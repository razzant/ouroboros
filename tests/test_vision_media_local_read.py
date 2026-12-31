"""Explicit media tool results through the ordinary loop and real API codecs."""
import base64
import hashlib
import io
import json
from pathlib import Path

import pytest

from tests._openrouter_wire import isolated  # noqa: F401 - fixture
from tests._vision_media_fixtures import GEMINI, MP4, PDF, PNG, _ALL, _carried, _catalog, _media_parts, _wav, official
from tests._vision_media_fixtures import chat as chat  # noqa: F401 - fixture


def _capture(model):
    from ouroboros.llm import LLMClient
    from ouroboros.physical_attempt_context import PhysicalAttemptContext
    from ouroboros.usage_accounting import bind_physical_attempt_context, last_physical_attempt_capture

    context = PhysicalAttemptContext("owner_low", "low", "cold_estimate", "test", "read-round", None, None, False, False)
    with bind_physical_attempt_context(context):
        LLMClient().chat([{"role": "user", "content": "inspect"}], model, max_tokens=16)
        capture = last_physical_attempt_capture()
    assert capture.state == "settled" and capture.physical_context.recipient
    return capture


def _tool(tmp_path, capture, *, model=GEMINI, content="Inspect these files"):
    from ouroboros.tools.registry import ToolRegistry

    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    ctx = registry._ctx
    ctx.active_model, ctx.task_id = model, "view-task"
    ctx._current_llm_call_meta = {"model": model, "physical_attempt_id": capture.attempt_id}
    ctx._usable_main_capture = capture
    ctx.messages = [{"role": "user", "content": content}, {"role": "assistant", "content": "", "tool_calls": [
        {"id": "call_local", "type": "function", "function": {"name": "view_media", "arguments": "{}"}}]}]
    return registry


def _read(registry, paths):
    from ouroboros.loop_tool_execution import process_tool_results

    args = {"paths": [str(path) for path in paths]}
    result = registry.execute_result("view_media", args)
    trace = {"tool_calls": []}
    process_tool_results([{"fn_name": "view_media", "tool_call_id": "call_local", "result": result.text,
                          "is_error": result.status != "ok", "tool_result": result, "args_for_log": args,
                          "tool_args": args, "round_id": "read-round"}], registry._ctx.messages, trace,
                         lambda _line: None, tools=registry)
    return result


def _send(messages, model, *, usage=None):
    from ouroboros.llm import LLMClient
    from ouroboros.tools.vision_media import project_media_originals

    prepared = project_media_originals(messages, model, usage=usage)
    return LLMClient().chat(messages=prepared, model=model, max_tokens=16)


def test_mixed_read_retains_only_refs_and_sends_the_exact_sources_to_the_same_chat(chat, tmp_path):
    from PIL import Image
    from ouroboros.tools.view_media import TOOL_MEDIA_REFS_KEY

    _catalog(_ALL)
    capture = _capture(GEMINI)
    image = io.BytesIO()
    Image.new("RGB", (12, 19), (0, 150, 91)).save(image, format="PNG")
    files = [("image.png", image.getvalue()), ("voice.wav", _wav()), ("doc.pdf", PDF), ("clip.mp4", MP4)]
    for name, raw in files:
        (tmp_path / name).write_bytes(raw)
    registry = _tool(tmp_path, capture)
    result = _read(registry, [name for name, _raw in files])
    assert result.status == "ok", result.text
    messages = registry._ctx.messages
    assert messages[-1]["role"] == "tool" and isinstance(messages[-1]["content"], str)
    assert len(messages[-1][TOOL_MEDIA_REFS_KEY]) == 4
    before = json.dumps(messages)
    assert not any(base64.b64encode(raw).decode() in before for _name, raw in files)
    _send(messages, GEMINI)
    body = json.loads(chat.sent[-1].content)
    assert [row["role"] for row in body["messages"]] == ["user", "assistant", "tool", "user"]
    assert body["messages"][-1]["content"][0]["text"].startswith("[SYSTEM NOTICE]")
    assert [_carried(part) for part in _media_parts(body)] == [raw for _name, raw in files]
    wire = chat.sent[-1].content.decode()
    assert all(key not in wire for key in (TOOL_MEDIA_REFS_KEY, "_media_original", "_tool_native_media", "tool_source"))
    assert json.dumps(messages) == before


@pytest.mark.parametrize("wire", ["OpenAI Responses", "Anthropic Messages"])
def test_native_result_role_survives_the_real_api_codec(chat, tmp_path, monkeypatch, wire):
    model, _url, observed = official(monkeypatch, wire)
    capture = _capture(model)
    files = [("page.pdf", PDF)] if wire == "OpenAI Responses" else [("image.png", PNG), ("page.pdf", PDF)]
    for name, raw in files:
        (tmp_path / name).write_bytes(raw)
    registry = _tool(tmp_path, capture, model=model)
    result = _read(registry, [name for name, _ in files])
    assert result.status == "ok", result.text
    _send(registry._ctx.messages, model)
    payload = observed[-1].body
    if wire == "OpenAI Responses":
        [output] = [row for row in payload["input"] if row.get("type") == "function_call_output"]
        parts = [p for p in output["output"] if p.get("type") == "input_file"]
    else:
        [output] = [part for row in payload["messages"] for part in row["content"] if part.get("type") == "tool_result"]
        parts = [p for p in output["content"] if p.get("type") != "text"]
        assert [p["type"] for p in parts] == ["image", "document"]
    assert [_carried(part) for part in parts] == [raw for _, raw in files]
    assert "_tool_native_media" not in json.dumps(payload)


def test_read_again_after_same_recipient_success_and_after_unknown(chat, tmp_path):
    from ouroboros.tools.vision_media import quarantine_unknown_tool_media, settle_media_seen

    _catalog(_ALL)
    capture = _capture(GEMINI)
    (tmp_path / "voice.wav").write_bytes(_wav())
    registry = _tool(tmp_path, capture)
    assert _read(registry, ["voice.wav"]).status == "ok"
    usage, messages = {}, registry._ctx.messages
    _send(messages, GEMINI, usage=usage)
    settle_media_seen(usage, registry._ctx, messages)
    messages.extend([{"role": "assistant", "content": "OK"}, {"role": "user", "content": "What about its ending?"}])
    _send(messages, GEMINI, usage=usage)
    assert [_carried(part) for part in _media_parts(json.loads(chat.sent[-1].content))] == [_wav()]
    quarantine_unknown_tool_media(usage)
    _send(messages, GEMINI, usage=usage)
    assert not _media_parts(json.loads(chat.sent[-1].content))
    assert "delivery is unknown" in chat.sent[-1].content.decode()


def test_owner_attachment_cannot_be_rebound_by_path(chat, tmp_path, monkeypatch):
    from ouroboros.tools.vision_media import MEDIA_REF_KEY

    _catalog(_ALL)
    owner_content = chat.message(("voice.wav", _wav()))
    [ref] = [b[MEDIA_REF_KEY] for b in owner_content if MEDIA_REF_KEY in b]
    monkeypatch.setenv("OPENROUTER_API_KEY", "other-synthetic-account")
    capture = _capture(GEMINI)
    registry = _tool(tmp_path, capture, content=owner_content)
    # The staged file's path and bytes are available locally; this guard is about recipient authority.
    monkeypatch.setattr("ouroboros.tools.vision._allowed_file_roots", lambda *_a, **_k: [chat.data])
    result = _read(registry, [ref["path"]])
    assert result.status == "error" and "no confirmed grant" in result.text
    assert not result.meta.get("_tool_media_refs")


@pytest.mark.parametrize("layout", ["direct", "headless", "task_drive", "nested"])
def test_staged_source_without_matching_row_cannot_be_rebound(chat, tmp_path, monkeypatch, layout):
    from ouroboros.artifacts import stage_task_attachments, task_artifact_dir_path
    from ouroboros.task_custody import HEADLESS_TASKS_DIR, TASK_DRIVES_DIR
    from ouroboros.tools.tool_result import TOOL_MEDIA_REFS_KEY

    _catalog(_ALL)
    capture = _capture(GEMINI)
    registry = _tool(tmp_path, capture)
    source = tmp_path / "voice.wav"
    source.write_bytes(_wav())
    task_id = "source-task"
    drive = tmp_path
    if layout in ("headless", "nested"):
        drive = drive / HEADLESS_TASKS_DIR / task_id / "data"
    if layout in ("task_drive", "nested"):
        drive = drive / TASK_DRIVES_DIR / task_id
    [entry] = stage_task_attachments(drive, task_id, [{"path": str(source)}])
    assert entry["status"] == "staged", entry
    path = task_artifact_dir_path(drive, task_id) / entry["relpath"]
    monkeypatch.setattr("ouroboros.tools.vision._allowed_file_roots", lambda *_a, **_k: [tmp_path.resolve()])
    result = _read(registry, [path])
    assert result.status == "error" and "no confirmed grant" in result.text
    assert not result.meta.get(TOOL_MEDIA_REFS_KEY)


def test_pdf_page_names_its_exact_source_and_another_picture_at_its_address_does_not(chat, tmp_path):
    from ouroboros.context_budget import TOOL_MEDIA_REFS_KEY
    from ouroboros.tool_access import resource_root_path
    from ouroboros.tools.view_media import record_cut
    from ouroboros.tools.vision_media import MEDIA_REF_KEY

    _catalog(_ALL)
    registry = _tool(tmp_path, _capture(GEMINI))
    ctx = registry._ctx
    source = tmp_path / "source.pdf"
    source.write_bytes(PDF)
    folder = "pdf_pages/cut"
    target = Path(resource_root_path(ctx, "artifact_store")) / folder / "page-2.png"
    target.parent.mkdir(parents=True)
    target.write_bytes(PNG)
    source_sha, cut_sha = hashlib.sha256(PDF).hexdigest(), hashlib.sha256(PNG).hexdigest()
    record_cut(ctx, target.parent, {
        "source_path": str(source.resolve()), "source_sha256": source_sha,
        "files": [{"file": target.name, "pages": "2", "sha256": cut_sha}], "pages_total": 3})
    result = registry.execute_result("view_media", {"paths": [str(target)]})
    [part] = result.meta[TOOL_MEDIA_REFS_KEY]
    assert part[MEDIA_REF_KEY]["tool_source"] == {  # the cut's own digest stays host-only beside its source's
        "source_path": str(source.resolve()), "source_sha256": source_sha,
        "access": "sample", "coverage": {"pages": "2", "of": 3}, "sample_sha256": cut_sha}
    target.write_bytes(PNG + b"different")
    changed = registry.execute_result("view_media", {"paths": [str(target)]})
    [part] = changed.meta[TOOL_MEDIA_REFS_KEY]  # an ordinary picture, never called the PDF's page
    assert part[MEDIA_REF_KEY]["tool_source"]["source_path"] == str(target)


def test_old_model_and_recipient_change_keep_text_and_send_no_new_file(chat, tmp_path, monkeypatch):
    _catalog(_ALL)
    capture = _capture(GEMINI)
    (tmp_path / "voice.wav").write_bytes(_wav())
    registry = _tool(tmp_path, capture)
    assert _read(registry, ["voice.wav"]).status == "ok"
    _catalog(["text", "image"])
    _send(registry._ctx.messages, GEMINI)
    assert not _media_parts(json.loads(chat.sent[-1].content))
    assert "lists no audio input" in chat.sent[-1].content.decode()
    _catalog(_ALL)
    monkeypatch.setenv("OPENROUTER_API_KEY", "other-synthetic-account")
    _send(registry._ctx.messages, GEMINI)
    assert not _media_parts(json.loads(chat.sent[-1].content))
    assert "not the route it was attached for" in chat.sent[-1].content.decode()


@pytest.mark.parametrize("ordinary,width", [(0, 8000), (20, 2000)])
def test_tool_picture_uses_anthropic_limits_with_owner_pictures(chat, tmp_path, monkeypatch, ordinary, width):
    from PIL import Image

    from ouroboros.loop_llm_call import _prepare_main_messages
    from ouroboros.llm import LLMClient
    from ouroboros.usage_accounting import last_physical_attempt_capture
    from ouroboros.vision_routing import candidate_images

    monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", "inline")
    model, _, sent = official(monkeypatch, "Anthropic Messages")
    source = tmp_path / "wide.png"
    Image.new("RGB", (9000, 24), "turquoise").save(source)
    original = source.read_bytes()
    small = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(PNG).decode()}}
    registry = _tool(tmp_path, _capture(model), model=model, content=[{"type": "text", "text": "Look."},
                                                                      *[small] * ordinary])
    assert _read(registry, [source.name]).status == "ok"
    messages, usage, llm = registry._ctx.messages, {}, LLMClient()
    prepared = _prepare_main_messages(messages, model=model, llm=llm, accumulated_usage=usage, drive_root=chat.data,
                                     task_id="view-task", event_queue=None, use_local=False)
    llm.chat(prepared, model, max_tokens=16)
    [output] = [p for row in sent[-1].body["messages"] for p in row["content"] if p.get("type") == "tool_result"]
    [picture] = [p for p in output["content"] if p.get("type") == "image"]
    with Image.open(io.BytesIO(_carried(picture))) as actual:
        assert actual.width == width and actual.height > 0
    [rep] = list(usage["_media_projection"]["parts"].values())
    assert rep["image_form"] == "prepared" and rep["image_digest"] in candidate_images(last_physical_attempt_capture())
    assert rep["tool_source"]["source_sha256"] == hashlib.sha256(original).hexdigest()
    assert source.read_bytes() == original
    assert all(key not in json.dumps(sent[-1].body) for key in ("_tool_image", "_image_form", "image_digest", "tool_source"))


@pytest.mark.parametrize("mode", ["off", "caption", "auto"])
def test_a_picture_a_tool_opened_is_described_by_the_chosen_vision_as_a_photo_is(chat, tmp_path, monkeypatch, mode):
    from ouroboros.loop_llm_call import _prepare_main_messages
    from ouroboros.llm import LLMClient

    monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", mode)
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", "openrouter::other-payer")
    _catalog(_ALL)
    registry = _tool(tmp_path, _capture(GEMINI))
    (tmp_path / "dot.png").write_bytes(PNG)
    assert _read(registry, ["dot.png"]).status == "ok"
    monkeypatch.setattr("ouroboros.vision_routing.supports_vision", lambda *_a, **_k: False)
    asked = []
    monkeypatch.setattr(LLMClient, "vision_query", lambda *_a, model, **_k: (
        asked.append(model), ("A turquoise dot.", {}))[1])
    usage, llm = {}, LLMClient()
    prepared = _prepare_main_messages(registry._ctx.messages, model=GEMINI, llm=llm, accumulated_usage=usage,
                                     drive_root=chat.data, task_id="view-task", event_queue=None, use_local=False)
    llm.chat(prepared, GEMINI, max_tokens=16)
    assert len(chat.sent) == 2 and not _media_parts(json.loads(chat.sent[-1].content))
    assert asked == ([] if mode == "off" else ["openrouter::other-payer"])
    assert ("A turquoise dot." in chat.sent[-1].content.decode()) is (mode != "off")


@pytest.mark.parametrize("wire", ["OpenAI Responses", "Anthropic Messages"])
def test_tool_envelopes_separate_mixed_refusals_from_image_refusals(chat, tmp_path, monkeypatch, wire):
    from types import SimpleNamespace

    from ouroboros.usage_accounting import last_physical_attempt_capture
    from ouroboros.vision_routing import candidate_images, image_refusal

    model, _, _ = official(monkeypatch, wire)
    files = {"page.pdf": PDF, "dot.png": PNG}
    if wire == "OpenAI Responses":
        files["tone.wav"] = _wav()
    for name, raw in files.items():
        (tmp_path / name).write_bytes(raw)
    for original in [None, *(name for name in files if name != "dot.png")]:
        registry = _tool(tmp_path, _capture(model), model=model)
        assert _read(registry, ["dot.png", original] if original else ["dot.png"]).status == "ok"
        _send(registry._ctx.messages, model)
        capture = last_physical_attempt_capture()
        failed = SimpleNamespace(candidate_raw_sha256=capture.candidate_raw_sha256, provider_status_code=422)
        assert len(candidate_images(failed)) == 1  # this image really traveled inside the tool envelope
        refusal = image_refusal({"_last_llm_error_kind": "bad_request"}, failed)
        assert refusal["digests"] == candidate_images(failed) and ("beside_original" in refusal) is bool(original), original

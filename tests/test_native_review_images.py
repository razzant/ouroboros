"""Pixels, not paths/captions, cross the native review's tool-round boundary."""
import base64
import copy
import dataclasses
import hashlib
import io
import json
import pathlib
import random
import threading
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from ouroboros import review_native_episode as native
from ouroboros.artifacts import read_actor_source_bytes, store_task_artifact_bytes
from ouroboros.tools import vision
from ouroboros.tools.registry import ToolContext, ToolRegistry
from tests.test_commit_review_task_evidence import (
    evidence_context as _evidence_context, model_response, tool_response,
)
from tests.test_native_tool_round_executor import _assignment, _ScriptedLLM, _tool_call, _VERDICT

evidence_context = _evidence_context


@pytest.fixture
def screenshot():
    # Realistic dimensions, detail and >120K bytes: catches accidental text paging of base64.
    image = Image.frombytes("RGB", (1100, 750), random.Random(43).randbytes(1100 * 750 * 3))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 1099, 85), fill="#36252b")
    draw.rectangle((100, 140, 920, 550), fill="#713746")
    draw.text((125, 170), "Main -> this work   17:19", fill="white")
    draw.rectangle((125, 240, 885, 400), fill="#284576")
    draw.text((145, 270), "Your words: the note is from another room.", fill="white")
    raw = io.BytesIO()
    image.save(raw, format="PNG")
    assert len(raw.getvalue()) > 120_000
    return raw.getvalue()


@pytest.fixture(autouse=True)
def image_capability(monkeypatch):
    # Offline, exact route fact; tests exercise True, False and unknown explicitly.
    monkeypatch.setattr("ouroboros.vision_routing.supports_vision", lambda *a, **kw: True)


def _executor(tmp_path, path, *, llm=None, data=None):
    repo = tmp_path / "repo"
    repo.mkdir(exist_ok=True)
    (repo / "source.txt").write_text("The text source remains reviewable.")
    if llm is None:
        llm = _ScriptedLLM([
            {"tool_calls": [_tool_call("view_image", {"path": str(path)}, "picture"),
                            _tool_call("read_file", {"path": "source.txt"}, "text")]},
            {"content": _VERDICT},
        ])
    assignment = dataclasses.replace(_assignment(repo, llm), custody_root=data or tmp_path / "data")
    return native.NativeToolRoundReviewExecutor(assignment, llm=llm), llm


def _parts(call):
    return [part for message in call["messages"] if isinstance(message.get("content"), list)
            for part in message["content"] if part.get("type") == "image_url"]


def _receipt(result):
    return next(row["image_attachment"] for row in result.usage["native_tool_receipts"] if row["tool"] == "view_image")


def _shot(tmp_path, raw):
    path = tmp_path / "data" / "uploads" / "frame.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return path


@pytest.mark.parametrize("capability", [True, None])
def test_retained_screenshot_reaches_next_request_after_all_tool_replies(tmp_path, screenshot, monkeypatch, capability):
    monkeypatch.setattr("ouroboros.vision_routing.supports_vision", lambda *a, **kw: capability)
    path = _shot(tmp_path, screenshot)
    executor, llm = _executor(tmp_path, path)
    result = executor.execute()
    assert result.raw_text == _VERDICT and len(llm.calls) == 2
    assert "view_image" in {tool["function"]["name"] for tool in llm.calls[0]["tools"]}
    second = llm.calls[1]
    assert [m["role"] for m in second["messages"]][-4:] == ["assistant", "tool", "tool", "user"]
    assert [m["tool_call_id"] for m in second["messages"] if m["role"] == "tool"] == ["picture", "text"]
    assert len(_parts(second)) == 1
    pixels = base64.b64decode(_parts(second)[0]["image_url"]["url"].split(",", 1)[1])
    assert pixels == screenshot
    fact = _receipt(result)
    digest = hashlib.sha256(screenshot).hexdigest()
    assert fact["status"] == "delivered" and fact["delivered"] is True
    assert fact["source_sha256"] == fact["deliveries"][0]["sha256"] == digest
    assert fact["deliveries"][0]["round"] == 2 and fact["deliveries"][0]["bytes"] == len(screenshot)
    assert pathlib.Path(fact["source_path"]).read_bytes() == screenshot
    size = native._wire_size(second["messages"], second["tools"])
    assert size > len(screenshot) and result.usage["native_transcript_chars"] == size
    assert result.usage["native_context"]["serialized_chars"] == size
    assert result.usage["native_context"]["images"] == [fact]
    history = json.loads(read_actor_source_bytes(executor.assignment.custody_root, "t-native",
                                                result.usage["native_history_source"]))
    assert history["read_receipts"][0]["image_attachment"] == fact
    final_round = json.loads(read_actor_source_bytes(executor.assignment.custody_root, "t-native",
                                                    history["round_sources"][-1]))
    assert final_round["read_receipts"][0]["image_attachment"]["delivered"] is True
    from tests.test_delivery_cache_projection import _wires
    for wire in _wires(second["messages"], monkeypatch).values():
        encoded = json.dumps(wire)
        assert "_review_image_id" not in encoded and "_source_sha256" not in encoded
        assert _parts({"messages": wire["messages"]}) or any(
            part.get("type") == "image" for message in wire["messages"]
            if isinstance(message.get("content"), list) for part in message["content"])


@pytest.mark.parametrize("gap", ["route", "missing", "roots"])
def test_image_gap_keeps_text_and_verdict_without_delivery_claim(tmp_path, screenshot, monkeypatch, gap):
    path = _shot(tmp_path, screenshot)
    expected = ""
    if gap == "route":
        monkeypatch.setattr("ouroboros.vision_routing.supports_vision", lambda *a, **kw: False)
        expected = "no image input"
    elif gap == "missing":
        path.unlink()
        expected = "FILE_NOT_FOUND"
    elif gap == "mime":
        path.write_bytes(b"this is text, despite the PNG suffix")
        expected = "supported image"
    elif gap == "size":
        monkeypatch.setattr(vision, "_VLM_MAX_FILE_BYTES", len(screenshot) - 1)
        expected = "too large"
    elif gap == "roots":
        monkeypatch.setattr(vision, "_allowed_file_roots", lambda *a, **kw: [tmp_path / "other"])
        expected = "file_path must be inside"
    executor, llm = _executor(tmp_path, path)
    if gap == "local":
        executor.assignment = dataclasses.replace(executor.assignment,
                                                  slot=dataclasses.replace(executor.assignment.slot, use_local=True))
        expected = "local"
    result = executor.execute()
    assert result.raw_text == _VERDICT and not _parts(llm.calls[1])
    tool_text = next(m["content"] for m in llm.calls[1]["messages"] if m.get("tool_call_id") == "picture")
    assert expected in tool_text, tool_text
    assert "text source remains reviewable" in str(llm.calls[1]["messages"])
    fact = _receipt(result)
    assert fact["status"] == "unavailable" and fact["delivered"] is False
    assert expected in fact["reason"] and not fact.get("deliveries")


def test_author_evidence_retained_original_opens_after_temporary_path_deleted(evidence_context, screenshot):
    from ouroboros.review_evidence import capture_commit_review_evidence
    from ouroboros.loop_tool_execution import _typed_result_metadata

    ctx = evidence_context
    path = ctx.repo_dir / "temporary.png"
    path.write_bytes(screenshot)
    ctx.messages = []
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    typed = registry.execute_result("view_image", {"path": str(path)})
    assert typed.status == "ok", typed.text
    observation = typed.meta["image_attachment"]
    text = typed.text
    # The author's child drive and canonical data plane differ, as in a delegated task.
    retained = pathlib.Path(observation["source_path"])
    assert retained.is_relative_to(pathlib.Path(ctx.budget_drive_root))
    meta = _typed_result_metadata("view_image", text, False, typed)
    model_response(ctx, "before", "Open the screenshot")
    row = tool_response(ctx, "picture", "before", args={"path": str(path)}, result=text)
    row["image_attachment"] = meta["image_attachment"]
    model_response(ctx, "after", "The address line is visible.")
    source = capture_commit_review_evidence(ctx)
    exact = read_actor_source_bytes(ctx.budget_drive_root, ctx.task_id, source["source_ref"]).decode()
    # The evidence text is JSON: the path appears as its JSON string (escaped backslashes on Windows).
    assert json.dumps(str(retained), ensure_ascii=False) in exact and observation["source_sha256"] in exact
    path.unlink()
    executor, llm = _executor(ctx.repo_dir.parent, retained, data=pathlib.Path(source["data_root"]))
    result = executor.execute()
    assert _receipt(result)["delivered"] and _parts(llm.calls[1])
    assert _receipt(result)["source_sha256"] == hashlib.sha256(screenshot).hexdigest()


@pytest.mark.parametrize("child_drive", [False, True])
def test_result_review_produced_artifact_is_readable_with_same_roots(tmp_path, screenshot, child_drive):
    from ouroboros.tools.review_result import produced_material

    data = tmp_path / "data"
    producer_root = data / "state" / "headless_tasks" / "t-native" / "data" if child_drive else data
    store_task_artifact_bytes(producer_root, "t-native", "screen.png", screenshot)
    ctx = ToolContext(repo_dir=tmp_path / "repo", drive_root=producer_root, budget_drive_root=str(data), task_id="t-native")
    produced = produced_material(ctx)
    path = next(row["path"] for row in produced["files"] if row["path"].endswith("screen.png"))
    executor, llm = _executor(tmp_path, path)
    result = executor.execute()
    assert _receipt(result)["delivered"] and _parts(llm.calls[1])


def test_a_relative_view_reads_the_reviewed_tree_not_the_process_directory(tmp_path, screenshot, monkeypatch):
    other = io.BytesIO()
    Image.new("RGB", (32, 16), (200, 30, 30)).save(other, format="PNG")
    for root, raw in ((tmp_path / "repo", screenshot), (tmp_path / "serving", other.getvalue())):
        (root / "shots").mkdir(parents=True)
        (root / "shots" / "frame.png").write_bytes(raw)
    monkeypatch.chdir(tmp_path / "serving")

    executor, llm = _executor(tmp_path, "shots/frame.png")
    result = executor.execute()

    assert _receipt(result)["source_sha256"] == hashlib.sha256(screenshot).hexdigest()
    assert base64.b64decode(_parts(llm.calls[1])[0]["image_url"]["url"].split(",", 1)[1]) == screenshot


def test_abandoned_worker_cannot_attach_after_episode_returns(tmp_path, screenshot, monkeypatch):
    path = _shot(tmp_path, screenshot)
    release, finished = threading.Event(), threading.Event()
    original = vision._view_image

    def slow(ctx, **args):
        assert release.wait(10)
        try:
            return original(ctx, **args)
        finally:
            finished.set()

    monkeypatch.setattr(vision, "_view_image", slow)
    from ouroboros import loop_tool_execution
    normal_timeout = loop_tool_execution._get_tool_timeout
    monkeypatch.setattr(loop_tool_execution, "_get_tool_timeout",
                        lambda registry, name, args: 0.05 if name == "view_image" else normal_timeout(registry, name, args))
    executor, llm = _executor(tmp_path, path)
    try:
        result = executor.execute()
        before = copy.deepcopy(executor._images.sent_messages)
        facts = copy.deepcopy(result.usage["native_tool_receipts"])
        assert not _parts(llm.calls[1]) and _receipt(result)["delivered"] is False
        assert result.usage["native_source_gap"] == "native_tool_abandoned"
    finally:
        release.set()
    assert finished.wait(10)
    assert executor._images.sent_messages == before and result.usage["native_tool_receipts"] == facts
    assert executor._images.pending == []


@pytest.mark.parametrize("overflow", [True, False])
def test_only_actual_window_refusal_withholds_image_and_preserves_original(tmp_path, screenshot, overflow):
    path = _shot(tmp_path, screenshot)

    class WindowReviewer(_ScriptedLLM):
        def chat(self, **kwargs):
            if len(self.calls) == 1 and overflow:
                self.calls.append(copy.deepcopy(kwargs))
                error = RuntimeError("request exceeds provider window")
                error.code = "context_length_exceeded"
                error.physical_attempt_capture = SimpleNamespace(state="settled", attempt_id="image-refusal",
                                                                 provider_status_code=400)
                raise error
            return super().chat(**kwargs)

    llm = WindowReviewer([{"tool_calls": [_tool_call("view_image", {"path": str(path)}, "picture")]},
                          {"content": _VERDICT}])
    executor, _ = _executor(tmp_path, path, llm=llm)
    result = executor.execute()
    assert result.raw_text == _VERDICT and _parts(llm.calls[1])
    fact = _receipt(result)
    assert pathlib.Path(fact["source_path"]).read_bytes() == screenshot
    if overflow:
        assert len(llm.calls) == 3 and not _parts(llm.calls[2])
        assert "provider context window" in str(llm.calls[2]["messages"])
        assert fact["delivered"] is False and not fact.get("deliveries")
        refused = fact["refused_requests"][0]
        assert refused["bytes"] == len(screenshot) and refused["sha256"] == hashlib.sha256(screenshot).hexdigest()
        assert refused["serialized_chars"] == native._wire_size(llm.calls[1]["messages"], llm.calls[1]["tools"])
        assert result.usage["native_rounds"] == 3
    else:
        assert len(llm.calls) == 2 and fact["delivered"] is True


def test_a_late_strict_stamp_failure_ends_the_episode_instead_of_resending_without_the_image(tmp_path, screenshot):
    """#1652: a window refusal the provider completed would continue the episode without the image;
    after a strict paid stamp failed for that send the episode stops there with the refusal raised."""
    from ouroboros.review_dispatch import ReviewPaidStamp

    path = _shot(tmp_path, screenshot)

    class WindowReviewer(_ScriptedLLM):
        def chat(self, **kwargs):
            if len(self.calls) == 1:
                self.calls.append(copy.deepcopy(kwargs))
                error = RuntimeError("request exceeds provider window")
                error.code = "context_length_exceeded"
                error.physical_attempt_capture = SimpleNamespace(state="settled", attempt_id="image-refusal",
                                                                 provider_status_code=400)
                raise error
            return super().chat(**kwargs)

    def refuse():
        raise RuntimeError("commit review paid write-ahead could not be verified")

    llm = WindowReviewer([{"tool_calls": [_tool_call("view_image", {"path": str(path)}, "picture")]},
                          {"content": _VERDICT}])
    executor, _ = _executor(tmp_path, path, llm=llm)
    executor.assignment = dataclasses.replace(executor.assignment, dispatch_stamp=ReviewPaidStamp(refuse, fail_closed=True))
    with pytest.raises(RuntimeError, match="request exceeds provider window"):
        executor.execute()
    assert len(llm.calls) == 2, "no send without the image after the failed strict stamp"


def test_route_switch_reprepares_original_without_delivering_caption(tmp_path, screenshot, monkeypatch):
    path = _shot(tmp_path, screenshot)
    executor, _ = _executor(tmp_path, path)
    registry, schemas, messages, _ = executor._open_episode(str(tmp_path / "repo"), str(tmp_path / "data"))
    call = _tool_call("view_image", {"path": str(path)}, "picture")
    messages.append({"role": "assistant", "tool_calls": [call]})
    executor._complete_tool_round(registry, [call], {}, messages, schemas, 1)
    monkeypatch.setattr("ouroboros.vision_routing.supports_vision", lambda *a, **kw: False)
    values = executor._chat_kwargs(messages, schemas, 1000)
    assert not _parts(values)
    monkeypatch.setattr("ouroboros.vision_routing.supports_vision", lambda *a, **kw: True)
    values["model"] = "openai/vision-reviewer"
    updated = executor._reprepare_model_call(values, messages=messages)
    assert base64.b64decode(_parts(updated)[0]["image_url"]["url"].split(",", 1)[1]) == screenshot
    assert executor._images.facts["1:picture"]["delivered"] is False  # Preparation is not a send.


def test_reused_call_id_does_not_credit_failed_read_with_an_older_image(tmp_path, screenshot):
    path = _shot(tmp_path, screenshot)
    llm = _ScriptedLLM([
        {"tool_calls": [_tool_call("view_image", {"path": str(path)}, "picture")]},
        {"tool_calls": [_tool_call("view_image", {"path": str(path.parent / 'missing.png')}, "picture")]},
        {"content": _VERDICT},
    ])
    executor, _ = _executor(tmp_path, path, llm=llm)
    result = executor.execute()
    first, second = [row["image_attachment"] for row in result.usage["native_tool_receipts"]]
    assert first["delivered"] and len(first["deliveries"]) == 2
    assert second["delivered"] is False and not second.get("deliveries")
    assert "FILE_NOT_FOUND" in second["reason"]


@pytest.mark.parametrize("rejected", [True, False])
def test_unknown_route_completed_image_refusal_continues_with_named_gap(tmp_path, screenshot, monkeypatch, rejected):
    import httpx
    import openai

    monkeypatch.setattr("ouroboros.vision_routing.supports_vision", lambda *a, **kw: None)
    path = _shot(tmp_path, screenshot)

    class RejectingReviewer(_ScriptedLLM):
        def chat(self, **kwargs):
            if len(self.calls) == 1 and rejected:
                self.calls.append(copy.deepcopy(kwargs))
                error = openai.BadRequestError("image input unsupported", body={"code": "unsupported_image"},
                    response=httpx.Response(400, request=httpx.Request("POST", "https://provider.invalid/chat")))
                error.physical_attempt_capture = SimpleNamespace(state="settled", attempt_id="image-refusal",
                    provider_status_code=400, provider_code="unsupported_image", provider_error="image input unsupported")
                raise error
            return super().chat(**kwargs)

    llm = RejectingReviewer([{"tool_calls": [_tool_call("view_image", {"path": str(path)}, "picture")]},
                            {"content": _VERDICT}])
    executor, _ = _executor(tmp_path, path, llm=llm)
    result = executor.execute()
    assert result.raw_text == _VERDICT and _parts(llm.calls[1])
    if rejected:
        assert not _parts(llm.calls[2]) and "unsupported_image" in str(llm.calls[2]["messages"])
        assert _receipt(result)["delivered"] is False and not _receipt(result).get("deliveries")
    else:
        assert _receipt(result)["delivered"] and len(llm.calls) == 2


def test_dispatched_transport_failure_never_claims_visual_inspection(tmp_path, screenshot):
    path = _shot(tmp_path, screenshot)

    class BrokenReviewer(_ScriptedLLM):
        def chat(self, **kwargs):
            if len(self.calls) == 1:
                self.calls.append(copy.deepcopy(kwargs))
                error = RuntimeError("connection lost after dispatch")
                error.physical_attempt_capture = SimpleNamespace(state="dispatched", attempt_id="image-send",
                                                                 provider_status_code=None)
                raise error
            return super().chat(**kwargs)

    llm = BrokenReviewer([{"tool_calls": [_tool_call("view_image", {"path": str(path)}, "picture")]}])
    executor, _ = _executor(tmp_path, path, llm=llm)
    with pytest.raises(RuntimeError, match="connection lost"):
        executor.execute()
    facts = executor.failure_custody()
    image = facts["native_tool_receipts"][0]["image_attachment"]
    assert image["status"] == "unconfirmed" and image["delivered"] is False and not image.get("deliveries")
    assert facts["native_transcript_chars"] == native._wire_size(llm.calls[1]["messages"], llm.calls[1]["tools"])


# --- The author's frames (review_frames) on the tool-round and packet routes. ---

def _authored(tmp_path, data, frames, task_id="t-native"):
    from ouroboros.review_frames import freeze_frames_manifest

    folder = tmp_path / "shots"
    folder.mkdir(exist_ok=True)
    rows = []
    for index, (name, raw) in enumerate(frames.items()):
        (folder / name).write_bytes(raw)
        rows.append({"id": f"f{index + 1}", "path": name, "screen": f"screen {index + 1}", "state": "loaded",
                     "size": "1100x750", "theme": "dark", "engine": "Chromium", "surface": "desktop shell",
                     "phase": "before" if index == 0 else "after"})
    (folder / "frames.json").write_text(json.dumps({"frames": rows, "not_taken": [
        {"what": "phone landscape", "reason": "no touch emulation here"}]}), encoding="utf-8")
    return freeze_frames_manifest(folder / "frames.json", data_root=data, task_id=task_id)


def _printed_call(section):
    """The tool call a tool-round seat's brief prints for a frame, exactly as printed: ``(tool, {argument: value})``."""
    import re

    tool, argument, value = re.search(r'(\w+)\((\w+)="([^"]+)"\)', section).groups()
    return tool, {argument: value}


def test_a_tool_round_seat_opens_the_authors_frozen_frame_with_the_call_its_brief_prints(tmp_path, screenshot):
    from ouroboros.review_frames import frames_section

    data = tmp_path / "data"
    exhibit = _authored(tmp_path, data, {"after.png": screenshot})
    tool, arguments = _printed_call(frames_section(exhibit, delivery="native"))
    (tmp_path / "shots" / "after.png").write_bytes(b"edited after the freeze")

    def follow(call):  # the seat makes this call, argument name included, through its inspection registry
        llm = _ScriptedLLM([{"tool_calls": [_tool_call(tool, call, "picture")]}, {"content": _VERDICT}])
        executor, _ = _executor(tmp_path, "", llm=llm, data=data)  # the seat's admitted root is its data root
        return _receipt(executor.execute()), llm
    fact, llm = follow(arguments)
    assert fact["delivered"] and fact["source_sha256"] == exhibit["frames"][0]["sha256"], fact
    assert base64.b64decode(_parts(llm.calls[1])[0]["image_url"]["url"].split(",", 1)[1]) == screenshot
    # The tool refuses another spelling of its argument: the brief must print the one it takes.
    [value] = arguments.values()
    refused, _ = follow({"file_path": value})
    assert refused["delivered"] is False and "file_path" in refused["reason"], refused


def _packet(exhibit, llm, *, model="openai/vision-fixture", use_local=False):
    from ouroboros.review_execution import ApiChatReviewExecutor, ReviewAssignment
    from ouroboros.review_records import ReviewRequest, ReviewSlot

    request = ReviewRequest(surface="multi_model_review", goal="review", task_id="t-native",
                            messages=[{"role": "system", "content": "rules"}, {"role": "user", "content": "PACKET"}],
                            evidence={"authored_frames": exhibit} if exhibit else {})
    return ApiChatReviewExecutor(ReviewAssignment(request=request, slot=ReviewSlot(
        slot_id="p1", model=model, use_local=use_local), call_id="op-packet"), llm=llm)


def _sent_images(call):
    blocks = call["messages"][-1]["content"]
    return [(blocks[i - 1]["text"], base64.b64decode(block["image_url"]["url"].split(",", 1)[1]))
            for i, block in enumerate(blocks) if isinstance(block, dict) and block.get("type") == "image_url"]


def test_a_packet_seat_that_takes_images_receives_each_frames_pixels_beside_its_label(tmp_path):
    from tests.test_commit_review_task_evidence import _png

    before, after = _png("red"), _png("blue")
    exhibit = _authored(tmp_path, tmp_path / "data", {"before.png": before, "after.png": after})
    llm = _ScriptedLLM([{"content": _VERDICT}])
    executor = _packet(exhibit, llm)
    assert executor.execute().raw_text == _VERDICT
    images = _sent_images(llm.calls[0])
    assert [(label.split(":")[0], raw) for label, raw in images] == [
        ("Image of frame f1", before), ("Image of frame f2", after)]
    assert "screen=screen 1" in images[0][0] and "phase=before" in images[0][0] and "phase=after" in images[1][0]
    assert "2 of 2 frozen frames are attached" in str(llm.calls[0]["messages"][-1])
    assert executor._frames_sent is True
    # The prompt record keeps the text packet: labels and digests travel in its text, never pixels.
    assert executor.prompt_payload()["messages"] == executor.assignment.request.messages
    assert "base64" not in json.dumps(executor.prompt_payload())


@pytest.mark.parametrize("why", ["metadata", "local", "none"])
def test_a_packet_seat_that_cannot_take_images_gets_the_labels_and_why_never_an_image(tmp_path, monkeypatch, why):
    from tests.test_commit_review_task_evidence import _png

    exhibit = _authored(tmp_path, tmp_path / "data", {"after.png": _png("red")}) if why != "none" else {}
    if why == "metadata":
        monkeypatch.setattr("ouroboros.vision_routing.supports_vision", lambda *a, **kw: False)
    llm = _ScriptedLLM([{"content": _VERDICT}])
    executor = _packet(exhibit, llm, use_local=why == "local")
    assert executor.execute().raw_text == _VERDICT
    sent = llm.calls[0]["messages"]
    assert not _parts(llm.calls[0])
    if why == "none":  # a request without frames sends today's messages unchanged
        assert sent == executor.messages == executor.assignment.request.messages
        return
    note = sent[-1]["content"][-1]["text"]
    assert "0 of 1 frozen frames are attached" in note and "not delivered to this reviewer" in note
    assert "frame f1" in note and '"not seen"' in note
    assert ("no image input" in note) if why == "metadata" else len(note.split("not delivered to this reviewer: ", 1)[1]) > 2


def test_a_provider_that_refuses_the_frames_hears_the_same_request_again_with_the_refusal_stated(tmp_path):
    import httpx
    import openai
    from tests.test_commit_review_task_evidence import _png

    exhibit = _authored(tmp_path, tmp_path / "data", {"after.png": _png("red")})

    class RefusingImages(_ScriptedLLM):
        def chat(self, **kwargs):
            if not self.calls:
                self.calls.append(copy.deepcopy(kwargs))
                error = openai.BadRequestError("image input unsupported", body={"code": "unsupported_image"},
                    response=httpx.Response(400, request=httpx.Request("POST", "https://provider.invalid/chat")))
                error.physical_attempt_capture = SimpleNamespace(state="settled", attempt_id="frames-refusal",
                    provider_status_code=400, provider_code="unsupported_image", provider_error="image input unsupported")
                raise error
            return super().chat(**kwargs)
    llm = RefusingImages([{"content": _VERDICT}])
    assert _packet(exhibit, llm).execute().raw_text == _VERDICT
    assert len(llm.calls) == 2 and _parts(llm.calls[0]) and not _parts(llm.calls[1])
    note = llm.calls[1]["messages"][-1]["content"][-1]["text"]
    assert "provider refused the request containing this image" in note and "unsupported_image" in note

    class Broken(_ScriptedLLM):  # any other failure stays the send's own failure, never a resend
        def chat(self, **kwargs):
            self.calls.append(copy.deepcopy(kwargs))
            raise RuntimeError("connection lost")
    broken = Broken([])
    with pytest.raises(RuntimeError, match="connection lost"):
        _packet(exhibit, broken).execute()
    assert len(broken.calls) == 1


def test_the_delivery_note_counts_what_the_routes_preparation_left_as_an_image(tmp_path, monkeypatch):
    """One good frame and one whose image the route's own preparation replaces: the note says one arrived and names
    the other with the preparation's reason; with no image left, nothing is said to have been sent."""
    from ouroboros import vision_image_limits
    from ouroboros.review_frames import frames_for_send
    from tests.test_commit_review_task_evidence import _png

    good, bad = _png("green"), _png("red")
    data = tmp_path / "data"

    def prepare(block, model):  # the route seam: this route cannot represent the second frame
        if base64.b64decode(block["image_url"]["url"].split(",", 1)[1]) == bad:
            raise ValueError("IMAGE_ROUTE_FORMAT_UNSUPPORTED: this route cannot take the image")
        return block, ""
    monkeypatch.setattr(vision_image_limits, "prepare_image_block_for_route", prepare)
    executor = _packet(_authored(tmp_path, data, {"good.png": good, "bad.png": bad}), None)
    sent = frames_for_send(executor)
    assert [(label.split(":")[0], raw) for label, raw in _sent_images({"messages": sent})] == [("Image of frame f1", good)]
    note = next(block["text"] for block in sent[-1]["content"] if "Delivery of the author's frames" in block.get("text", ""))
    assert "1 of 2 frozen frames are attached" in note and executor._frames_sent is True
    gap = next(line for line in note.splitlines() if "not delivered to this reviewer" in line)
    assert "frame f2" in gap and "IMAGE_ROUTE_FORMAT_UNSUPPORTED" in gap and "frame f1" not in gap
    (tmp_path / "alone").mkdir()
    alone = _packet(_authored(tmp_path / "alone", data, {"bad.png": bad}), None)
    only = frames_for_send(alone)
    assert "0 of 1 frozen frames are attached" in str(only[-1]) and not _parts({"messages": only})
    assert alone._frames_sent is False  # no pixels went: a later refusal is never read as a refusal of images


def test_a_framed_send_prepares_the_image_blocks_the_packet_itself_carried(tmp_path, monkeypatch):
    """A caller's own BMP in the packet's user turn beside one authored PNG, on a route that takes no BMP (the direct
    Anthropic endpoint): the adapter receives no BMP, and the note counts the authored frame alone. The same request
    without frames goes as it is, as before."""
    from tests.test_commit_review_task_evidence import _png

    raw = io.BytesIO()
    Image.new("RGB", (2, 2)).save(raw, format="BMP")
    own = {"type": "image_url", "image_url": {"url": "data:image/bmp;base64," + base64.b64encode(raw.getvalue()).decode("ascii")}}
    monkeypatch.setattr("ouroboros.llm.LLMClient._resolve_remote_target",
                        lambda self, model: {"provider": "anthropic", "base_url": "https://api.anthropic.com/v1"})

    def send(exhibit):
        llm = _ScriptedLLM([{"content": _VERDICT}])
        executor = _packet(exhibit, llm)
        request = dataclasses.replace(executor.assignment.request, messages=[
            {"role": "user", "content": [{"type": "text", "text": "PACKET"}, own]}])
        executor.assignment = dataclasses.replace(executor.assignment, request=request)
        assert executor.execute().raw_text == _VERDICT
        return llm.calls[0], executor
    call, executor = send(_authored(tmp_path, tmp_path / "data", {"after.png": _png("red")}))
    media = [part["image_url"]["url"].split(";")[0] for part in _parts(call)]
    assert media == ["data:image/png", "data:image/png"], "the packet's own BMP reached a route that takes none"
    assert "1 of 1 frozen frames are attached" in str(call["messages"][-1]) and executor._frames_sent is True
    plain, executor = send({})
    assert plain["messages"] == executor.assignment.request.messages and executor._frames_sent is False


def test_frames_on_a_request_without_a_user_turn_leave_its_messages_as_they_are(tmp_path):
    from ouroboros.review_frames import frames_for_send
    from tests.test_commit_review_task_evidence import _png

    executor = _packet(_authored(tmp_path, tmp_path / "data", {"after.png": _png("red")}), None)
    executor._messages = [{"role": "system", "content": "rules"}]
    assert frames_for_send(executor) is executor.messages and executor._frames_sent is False
    executor._messages = [{"role": "user", "content": "PACKET"}]  # the working case: a user turn takes the frames
    assert _parts({"messages": frames_for_send(executor)}) and executor._frames_sent is True


def test_only_a_providers_refusal_of_the_images_buys_the_second_send(tmp_path):
    """The owner's controls, an interrupt, a cancellation, a failed strict paid stamp and a cancelled retry leave one
    send, whatever their words say; a provider's real refusal of the images still gets its resend without them, and
    the seat's costs hold both sends."""
    import asyncio

    import httpx
    import openai
    from ouroboros.budget_pause import BudgetPauseRequested
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.owner_pause import OwnerPauseRefused
    from ouroboros.review_dispatch import ReviewPaidStamp
    from ouroboros.review_native_images import image_refusal_reason
    from ouroboros.usage_accounting import BudgetExceeded
    from ouroboros.usage_ledger import BillingAuthorityUnavailable, ControlAuthorityUnavailable
    from tests.test_commit_review_task_evidence import _png

    exhibit = _authored(tmp_path, tmp_path / "data", {"after.png": _png("red")})
    words = "this model's maximum context length is 1 tokens; context length exceeded"

    class Raising(_ScriptedLLM):
        def __init__(self, error, script=()):
            super().__init__(script)
            self.error = error

        def chat(self, **kwargs):
            if not self.calls:
                self.calls.append(copy.deepcopy(kwargs))
                raise self.error
            return super().chat(**kwargs)

    def refusal(attempt="frames-refusal"):  # a completed provider answer that refuses the request for its size
        error = RuntimeError(words)
        error.code = "context_length_exceeded"
        error.physical_attempt_capture = SimpleNamespace(state="settled", attempt_id=attempt, provider_status_code=400)
        return error

    assert image_refusal_reason(refusal()), "the fixture's words alone read as a refusal of the request's size"
    for control in (BudgetExceeded(words), BillingAuthorityUnavailable(words), ControlAuthorityUnavailable(words),
                    BudgetPauseRequested({"pause_id": words}), OwnerPauseRefused(words), ModelWaitInterrupted(words),
                    KeyboardInterrupt(words), asyncio.CancelledError(words)):
        llm = Raising(control, [{"content": _VERDICT}])
        with pytest.raises(type(control)):
            _packet(exhibit, llm).execute()
        assert len(llm.calls) == 1, f"{type(control).__name__} was read as a refusal of the images"

    def stamp_failed():
        raise RuntimeError("commit review paid write-ahead could not be verified")
    llm = Raising(refusal(), [{"content": _VERDICT}])
    executor = _packet(exhibit, llm)
    executor.assignment = dataclasses.replace(executor.assignment, dispatch_stamp=ReviewPaidStamp(stamp_failed, fail_closed=True))
    with pytest.raises(RuntimeError, match="context length exceeded"):
        executor.execute()
    assert len(llm.calls) == 1, "no send without the images after the failed strict stamp"

    llm = Raising(refusal(), [{"content": _VERDICT}])
    executor = _packet(exhibit, llm)
    executor._retry_cancelled = lambda: True  # the coordinator's durable stop fence
    with pytest.raises(RuntimeError, match="context length exceeded"):
        executor.execute()
    assert len(llm.calls) == 1, "no send after the owner stopped the work"

    rejected = openai.BadRequestError("image input unsupported", body={"code": "unsupported_image"},
        response=httpx.Response(400, request=httpx.Request("POST", "https://provider.invalid/chat")))
    rejected.physical_attempt_capture = SimpleNamespace(state="settled", attempt_id="frames-refusal",
        provider_status_code=400, provider_code="unsupported_image", provider_error="image input unsupported")
    for provider_answer in (refusal(), rejected):  # the two refusals the tool-round seats classify too
        llm = Raising(provider_answer, [{"content": _VERDICT}])
        executor, events = _packet(exhibit, llm), []
        executor.usage_observer = events.append
        executor._retry_cancelled = lambda: False
        assert executor.execute().raw_text == _VERDICT
        assert len(llm.calls) == 2 and _parts(llm.calls[0]) and not _parts(llm.calls[1])
        # Both physical sends are on the seat's books: the refused one by its attempt id, then the answered one.
        assert "frames-refusal" in executor.attempt_costs._observed
        assert [event.get("ledger_attempt_ids") for event in events][0] == ["frames-refusal"], events

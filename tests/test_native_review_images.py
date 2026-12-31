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


# --- K14: the readers a native seat is pointed at are the seat's own ------------------------------------------------

def _tool_replies(call):
    return {m["tool_call_id"]: str(m["content"]) for m in call["messages"] if m["role"] == "tool"}


@pytest.mark.parametrize("vision_route", [True, False])
def test_a_change_review_seat_holds_the_text_readers_on_any_route(tmp_path, monkeypatch, vision_route):
    """One inspection set for every native surface: a change review's seat is offered the PDF and ZIP readers beside
    view_image, on an image-incapable route too, and reads with them; their registered alias (ocr_pdf) is offered to
    no seat, and enable_tools stays withheld."""
    from tests.test_tool_usability_slice import _write_pdf

    monkeypatch.setattr("ouroboros.vision_routing.supports_vision", lambda *a, **kw: vision_route)
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_pdf(repo / "spec.pdf", ["Spec text"], binary=True)
    llm = _ScriptedLLM([{"tool_calls": [_tool_call("extract_pdf_text", {"path": "spec.pdf"}, "pdf"),
                                        _tool_call("ocr_pdf", {"path": "spec.pdf"}, "alias"),
                                        _tool_call("enable_tools", {"tools": "run_script"}, "load")]},
                        {"content": _VERDICT}])
    assert native.NativeToolRoundReviewExecutor(_assignment(repo, llm), llm=llm).execute().raw_text == _VERDICT
    offered = {tool["function"]["name"] for tool in llm.calls[0]["tools"]}
    assert {"read_file", "view_image", "extract_pdf_text", "read_archive", "extract_video_frames"} <= offered
    assert not offered & {"ocr_pdf", "enable_tools"}
    replies = _tool_replies(llm.calls[1])
    assert "Spec text" in replies["pdf"]
    assert replies["alias"].startswith("⚠️") and replies["load"].startswith("⚠️"), replies


def test_the_inspection_registry_never_withholds_a_held_reader_through_its_alias(tmp_path):
    """The seam of the disabled set (``inspection_registry``): the dispatch guard withholds ocr_pdf and
    extract_pdf_text together, so the set keeps a held reader's registered alias out of disabled_tools. Both ways:
    the held reader dispatches, and the same context with the alias withheld refuses it; tools outside the set stay
    withheld."""
    from tests.test_tool_usability_slice import _write_pdf

    repo = tmp_path / "repo"
    repo.mkdir()
    _write_pdf(repo / "spec.pdf", ["Spec text"], binary=True)
    registry, ctx, _schemas = native.inspection_registry(str(repo), str(tmp_path))
    disabled = ctx.task_contract["disabled_tools"]
    assert "ocr_pdf" not in disabled and "enable_tools" in disabled
    assert "Spec text" in registry.execute("extract_pdf_text", {"path": "spec.pdf"})
    assert registry.execute("enable_tools", {"tools": "run_script"}).startswith("⚠️")
    ctx.task_contract = {**ctx.task_contract, "disabled_tools": [*disabled, "ocr_pdf"]}
    assert "Spec text" not in registry.execute("extract_pdf_text", {"path": "spec.pdf"})


def test_a_result_seat_reads_produced_pdf_and_deck_text_from_their_exact_copies(tmp_path, monkeypatch, screenshot):
    """A real result review (``review_change(subject="result")``: parts ["result"] through the common fan-out to a
    native api seat). The seat reads a two-page PDF (a text page and one without a text layer) and a deck's slide
    member from their retained copies; the empty page is stated with its number and no tool; read_file on each copy
    names the reader the seat holds, never enable_tools, which nothing sent to the seat names."""
    import zipfile

    from ouroboros.tools import review as review_mod
    from ouroboros.tools.review_change import run_review_change
    from ouroboros.tools.review_result import produced_material
    from tests.review_pool_rosters import pool_roster, pool_seat, set_review_pool
    from tests.test_review_change_end_to_end import _foreign_project
    from tests.test_tool_usability_slice import _write_pdf

    ctx, _project = _foreign_project(tmp_path, monkeypatch)
    set_review_pool(monkeypatch, pool_roster(pool_seat("t1", "openai/fake-reviewer", delivery="native")))
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-review-key")
    deck = io.BytesIO()
    with zipfile.ZipFile(deck, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("ppt/slides/slide1.xml", "<p:sld><a:t>Quarter results: 42</a:t></p:sld>")
    pdf = _write_pdf(tmp_path / "report.pdf", ["Revenue grew 42 percent", ""], binary=True).read_bytes()
    for name, data in (("report.pdf", pdf), ("deck.pptx", deck.getvalue()), ("cover.png", screenshot)):
        store_task_artifact_bytes(ctx.drive_root, ctx.task_id, name, data)
    copies = {pathlib.Path(row["path"]).name: row["retained"] for row in produced_material(ctx)["files"]}
    assert sorted(copies) == ["cover.png", "deck.pptx", "report.pdf"]
    reviewer = _ScriptedLLM([
        {"tool_calls": [_tool_call("extract_pdf_text", {"path": copies["report.pdf"]}, "pdf"),
                        _tool_call("read_archive", {"path": copies["deck.pptx"], "member": "ppt/slides/slide1.xml"},
                                   "slide"),
                        *(_tool_call("read_file", {"path": copy}, f"raw {name}") for name, copy in copies.items())]},
        {"content": "[]"}])
    monkeypatch.setattr(review_mod, "LLMClient", lambda *_a, **_k: reviewer)
    outcome = run_review_change(ctx, subject="result", answer="The report, the deck and its cover are ready.")
    assert outcome["aggregate"] == "PASS" and len(reviewer.calls) == 2, outcome
    offered = {tool["function"]["name"] for tool in reviewer.calls[0]["tools"]}
    assert {"extract_pdf_text", "read_archive", "view_image"} <= offered and not offered & {"ocr_pdf", "enable_tools"}
    replies = _tool_replies(reviewer.calls[1])
    assert "Revenue grew 42 percent" in replies["pdf"]
    assert ("- 1 page(s) 2: no text layer (scanned/image-only?); this tool reads only that layer (no OCR), so their "
            "content was not read") in replies["pdf"].splitlines()
    assert not any(door in replies["pdf"] for door in ("view_image", "vlm_query", "render"))
    assert "Quarter results: 42" in replies["slide"]
    assert "(it is a PDF); extract_pdf_text(path=" in replies["raw report.pdf"]
    assert "(it is a ZIP archive); read_archive(" in replies["raw deck.pptx"]
    assert "(it is a PNG image); view_image(path=" in replies["raw cover.png"]
    sent = json.dumps([[m for m in call["messages"] if m["role"] != "assistant"] for call in reviewer.calls]
                      + [reviewer.calls[0]["tools"]], ensure_ascii=False)
    assert "enable_tools" not in sent


def test_a_view_the_author_declares_reaches_a_native_reviewer_from_its_retained_copy(tmp_path, monkeypatch):
    """K14 W6, the road with the product's ordinary tools: a view of the result the author looked at reaches reviewers
    only as a produced file. Written in the task's scratch and declared by run_script's outputs=[...], it is listed by
    produced_material with a retained copy, and a native episode opens that copy with view_image; an undeclared
    scratch file beside it is not listed."""
    from ouroboros.tools.review_result import produced_material
    from tests._fake_home_registry import _registry_under_fake_home

    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **k: (True, ""))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "light")
    registry, _repo, data, _desktop = _registry_under_fake_home(tmp_path, monkeypatch)
    registry._ctx.task_id = "t-native"
    view = io.BytesIO()
    Image.new("RGB", (48, 24), (200, 30, 30)).save(view, format="PNG")
    script = ("from pathlib import Path\n"
              f"Path('view.png').write_bytes(bytes.fromhex({view.getvalue().hex()!r}))\n"
              f"Path('draft.png').write_bytes(bytes.fromhex({view.getvalue().hex()!r}))\n")
    ran = registry.execute("run_script", {"script": script, "cwd": "task_drive", "outputs": ["view.png"]})
    assert "exit_code=0" in ran, ran
    rows = {pathlib.Path(row["path"]).name: row for row in produced_material(registry._ctx)["files"]}
    assert "draft.png" not in rows and rows["view.png"].get("retained"), rows
    executor, llm = _executor(tmp_path, rows["view.png"]["retained"], data=data)
    result = executor.execute()
    assert _receipt(result)["delivered"], _receipt(result)
    assert base64.b64decode(_parts(llm.calls[1])[0]["image_url"]["url"].split(",", 1)[1]) == view.getvalue()


def test_a_native_seat_cuts_frames_into_its_own_scratch_never_the_reviewed_tasks_store(tmp_path, monkeypatch):
    """K14 amendment (the frame cutter joins the native set): in a result review's episode configuration (its data
    root the reviewed task's), the seat's frames land in the episode's own scratch, view_image opens one there, the
    reviewed task's deliverables list none of them, and the scratch is gone when the episode ends. An author's call,
    with no episode scratch on its context, still keeps its frames under artifact_store/video_frames."""
    from ouroboros.artifacts import collect_task_artifact_records
    from ouroboros.tool_access import resource_root_path
    from ouroboros.tools import media
    from ouroboros.tools.review_result import produced_material

    data = tmp_path / "data"
    (tmp_path / "repo").mkdir()
    store_task_artifact_bytes(data, "t-native", "clip.mp4", b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00" + b"\x00" * 64)
    author = ToolContext(repo_dir=tmp_path / "repo", drive_root=data, budget_drive_root=str(data), task_id="t-native")
    clip = next(row["retained"] for row in produced_material(author)["files"] if row["path"].endswith("clip.mp4"))
    still = io.BytesIO()
    Image.new("RGB", (64, 36), (30, 90, 200)).save(still, format="JPEG")

    def ffmpeg(cmd, **_kwargs):  # an installed ffmpeg's effect: the one still frame it was asked for
        pathlib.Path(cmd[-1]).write_bytes(still.getvalue())
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(media, "_resolve_ffmpeg", lambda: "/fake/ffmpeg")
    monkeypatch.setattr("ouroboros.tools.shell._tracked_subprocess_run", ffmpeg)

    class FrameReviewer(_ScriptedLLM):
        def chat(self, **kwargs):
            if len(self.calls) == 1:  # look at the frame the first round cut, at the path its reply names
                self.script[0] = {"tool_calls": [_tool_call(
                    "view_image", {"path": _tool_replies(kwargs)["cut"].splitlines()[1]}, "look")]}
            return super().chat(**kwargs)

    llm = FrameReviewer([{"tool_calls": [_tool_call("extract_video_frames", {"path": clip, "timestamps": "0"}, "cut")]},
                         None, {"content": _VERDICT}])
    executor, _ = _executor(tmp_path, clip, llm=llm, data=data)
    result = executor.execute()
    shot = pathlib.Path(_tool_replies(llm.calls[1])["cut"].splitlines()[1])
    scratch = shot.parent.parent.parent
    assert shot.parent.parent.name == "video_frames" and scratch.name.startswith("ouro-native-review-"), shot
    assert _receipt(result)["delivered"] and _receipt(result)["source_sha256"] == hashlib.sha256(still.getvalue()).hexdigest()
    assert not scratch.exists(), "the episode removes its own scratch, frames included"
    assert not [row for row in collect_task_artifact_records(data, "t-native") if "video_frames" in json.dumps(row)]
    assert scratch.resolve() not in vision._allowed_file_roots(author), "only an episode's own context admits it"
    authored = pathlib.Path(media._extract_video_frames(author, clip, timestamps="0").splitlines()[1])
    assert authored.parent.parent == (resource_root_path(author, "artifact_store") / "video_frames").resolve()
    assert [row for row in collect_task_artifact_records(data, "t-native") if "video_frames" in json.dumps(row)]


@pytest.mark.parametrize("settles", ["while_the_episode_runs", "during_its_removal"])
def test_an_abandoned_frame_call_leaves_no_scratch_behind_its_episode(tmp_path, monkeypatch, settles):
    """Astra r2: a frame call abandoned at its bound can still write after the episode's removal listed the scratch
    and before its last rmdir. A worker that finishes after its episode ended removes that scratch itself, before its
    call settles (Astra r3: nothing that waits for settled work may see it done first); one that finishes while the
    episode still runs leaves the scratch, and its frame, to the episode's own removal."""
    import os
    import shutil

    from ouroboros import model_wait
    from ouroboros.tools import media

    started, resume, settled, roots, futures = threading.Event(), threading.Event(), threading.Event(), [], []
    resolve, wait, remove, rmtree = media._resolve_local_file, model_wait.future_result, os.rmdir, shutil.rmtree
    test_thread, workers, worker_removals = threading.current_thread(), [], []

    def resolving(ctx, *args, **kwargs):  # the worker is inside the cut, before its frame folder, until released
        roots.append(pathlib.Path(ctx.task_metadata["native_episode_scratch"]))
        workers.append(threading.current_thread())
        started.set()
        assert resume.wait(20)
        return resolve(ctx, *args, **kwargs)

    def bound(future, timeout):  # the cut outlives its bound: the episode walks away from its running worker
        if futures or threading.current_thread() is not test_thread:
            return wait(future, timeout)
        futures.append(future)
        assert started.wait(20)
        raise TimeoutError("fixture bound")

    def release():  # a done-callback: it fires once the worker's own removal, if any, has run
        futures[0].add_done_callback(lambda _: settled.set())
        resume.set()
        assert settled.wait(20)

    def rmdir(path, *args, **kwargs):  # the removal has listed the scratch; the worker writes before this rmdir
        if settles == "during_its_removal" and roots and pathlib.Path(path) == roots[0] and not resume.is_set():
            release()
        return remove(path, *args, **kwargs)

    def removing(path, *args, **kwargs):  # the worker's own removal runs before its call settles
        if workers and threading.current_thread() is workers[0]:
            worker_removals.append(futures[0].done())
        return rmtree(path, *args, **kwargs)

    def ffmpeg(cmd, **_kwargs):
        pathlib.Path(cmd[-1]).write_bytes(b"frame")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    seen = []

    class Reviewer(_ScriptedLLM):
        def chat(self, **kwargs):
            if len(self.calls) == 1 and settles == "while_the_episode_runs":
                release()
                seen.extend(roots[0].glob("video_frames/*/*.jpg"))
            return super().chat(**kwargs)

    monkeypatch.setattr(media, "_resolve_ffmpeg", lambda: "/fake/ffmpeg")
    monkeypatch.setattr(media, "_resolve_local_file", resolving)
    monkeypatch.setattr("ouroboros.tools.shell._tracked_subprocess_run", ffmpeg)
    monkeypatch.setattr(model_wait, "future_result", bound)
    monkeypatch.setattr(os, "rmdir", rmdir)
    monkeypatch.setattr(shutil, "rmtree", removing)
    clip = tmp_path / "repo" / "clip.mp4"
    clip.parent.mkdir()
    clip.write_bytes(b"clip")
    llm = Reviewer([{"tool_calls": [_tool_call("extract_video_frames", {"path": str(clip), "timestamps": "0"}, "cut")]},
                    {"content": _VERDICT}])
    executor, _ = _executor(tmp_path, clip, llm=llm)
    try:
        result = executor.execute()
    finally:
        resume.set()
        if futures:
            futures[0].result(timeout=20)
    assert result.usage["native_source_gap"] == "native_tool_abandoned" and settled.is_set()
    if settles == "while_the_episode_runs":
        assert len(seen) == 1, "a worker settling while its episode runs leaves the scratch and its frame"
    assert not roots[0].exists(), "a finished episode leaves no scratch, a late frame included"
    assert worker_removals == ([False] if settles == "during_its_removal" else []), worker_removals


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


def test_claude_codes_20_images_cover_the_packets_own_and_the_authors_frames_as_one_request(tmp_path, monkeypatch):
    """Claude Code takes 20 images in a conversation. The packet's 19 own images and 3 authored frames are one
    request: the preparation runs once, the oldest two go (the packet's, the oldest with its caption and file kept),
    and the note counts the 3 frames that arrive. 21 frames alone lose the oldest frame by name; another route loses
    nothing; no frozen file is read twice."""
    import ouroboros.artifacts as artifacts
    from ouroboros import vision_image_limits
    from ouroboros.review_frames import frames_for_send
    from io import BytesIO

    from PIL import Image

    def tiny_png(color, size):
        sink = BytesIO()
        Image.new("RGB", size, color).save(sink, format="PNG")
        return sink.getvalue()

    def own(index, **facts):
        raw = base64.b64encode(tiny_png("white", size=(3 + index, 3))).decode("ascii")
        return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + raw}, **facts}

    def request(route, own_images, frames, data):
        monkeypatch.setattr("ouroboros.llm.LLMClient._resolve_remote_target", lambda self, model: route)
        folder = tmp_path / f"{len(own_images)}-{frames}-{route['provider']}"
        folder.mkdir()
        exhibit = _authored(folder, data, {f"{index}.png": tiny_png("red", size=(6 + index, 4)) for index in range(frames)})
        executor = _packet(exhibit, None)
        executor._messages = [{"role": "system", "content": "rules"},
                              {"role": "user", "content": [{"type": "text", "text": "PACKET"}, *own_images]}]
        return executor

    def seen(sent):
        images = [part for message in sent if isinstance(message.get("content"), list)
                  for part in message["content"] if part.get("type") == "image_url"]
        note = next(part["text"] for part in sent[-1]["content"] if "Delivery of the author's frames" in part.get("text", ""))
        return images, note

    claude, other = ({"provider": "claudexor", "source": "claude"},
                     {"provider": "openrouter", "base_url": "https://openrouter.ai/api/v1"})
    reads, preparations = [], []
    real_read, real_prepare = artifacts.read_actor_source_bytes, vision_image_limits.prepare_route_images
    monkeypatch.setattr(artifacts, "read_actor_source_bytes", lambda *a, **kw: reads.append(a) or real_read(*a, **kw))
    monkeypatch.setattr(vision_image_limits, "prepare_route_images",
                        lambda *a, **kw: preparations.append(1) or real_prepare(*a, **kw))
    data = tmp_path / "data"
    packet = [own(0, _caption="Settings after Save", _source_path="/work/shots/settings.png"),
              *(own(index) for index in range(1, 19))]
    executor = request(claude, packet, 3, data)
    sent = frames_for_send(executor)
    images, note = seen(sent)
    assert len(images) == 20 and "3 of 3 frozen frames are attached" in note and "not delivered" not in note
    assert len(reads) == 3 and len(preparations) == 1 and executor._frames_sent is True
    words = [part.get("text", "") for part in sent[-1]["content"]]
    assert "[image evicted: Settings after Save; path=/work/shots/settings.png]" in words  # the oldest keeps its source
    assert sum("takes at most 20 images in a conversation" in text for text in words) == 1  # the second one's reason
    assert [text.split(":")[0] for text in words if text.startswith("Image of frame")] == [
        "Image of frame f1", "Image of frame f2", "Image of frame f3"]
    reads.clear(), preparations.clear()
    executor = request(claude, [], 21, data)
    images, note = seen(frames_for_send(executor))
    assert len(images) == 20 and "20 of 21 frozen frames are attached" in note and executor._frames_sent is True
    gaps = [line for line in note.splitlines() if "not delivered to this reviewer" in line]
    assert len(gaps) == 1 and "frame f1" in gaps[0] and "takes at most 20 images in a conversation" in gaps[0]
    assert len(reads) == 21 and len(preparations) == 1
    control = request(other, packet, 3, data)  # route independent: nothing is removed on another route
    images, note = seen(frames_for_send(control))
    assert len(images) == 22 and "3 of 3 frozen frames are attached" in note and "not delivered" not in note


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

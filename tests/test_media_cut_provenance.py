"""A local cut, a viewed copy and a picture its send resized are credited to the staged file they come from only after
their exact pixels actually reach a recipient. A PDF part of a copy in other work goes where that file's own Send let
it, or to the Vision model the owner chose (who gets a page or a frame: ``tests.test_media_cut_recipients``)."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image
from pypdf import PdfWriter

from ouroboros import config, remote_recipients, vision_routing
from ouroboros.artifacts import attachment_manifest_projection
from ouroboros.attachment_access import answer_meta, assembled_files, note_answered_request, note_files
from ouroboros.context import build_user_content
from ouroboros.context_images import image_placeholder
from ouroboros.contracts.task_contract import attach_task_contract
from ouroboros.llm import LLMClient
from ouroboros.loop_llm_call import _prepare_main_messages, _send_main_candidate
from ouroboros.loop_tool_execution import _typed_result_metadata, process_tool_results
from ouroboros.model_wait import task_model_wait_scope
from ouroboros.owner_relay import quote_content
from ouroboros.physical_attempt_context import PhysicalAttemptContext
from ouroboros.tools import media, shell, vision, vision_process
from ouroboros.tools.registry import ToolRegistry
from ouroboros.tools.tool_result import TOOL_MEDIA_REFS_KEY
from ouroboros.tools.view_media import cut_source
from ouroboros.tools.vision_media import MEDIA_REF_KEY, project_media_originals, settle_media_seen
from ouroboros.tools.vision_media_recipient import media_recipient_witness, media_route_key
from ouroboros.transport_custody import RESTORED_UNKNOWN_ROUND_KEY, TIMEOUT_REPEAT_KEY
from ouroboros.usage_accounting import bind_physical_attempt_context, last_physical_attempt_capture
from ouroboros.vision_routing import _has_image
from tests._openrouter_wire import _keepalive_wire, isolated  # noqa: F401 - fixture
from tests._store_shared import seed_result
from tests._vision_media_fixtures import (
    GEMINI, OTHER, SUBSCRIPTION, _ALL, _carried, _catalog, _media_parts, _turn, accepted_message, official,
    own_vision_process, prepared_turn, shown_route,
)
from tests._vision_media_fixtures import chat as chat  # noqa: F401 - fixture
from tests.test_vision_model_wait import _child_here


def _png(color=(10, 80, 150), size=(12, 12)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, color).save(out, format="PNG")
    return out.getvalue()


def _pdf(pages=8) -> bytes:
    out, writer = io.BytesIO(), PdfWriter()
    for index in range(1, pages + 1):
        writer.add_blank_page(width=200 + index, height=400)
    writer.write(out)
    return out.getvalue()


def _answering_capture():
    context = PhysicalAttemptContext("owner_low", "low", "cold_estimate", "test", "cut", None, None, False, False)
    with bind_physical_attempt_context(context):
        LLMClient().chat([{"role": "user", "content": "inspect"}], GEMINI, max_tokens=16)
        capture = last_physical_attempt_capture()
    assert capture.state == "settled" and capture.physical_context.recipient
    return capture


@pytest.fixture
def tools(chat, tmp_path):
    _catalog(_ALL)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    registry = ToolRegistry(repo_dir=workspace, drive_root=chat.data)
    ctx = registry._ctx
    ctx.active_model, ctx.task_id = GEMINI, "media-task"
    capture = _answering_capture()
    ctx._current_llm_call_meta = {"model": GEMINI, "physical_attempt_id": capture.attempt_id}
    ctx._usable_main_capture = capture
    ctx.messages = [{"role": "user", "content": "Inspect the file."}]
    return registry


def _call(registry, tool, **args):
    ctx = registry._ctx
    call = f"call_{len(ctx.messages)}"
    ctx.messages.append({"role": "assistant", "content": "", "tool_calls": [{
        "id": call, "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}]})
    result = registry.execute_result(tool, args)
    trace = {"tool_calls": []}
    process_tool_results([{"fn_name": tool, "tool_call_id": call, "result": result.text,
                          "is_error": result.status != "ok", "tool_result": result, "args_for_log": args,
                          "result_meta": _typed_result_metadata(tool, result.text, result.status != "ok", result),
                          "tool_args": args, "round_id": "cut"}], ctx.messages, trace,
                         lambda *_a, **_k: None, tools=registry)
    return result, trace


def _owner_pdf(registry, chat, raw=None, **said):
    raw = raw or _pdf()
    blocks = chat.message(("deck.pdf", raw), **said)
    registry._ctx.messages[0]["content"] = blocks
    [ref] = [item[MEDIA_REF_KEY] for item in blocks if MEDIA_REF_KEY in item]
    assert ref["sha256"] == hashlib.sha256(raw).hexdigest()
    return ref


def _cut(registry, path, pages, output):
    result, _ = _call(registry, "extract_pdf_text", path=str(path), pages=pages, output=output)
    assert result.status == "ok" and result.meta["pdf_view"]["files"], result.text
    return Path(result.text.splitlines()[1])


def _page_image(registry, source, monkeypatch):
    raw = _png()

    def render(_source, reader, number, out, _deadline):
        assert reader.pages[number - 1].mediabox.width == 205  # this file really contains page 5
        out.write_bytes(raw)
        return ""

    monkeypatch.setattr(media, "_page_picture", render)
    first = _cut(registry, source, "2,4-6,8", "pdf")
    second = _cut(registry, first, "2-4", "pdf")
    return _cut(registry, second, "2", "images"), raw


def _asks_vision(registry, chat, monkeypatch, *cuts, vision=OTHER):
    """``(answers, requests sent)`` of one ``vlm_query`` for each cut, with the owner's own Vision model chosen."""
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", vision)
    own_vision_process(monkeypatch)
    before = len(chat.sent)
    answers = [_call(registry, "vlm_query", file_path=str(cut), prompt="What color is it?")[0] for cut in cuts]
    return answers, chat.sent[before:]


def _note_pending(ctx, ref):
    """Register the source declaration through the real assembly seam, without claiming the original was carried."""
    path = Path(ref["path"])
    entry = {"relpath": path.name, "label": ref.get("name", path.name), "mime": ref["mime"], "sha256": ref["sha256"]}
    files = assembled_files({}, [entry], [], {}, path.parent)
    note_files(ctx, {"_files": files}, "opening")
    return files[0]


def test_three_cuts_keep_the_staged_file_and_page_number(tools, chat, monkeypatch):
    ref = _owner_pdf(tools, chat)
    page, raw = _page_image(tools, ref["path"], monkeypatch)
    ctx = tools._ctx
    Path(ref["path"]).unlink()  # the original's bytes are unnecessary for viewing a cut
    provenance = cut_source(page)
    assert provenance["source_path"] == ref["path"] and provenance["source_sha256"] == ref["sha256"]
    assert provenance["coverage"] == {"pages": "5", "of": 8}
    _note_pending(ctx, ref)
    assert answer_meta({}, {}, {}, ctx)["attachment_access"][0]["access"] == "unknown"

    result, trace = _call(tools, "view_media", paths=[str(page)])
    assert result.status == "ok", result.text
    [block] = result.meta[TOOL_MEDIA_REFS_KEY]
    witness = block[MEDIA_REF_KEY]["tool_source"]
    assert witness["owner_file"] and witness["sample_sha256"] == hashlib.sha256(raw).hexdigest()
    assert witness["coverage"] == provenance["coverage"]
    assert answer_meta({}, {}, trace, ctx)["attachment_access"][0]["access"] == "unknown"

    usage = {}
    LLMClient().chat(project_media_originals(ctx.messages, GEMINI, usage=usage), GEMINI, max_tokens=16)
    content = json.loads(chat.sent[-1].content)
    assert [_carried(part) for part in _media_parts(content) if part["type"] == "image_url"] == [raw]
    ctx._usable_main_capture = last_physical_attempt_capture()
    note_answered_request(ctx, ctx.messages, usage)
    [row] = answer_meta({}, usage, trace, ctx)["attachment_access"]
    assert (row["access"], row["part"]) == ("sample", {"pages": "5", "of": 8})


def test_changed_bytes_cannot_relabel_a_cut(tools, chat, monkeypatch):
    ref = _owner_pdf(tools, chat)
    first = _cut(tools, ref["path"], "4-6", "pdf")
    first.write_bytes(first.read_bytes() + b"\n% synthetic revision\n")
    result, _ = _call(tools, "extract_pdf_text", path=str(first), pages="2", output="images")
    assert result.status == "unavailable" and "Extract it again" in result.text

    page, raw = _page_image(tools, ref["path"], monkeypatch)
    page.write_bytes(_png((9, 9, 9)))  # another picture at its address is a picture of its own
    assert cut_source(page) and not cut_source(page, hashlib.sha256(page.read_bytes()).hexdigest())
    result, _ = _call(tools, "view_media", paths=[str(page)])
    assert result.meta[TOOL_MEDIA_REFS_KEY][0][MEDIA_REF_KEY]["tool_source"] == {
        "source_path": str(page), "source_sha256": hashlib.sha256(page.read_bytes()).hexdigest(), "access": "read"}
    workspace_image = Path(tools._ctx.repo_dir) / "task_results/artifacts/example/pdf_pages/local.png"
    workspace_image.parent.mkdir(parents=True)
    workspace_image.write_bytes(raw)
    result, _ = _call(tools, "view_image", path=str(workspace_image))
    assert result.status == "ok" and result.meta["image_attachment"]["status"] == "attached"


def test_a_page_the_bounded_facts_leave_out_is_still_viewed_checked_and_placed(tools, chat, monkeypatch):
    """One call writes 200 pictures: its public facts name the first ones, the record beside them keeps them all."""
    ref, ctx = _owner_pdf(tools, chat, _pdf(200)), tools._ctx
    monkeypatch.setattr(media, "_page_picture", lambda _source, _reader, number, out, _deadline:
                        out.write_bytes(_png((number, 80, 150))) and "")
    result, _ = _call(tools, "extract_pdf_text", path=ref["path"], output="images", max_pages=200)
    facts, page = result.meta["pdf_view"], Path(result.text.split("\n\n", 1)[0].splitlines()[-1])
    assert page.name == "page_0200.jpg" and facts["delivered"] == "1-200"
    assert facts["files_omitted"] == 200 - len(facts["files"]) > 0  # the metadata bound still holds

    ctx.messages = ctx.messages[:1]  # the history was folded
    place, digest = {"pages": "200", "of": 200}, hashlib.sha256(_png((200, 80, 150))).hexdigest()
    viewed, _ = _call(tools, "view_media", paths=[str(page)])
    assert viewed.status == "ok", viewed.text
    [block] = viewed.meta[TOOL_MEDIA_REFS_KEY]
    witness = block[MEDIA_REF_KEY]["tool_source"]
    assert (witness["source_path"], witness["coverage"], witness["sample_sha256"]) == (ref["path"], place, digest)


@pytest.mark.parametrize("outcome", ["pixels", "text_only", "no_capture"])
def test_explicit_vision_needs_an_accepted_image_and_credits_the_original_pages(tools, chat, monkeypatch, outcome):
    ref = _owner_pdf(tools, chat)
    page, raw = _page_image(tools, ref["path"], monkeypatch)
    _note_pending(tools._ctx, ref)
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", GEMINI)
    before, query = len(chat.sent), LLMClient.vision_query

    def in_child(client, **args):
        assert args["images"] and not args.get("media")
        if outcome == "pixels":
            return query(client, **args)  # real wire and candidate evidence through the in-memory receiver
        if outcome == "text_only":
            return query(client, prompt="Only text", model=GEMINI, images=[])
        return "answer without a physical image receipt", {"_vision_query_receipt": {"model": GEMINI}}

    monkeypatch.setattr(LLMClient, "vision_query", in_child)
    monkeypatch.setattr(vision_routing, "_CANDIDATE_IMAGES", {})
    own_vision_process(monkeypatch)
    result, trace = _call(tools, "vlm_query", file_path=str(page), prompt="What color is it?")
    assert result.status == "ok", result.text
    assert vision_routing._CANDIDATE_IMAGES == {}  # the parent never saw the request: only the child's receipt says
    [row] = answer_meta({}, {}, trace, tools._ctx)["attachment_access"]
    if outcome != "pixels":
        assert "No accepted delivery" in result.text and row["access"] == "unknown"
        assert "attachment_delivered" not in result.meta
        assert len(chat.sent) == before + (outcome == "text_only")
    else:
        assert len(chat.sent) == before + 1
        assert [_carried(part) for part in _media_parts(json.loads(chat.sent[-1].content))] == [raw]
        delivered = result.meta["attachment_delivered"]
        assert delivered == {"source_path": ref["path"], "source_sha256": ref["sha256"], "access": "sample",
                             "coverage": {"pages": "5", "of": 8}, "other": True, "by": GEMINI}
        assert row["other"] and row["part"] == {"pages": "5", "of": 8}


def test_a_route_that_refused_a_cut_is_not_given_it_again_in_this_task(tools, chat, monkeypatch):
    """The 400 of a separate Vision call about a page cut from the owner's file is an answer about those pixels:
    the conversation's own copy does not give them to that route again."""
    page, raw = _page_image(tools, _owner_pdf(tools, chat)["path"], monkeypatch)
    ctx, sent = tools._ctx, []
    viewed, _ = _call(tools, "view_image", path=str(page))
    assert viewed.status == "ok", viewed.text
    ctx._accumulated_usage = {}
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", GEMINI)
    monkeypatch.setattr(shell, "_tracked_subprocess_run", _child_here)
    _keepalive_wire(monkeypatch, lambda request: sent.append(request) or httpx.Response(
        400, json={"error": {"message": "Cannot read this content", "code": "bad_part"}}))

    refused, _ = _call(tools, "vlm_query", file_path=str(page), prompt="What color is it?")
    assert refused.status == "error" and "Cannot read this content" in refused.text
    assert [_carried(part) for part in _media_parts(json.loads(sent[0].content))] == [raw]

    def main_copy(known):
        return _prepare_main_messages(ctx.messages, model=GEMINI, llm=LLMClient(), accumulated_usage=known,
                                      drive_root=chat.data, task_id="media-task", event_queue=None, use_local=False)

    assert _has_image(main_copy({}))  # control: without the refusal the page goes as pixels
    copy = main_copy(ctx._accumulated_usage)
    assert not _has_image(copy)
    assert "this route refused this image earlier in the task (HTTP 400" in str(copy)


@pytest.mark.parametrize("account", ["vision-b", ""], ids=["pin", "explicit Auto"])
def test_a_cut_goes_on_the_account_the_owner_chose_while_vision_waited(tools, chat, monkeypatch, account):
    """The wait's whole choice reaches the child through ``model_waitable``: a PDF part is bound to the account it is
    sent on, a pin or explicit Auto, never the saved one."""
    part = _cut(tools, _owner_pdf(tools, chat)["path"], "5", "pdf")
    asked, chosen = [], {"model": SUBSCRIPTION, "use_local": False, "model_account_override": account}
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", SUBSCRIPTION)
    monkeypatch.setenv("OUROBOROS_MODEL_ACCOUNTS", json.dumps({"vision": "saved"}))
    monkeypatch.setattr(vision_process, "run_vision_child", lambda **args: asked.append(args) or ("blue", {}))
    with task_model_wait_scope(task={"id": "media-task"}, drive_root=chat.data, event_queue=None,
                               worker_slot_held=False, owner_control=lambda: None) as wait:
        wait.overrides["vision"] = chosen
        reply = vision._vlm_query(tools._ctx, "What color is it?", file_path=str(part))
    assert reply.endswith("blue"), reply
    sent_as, saved = (media_route_key(SUBSCRIPTION, role="vision", account=policy) for policy in (account, None))
    [child] = asked
    assert child["use_local"] is False
    assert (child["model"], child["model_account_override"]) == (SUBSCRIPTION, account)
    assert child["media"][0]["_media_send_recipient"] == sent_as != saved


@pytest.mark.parametrize("named, pin, credited", [
    ({}, "", True), ({}, "account-a", True), ({"credentialProfileId": None}, "", False), ({}, "account-b", False),
], ids=["auto", "pinned", "unnamed", "another"])
def test_a_cut_on_claudexor_needs_a_reply_that_names_who_took_it(tools, chat, monkeypatch, named, pin, credited):
    from ouroboros import llm_claudexor as transport
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
    from tests._native_model_testing import MODEL, ROUTE, Gateway, result as reply

    ref = _owner_pdf(tools, chat)
    page, raw = _page_image(tools, ref["path"], monkeypatch)
    _note_pending(tools._ctx, ref)
    answer = {"role": "assistant", "content": "a blue square"}
    gateway = Gateway([{**reply(route={**ROUTE, **named}), "message": answer}] * 2)
    for opened in ("ensure_owned_gateway", "read_owned_gateway"):
        monkeypatch.setattr(transport, opened, lambda **_kwargs: gateway)
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"vision": pin}))
    own_vision_process(monkeypatch)
    result, trace = _call(tools, "vlm_query", file_path=str(page), prompt="What color is it?")
    assert result.status == "ok" and "a blue square" in result.text, result.text  # a paid reply is never dropped
    [upload] = gateway.uploaded_bytes
    assert [_carried(part) for part in _media_parts(json.loads(upload))] == [raw]
    [row] = answer_meta({}, {}, trace, tools._ctx)["attachment_access"]
    if credited:
        assert result.meta["attachment_delivered"]["by"] == MODEL and (row["access"], row["other"]) == ("sample", True)
    else:
        assert "No accepted delivery" in result.text and row["access"] == "unknown"
        assert "attachment_delivered" not in result.meta

    monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", "caption")
    viewed, _ = _call(tools, "view_image", path=str(page))
    assert viewed.status == "ok", viewed.text
    usage = {}
    copy = str(_send_copy(tools._ctx, usage, GEMINI))
    assert [_carried(part) for part in _media_parts(json.loads(gateway.uploaded_bytes[1]))] == [raw]
    assert "[image caption: a blue square]" in copy  # its words stand for the page; the read needs the same proof
    tools._ctx._attachment_files = {}
    _note_pending(tools._ctx, ref)
    [row] = _credited(tools._ctx, usage)
    assert (row["access"], row.get("other", False)) == (("sample", True) if credited else ("unknown", False))


@pytest.mark.parametrize("staged", [False, True])
def test_containers_without_an_inline_form_give_an_actionable_refusal(tools, chat, staged):
    raw = b"RIFF\x10\x00\x00\x00AVI " + bytes(32)
    if staged:
        blocks = chat.message(("short.avi", raw))
        tools._ctx.messages[0]["content"] = blocks
        [ref] = [block[MEDIA_REF_KEY] for block in blocks if MEDIA_REF_KEY in block]
        assert ref["unsent"] == "unsupported_container"
        path = ref["path"]
    else:
        path = Path(tools._ctx.repo_dir) / "short.avi"
        path.write_bytes(raw)
    result, _ = _call(tools, "view_media", paths=[str(path)])
    assert result.status == "error" and "No inline form" in result.text and "extract" in result.text
    assert TOOL_MEDIA_REFS_KEY not in result.meta


def test_the_staged_image_hint_names_the_working_tool_and_path(tools, chat):
    raw = _png()
    blocks = chat.message(("owner.png", raw))
    tools._ctx.messages[0]["content"] = blocks
    [block] = [item for item in blocks if item.get("type") == "image_url"]
    path = f"attachments/{Path(block['_source_path']).name}"
    wrong, _ = _call(tools, "view_media", paths=[path])
    assert wrong.status == "error" and "Use view_image" in wrong.text
    viewed, _ = _call(tools, "view_image", path=path)
    assert viewed.status == "ok" and viewed.meta["image_attachment"]["source_sha256"] == hashlib.sha256(raw).hexdigest()


def _owner_pictures(registry, chat, *pictures):
    """The owner's staged pictures in the opening message, registered as an opening turn registers them."""
    facts = {}
    registry._ctx.messages[0]["content"] = blocks = chat.message(*pictures, facts=facts)
    note_files(registry._ctx, facts, "opening")
    return blocks, facts["_files"]


def _send_copy(ctx, usage, model, *, waited=None, use_local=False, **round_):
    """The loop's own send copy; ``waited``: the Vision choice the owner made during a wait."""
    with task_model_wait_scope(task={"id": ctx.task_id}, drive_root=ctx.drive_root, event_queue=None,
                               worker_slot_held=True, owner_control=lambda: None) as wait:
        wait.tool_context = ctx  # where a send copy notes what it did to a picture (``note_image_projection``)
        wait.overrides.update({"vision": waited} if waited else {})
        return _prepare_main_messages(ctx.messages, model=model, llm=LLMClient(), accumulated_usage=usage, **round_,
                                      drive_root=ctx.drive_root, task_id=ctx.task_id, event_queue=None, use_local=use_local)


def _credited(ctx, usage):
    note_answered_request(ctx, ctx.messages, usage)
    return answer_meta({}, usage, {}, ctx)["attachment_access"]


def _send_answer(ctx, messages, model):
    physical = PhysicalAttemptContext("owner_low", "low", "cold_estimate", "test", "cut", None, None, False, False)
    _send_main_candidate(LLMClient(), {"messages": messages, "model": model, "max_tokens": 16},
                         model=model, use_local=False, deadline_ts=None, physical_context=physical,
                         candidate_predicate=None, canonical_messages=ctx.messages)
    ctx._usable_main_capture = last_physical_attempt_capture()


def _answered(registry, usage, model=GEMINI):
    """One Main round: the loop's own send copy, the real wire, and what its answer credits."""
    ctx = registry._ctx
    _send_answer(ctx, _send_copy(ctx, usage, model), model)
    return _credited(ctx, usage)


def test_a_viewed_staged_picture_is_the_owner_s_file_while_its_pixels_are_carried(tools, chat):
    ctx, usage = tools._ctx, {}
    pictures = [_png((30 * n, 80, 150)) for n in range(1, 8)]
    _, files = _owner_pictures(tools, chat, *((f"p{n}.png", raw) for n, raw in enumerate(pictures, 1)))
    staged = [f"attachments/{file['staged']}" for file in files]
    Path(files[6]["path"]).write_bytes(_png((0, 0, 0)))  # no longer the bytes the owner sent

    def view(path):
        result = tools.execute_result("view_image", {"path": str(path)})
        assert result.status == "ok", result.text
        return ctx.messages[-1]["content"][-1]

    rows = _answered(tools, usage)
    assert [row["access"] for row in rows] == ["original"] * 5 + ["unknown"] * 2
    assert rows[5]["why"] == "image_count_limit"

    view(staged[0])  # carried twice now, as one file
    view(staged[6])
    sixth = view(staged[5])
    assert Path(sixth["_source_path"]).parent.name == "views"  # the retained copy stays the path to view again
    rows = _answered(tools, usage)
    assert [row["access"] for row in rows] == ["original"] * 6 + ["unknown"] and not any("other" in row for row in rows)
    assert _carried(_media_parts(json.loads(chat.sent[-1].content))[-1]) == pictures[5]
    assert b"_admitted_path" not in chat.sent[-1].content

    ctx.messages[-1]["content"][-1] = image_placeholder(sixth)  # what an eviction leaves in its place
    assert _answered(tools, usage)[5]["why"] == "earlier_delivery"
    view(sixth["_source_path"])  # the path that placeholder names
    assert _answered(tools, usage)[5]["access"] == "original"

    twin = Path(ctx.repo_dir) / "twin.png"
    twin.write_bytes(pictures[5])
    view(twin)  # the same pixels from a file nobody attached: which of the two was answered is unknown
    assert _answered(tools, usage)[5]["access"] == "unknown"


@pytest.mark.parametrize("wire, size, access, why", [
    ("", (12, 12), "original", None), ("Anthropic Messages", (9000, 24), "sample", "image_prepared"),
    ("no receipt", (12, 12), "unknown", None)])
def test_a_separate_model_is_credited_with_what_its_request_carried(tools, chat, monkeypatch, wire, size, access, why):
    ctx, raw, model, sent = tools._ctx, _png(size=size), GEMINI, chat.sent
    _, [file] = _owner_pictures(tools, chat, ("p1.png", raw))
    staged = f"attachments/{file['staged']}"
    assert tools.execute_result("view_image", {"path": staged}).status == "ok"
    viewed = ctx.messages[-1]["content"][-1]["_source_path"]
    if wire == "no receipt":
        said = {"_vision_query_receipt": {"model": GEMINI}}
        monkeypatch.setattr(LLMClient, "vision_query", lambda *_args, **_kwargs: ("ok", said))
    elif wire:
        model, _url, sent = official(monkeypatch, wire)
    own_vision_process(monkeypatch)
    for path in (staged, viewed):  # the staged file, then the copy its view retained
        result, trace = _call(tools, "vlm_query", file_path=path, model=model, prompt="What is it?")
        assert result.status == "ok", result.text
        [row] = answer_meta({}, {}, trace, ctx)["attachment_access"]
        delivered = access != "unknown"
        assert (row["access"], row.get("why"), row.get("other", False)) == (access, why, delivered)
        assert ("attachment_delivered" in (result.meta or {})) is delivered
        if delivered:
            [part] = _media_parts(json.loads(sent[-1].content))
            assert (_carried(part) == raw) is (access == "original")


def test_a_picture_its_send_resized_is_a_prepared_sample_of_the_staged_file(tools, chat, monkeypatch):
    ctx, usage = tools._ctx, {}
    blocks, _ = _owner_pictures(tools, chat, ("wide.png", _png(size=(9000, 24))))
    assert _answered(tools, usage)[0]["access"] == "original"  # this route's limits are unknown: it goes as it is

    model, _url, sent = official(monkeypatch, "Anthropic Messages")
    [row] = _answered(tools, usage, model)
    assert (row["access"], row["why"]) == ("sample", "image_prepared") and "other" not in row
    [part] = _media_parts(sent[-1].body)
    assert Image.open(io.BytesIO(_carried(part))).width == 8000 and blocks[-1]["_attachment_image"] == "original"

    answered = ctx._usable_main_capture
    ctx._usable_main_capture = replace(answered, attempt_id="no-binding", physical_context=None)
    assert _credited(ctx, usage)[0]["access"] == "unknown"  # its pixels alone say nothing about the source
    ctx._usable_main_capture = replace(answered, attempt_id="other-pixels", candidate_image_digests=("0" * 64,))
    assert _credited(ctx, usage)[0]["access"] == "unknown"  # converted for a request that carried other pixels
    pathless = {"type": "image_url", "image_url": dict(blocks[-1]["image_url"])}
    ctx.messages.append({"role": "user", "content": [pathless]})
    assert _answered(tools, usage, model)[0]["access"] == "unknown"  # the same pixels, one of them without an address


def test_an_unsent_resize_of_another_staged_file_cannot_claim_the_answers_pixels(tools, chat, monkeypatch):
    ctx, usage, raw = tools._ctx, {}, _png(size=(9000, 24))
    blocks, files = _owner_pictures(tools, chat, ("wide-first.png", raw), ("wide-second.png", raw))
    model, _url, sent = official(monkeypatch, "Anthropic Messages")
    first, second = [block for block in blocks if block.get("type") == "image_url"]

    ctx.messages[0]["content"] = [first]
    answered = _send_copy(ctx, usage, model)
    ctx.messages[0]["content"] = [second]
    unused = _send_copy(ctx, usage, model)
    assert files[0]["path"] != files[1]["path"]
    assert answered[0]["content"][-1]["image_url"] == unused[0]["content"][-1]["image_url"]

    ctx.messages[0]["content"] = blocks
    _send_answer(ctx, answered, model)
    assert len(sent) == 1 and len(_media_parts(sent[0].body)) == 1
    rows = _credited(ctx, usage)
    assert [(row["name"], row["access"]) for row in rows] == [("wide-first.png", "sample"), ("wide-second.png", "unknown")]


# --- "Always describe": Main reads a cut as its caption --------------------------------------------------------------

CAPTION = "[image caption: ok]"  # every in-memory receiver here answers "ok"


def _described(registry, monkeypatch, source, vision=OTHER, tool="view_image"):
    """A page cut from ``source``, viewed while the owner has every picture described by ``vision``."""
    page, raw = _page_image(registry, source, monkeypatch)
    monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", "caption")
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", vision)
    viewed, _ = _call(registry, tool, **({"path": str(page)} if tool == "view_image" else {"paths": [str(page)]}))
    assert viewed.status == "ok", viewed.text
    return raw


def _next_copy(ctx, usage, **round_):
    """One more Main request, settled as an answered one."""
    copy = _send_copy(ctx, usage, GEMINI, **round_)
    assert not _has_image(copy)
    settle_media_seen(usage, ctx, ctx.messages)
    return str(copy)


def test_always_describe_puts_the_owner_s_vision_caption_in_place_of_a_cut(tools, chat, monkeypatch):
    ref, usage = _owner_pdf(tools, chat), {}
    raw = _described(tools, monkeypatch, ref["path"])
    Path(ref["path"]).unlink()  # only the cut can be sent now
    _note_pending(tools._ctx, ref)
    before = len(chat.sent)
    [row] = _answered(tools, usage)
    asked, main = (json.loads(request.content) for request in chat.sent[before:])
    assert asked["model"] == "google/gemini-fallback-fixture"
    assert [_carried(part) for part in _media_parts(asked)] == [raw]
    assert main["model"] == "google/gemini-fixture" and not _media_parts(main) and CAPTION in str(main)
    assert (row["access"], row["other"], row["part"]) == ("sample", True, {"pages": "5", "of": 8})
    settle_media_seen(usage, tools._ctx, tools._ctx.messages)
    assert all(CAPTION in _next_copy(tools._ctx, usage) for _ in range(2))
    assert len(chat.sent) == before + 2  # the kept caption is not bought again


def test_a_kept_description_of_a_cut_is_not_bought_again_on_another_account(tools, chat, monkeypatch):
    ctx, usage, ref = tools._ctx, {}, _owner_pdf(tools, chat)
    model, _url, sent = official(monkeypatch, "Anthropic Messages")
    _described(tools, monkeypatch, ref["path"], model)
    assert all(CAPTION in _next_copy(ctx, usage) for _ in range(2)) and len(sent) == 1
    monkeypatch.setenv("ANTHROPIC_API_KEY", "another-synthetic-account")
    assert CAPTION in _next_copy(ctx, usage) and len(sent) == 1


@pytest.mark.parametrize("followup", [False, True], ids=["same owner input", "next owner input"])
def test_an_unsent_caption_does_not_retire_the_cut(tools, chat, monkeypatch, followup):
    from ouroboros.context_budget import OWNER_INPUT_STAMP_KEY
    from ouroboros.tools.vision_media import mark_media_answered

    ctx, usage, ref = tools._ctx, {}, _owner_pdf(tools, chat)
    raw = _described(tools, monkeypatch, ref["path"], tool="view_media")
    _note_pending(ctx, ref)
    Path(ref["path"]).unlink()  # exercising the cut, not a second chance to send the whole file
    ctx.messages[0][OWNER_INPUT_STAMP_KEY] = ["initial", True]
    before = len(chat.sent)
    with monkeypatch.context() as blocked:
        blocked.setattr(remote_recipients, "media_refusal",
                        lambda _target, role, **_kw: "sharing was not confirmed" if role == "vision" else "")
        [access] = _answered(tools, usage)
        assert "sharing was not confirmed" in chat.sent[-1].content.decode() and "other" not in access
        assert len(chat.sent) == before + 1  # Main's text answer, no Vision invocation
        settle_media_seen(usage, ctx, ctx.messages)
    if followup:
        mark_media_answered(usage)
        ctx.messages.extend([{"role": "assistant", "content": "I could not see the cut yet."},
                             {"role": "user", "content": "And now?", OWNER_INPUT_STAMP_KEY: ["next", True]}])
    [access] = _answered(tools, usage)
    asked, main = (json.loads(request.content) for request in chat.sent[before + 1:])
    assert asked["model"] == "google/gemini-fallback-fixture"
    assert [_carried(part) for part in _media_parts(asked)] == [raw]
    assert CAPTION in str(main) and access["other"] and access["access"] == "sample"
    settle_media_seen(usage, ctx, ctx.messages)
    assert CAPTION in _next_copy(ctx, usage) and len(chat.sent) == before + 3


def test_builtin_llama_can_caption_an_ordinary_picture_only_on_allowed_explicit_vision(tools, chat, monkeypatch):
    from ouroboros.route_rules import INTENT_KEY

    ctx = tools._ctx
    _owner_pictures(tools, chat, ("dot.png", _png()))
    monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", "auto")
    before = len(chat.sent)
    local = "fixture.gguf"
    assert "no caption route is available" in str(_send_copy(ctx, {}, local, use_local=True))
    assert len(chat.sent) == before
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", OTHER)
    assert CAPTION in str(_send_copy(ctx, {}, local, use_local=True))
    ctx.task_metadata = {INTENT_KEY: {"revision": "fixture-rules", "local_only": True}}
    assert "no caption route is available" in str(_send_copy(ctx, {}, local, use_local=True))
    [asked] = chat.sent[before:]
    assert json.loads(asked.content)["model"] == "google/gemini-fallback-fixture"


def test_native_ollama_cut_keeps_its_picture_route_or_uses_explicit_vision_as_allowed(tools, chat, monkeypatch):
    from ouroboros.route_rules import INTENT_KEY
    from tests.test_vision_media_recipient import _wire

    ctx = tools._ctx
    model = _wire(monkeypatch, "native ollama")
    ref = _owner_pdf(tools, chat, turn=_turn(model))
    assert ref["route"]["model"] == model and ref["route"]["key"]
    ctx.active_model = model
    ctx._current_llm_call_meta = {"model": model, "media_recipient": ref["route"]}
    raw = _described(tools, monkeypatch, ref["path"])
    before, usage = len(chat.sent), {}
    ctx.task_metadata = {INTENT_KEY: {"revision": "fixture-rules", "local_only": True}}
    prepared = _send_copy(ctx, usage, model)
    assert "no caption route is available" in str(prepared) and not _has_image(prepared)
    settle_media_seen(usage, ctx, ctx.messages)
    assert len(chat.sent) == before
    # Compare the same case without a local-only rule: keep the cut, not the whole PDF, on the pictures-only route.
    ctx.task_metadata = {}
    assert CAPTION in str(_send_copy(ctx, usage, model))
    [asked] = chat.sent[before:]
    assert [_carried(part) for part in _media_parts(json.loads(asked.content))] == [raw]
    monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", "inline")
    inline = _send_copy(ctx, usage, model)
    assert _has_image(inline) and "native Ollama chat wire" in str(inline) and len(chat.sent) == before + 1


@pytest.mark.parametrize("held, place", [
    ({TIMEOUT_REPEAT_KEY: {}}, {}),
    ({"execution_id": "run", RESTORED_UNKNOWN_ROUND_KEY: {"round_id": "run:round:3"}}, {"round_idx": 3}),
], ids=["timeout repeat", "resumed round"])
def test_a_round_that_buys_no_caption_leaves_the_cut_to_a_later_one(tools, chat, monkeypatch, held, place):
    ctx, ref, usage = tools._ctx, _owner_pdf(tools, chat), dict(held)
    _described(tools, monkeypatch, ref["path"])
    before = len(chat.sent)
    assert "no new caption is generated" in _next_copy(ctx, usage, **place) and len(chat.sent) == before
    for key in held:
        usage.pop(key)
    assert CAPTION in _next_copy(ctx, usage) and len(chat.sent) == before + 1


def test_always_describe_treats_a_cut_of_a_workspace_file_as_an_ordinary_picture(tools, chat, monkeypatch):
    source, usage = Path(tools._ctx.repo_dir) / "report.pdf", {}
    source.write_bytes(_pdf())
    raw = _described(tools, monkeypatch, source)
    before = len(chat.sent)
    assert all(CAPTION in _next_copy(tools._ctx, usage) for _ in range(2))
    [request] = chat.sent[before:]
    assert [_carried(part) for part in _media_parts(json.loads(request.content))] == [raw]
    [key] = usage["_vision_caption_memo"]
    assert key.split("|")[1] == OTHER  # kept by the model that described it, as any ordinary picture's caption


def test_a_plain_picture_read_before_always_describe_is_described_as_an_attached_one(tools, chat, monkeypatch):
    ctx, usage, picture = tools._ctx, {}, Path(tools._ctx.repo_dir) / "plain.png"
    picture.write_bytes(_png())
    viewed, _ = _call(tools, "view_media", paths=[str(picture)])
    assert viewed.status == "ok" and _has_image(_send_copy(ctx, usage, GEMINI)), viewed.text
    settle_media_seen(usage, ctx, ctx.messages)
    before = len(chat.sent)
    monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", "caption")
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", OTHER)
    assert all(CAPTION in _next_copy(ctx, usage) for _ in range(2)) and len(chat.sent) == before + 1


# --- A copy of the file in other work keeps the word of its own acceptance -------------------------------------------

def _accepted(chat, monkeypatch, shown="main"):
    """The owner's Send of a PDF in Main, taken in as the supervisor takes it."""
    from supervisor.message_ingress import record_inbound_message

    monkeypatch.setenv("OUROBOROS_MODEL", GEMINI)
    message = accepted_message(chat.data, monkeypatch, "earlier", [("deck.pdf", _pdf())], shown=shown)
    record_inbound_message(None, message, chat_id=1, user_id=1, client_message_id="earlier", text=message["text"],
                           ts=message["accepted_source_row"]["ts"])
    return message


def _work(chat, task_id, manifest):
    rows = attachment_manifest_projection(chat.data, task_id, manifest)
    return attach_task_contract({"id": task_id, "type": "task", "text": "Read page five.", "drive_root": str(chat.data),
                                 **rows, "attachments": rows["attachment_manifest"]})


def _started(chat, monkeypatch, message, *, fresh=False):
    """The separate work a turn starts: with its own fresh uploads, else with the files of the row it answers."""
    from ouroboros.tools.control_routing import _source_files
    from supervisor import workers

    monkeypatch.setattr(workers, "DRIVE_ROOT", chat.data)
    uploads = message["task_metadata"]["chat_attachment_uploads"] if fresh else []
    event = {"source_ref": message["accepted_source_ref"], "attachment_uploads": uploads}
    turn = {"origin_message_snapshot": message["_origin_snapshot"], "chat_attachment_uploads": uploads}
    _source_files(SimpleNamespace(drive_root=chat.data, task_metadata=turn), event, selected=False)
    manifest, refusal = workers._stage_promoted_initial_attachments(event, {}, "started")
    assert refusal is None
    return _work(chat, "started", manifest)


def _helper(chat, parent):
    from ouroboros.tools.control_scheduling import _materialize_child_attachment_manifest

    authority, why = _materialize_child_attachment_manifest(
        parent["task_contract"], chat.data, "helper", owner_drive=chat.data, owner_task_id=parent["id"])
    assert not why
    return _work(chat, "helper", authority["attachment_manifest"])


def _api_task(chat, monkeypatch, tmp_path, main=GEMINI, **claimed):
    """The task ``POST /api/tasks`` queues for a local file while Main is ``main``; ``claimed``: its caller's words."""
    from ouroboros.gateway.tasks import api_tasks_create
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient
    from supervisor import queue, workers

    queued, source = [], tmp_path / "deck.pdf"
    source.write_bytes(_pdf())
    monkeypatch.setenv("OUROBOROS_MODEL", main)
    monkeypatch.setattr(config, "SETTINGS_PATH", chat.data / "settings.json")
    monkeypatch.setattr(workers, "WORKERS", {0: SimpleNamespace(busy_task_id=None, reaping=False)})
    monkeypatch.setattr(workers, "_WORKER_POOL_DISABLED_REASON", "")
    monkeypatch.setattr(queue, "enqueue_task", lambda task: queued.append(task) or task)
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda reason="": True)
    app = Starlette(routes=[Route("/api/tasks", endpoint=api_tasks_create, methods=["POST"])])
    app.state.drive_root, app.state.repo_dir = chat.data, tmp_path / "workspace"
    reply = TestClient(app).post("/api/tasks", json={
        "task_id": "api", "description": "Read page five.", "metadata": claimed,
        "attachments": [{"path": str(source), "label": "deck.pdf", **claimed}]})
    assert reply.status_code == 200, reply.text
    return queued[0]


def _acts(registry, task_id, content, **metadata):
    ctx = registry._ctx
    ctx.task_id, ctx.task_metadata, ctx.messages = task_id, metadata, [{"role": "user", "content": content}]


def _in_work(registry, task):
    """The work acts on its own first request; returns the path of its copy."""
    _acts(registry, task["id"], build_user_content(task), task_contract=task["task_contract"])
    [row] = task["task_contract"]["attachment_manifest"]
    return row["abs_path"]


def _in_a_later_turn(registry, chat, message, *, quoted=False):
    """The next question in Main reads the copy the finished turn holds, or its own copy of the row it quotes."""
    _acts(registry, "later", "And page five?")
    if quoted:
        content = quote_content(registry._ctx, {"relay_canonical_root": str(chat.data)}, message["accepted_source_row"],
                                "And page five of this file?")
        registry._ctx.messages[0]["content"] = content
        [ref] = [block[MEDIA_REF_KEY] for block in content if MEDIA_REF_KEY in block]
        return ref["path"]
    contract = prepared_turn(chat.data, "earlier", message)["task_contract"]
    seed_result(chat.data, "earlier", {"status": "completed", "task_contract": contract})
    [row] = contract["attachment_manifest"]
    return row["abs_path"]


def _next_media(ctx, chat):
    """What one Main request really carries beside its words."""
    _send_answer(ctx, _send_copy(ctx, {}, GEMINI), GEMINI)
    return [_carried(part) for part in _media_parts(json.loads(chat.sent[-1].content))]


@pytest.mark.parametrize("copy", ["started", "fresh upload", "helper", "api", "next question", "quote"])
def test_a_pdf_part_of_a_copy_goes_where_its_file_was_admitted_and_nowhere_else(tools, chat, monkeypatch, tmp_path, copy):
    ctx = tools._ctx
    if copy == "api":
        original = _in_work(tools, _api_task(chat, monkeypatch, tmp_path))
    else:
        message = _accepted(chat, monkeypatch)
        if copy in ("next question", "quote"):
            original = _in_a_later_turn(tools, chat, message, quoted=copy == "quote")
        else:
            work = _started(chat, monkeypatch, message, fresh=copy == "fresh upload")
            original = _in_work(tools, _helper(chat, work) if copy == "helper" else work)
    assert media_route_key(GEMINI) not in json.dumps([ctx.messages, ctx.task_metadata])  # an opaque word, no address

    part = _cut(tools, original, "5", "pdf")
    raw = part.read_bytes()
    viewed, _ = _call(tools, "view_media", paths=[str(part)])
    assert viewed.status == "ok", viewed.text
    whole, _ = _call(tools, "view_media", paths=[original])
    assert whole.status == "error" and "no confirmed grant" in whole.text
    assert _next_media(ctx, chat) == [raw]  # the cut alone: nothing sends the original from a copy
    [answer], [request] = _asks_vision(tools, chat, monkeypatch, part)  # and, asked about it, the owner's own Vision
    assert answer.status == "ok" and [_carried(each) for each in _media_parts(json.loads(request.content))] == [raw]

    monkeypatch.setenv("OPENROUTER_API_KEY", "different-synthetic-account")
    ctx._usable_main_capture = capture = _answering_capture()
    ctx._current_llm_call_meta["physical_attempt_id"] = capture.attempt_id
    refused, _ = _call(tools, "view_media", paths=[str(part)])
    assert refused.status == "error" and "no confirmed grant" in refused.text
    assert not _next_media(ctx, chat)


@pytest.mark.parametrize("why", ["refused at Send", "a caller's word", "changed bytes"])
def test_a_pdf_part_of_a_copy_its_send_refused_a_caller_s_word_or_changed_bytes_is_not_sent(
        tools, chat, monkeypatch, tmp_path, why):
    said, key = "no confirmed grant", media_route_key(GEMINI)
    if why == "a caller's word":
        original = _in_work(tools, _api_task(
            chat, monkeypatch, tmp_path, main=OTHER, admitted_to=media_recipient_witness({"key": key}),
            _attachment_route={"model": GEMINI, "key": key}))
    else:
        message = _accepted(chat, monkeypatch, shown=shown_route(OTHER) if why == "refused at Send" else "main")
        original = _in_work(tools, _started(chat, monkeypatch, message))
        if why == "changed bytes":
            Path(original).write_bytes(_pdf(9))
            said = "does not match the granted attachment bytes"
    part = _cut(tools, original, "5", "pdf")
    refused, _ = _call(tools, "view_media", paths=[str(part)])
    assert refused.status == "error" and said in refused.text
    assert not _next_media(tools._ctx, chat)
    [answer], sent = _asks_vision(tools, chat, monkeypatch, part)
    let_go = why == "a caller's word"  # its true record names the Main it was sent to: the owner's Vision may be asked
    assert (answer.status, len(sent)) == (("ok", 1) if let_go else ("error", 0)) and (said in answer.text) is not let_go

"""A caption is a separate Vision call: where its pinned pixels may go while it waits, which failure holds a cut, what
its success proves about the owner's file, and when its words leave the conversation.

Each case runs the real projection, ``vision_query`` and wire over an in-memory receiver that answers "ok"; a double
stands only where the case names it. Every byte is an inert synthetic marker.
"""
from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from ouroboros.attachment_access import answered_occurrences
from ouroboros.context_budget import OWNER_INPUT_STAMP_KEY
from ouroboros.llm import LLMClient
from ouroboros.media_wire import media_part
from ouroboros.model_slots import apply_wait_rebind
from ouroboros.model_wait import ModelWaitInterrupted, task_model_wait_scope
from ouroboros.tools import media
from ouroboros.tools.vision_media import (
    _WIRE_RECIPIENT,
    MediaRecipientChanged,
    mark_media_answered,
    pin_required_original,
)
from ouroboros.tools.vision_media_recipient import media_route_key
from ouroboros.usage_accounting import BudgetExceeded
from ouroboros.vision_routing import query_image_digests
from tests._openrouter_wire import isolated as isolated  # noqa: F401 - fixture
from tests._vision_media_fixtures import GEMINI, OTHER, SUBSCRIPTION, _carried, _catalog, _media_parts, official
from tests._vision_media_fixtures import chat as chat  # noqa: F401 - fixture
from tests.test_media_cut_provenance import (
    CAPTION,
    _answered,
    _call,
    _described,
    _next_copy,
    _note_pending,
    _owner_pdf,
    _owner_pictures,
    _page_image,
    _pdf,
    _png,
    _send_copy,
)
from tests.test_media_cut_provenance import tools as tools  # noqa: F401 - fixture


def _sent(requests):
    """``(model, the pictures it carried)`` of each request the receiver took."""
    bodies = [json.loads(request.content) for request in requests]
    return [(body["model"], [_carried(part) for part in _media_parts(body)]) for body in bodies]


def _describes(monkeypatch, vision=OTHER):
    monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", "caption")
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", vision)


# --- The wait: only a Switch made during the call takes its cut elsewhere --------------------------------------------

_CHOICE = ("model", "use_local", "model_account_override")


def _pinned(model, account=None):
    """A PDF part bound to its one recipient, as ``vlm_query`` hands it to ``vision_query``."""
    return pin_required_original(media_part(_pdf(1), "application/pdf", "file", "part.pdf"), model, account=account)


def _waiting(root):
    return task_model_wait_scope(task={"id": "vlm"}, drive_root=root, event_queue=None, worker_slot_held=False,
                                 owner_control=lambda: None)


def _wait_ends_on(monkeypatch, wait, route, *, switch, send=None):
    """The next ``chat`` waits and resumes on ``route`` as ``TaskModelWait`` resumes it: an accepted Switch has left a
    fresh entry, Retry or another choice in Settings none. ``send``: what takes the resumed call."""
    send = send or LLMClient.chat

    def waited(client, **values):
        monkeypatch.setattr(LLMClient, "chat", send)
        if switch:
            wait.overrides["vision"] = dict(zip(_CHOICE, route))
        return send(client, **wait.reprepare("vision", apply_wait_rebind(values, route, explicit=switch)))

    monkeypatch.setattr(LLMClient, "chat", waited)


@pytest.mark.parametrize("change, goes_to", [
    ("Retry", "google/gemini-fixture"), ("Switch", "google/gemini-fallback-fixture"),
    ("Settings", ""), ("an earlier choice", "")])
def test_only_a_switch_during_the_call_takes_its_cut_elsewhere(chat, monkeypatch, tmp_path, change, goes_to):
    """A separate Vision cleared or replaced in Settings while the call waits, or a choice that stood before it, also
    names another route: the cut stays bound to the first recipient and nothing is sent."""
    other = (OTHER, False, "")
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", OTHER if change == "Settings" else GEMINI)  # what Settings name when the wait ends
    with _waiting(tmp_path) as wait:
        if change == "an earlier choice":
            wait.overrides["vision"] = dict(zip(_CHOICE, other))
        else:
            _wait_ends_on(monkeypatch, wait, (GEMINI, False, "") if change == "Retry" else other,
                          switch=change == "Switch")
        with nullcontext() if goes_to else pytest.raises(
                MediaRecipientChanged, match="VLM_MEDIA_RECIPIENT_CHANGED: nothing was sent"):
            LLMClient().vision_query("What is it?", [], model=GEMINI, media=[_pinned(GEMINI)])
    assert _sent(chat.sent) == ([(goes_to, [_pdf(1)])] if goes_to else [])


@pytest.mark.parametrize("switch", [True, False], ids=["Switch to Auto", "Settings on Auto"])
def test_a_cut_pinned_to_an_account_goes_on_auto_only_by_the_owner_s_switch(chat, monkeypatch, tmp_path, switch):
    pinned, auto = (media_route_key(SUBSCRIPTION, role="vision", account=account) for account in ("account-a", ""))
    assert pinned and auto and pinned != auto
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", SUBSCRIPTION)
    resumed = []
    with _waiting(tmp_path) as wait:
        _wait_ends_on(monkeypatch, wait, (SUBSCRIPTION, False, ""), switch=switch,
                      send=lambda _client, **values: resumed.append(values) or ({"content": "ok"}, {}))
        LLMClient().vision_query("What is it?", [], model=SUBSCRIPTION, model_account_override="account-a",
                                 media=[_pinned(SUBSCRIPTION, "account-a")])
    [values] = resumed
    assert values["model"] == SUBSCRIPTION and values["model_account_override"] == ""
    assert values["messages"][0]["content"][-1][_WIRE_RECIPIENT] == (auto if switch else pinned)


# --- A failed call: what holds the cut -------------------------------------------------------------------------------

def _paused_on(state, status=None):
    """A Pause of the call whose last physical attempt stands so."""
    cause = RuntimeError("the attempt")
    cause.physical_attempt_capture = SimpleNamespace(
        attempt_id="last", state=state, provider="openrouter", provider_status_code=status)
    return ModelWaitInterrupted("owner_pause", role="vision", cause=cause)


@pytest.mark.parametrize("error, held", [
    (MediaRecipientChanged("VLM_MEDIA_RECIPIENT_CHANGED: nothing was sent"), False),
    (ModelWaitInterrupted("owner_pause", role="vision"), False),
    (_paused_on("unresolved", 402), False),
    (BudgetExceeded("the limit is reached"), False),
    (httpx.ConnectError("no connection was opened"), False),
    (_paused_on("dispatched"), True),
    (httpx.HTTPStatusError("HTTP 429", request=httpx.Request("POST", "https://example.test"),
                          response=httpx.Response(429)), False),
    (httpx.HTTPStatusError("HTTP 503", request=httpx.Request("POST", "https://example.test"),
                          response=httpx.Response(503)), False),
    (None, False),
], ids=["another recipient", "a stopped wait", "a wait on a refused key", "a spent limit", "no connection",
        "an open attempt", "rate limit", "unavailable", "empty answer"])
def test_only_a_call_that_left_holds_its_cut(tools, chat, monkeypatch, error, held):
    """Only a stop with an attempt still open is retained here; returned errors and empty answers can be retried."""
    ctx, usage, asked, query = tools._ctx, {}, [], LLMClient.vision_query
    _described(tools, monkeypatch, _owner_pdf(tools, chat)["path"])

    def fails_first(client, *args, **values):
        asked.append(values["model"])
        if len(asked) == 1:
            if error is None:
                return "", {}
            raise error
        return query(client, *args, **values)

    monkeypatch.setattr(LLMClient, "vision_query", fails_first)
    with pytest.raises(ModelWaitInterrupted) if isinstance(error, ModelWaitInterrupted) else nullcontext():
        _send_copy(ctx, usage, GEMINI)
    copy = _next_copy(ctx, usage)
    assert (CAPTION in copy, len(asked)) == ((False, 1) if held else (True, 2))
    if error is not None:
        assert (str(error) in copy) is held


# --- A described cut stays for its question --------------------------------------------------------------------------

def test_a_described_cut_leaves_with_the_answer_about_its_file(tools, chat, monkeypatch):
    """Vision read it for this question, so its answer retires it like pixels Main saw. The record names whose file it
    was and never says that Main received it."""
    ctx, usage, ref = tools._ctx, {}, _owner_pdf(tools, chat)
    model, _url, sent = official(monkeypatch, "Anthropic Messages")
    _described(tools, monkeypatch, ref["path"], model, tool="view_media")
    page = next(json.loads(row["tool_calls"][0]["function"]["arguments"])["paths"][0]
                for row in reversed(ctx.messages) if row.get("tool_calls"))
    Path(ref["path"]).unlink()  # the page alone can still go
    ctx.messages[0][OWNER_INPUT_STAMP_KEY] = ["initial", True]
    assert CAPTION in _next_copy(ctx, usage)
    [(occ, item)] = [(occ, item) for occ, item in usage["_media_seen"].items() if "aside" in item]
    assert item == {"aside": True, "source": {"source_path": ref["path"], "source_sha256": ref["sha256"]}}
    fact = _note_pending(ctx, ref)
    assert answered_occurrences(usage, [fact]) == {occ}
    assert not answered_occurrences(usage, [{**fact, "sha256": "0" * 64}])
    assert not answered_occurrences(usage, [{**fact, "path": str(Path(fact["path"]).with_name("another.pdf"))}])
    del item["source"]  # a checkpoint written before this record: the next request completes it
    assert CAPTION in _next_copy(ctx, usage) and "source" in usage["_media_seen"][occ]

    mark_media_answered(usage)
    assert CAPTION in _next_copy(ctx, usage) and len(sent) == 1  # the same question keeps the words it has
    ctx.messages.extend([{"role": "assistant", "content": "A blue square."},
                         {"role": "user", "content": "And now?", OWNER_INPUT_STAMP_KEY: ["next", True]}])
    monkeypatch.setenv("ANTHROPIC_API_KEY", "another-synthetic-account")
    later, again = (_next_copy(ctx, usage) for _ in range(2))
    assert later == again and CAPTION not in later and len(sent) == 1
    assert "its earlier owner question was answered" in later and "only from what this conversation has read" in later

    viewed, _ = _call(tools, "view_media", paths=[page])  # a new read brings back the words already paid for
    assert viewed.status == "ok" and CAPTION in _next_copy(ctx, usage) and len(sent) == 1, viewed.text


# --- What a caption proves about the owner's file --------------------------------------------------------------------

@pytest.mark.parametrize("block, wire, size, access, why", [
    ("attached", "", (12, 12), "original", None), ("viewed", "", (12, 12), "original", None),
    ("attached", "Anthropic Messages", (9000, 24), "sample", "image_prepared")])
def test_a_caption_is_vision_s_read_of_the_picture_its_request_carried(
        tools, chat, monkeypatch, block, wire, size, access, why):
    """Main answers from the words, so the receipt names the other model: the file itself, or a sample of one the send
    had to resize."""
    ctx, raw, main, vision, sent = tools._ctx, _png(size=size), GEMINI, OTHER, chat.sent
    blocks, [file] = _owner_pictures(tools, chat, ("p1.png", raw))
    if block == "viewed":  # only the copy that a view retained is left in the conversation
        assert tools.execute_result("view_image", {"path": f"attachments/{file['staged']}"}).status == "ok"
        ctx.messages[0]["content"] = [part for part in blocks if part.get("type") != "image_url"]
    if wire:
        main, _url, sent = official(monkeypatch, wire)
        vision = main
    _describes(monkeypatch, vision)
    before = len(sent)
    [row] = _answered(tools, {}, main)
    (_vision, [picture]), (_main, pictures) = _sent(sent[before:])
    assert (picture == raw) is (access == "original") and not pictures
    assert "[image caption: " in str(json.loads(sent[-1].content))
    assert (row["access"], row.get("why"), row["other"]) == (access, why, True)


@pytest.mark.parametrize("reply", ["no request of its own", "a subscription that names no one"])
def test_a_caption_without_its_own_proven_request_credits_no_read(tools, chat, monkeypatch, reply):
    query = LLMClient.vision_query

    def unproven(client, prompt, images, **values):
        if reply == "no request of its own":
            return "ok", {"_vision_query_receipt": {"model": OTHER, "digests": query_image_digests(images)}}
        text, usage = query(client, prompt, images, **values)
        usage["_vision_query_receipt"]["model"] = SUBSCRIPTION
        return text, usage

    _owner_pictures(tools, chat, ("p1.png", _png()))
    _describes(monkeypatch)
    monkeypatch.setattr(LLMClient, "vision_query", unproven)
    [row] = _answered(tools, {})
    assert CAPTION in str(json.loads(chat.sent[-1].content))  # its words still stand for it
    assert "other" not in row and row["access"] not in ("original", "sample", "read")


def test_equal_pictures_share_the_words_and_one_receipt(tools, chat, monkeypatch):
    raw = _png()
    _owner_pictures(tools, chat, ("first.png", raw), ("second.png", raw))
    _describes(monkeypatch)
    before = len(chat.sent)
    first, second = _answered(tools, {})
    assert [pictures for _model, pictures in _sent(chat.sent[before:])] == [[raw], []]
    assert str(json.loads(chat.sent[-1].content)).count(CAPTION) == 2
    assert (first["access"], first["other"]) == ("original", True)
    assert "other" not in second and second["access"] not in ("original", "sample", "read")


def test_equal_pages_share_the_words_and_the_receipt_names_the_page_that_went(tools, chat, monkeypatch):
    ctx, usage, ref, raw = tools._ctx, {}, _owner_pdf(tools, chat), _png()
    monkeypatch.setattr(media, "_page_picture", lambda _source, _reader, _number, out, _deadline:
                        out.write_bytes(raw) and "")
    cuts, _ = _call(tools, "extract_pdf_text", path=ref["path"], pages="2,5", output="images")
    _describes(monkeypatch)
    for page in cuts.text.split("\n\n", 1)[0].splitlines()[1:]:
        viewed, _ = _call(tools, "view_image", path=page)
        assert viewed.status == "ok", viewed.text
    Path(ref["path"]).unlink()
    _note_pending(ctx, ref)
    before = len(chat.sent)
    [row] = _answered(tools, usage)
    assert [pictures for _model, pictures in _sent(chat.sent[before:])] == [[raw], []]
    assert str(json.loads(chat.sent[-1].content)).count(CAPTION) == 2
    assert (row["access"], row["other"], row["part"]) == ("sample", True, {"pages": "2", "of": 8})


# --- Auto: a Main that takes no pictures -----------------------------------------------------------------------------

@pytest.mark.parametrize("source", [
    "the owner's file", "a workspace file"])
def test_auto_describes_a_page_through_vision(tools, chat, monkeypatch, source):
    ctx, path = tools._ctx, _owner_pdf(tools, chat)["path"]
    if source == "a workspace file":
        path = Path(ctx.repo_dir) / "report.pdf"
        path.write_bytes(_pdf())
    page, raw = _page_image(tools, path, monkeypatch)
    viewed, _ = _call(tools, "view_image", path=str(page))  # admitted while Main took pictures
    assert viewed.status == "ok", viewed.text
    _catalog(["text"])
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", OTHER)
    before = len(chat.sent)
    assert CAPTION in _next_copy(ctx, {})
    assert _sent(chat.sent[before:]) == [("google/gemini-fallback-fixture", [raw])]

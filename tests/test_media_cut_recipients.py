"""Who gets a frame or a page cut from a recording or a PDF, and who a part of it that is again one of them.

A frame or a page our tools cut is a picture like any attached photo: every case here sends both and compares what each
receiver took. One thing stays the owner's to allow: such a picture of their own file goes to a server engine only with
Media sharing on, which the record beside the frame tells. A WAV, MP4 or PDF cut keeps the recipient the file's Send
confirmed. Synthetic and offline."""
from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from ouroboros import chat_uploads, remote_recipients
from ouroboros import owner_words as ow
from ouroboros.artifacts import task_artifact_dir_path
from ouroboros.owner_held_state import owner_row_identity
from ouroboros.owner_mailbox import write_owner_message
from ouroboros.owner_relay import owner_row_address
from ouroboros.server_owner_routing import _stage_mailbox_attachments
from ouroboros.tools import view_media
from ouroboros.tools.vision_media import settle_media_seen
from ouroboros.vision_routing import _has_image, _url_digest, record_image_refusal
from tests._openrouter_wire import isolated  # noqa: F401 - fixture
from tests._vision_media_fixtures import GEMINI, OTHER, _carried, _catalog, _media_parts, _turn, shown_route
from tests._vision_media_fixtures import chat as chat  # noqa: F401 - fixture
from tests.test_media_cut_provenance import (
    CAPTION, _accepted, _acts, _asks_vision, _call, _credited, _cut, _helper, _in_a_later_turn, _in_work, _next_media,
    _note_pending, _owner_pdf, _page_image, _pdf, _send_answer, _send_copy, _started,
)
from tests.test_media_cut_provenance import tools as tools  # noqa: F401 - fixture

LOCAL = "fixture.gguf"
_VISION, _MAIN = "google/gemini-fallback-fixture", "google/gemini-fixture"
own_lanes = pytest.mark.parametrize("model, use_local, lane", [
    (LOCAL, True, "local llama.cpp"), ("gigachat::GigaChat-2-Max", False, "GigaChat")], ids=["local", "gigachat"])


def _took(requests):
    """``(model, the pictures it was sent)`` of each request that carried one (the owner's PDF may go beside it)."""
    bodies = [json.loads(request.content) for request in requests]
    return [(body["model"], [_carried(part) for part in pictures]) for body in bodies
            if (pictures := [part for part in _media_parts(body) if part["type"] == "image_url"])]


# --- A frame or a page behaves as an attached photo ------------------------------------------------------------------

# Who then acts, and who is sent the pixels: the acting model itself, or Vision, whose words stand in their place.
READERS = {
    "Main": _MAIN, "a fallback": _VISION, "a new account": _MAIN, "Main without vision": _VISION, "our own lane": _VISION,
    "always describe": _VISION, "always describe, none chosen": _MAIN, "the provider refused the picture": _VISION, "separate Vision": _VISION,
    "separate Vision, none chosen": _MAIN, "no reply confirmed a recipient": _MAIN, "a folded history": _MAIN}


def _read_by(registry, chat, monkeypatch, path, reader, tool="view_image"):
    """``path`` read under ``reader``: what each receiver was sent, whether pixels or words stand in the request."""
    ctx, usage, acting, local = registry._ctx, {}, GEMINI, False
    kept, call = list(ctx.messages), dict(ctx._current_llm_call_meta)
    with monkeypatch.context() as now:
        now.setenv("OUROBOROS_IMAGE_INPUT_MODE", "caption" if reader.startswith("always describe") else "auto")
        now.setenv("OUROBOROS_MODEL_VISION", "" if reader.endswith("none chosen") else OTHER)
        if reader == "a folded history":
            ctx.messages = [{"role": "user", "content": "And now?"}]
        elif reader == "no reply confirmed a recipient":
            ctx._current_llm_call_meta = {}
        before = len(chat.sent)
        if reader.startswith("separate Vision"):
            [answer], sent = _asks_vision(registry, chat, now, path, vision="" if "none" in reader else OTHER)
            assert answer.status == "ok", answer.text
            result = _took(sent), None, None
        else:
            viewed, _ = _call(registry, tool, **({"path": str(path)} if tool == "view_image" else {"paths": [str(path)]}))
            assert viewed.status == "ok", viewed.text
            if reader == "a fallback":
                acting = OTHER
            elif reader == "a new account":
                now.setenv("OPENROUTER_API_KEY", "another-synthetic-account")
            elif reader == "Main without vision":
                _catalog(["text"])
            elif reader == "our own lane":
                acting, local = LOCAL, True
            elif reader == "the provider refused the picture":
                url = "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()
                record_image_refusal(usage, GEMINI, [_url_digest(url)], {"status": 400, "message": "Cannot read it"})
            copy = _send_copy(ctx, usage, acting, use_local=local)
            if not local:
                _send_answer(ctx, copy, acting)
            result = _took(chat.sent[before:]), _has_image(copy), CAPTION in str(copy)
            settle_media_seen(usage, ctx, ctx.messages)
            again = len(chat.sent)
            assert (CAPTION in str(_send_copy(ctx, usage, acting, use_local=local))) is result[2]
            assert len(chat.sent) == again  # its words are bought once
    if reader == "Main without vision":
        _catalog(["text", "image", "file", "audio", "video"])
    ctx.messages, ctx._current_llm_call_meta = kept, call
    return result


@pytest.mark.parametrize("tool", ["view_image", "view_media"])
@pytest.mark.parametrize("source", [
    "sent to this Main", "nobody was named", "refused at Send", "sent to our own lane", "a helper's copy", "a later turn",
    "a workspace file"])
def test_a_page_goes_to_everyone_an_attached_photo_goes_to(tools, chat, monkeypatch, source, tool):
    ctx = tools._ctx
    if source in ("a helper's copy", "a later turn"):
        message = _accepted(chat, monkeypatch)
        original = _in_a_later_turn(tools, chat, message) if source == "a later turn" else (
            _in_work(tools, _helper(chat, _started(chat, monkeypatch, message))))
    elif source == "a workspace file":
        original = Path(ctx.repo_dir) / "report.pdf"
        original.write_bytes(_pdf())
    else:
        ref = _owner_pdf(tools, chat, turn={"nobody was named": None, "sent to our own lane": _turn(LOCAL, use_local=True)}
                         .get(source, _turn()))
        if source == "refused at Send":  # the model changed between the window and the Send
            ref["route"] = {"none": "the window showed another model when it was sent"}
        original = ref["path"]
    page, raw = _page_image(tools, original, monkeypatch)
    photo = Path(ctx.repo_dir) / "photo.png"
    photo.write_bytes(raw)
    for reader, took in READERS.items():
        ours = _read_by(tools, chat, monkeypatch, page, reader, tool)
        assert ours == _read_by(tools, chat, monkeypatch, photo, reader, tool), reader
        assert ours[0] == [(took, [raw])], reader
        if not reader.startswith("separate"):
            described = took == _VISION and reader != "a fallback" or reader.startswith("always describe")
            assert ours[1:] == (not described, described), reader


@pytest.mark.parametrize("folded", [False, True], ids=["history kept", "history folded"])
def test_the_record_beside_a_page_names_its_file_and_outlives_the_history(tools, chat, monkeypatch, folded):
    ctx, ref = tools._ctx, _owner_pdf(tools, chat)
    page, _raw = _page_image(tools, ref["path"], monkeypatch)
    Path(ref["path"]).unlink()  # nothing reopens the source
    if folded:
        ctx.messages = [{"role": "user", "content": "And now?"}]
    for part, wanted in ((page, ("sample", {"pages": "5", "of": 8})), (None, ("unknown", None))):
        if part is None:  # without its record a page is a picture of its own, and no file's
            (page.parent / view_media.CUT_RECORD).unlink()
            ctx.messages = ctx.messages[:1]
        _note_pending(ctx, ref)
        assert _call(tools, "view_image", path=str(page))[0].status == "ok"
        usage = {}
        _send_answer(ctx, _send_copy(ctx, usage, GEMINI), GEMINI)
        [row] = _credited(ctx, usage)
        assert (row["access"], row.get("part")) == wanted and "other" not in row


# --- The one limit: a server engine without Media sharing ------------------------------------------------------------

@pytest.mark.parametrize("tool", ["view_image", "view_media"])
@pytest.mark.parametrize("source, held", [
    ("the owner's file", True), ("the owner's file, its record gone", False), ("the owner's file, its record broken", False),
    ("a workspace file", False)])
def test_without_media_sharing_a_server_engine_gets_no_page_of_the_owner_s_file(
        tools, chat, monkeypatch, source, held, tool):
    ctx, why = tools._ctx, "Media sharing is off for this connection"
    path = Path(ctx.repo_dir) / "report.pdf"
    path.write_bytes(_pdf())
    page, raw = _page_image(tools, _owner_pdf(tools, chat)["path"] if source.startswith("the owner") else path, monkeypatch)
    record = page.parent / view_media.CUT_RECORD
    if source.endswith("gone"):
        record.unlink()
    elif source.endswith("broken"):
        record.write_text("{", encoding="utf-8")
    monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", "auto")
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", OTHER)
    viewed, _ = _call(tools, tool, **({"path": str(page)} if tool == "view_image" else {"paths": [str(page)]}))
    assert viewed.status == "ok", viewed.text
    unshared = {"main", "vision"}
    monkeypatch.setattr(remote_recipients, "media_refusal", lambda _target, role, **_kw: why if role in unshared else "")

    def sent():
        before, usage = len(chat.sent), {}
        copy = _send_copy(ctx, usage, GEMINI)
        _send_answer(ctx, copy, GEMINI)
        return _took(chat.sent[before:]), str(copy)

    took, copy = sent()
    assert took == ([] if held else [(_MAIN, [raw])]) and (why in copy) is held
    [answer], requests = _asks_vision(tools, chat, monkeypatch, page)
    assert (answer.status, _took(requests)) == (("error", []) if held else ("ok", [(_VISION, [raw])]))
    assert (why in answer.text) is held
    unshared.remove("vision")  # that connection may have it: its words reach Main
    took, copy = sent()
    assert took == ([(_VISION, [raw])] if held else [(_MAIN, [raw])]) and (CAPTION in copy) is held
    unshared.clear()
    assert sent()[0] == [(_MAIN, [raw])]


def test_the_address_view_image_names_keeps_a_helper_s_page_of_the_owner_s_file_home(tools, chat, monkeypatch):
    """The helper looks at its page, its history is folded, and it asks again by the address the answer named."""
    page, _raw = _page_image(tools, _in_work(tools, _helper(chat, _started(chat, monkeypatch, _accepted(chat, monkeypatch)))),
                             monkeypatch)
    ctx, why = tools._ctx, "Media sharing is off for this connection"
    monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", "auto")
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", OTHER)
    said, _ = _call(tools, "view_image", path=str(page))
    named = said.text.split("Original: ", 1)[1].split(". ", 1)[0]
    assert view_media.cut_source(named)["owner_file"] and Path(named).read_bytes() == page.read_bytes()
    monkeypatch.setattr(remote_recipients, "media_refusal", lambda _target, _role, **_kw: why)
    for tool in ("view_image", "view_media"):
        ctx.messages = [{"role": "user", "content": "And now?"}]
        assert _call(tools, tool, **({"path": named} if tool == "view_image" else {"paths": [named]}))[0].status == "ok"
        before, copy = len(chat.sent), _send_copy(ctx, {}, GEMINI)
        _send_answer(ctx, copy, GEMINI)
        assert why in str(copy) and _took(chat.sent[before:]) == []
    [answer], requests = _asks_vision(tools, chat, monkeypatch, named)
    assert answer.status == "error" and why in answer.text and _took(requests) == []


# --- A WAV, MP4 or PDF cut keeps the recipient of its file -----------------------------------------------------------

@pytest.mark.parametrize("named", ["nobody", "the rules", "refused at Send", "our own lane"])
def test_a_pdf_part_of_a_file_without_a_confirmed_recipient_goes_to_nobody(tools, chat, monkeypatch, named):
    ref = _owner_pdf(tools, chat, turn=_turn(LOCAL, use_local=True) if named == "our own lane" else None)
    if named in ("the rules", "refused at Send"):
        ref["route"] = {"none": "no original goes out"}
    part = _cut(tools, ref["path"], "5", "pdf")
    for path in (ref["path"], part):
        document, _ = _call(tools, "view_media", paths=[str(path)])
        assert document.status == "error" and "no confirmed grant" in document.text
    [answer], sent = _asks_vision(tools, chat, monkeypatch, part)
    assert answer.status == "error" and "no confirmed grant" in answer.text and not sent


@own_lanes
def test_our_own_lane_carries_no_pdf_part(tools, chat, monkeypatch, model, use_local, lane):
    ref = _owner_pdf(tools, chat, turn=_turn(model, use_local=use_local))
    assert "key" not in ref["route"]
    part = _cut(tools, ref["path"], "5", "pdf")
    tools._ctx.active_model, tools._ctx.active_use_local = model, use_local
    viewed, _ = _call(tools, "view_media", paths=[str(part)])
    assert viewed.status == "error" and f"Our {lane} lane carries no video, audio or PDF" in viewed.text


@pytest.mark.parametrize("why", ["routing rules keep it on this computer", "sharing was not confirmed"])
def test_the_work_s_rules_and_vision_s_consent_decide_about_a_pdf_part(tools, chat, monkeypatch, why):
    from ouroboros.route_rules import INTENT_KEY

    part = _cut(tools, _owner_pdf(tools, chat)["path"], "5", "pdf")
    if "rules" in why:
        tools._ctx.task_metadata = {INTENT_KEY: {"revision": "fixture-rules", "local_only": True}}
    else:
        monkeypatch.setattr(remote_recipients, "media_refusal",
                            lambda _target, role, **_kw: why if role == "vision" else "")
    [answer], sent = _asks_vision(tools, chat, monkeypatch, part)
    assert answer.status == "error" and why in answer.text and not sent, answer.text


def _unnamed_copy(registry, chat, message, where):
    """A copy of the sent PDF that no reference of the acting transcript names, left as ``where`` really leaves one."""
    ctx, row = registry._ctx, dict(message["accepted_source_row"])
    [ref] = chat_uploads.row_attachments(row, chat.data)
    if where == "a helper's birth":
        identity = owner_row_identity(row)
        rows = [ow._row(row["text"], source="origin_message", carrier="ctx", task_id="root", attachments=[ref],
                        ts=identity["ts"], row_sha256=identity["row_sha256"],
                        ref=f"chat 1 / {row['client_message_id']}")]
        chat_uploads.stage_birth_files(chat.data, chat.data, "helper", rows)
        _acts(registry, "helper", "Read page five.", root_task_id="root", **{ow.FIELD: rows})
        [copy] = (task_artifact_dir_path(chat.data, "helper") / "attachments").iterdir()
        return str(copy)
    _acts(registry, "later", "And page five?")
    if where == "a later letter":
        _note, manifest, _report = _stage_mailbox_attachments(None, chat.data, "later", message["task_metadata"])
        assert write_owner_message(chat.data, "Files?", "later", msg_id="letter", attachment_manifest=manifest)
        return manifest[0]["abs_path"]
    ctx._held_owner_messages = {owner_row_address(row): row}
    if where == "the saved upload":
        return str(chat_uploads.uploads_dir(chat.data) / chat_uploads.upload_id(ref["upload"]))
    [copy] = chat_uploads.stage_quoted(ctx, {"relay_canonical_root": str(chat.data)}, row)
    return copy["abs_path"]


@pytest.mark.parametrize("refused", [False, True], ids=["sent here", "refused at Send"])
@pytest.mark.parametrize("where", ["a held row", "the saved upload", "a later letter", "a helper's birth"])
def test_a_pdf_part_of_a_copy_no_message_here_names_is_judged_by_that_copy_s_own_send(
        tools, chat, monkeypatch, where, refused):
    message = _accepted(chat, monkeypatch, shown=shown_route(OTHER) if refused else "main")
    part = _cut(tools, _unnamed_copy(tools, chat, message, where), "5", "pdf")
    raw = part.read_bytes()
    viewed, _ = _call(tools, "view_media", paths=[str(part)])
    assert (viewed.status, "no confirmed grant" in viewed.text) == (
        ("error", True) if refused else ("ok", False)), viewed.text
    assert _next_media(tools._ctx, chat) == ([] if refused else [raw])


def test_a_pdf_part_of_a_copy_with_no_record_of_any_send_goes_nowhere_and_says_so(tools, chat, monkeypatch):
    _acts(tools, "later", "And page five?")
    orphan = task_artifact_dir_path(chat.data, "later") / "attachments" / "deck.pdf"
    orphan.parent.mkdir(parents=True, exist_ok=True)
    orphan.write_bytes(_pdf())
    part = _cut(tools, orphan, "5", "pdf")
    viewed, _ = _call(tools, "view_media", paths=[str(part)])
    [answer], sent = _asks_vision(tools, chat, monkeypatch, part)
    for refused in (viewed, answer):
        assert refused.status == "error" and "no record of its Send was found here" in refused.text
    assert not sent


def test_a_pdf_part_without_its_record_is_cut_again(tools, chat, monkeypatch):
    part = _cut(tools, _owner_pdf(tools, chat)["path"], "5", "pdf")
    (part.parent / view_media.CUT_RECORD).unlink()
    viewed, _ = _call(tools, "view_media", paths=[str(part)])
    [answer], sent = _asks_vision(tools, chat, monkeypatch, part)
    for refused in (viewed, answer):
        assert refused.status == "error" and "Extract it again" in refused.text
    assert not sent

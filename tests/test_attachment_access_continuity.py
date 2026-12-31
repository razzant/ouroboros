"""Attachment receipts follow observed delivery and survive a verified continuation as evidence."""
from copy import deepcopy
from hashlib import sha256
import io
import json
from types import SimpleNamespace

import pytest

from ouroboros import attachment_access as access, attachment_access_rows as wording
from ouroboros.artifacts import stage_task_attachments, task_artifact_dir_path
from ouroboros.context import _build_attachment_image_blocks
from ouroboros.llm_messages import project_wire_messages
from ouroboros.tools.view_media import CUT_RECORD, _shift_coverage, cut_source
from ouroboros.vision_routing import _image_digest


@pytest.mark.parametrize("picture, sound, expected", [
    ([2, 7], [2, 7], "picture and sound, 0:02–0:07"),
    (None, None, "picture and sound"),
    ([2, 7], [3, 7], "picture without sound, 0:02–0:03; picture and sound, 0:03–0:07"),
    ([2, 7], [2, 6.98], "picture and sound, 0:02–0:06.98; picture without sound, 0:06.98–0:07"),
    ([3, 6], [2, 7], "sound only, 0:02–0:03; picture and sound, 0:03–0:06; sound only, 0:06–0:07"),
    ([2, 3], [4, 7], "picture without sound, 0:02–0:03; sound only, 0:04–0:07"),
])
def test_the_receipt_combines_only_tracks_of_the_same_clip_on_the_same_interval(tmp_path, picture, sound, expected):
    path = tmp_path / "excerpt.mp4"
    digest = "0" * 64
    (tmp_path / CUT_RECORD).write_text(json.dumps({"source_path": "original.mp4", "source_sha256": digest,
        "clip_file": {"file": path.name, "sha256": digest, "sound": True,
                      "picture_range_sec": picture, "sound_range_sec": sound},
        "frames": [{"file": "frame.png", "sha256": digest, "pts_sec": 2}],
        "sound_file": {"file": "sound.wav", "sha256": digest, "range_sec": [2, 7]}}))

    def receipt(name):
        part = cut_source(tmp_path / name, digest)["coverage"]
        return wording.line({"name": name, "kind": "video", "access": "sample", "part": part})

    assert expected in receipt(path.name)
    assert "picture and sound" not in receipt("frame.png")
    assert "sound only, 0:02–0:07" in receipt("sound.wav")


def test_subclip_intersects_each_track_before_combining_and_preserves_both_edges():
    parent = {"zero_sec": 2, "coverage": {"pieces": [
        {"picture": True, "sound": False, "from_sec": 2, "to_sec": 7},
        {"picture": False, "sound": True, "from_sec": 3, "to_sec": 6.999123}]}}
    child = _shift_coverage({"picture": True, "sound": True, "from_sec": 0, "to_sec": 6}, parent)
    assert child == {"pieces": [
        {"picture": True, "sound": False, "from_sec": 2, "to_sec": 3},
        {"picture": True, "sound": True, "from_sec": 3, "to_sec": 6.999123},
        {"picture": True, "sound": False, "from_sec": 6.999123, "to_sec": 7}]}
    origin = {"zero_sec": 2, "coverage": child}
    assert _shift_coverage({"picture": True, "sound": True, "from_sec": 0, "to_sec": 5}, origin) == child
    assert _shift_coverage({"picture": True, "times_sec": [4.9999, 5]}, origin)["times_sec"] == [6.9999, None]
    assert _shift_coverage({"sound": True, "from_sec": 0, "to_sec": 5}, origin) == {
        "picture": False, "sound": True, "from_sec": 3, "to_sec": 6.999123}
    partial = _shift_coverage({"pieces": [{"picture": True, "from_sec": 1, "to_sec": 2}, {"sound": True}]}, origin)
    assert partial["picture"] and partial["sound"] and "from_sec" not in partial
    assert _shift_coverage({"picture": True, "times_sec": [1, 2]}, {"zero_sec": 2, "coverage": partial})[
        "times_sec"] == [3, None]


def _attach(ctx, names, *, source="opening"):
    """Stage synthetic, typed bytes through the real context file assembler."""
    store = task_artifact_dir_path(ctx.drive_root, ctx.task_id, create=True)
    entries = []
    for n, (name, mime, raw, size) in enumerate(names):
        path = store / "attachments" / name
        path.parent.mkdir(exist_ok=True)
        with path.open("wb") as file:
            file.write(raw)
            if size:
                file.truncate(size)
        entries.append({"ordinal": n, "status": "staged", "relpath": f"attachments/{name}", "abs_path": str(path),
                        "label": name, "mime": mime, "is_image": mime.startswith("image/"), "size": size or len(raw),
                        "sha256": sha256(raw if not size else raw.ljust(size, b"\0")).hexdigest()})
    facts = {}
    blocks = _build_attachment_image_blocks({"drive_root": ctx.drive_root, "id": ctx.task_id,
                                             "attachment_manifest": entries}, facts=facts)
    access.note_files(ctx, facts, source)
    return blocks, facts["_files"]


def _ctx(tmp_path):
    return SimpleNamespace(drive_root=tmp_path, task_id="receipt-task")


@pytest.mark.parametrize("witness,match,expected", [
    (None, True, "unknown"), ("other-route", True, "unknown"),
    ("admitted-route", False, "unknown"), ("admitted-route", True, "original"),
])
def test_a_claudexor_reply_only_credits_original_on_its_own_physical_binding(tmp_path, witness, match, expected):
    ctx = _ctx(tmp_path)
    blocks, [doc] = _attach(ctx, [("plan.pdf", "application/pdf", b"%PDF-1.7\n", 0)])
    ctx._usable_main_capture = SimpleNamespace(attempt_id="adopted", provider="claudexor",
                                               model="claudexor::agy=Gemini")
    call = {"physical_attempt_id": "adopted" if match else "earlier", "reported_model": "Gemini"}
    if witness is not None:
        call["media_recipient"] = {"model": "claudexor::agy=Gemini", "key": witness}
    usage = {"_last_llm_call_meta": call,
             "_media_projection": {"parts": {doc["occ"]: {"bytes": "admitted-route"}}}}
    access.note_answered_request(ctx, [{"role": "user", "content": blocks}], usage)
    [row] = access.answer_meta({}, usage, {}, ctx)[wording.FIELD]
    assert row["access"] == expected and row["kind"] == "pdf"
    assert "admitted-route" not in json.dumps(row) and str(tmp_path) not in json.dumps(row)
    if expected == "unknown":
        # A later presentation may know why it could not show this file without proving an earlier delivery.
        usage["_media_projection"]["parts"][doc["occ"]] = {"note": "unavailable", "carried": True,
                                                                "reason_code": "remote_media_unconfirmed"}
        access.note_answered_request(ctx, [{"role": "user", "content": blocks}], usage)
        [row] = access.answer_meta({}, usage, {}, ctx)[wording.FIELD]
        assert row["access"] == "omitted" and row["why"] == "remote_media_unconfirmed"


def test_staged_unsent_media_retains_typed_cause_without_inventing_path_exposure(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path)
    monkeypatch.setattr("ouroboros.tools.vision_media.MEDIA_MAX_BYTES", 32)
    _attach(ctx, [("large.pdf", "application/pdf", b"%PDF-1.7\n", 33),
                  ("sample.avi", "application/octet-stream", b"RIFF\0\0\0\0AVI ", 0)])
    rows = access.answer_meta({}, {}, {}, ctx)[wording.FIELD]
    assert [(row["kind"], row["access"], row["why"]) for row in rows] == [
        ("pdf", "unknown", "over_request_limit"), ("video", "unknown", "no_media_form")]


def test_every_file_survives_registration_and_public_storage_in_order(tmp_path):
    ctx = _ctx(tmp_path)
    plain = [(f"file-{n}.txt", "text/plain", str(n).encode(), 0) for n in range(65)]
    _attach(ctx, plain)
    _attach(ctx, [("image.png", "image/png", b"not decodable", 0)], source="another-owner-row")
    usage = {}
    access.note_answered_request(ctx, [], usage)
    all_rows = access.answer_meta({}, usage, {}, ctx)[wording.FIELD]
    assert len(all_rows) == 66 and all_rows[64]["n"] == 65 and all_rows[65]["m"] == 2
    [selected] = access.answer_meta({}, usage, {}, ctx,
                                   source_matches=lambda addr: addr == "another-owner-row")[wording.FIELD]
    assert selected["name"] == "image.png" and "m" not in selected
    assert access.answer_meta({}, usage, {}, ctx)[wording.FIELD] == all_rows


@pytest.mark.parametrize("transformed", ["recovered", "prepared", "original"])
def test_delivered_owner_image_names_the_preparation_and_repeated_occurrence(tmp_path, monkeypatch, transformed):
    from ouroboros.image_preparation import PreparedImage

    ctx = _ctx(tmp_path)
    raw = b"synthetic image bytes"
    prepared = raw if transformed == "original" else b"different prepared representation"
    monkeypatch.setattr("ouroboros.image_preparation.prepare_image_bytes",
                        lambda *a, **k: PreparedImage(prepared, "image/png", recovered=transformed == "recovered"))
    blocks, _ = _attach(ctx, [("image.png", "image/png", raw, 0)])
    [image] = [block for block in blocks if block["type"] == "image_url"]
    assert image["_attachment_image"] == transformed
    assert "_attachment_image" not in project_wire_messages([{"role": "user", "content": blocks}])[0]["content"][-1]
    ctx._usable_main_capture = SimpleNamespace(attempt_id="image", model="model", candidate_image_digests=[_image_digest(image)])
    usage = {}
    access.note_answered_request(ctx, [{"role": "user", "content": [*blocks, deepcopy(image)]}], usage)
    [row] = access.answer_meta({}, usage, {}, ctx)[wording.FIELD]
    assert row["access"] == ("original" if transformed == "original" else "sample")
    assert row.get("why") == (None if transformed == "original" else f"image_{transformed}")
    # An older block has no classification to fall back to, but its saved bytes still compare to the manifest.
    image.pop("_attachment_image")
    access.note_answered_request(ctx, [{"role": "user", "content": blocks}], usage)
    [legacy] = access.answer_meta({}, usage, {}, ctx)[wording.FIELD]
    assert legacy["access"] == ("original" if transformed == "original" else "unknown")


def test_cut_image_credits_only_physically_present_pieces(tmp_path):
    ctx = _ctx(tmp_path)
    _, [doc] = _attach(ctx, [("plan.pdf", "application/pdf", b"%PDF-1.7\n", 0)])
    ctx._usable_main_capture = SimpleNamespace(attempt_id="image", provider="openai", model="model",
                                               candidate_image_digests=["shown"])
    source = {"source_path": doc["path"], "source_sha256": doc["sha256"], "access": "sample"}
    usage = {"_media_projection": {"parts": {
        "one": {"bytes": "local-binding", "image_digest": "shown",
                "tool_source": {**source, "coverage": {"pages": "1", "of": 2}}},
        "two": {"bytes": "local-binding", "image_digest": "not-shown",
                "tool_source": {**source, "coverage": {"pages": "2", "of": 2}}},
    }}}
    access.note_answered_request(ctx, [], usage)
    [row] = access.answer_meta({}, usage, {}, ctx)[wording.FIELD]
    assert row["access"] == "sample" and row["part"] == {"pages": "1", "of": 2}


def test_recovery_pixels_do_not_count_as_original_even_with_real_jpeg_preparation(tmp_path):
    from PIL import Image

    stream = io.BytesIO()
    Image.new("RGB", (100, 100), "green").save(stream, "JPEG")
    ctx = _ctx(tmp_path)
    blocks, _ = _attach(ctx, [("recovered.jpg", "image/jpeg", stream.getvalue()[:-20], 0)])
    [image] = [block for block in blocks if block["type"] == "image_url"]
    assert image["_attachment_image"] == "recovered"
    ctx._usable_main_capture = SimpleNamespace(attempt_id="image", model="model", candidate_image_digests=[_image_digest(image)])
    state = {}
    access.note_answered_request(ctx, [{"role": "user", "content": blocks}], state)
    [row] = access.answer_meta({}, state, {}, ctx)[wording.FIELD]
    assert row["access"] == "sample" and row["why"] == "image_recovered" and not wording.quiet(row)


def _pdf_bytes():
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    fonts = DictionaryObject({NameObject("/F1"): DictionaryObject({NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"), NameObject("/BaseFont"): NameObject("/Helvetica")})})
    for n in range(1, 4):
        page = writer.add_blank_page(100, 100)
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): fonts})
        body = DecodedStreamObject()
        body.set_data(f"BT /F1 12 Tf 10 10 Td (Test page {n}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(body)
    stream = io.BytesIO()
    writer.write(stream)
    return stream.getvalue()


def test_paginated_pdf_text_joins_two_proven_ranges_not_the_unexposed_third(tmp_path, monkeypatch):
    """The provider gave the three reads one call id; each result and its call name the host's own run."""
    from pathlib import Path
    from ouroboros.context_compaction import context_units
    from ouroboros.tool_result_record import TOOL_RESULT_RECORD_KEY, make_tool_result_record
    from ouroboros.tools import media

    ctx = _ctx(tmp_path)
    blocks, [doc] = _attach(ctx, [("report.pdf", "application/pdf", _pdf_bytes(), 0)])
    monkeypatch.setattr(media, "_resolve_local_file", lambda *_a, **_k: (Path(doc["path"]), ""))
    meta = {}
    monkeypatch.setattr(media, "_publish_tool_result", lambda _ctx, result: meta.update(result.meta) or result.text)
    messages, trace = [{"role": "user", "content": blocks}], {"tool_calls": []}
    for n in range(1, 4):
        args = {"path": doc["path"], "pages": str(n)}
        text = media._ocr_pdf(ctx, **args)
        assert f"Test page {n}" in text
        run = {"tool_call_id": "call_0", "invocation_id": f"run-{n}"}
        call = {"id": "call_0", "type": "function", "function": {
            "name": "extract_pdf_text", "arguments": json.dumps(args)}}
        if n <= 2:
            record = make_tool_result_record({**run, "fn_name": "extract_pdf_text"}, text, facts={"status": "ok"})
            messages += [{"role": "assistant", "content": "", "tool_calls": [call]},
                         {"role": "tool", "tool_call_id": "call_0", "content": text, TOOL_RESULT_RECORD_KEY: record}]
        trace["tool_calls"].append({**run, "args": args, "tool_result_meta": dict(meta)})
    usage = {}
    ctx._usable_main_capture = SimpleNamespace(attempt_id="pdf", model="model")
    access.note_answered_request(ctx, messages, usage)
    ctx._last_context_observation = {"physical_source_status": "observed_projection", "messages": messages,
        "exposed_units": [{"unit_id": unit.unit_id, "raw_sha256": unit.raw_sha256}
                          for unit in context_units(messages, scope="dialogue")]}
    access.note_exposed_exchanges(ctx, usage)
    [row] = access.answer_meta({}, usage, trace, ctx)[wording.FIELD]
    assert row["access"] == "read" and row["part"] == {"pages": "1-2", "of": 3} and not row.get("whole")


@pytest.mark.parametrize("same_id", [True, False])
def test_a_verified_checkpoint_keeps_pending_and_settled_files_but_not_a_send_copy(tmp_path, monkeypatch, same_id):
    from ouroboros import owner_wait, working_checkpoint
    from tests._budget_pause_exact_helpers import _loop_ctx

    old, _ = _loop_ctx(tmp_path, "previous")
    _attach(old, [("photo.txt", "text/plain", b"used before", 0)], source="answered")
    (address,) = old._attachment_files
    settled = {"files": old._attachment_files, "seen": {address: {"got": ["model-before"], "last": "got"}},
               "reported_sources": ["answered"]}
    old._attachment_files = {}
    _attach(old, [("pending.pdf", "application/pdf", b"%PDF-1.7\n", 0)], source="pending")
    (_, pending), = old._attachment_files.items()
    access.observe_delivered(old, source_path=pending["path"], source_sha256=pending["sha256"], access="sample",
                             by="opaque@credential", coverage={"pages": "1", "of": 3})
    seen_media = {"answered-occurrence": {"bytes": "chosen-recipient", "answered_input": "answer-source"}}
    reusable_memo = {"digest|vision-model|v1": "A cat on a mat.",
                     "cut_unresolved|same-read|vision-model": "the dispatched Vision call has no known answer"}
    memo = {**reusable_memo, "cut_failure|old-read|vision-model": "not described: the Vision call failed"}
    before = {access.KEY: settled, "cost": 1.2, "_vision_caption_memo": memo, "_media_seen": seen_media, "_media_answer_input": "answer-source",
              "_media_projection": {"parts": {"prospective": {"bytes": "unused"}}}}
    state = owner_wait.continuation_state(old, [{"role": "user", "content": "fixture"}], {}, before, 2, [], {"acked"})
    state = json.loads(json.dumps(state))
    assert "_media_projection" not in state["usage"]
    state.update(_working_handoff={"source_task_id": old.task_id, "boundary": "ready"})
    ctx, limit = _loop_ctx(tmp_path, old.task_id if same_id else "successor", attempt=2)
    monkeypatch.setattr(owner_wait, "rebind_restored_route", lambda *_a: (None, "max"))
    monkeypatch.setattr("ouroboros.budget_pause.observe_task_runs", lambda *_a, **_k: {"custody_read": "ok"})
    monkeypatch.setattr("ouroboros.review_owner_custody.held_review_notice", lambda *_a: "")
    new_usage, seen = {}, set()
    working_checkpoint.resume_from_working(limit.tools, state, [], {}, new_usage, seen)
    earlier, separate = access.answer_meta({}, new_usage, {}, ctx)[wording.FIELD]
    assert seen == {"acked"} and "_media_projection" not in new_usage
    assert new_usage["_media_seen"] == seen_media and new_usage["_media_answer_input"] == "answer-source"
    assert new_usage["_vision_caption_memo"] == (memo if same_id else reusable_memo)
    assert ("cost" in new_usage) is same_id and new_usage[access.KEY]["reported_sources"] == ["answered"]
    assert earlier["access"] == ("original" if same_id else "unknown")
    if not same_id:
        assert earlier["why"] == "earlier_delivery"
    assert separate["other"] is True and "by" not in separate and separate["part"] == {"pages": "1", "of": 3}
    assert "a separate model" in wording.line(separate) and "opaque@credential" not in str(separate)


ROUTE, PDF = "admitted-route", b"%PDF-1.7\n"


def _png(color):
    from PIL import Image

    stream = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(stream, "PNG")
    return stream.getvalue()


def _staged(ctx, files, source="opening"):
    """``(label, bytes)`` files through the real staging, which keeps one copy of equal bytes under one name."""
    specs = []
    for label, raw in files:
        path = ctx.drive_root / "sent" / label
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        specs.append({"path": str(path), "label": label})
    rows, facts = list(stage_task_attachments(ctx.drive_root, ctx.task_id, specs)), {}
    blocks = _build_attachment_image_blocks({"drive_root": ctx.drive_root, "id": ctx.task_id,
                                             "attachment_manifest": rows}, facts=facts)
    access.note_files(ctx, facts, source)
    return blocks, rows, facts


def _replied(ctx, blocks, usage, *, provider="claudexor", key=ROUTE, attempt="adopted"):
    """The rows after an answered request that carried every picture of ``blocks``. ``attempt``: the physical attempt
    its call record names; ``key``: the recipient that record proved, ``None`` for a record without one."""
    ctx._usable_main_capture = SimpleNamespace(
        attempt_id="adopted", provider=provider, model="claudexor::agy=Gemini",
        candidate_image_digests=[_image_digest(block) for block in blocks if block["type"] == "image_url"])
    call = usage["_last_llm_call_meta"] = {"physical_attempt_id": attempt, "reported_model": "Gemini"}
    if key is not None:
        call["media_recipient"] = {"model": "claudexor::agy=Gemini", "key": key}
    access.note_answered_request(ctx, [{"role": "user", "content": blocks}], usage)
    return access.answer_meta({}, usage, {}, ctx)[wording.FIELD]


@pytest.mark.parametrize("provider,key,attempt,expected", [
    ("claudexor", ROUTE, "adopted", "original"), ("claudexor", None, "adopted", "unknown"),
    ("claudexor", "", "adopted", "unknown"), ("claudexor", ROUTE, "earlier", "unknown"),
    ("openrouter", None, "adopted", "original"),
])
def test_a_picture_like_an_original_is_credited_only_to_a_recipient_the_answering_attempt_proved(
        tmp_path, provider, key, attempt, expected):
    """Only a Claudexor reply has to prove one: without it the answer stands and what it saw is unknown."""
    ctx, files = _ctx(tmp_path), [("photo.png", "image/png", _png("red"), 0), ("plan.pdf", "application/pdf", PDF, 0)]
    blocks, [_, doc] = _attach(ctx, files)
    usage = {"_media_projection": {"parts": {doc["occ"]: {"bytes": ROUTE}}}}
    rows = _replied(ctx, blocks, usage, provider=provider, key=key, attempt=attempt)
    assert [(row["kind"], row["access"]) for row in rows] == [("image", expected), ("pdf", expected)]
    assert usage[access.KEY]["by"] == "Gemini"
    assert ROUTE not in json.dumps(rows) and str(tmp_path) not in json.dumps(rows)


@pytest.mark.parametrize("form", ["prepared", "recovered"])
def test_a_converted_picture_is_a_sample_only_with_a_proven_recipient(tmp_path, monkeypatch, form):
    from ouroboros.image_preparation import PreparedImage

    monkeypatch.setattr("ouroboros.image_preparation.prepare_image_bytes",
                        lambda *a, **k: PreparedImage(b"prepared pixels", "image/png", recovered=form == "recovered"))
    ctx, usage = _ctx(tmp_path), {}
    blocks, _ = _attach(ctx, [("photo.png", "image/png", _png("red"), 0)])
    assert _replied(ctx, blocks, usage, key=None) == [
        {"n": 1, "name": "photo.png", "kind": "image", "access": "unknown"}]
    [row] = _replied(ctx, blocks, usage)
    assert (row["access"], row["why"], row["by"]) == ("sample", f"image_{form}", "Gemini")


def test_a_picture_proven_once_is_an_earlier_delivery_after_a_reply_that_proved_no_recipient(tmp_path):
    ctx, usage = _ctx(tmp_path), {}
    blocks, _ = _attach(ctx, [("photo.png", "image/png", _png("red"), 0)])
    [proven] = _replied(ctx, blocks, usage)
    [later] = _replied(ctx, blocks, usage, key=None)
    assert proven["access"] == "original"
    assert (later["access"], later["why"], later["by"]) == ("unknown", "earlier_delivery", "Gemini")


def test_the_sixth_picture_equal_to_the_first_keeps_its_number_and_takes_none_of_its_credit(tmp_path):
    """Staging keeps one copy for both and the first five go: the sixth says the limit that left it out."""
    ctx, usage, same = _ctx(tmp_path), {}, _png("red")
    others = [(f"{color}.png", _png(color)) for color in ("green", "blue", "white", "black")]
    blocks, manifest, facts = _staged(ctx, [("before/frame.png", same), *others, ("after/frame.png", same)])
    assert manifest[0]["relpath"] == manifest[5]["relpath"] and len({row["relpath"] for row in manifest}) == 5
    assert [row["label"] for row in manifest][::5] == ["before/frame.png", "after/frame.png"]
    assert sum(block["type"] == "image_url" for block in blocks) == 5
    rows = _replied(ctx, blocks, usage)
    assert [(row["n"], row["access"]) for row in rows[:5]] == [(n, "original") for n in range(1, 6)]
    assert rows[5] == {"n": 6, "name": "frame.png", "kind": "image", "access": "unknown", "why": "image_count_limit",
                       "limit": 5, "same_name": True}
    assert [row["n"] for row in rows if row.get("same_name")] == [1, 6]
    access.note_files(ctx, facts, "opening")  # the same message noted again adds none, a saved record loses none
    assert access.answer_meta({}, json.loads(json.dumps(usage)), {}, ctx)[wording.FIELD] == rows


def test_equal_pictures_that_both_went_settle_neither_and_an_original_is_of_the_first_alone(tmp_path):
    ctx, same = _ctx(tmp_path / "pictures"), _png("red")
    blocks, _, _ = _staged(ctx, [("a/frame.png", same), ("b/frame.png", same), ("other.png", _png("blue"))])
    assert [row["access"] for row in _replied(ctx, blocks, {})] == ["unknown", "unknown", "original"]
    ctx = _ctx(tmp_path / "documents")
    blocks, _, facts = _staged(ctx, [("a/plan.pdf", PDF), ("b/plan.pdf", PDF)])
    first, second = facts["_files"]
    assert first["path"] == second["path"] and "occ" not in second
    rows = _replied(ctx, blocks, {"_media_projection": {"parts": {first["occ"]: {"bytes": ROUTE}}}})
    assert [(row["n"], row["access"]) for row in rows] == [(1, "original"), (2, "unknown")]


def test_one_file_sent_in_two_messages_is_declared_twice_and_its_receipt_is_neithers(tmp_path):
    ctx, files = _ctx(tmp_path), [("photo.png", "image/png", _png("red"), 0), ("plan.pdf", "application/pdf", PDF, 0)]
    first, [_, doc] = _attach(ctx, files, source="row-1")
    second, _ = _attach(ctx, files, source="row-2")
    usage = {"_media_projection": {"parts": {doc["occ"]: {"bytes": ROUTE}}}}
    rows = _replied(ctx, [*first, *second], usage)
    assert [(row["m"], row["n"], row["access"]) for row in rows] == [(m, n, "unknown") for m in (1, 2) for n in (1, 2)]
    # An answer to the second message alone still knows that the first one declares the same copies.
    rows = access.answer_meta({}, usage, {}, ctx, source_matches=lambda source: source == "row-2")[wording.FIELD]
    assert [(row["n"], row["access"], "m" in row) for row in rows] == [(1, "unknown", False), (2, "unknown", False)]


def test_messages_noted_without_an_address_keep_their_files_apart(tmp_path):
    ctx = _ctx(tmp_path)
    for _ in range(3):
        blocks, [doc] = _attach(ctx, [("plan.pdf", "application/pdf", PDF, 0)], source="")
    rows = _replied(ctx, blocks, {"_media_projection": {"parts": {doc["occ"]: {"bytes": ROUTE}}}})
    assert [(row["m"], row["n"], row["access"]) for row in rows] == [(m, 1, "unknown") for m in (1, 2, 3)]


@pytest.mark.parametrize("answered", [True, False])
@pytest.mark.parametrize("source,count,rows", [("row-1", 1, 1), ("row-1", 2, 2), ("row-2", 1, 2), ("", 1, 2)])
def test_a_file_an_older_checkpoint_kept_under_its_path_hides_no_other_declaration(
        tmp_path, answered, source, count, rows):
    """Only the same number of the same message is that file again. Its receipt stays its own, and pixels that
    several declarations share settle none of them."""
    ctx, same = _ctx(tmp_path), ("frame.png", "image/png", _png("red"), 0)
    blocks, [fact] = _attach(ctx, [same], source="row-1")
    older = json.loads(json.dumps({fact["path"]: {**fact, "message": "row-1", "source": "row-1"}}))
    usage = {access.KEY: {"by": "Gemini", "files": older, "seen": {fact["path"]: {"got": ["Gemini"], "last": "got"}}}}
    ctx._attachment_files, usage = ({}, usage) if answered else (older, {})
    _attach(ctx, [same] * count, source=source)
    found = access.answer_meta({}, usage, {}, ctx)[wording.FIELD]
    assert [row["access"] for row in found] == ["original" if answered else "unknown", "unknown"][:rows]
    assert [row["access"] for row in _replied(ctx, blocks, usage)] == (["original"] if rows == 1 else ["unknown"] * 2)


def test_an_addressed_answer_reads_both_registers_an_older_checkpoint_kept_under_one_path(tmp_path):
    from ouroboros.tools.owner_delivery import _record_attachment_answer

    ctx, older = _ctx(tmp_path), []
    for source in ("row-1", "row-2"):
        _, [fact] = _attach(ctx, [("plan.pdf", "application/pdf", PDF, 0)], source=source)
        older.append({fact["path"]: {**fact, "message": source, "source": source}})
    usage, ctx._attachment_files = {access.KEY: {"files": older[0]}}, older[1]
    _record_attachment_answer(usage, ctx, {"row-1", "row-2"}, live=False, whole=False)
    assert usage[access.KEY]["reported_sources"] == ["row-1", "row-2"]

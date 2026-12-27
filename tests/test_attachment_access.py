"""What the answering model received of each owner file (``ouroboros/attachment_access.py``), from synthetic send
and tool events: an answered request's physical images and media parts, its accepted exposure of tool exchanges and
producers' settled observations; the record's rows; and the lines the Web, Telegram and the terminal draw."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import re
import sys
import types
from pathlib import Path

import pytest

from ouroboros import attachment_access as aa
from ouroboros import attachment_access_rows as words
from ouroboros.context_compaction import _source_atoms, context_units
from ouroboros.tools.vision_media import MEDIA_REF_KEY, _occurrence
from ouroboros.vision_routing import _image_digest

REPO = Path(__file__).resolve().parents[1]
SYSTEM = {"role": "system", "content": "rules"}


@pytest.fixture(autouse=True)
def _sealed_exposure(monkeypatch):
    def read(_root, ref, *, task_id, call_types):
        assert task_id == "t1" and call_types == ("physical_llm_candidate",)
        return ref

    monkeypatch.setattr("ouroboros.observability.read_call_manifest_ref", read)


def _slot(model="model-a", images=()):
    return types.SimpleNamespace(task_id="t1", _usable_main_capture=types.SimpleNamespace(
        model=model, candidate_image_digests=frozenset(images)))


def _entry(n, name, staged, *, mime="image/png", image=True, sha="", size=10):
    return {"ordinal": n - 1, "label": name, "mime": mime, "size": size, "sha256": sha or f"sha-{staged}",
            "status": "staged", "root": "artifact_store", "relpath": f"attachments/{staged}", "is_image": image}


def _image(tmp_path, staged, pixels="AAAA"):
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{pixels}"},
            "_source_path": str(tmp_path / "attachments" / staged)}


def _media(tmp_path, staged, *, kind="video", mime="video/mp4", sha="sha-clip"):
    ref = {"path": str(tmp_path / "attachments" / staged), "name": staged, "mime": mime, "kind": kind, "size": 100,
           "sha256": sha, "route": "main"}
    return {"type": "text", "text": f"[{kind}: {staged}]", MEDIA_REF_KEY: ref}


def _register(slot, tmp_path, entries, blocks, decisions, source="opening"):
    facts = {"attachment_items": [{"number": n, "decision": d} for n, d in decisions]}
    facts["_files"] = aa.assembled_files({}, entries, blocks, facts, tmp_path)
    aa.note_files(slot, facts, source)
    slot.drive_root = tmp_path
    slot.initial_pixels = [*getattr(slot, "initial_pixels", ()), *(block for block in blocks if block["type"] == "image_url")]
    return facts["_files"]


def _answered(slot, messages, usage, *, exposed=None, paths=True, pixels=True):
    """One answered Main request, as ``loop._record_transcript_prefix`` runs its two hooks."""
    from ouroboros.model_send_seal import EXPOSURE_ATOMS_BASIS

    files = {**(usage.get(aa.KEY) or {}).get("files", {}), **getattr(slot, "_attachment_files", {})}
    inputs = [_owner(fact["path_line"]) for fact in files.values() if paths is True or paths and fact["name"] in paths]
    capture = slot._usable_main_capture
    capture.attempt_id = str(len(messages))
    capture.candidate_manifest_ref = {"exposure_atoms_basis": EXPOSURE_ATOMS_BASIS, "exposure_atoms": _source_atoms(inputs),
                                      "model_send_seal": {"attempt_id": capture.attempt_id}}
    logical = [*messages, _owner(slot.initial_pixels)] if pixels and getattr(slot, "initial_pixels", ()) else messages
    aa.note_answered_request(slot, [*logical, *[_owner(fact["path_line"]) for fact in files.values()]], usage)
    usage.pop("_media_projection", None)  # ``settle_media_seen`` consumes it
    observed = copy.deepcopy(messages)
    units = [{"unit_id": u.unit_id, "raw_sha256": u.raw_sha256} for u in context_units(observed, scope="dialogue")]
    slot._last_context_observation = {"messages": observed, "physical_source_status": "observed_projection",
                                      "exposed_units": units if exposed is None else exposed}
    aa.note_exposed_exchanges(slot, usage)


def _owner(text="look"):
    return {"role": "user", "content": text}


def _rows(slot, usage, trace=None, task=None):
    return aa.answer_meta(task or {"id": "t1"}, usage, trace or {"tool_calls": []}, slot).get(words.FIELD) or []


def _state_lines(rows):
    return words.lines(rows, next_step=False)


def test_pixels_the_answering_request_carried_are_a_quiet_whole_delivery(tmp_path):
    slot, usage = _slot(), {}
    block = _image(tmp_path, "u1_cat.png")
    _register(slot, tmp_path, [_entry(1, "cat.png", "u1_cat.png")], [block], [(1, "prepared_pixels")])
    slot._usable_main_capture.candidate_image_digests = frozenset({_image_digest(block)})
    _answered(slot, [SYSTEM, _owner()], usage)
    rows = _rows(slot, usage)
    assert rows == [{"n": 1, "name": "cat.png", "kind": "image", "access": "original", "by": "model-a"}]
    assert _state_lines(rows) == []  # quiet: the record keeps it, no surface draws it
    assert "u1_cat.png" not in json.dumps(rows) and "sha-" not in json.dumps(rows)  # no paths or digests in rows


def test_a_later_model_without_the_pixels_does_not_inherit_an_earlier_delivery(tmp_path):
    slot, usage = _slot(), {}
    block = _image(tmp_path, "u1_cat.png")
    _register(slot, tmp_path, [_entry(1, "cat.png", "u1_cat.png")], [block], [(1, "prepared_pixels")])
    slot._usable_main_capture.candidate_image_digests = frozenset({_image_digest(block)})
    _answered(slot, [SYSTEM, _owner()], usage)
    # A fallback to a model without eyes: its send copy put a caption in the image's place.
    slot._usable_main_capture = types.SimpleNamespace(model="model-b", candidate_image_digests=frozenset())
    slot._context_image_projections = {1: (block, "caption")}
    _answered(slot, [SYSTEM, _owner(), {"role": "assistant", "content": "a cat"}, _owner("more")], usage)
    rows = _rows(slot, usage)
    assert rows == [{"n": 1, "name": "cat.png", "kind": "image", "access": "original", "by": "model-a", "other": True,
                     "later": True, "why": "caption"}]
    assert _state_lines(rows) == ["cat.png: seen by model-a, not by the model that answered (a description in words "
                              "replaced it)"]


def test_a_loss_after_a_delivery_to_the_same_model_is_said_and_a_later_delivery_settles_it(tmp_path):
    slot, usage = _slot(), {}
    block = _image(tmp_path, "u1_cat.png")
    _register(slot, tmp_path, [_entry(1, "cat.png", "u1_cat.png")], [block], [(1, "prepared_pixels")])
    slot._usable_main_capture.candidate_image_digests = frozenset({_image_digest(block)})
    _answered(slot, [SYSTEM, _owner()], usage)
    slot._usable_main_capture.candidate_image_digests = frozenset()
    slot._context_image_projections = {1: (block, "images_off")}  # the owner turned images off mid-work
    _answered(slot, [SYSTEM, _owner(), {"role": "assistant", "content": "a cat"}, _owner("more")], usage)
    assert _state_lines(_rows(slot, usage)) == [
        "cat.png: seen in an earlier request, not in the one that answered (images are turned off in Settings)"]
    slot._usable_main_capture.candidate_image_digests = frozenset({_image_digest(block)})
    _answered(slot, [SYSTEM, _owner(), {"role": "assistant", "content": "a cat"}, _owner("more"),
                     {"role": "assistant", "content": "ok"}, _owner("and now")], usage)
    assert _state_lines(_rows(slot, usage)) == []  # its latest request carried it again


def test_identical_pixels_in_two_files_settle_neither_from_one_surviving_block(tmp_path):
    slot, usage = _slot(), {}
    first = _image(tmp_path, "u1_cat.png")
    _register(slot, tmp_path, [_entry(1, "cat.png", "u1_cat.png")], [first], [(1, "prepared_pixels")],
              source="row:1")
    slot._usable_main_capture.candidate_image_digests = frozenset({_image_digest(first)})
    _answered(slot, [SYSTEM, _owner()], usage)
    again = _image(tmp_path, "u2_cat-copy.png")  # the same pixels attached again under another name
    _register(slot, tmp_path, [_entry(1, "cat-copy.png", "u2_cat-copy.png")], [again], [(1, "prepared_pixels")],
              source="row:2")
    _answered(slot, [SYSTEM, _owner(), {"role": "assistant", "content": "a cat"}, _owner("same")], usage)
    rows = _rows(slot, usage)
    assert [(row["name"], row["access"], row.get("why")) for row in rows] == [
        ("cat.png", "unknown", "earlier_delivery"), ("cat-copy.png", "unknown", None)]
    slot._usable_main_capture.candidate_image_digests = frozenset()
    slot._context_image_projections = {1: (again, "caption")}
    _answered(slot, [SYSTEM, _owner(), {"role": "assistant", "content": "a cat"}, _owner("same"),
                     {"role": "assistant", "content": "ok"}, _owner("again")], usage)
    assert [row["access"] for row in _rows(slot, usage)] == ["unknown", "omitted"]  # no claim for the other occurrence


def test_a_picture_the_send_replaced_says_what_replaced_it(tmp_path):
    slot, usage = _slot(images=()), {}
    block = _image(tmp_path, "u1_cat.png")
    _register(slot, tmp_path, [_entry(1, "cat.png", "u1_cat.png")], [block], [(1, "prepared_pixels")])
    slot._context_image_projections = {1: (block, "images_off")}
    _answered(slot, [SYSTEM, _owner()], usage)
    assert _state_lines(_rows(slot, usage)) == ["cat.png: not shown to the model (images are turned off in Settings)"]


def test_without_the_physical_candidates_images_nothing_is_claimed(tmp_path):
    slot, usage = _slot(), {}
    block = _image(tmp_path, "u1_cat.png")
    _register(slot, tmp_path, [_entry(1, "cat.png", "u1_cat.png")], [block], [(1, "prepared_pixels")])
    slot._usable_main_capture = types.SimpleNamespace(model="model-a", candidate_image_digests=None,
                                                      candidate_raw_sha256="never-sealed")
    slot._context_image_projections = {1: (block, "caption")}
    _answered(slot, [SYSTEM, _owner()], usage)
    assert _state_lines(_rows(slot, usage)) == ["cat.png: delivery not confirmed"]


def test_assembly_limits_name_their_own_numbers_and_a_file_no_answer_followed_stays_unknown(tmp_path):
    slot, usage = _slot(), {}
    _register(slot, tmp_path, [_entry(1, "six.png", "u6_six.png"), _entry(2, "big.png", "u7_big.png")], [],
              [(1, "image_count_limit"), (2, "image_byte_limit")])
    assert [row["access"] for row in _rows(slot, usage)] == ["unknown", "unknown"]
    _answered(slot, [SYSTEM, _owner()], usage)
    assert _state_lines(_rows(slot, usage)) == [
        "six.png: not opened (only the first 5 pictures of a message are shown); only its path reached the model",
        "big.png: not opened (over the 8 MB a picture may have); only its path reached the model"]


def _read_exchange(call_id, staged, text="notes"):
    call = {"id": call_id, "type": "function", "function": {
        "name": "read_file", "arguments": json.dumps({"root": "artifact_store", "path": f"attachments/{staged}"})}}
    return [{"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call_id, "content": text}]


def _read_trace(tmp_path, call_id, staged, start, end, whole, *, text="a" * 64, **extra):
    return {"tool": "read_file", "tool_call_id": call_id, "args": {"path": f"attachments/{staged}"}, "is_error": False,
            "tool_result_meta": {"read_view": {"target": str(tmp_path / "attachments" / staged),
                                               "source_start_char": start, "source_end_char": end,
                                               "complete_chars": whole, "complete_sha256": text}}, **extra}


def test_a_tool_read_counts_only_once_an_accepted_exposure_carried_its_exchange(tmp_path):
    slot, usage = _slot(), {}
    entries = [_entry(1, "notes.txt", "u1_notes.txt", mime="text/plain", image=False),
               _entry(2, "plan.txt", "u2_plan.txt", mime="text/plain", image=False),
               _entry(3, "spare.txt", "u3_spare.txt", mime="text/plain", image=False)]
    _register(slot, tmp_path, entries, [], [(n, "not_selected_as_image") for n in (1, 2, 3)])
    messages = [SYSTEM, _owner()]
    _answered(slot, messages, usage)
    messages += _read_exchange("call_1", "u1_notes.txt") + _read_exchange("call_2", "u2_plan.txt")
    _answered(slot, messages, usage)
    trace = {"tool_calls": [_read_trace(tmp_path, "call_1", "u1_notes.txt", 0, 100, 100),
                            _read_trace(tmp_path, "call_2", "u2_plan.txt", 0, 40, 100)]}
    rows = _rows(slot, usage, trace)
    assert rows[0] == {"n": 1, "name": "notes.txt", "kind": "file", "access": "read", "whole": True, "by": "model-a"}
    assert _state_lines(rows) == ["plan.txt: partly read (about 40%)",
                              "spare.txt: not opened; only its path reached the model"]


def test_read_windows_of_one_text_add_up_and_only_nonempty_spans_inside_it_count(tmp_path):
    slot, usage = _slot(), {}
    a, b = "a" * 64, "b" * 64
    cases = {  # the text's length, the windows of it that were read (with the digest of the text they showed), the row
        "halves.txt": (100, [(50, 100, a), (0, 50, a)], {"access": "read", "whole": True, "by": "model-a"}),
        "overlap.txt": (100, [(0, 40, a), (20, 60, a)], {"access": "read", "by": "model-a", "part": {"percent": 60}}),
        "changed.txt": (100, [(0, 50, a), (50, 100, b)], {"access": "read", "by": "model-a", "part": {"percent": 50}}),
        "empty.txt": (0, [(0, 0, a)], {"access": "unknown"}),
        "past.txt": (100, [(100, 100, a)], {"access": "unknown"}),
        "forged.txt": (100, [(0, 500, a), (-5, 100, a), (60, 40, a), (0, 100, "not-a-digest")], {"access": "unknown"}),
        "late.txt": (100, [(100, 100, a), (0, 1, a)], {"access": "read", "by": "model-a", "part": {"percent": 1}}),
        "unexposed.txt": (100, [(0, 50, a), (50, 100, a)], {"access": "read", "by": "model-a", "part": {"percent": 50}}),
    }
    _register(slot, tmp_path, [_entry(n, name, name, mime="text/plain", image=False) for n, name in enumerate(cases, 1)],
              [], [])
    messages, trace = [SYSTEM, _owner()], {"tool_calls": []}
    for name, (whole, windows, _row) in cases.items():
        for start, end, text in windows:
            call = f"{name}-{start}"
            if call != "unexposed.txt-50":  # this second half never reached the answering request
                messages += _read_exchange(call, name)
            trace["tool_calls"].append(_read_trace(tmp_path, call, name, start, end, whole, text=text))
    _answered(slot, messages, usage)
    assert _rows(slot, usage, trace) == [{"n": n, "name": name, "kind": "file", **row}
                                         for n, (name, (_whole, _windows, row)) in enumerate(cases.items(), 1)]


def test_the_readers_own_windows_of_a_crlf_file_join_by_its_text_not_its_bytes(tmp_path):
    """What read_file states of two one-line windows and one past the end: the digest they share is the normalized
    text's, and the last window's header arrives with no character of the file. A read of bytes other than the ones
    attached proves nothing."""
    from ouroboros.tools import core_file_tools

    slot, usage = _slot(), {}
    raw, staged = b"one\r\ntwo\r\n", tmp_path / "attachments" / "u1_notes.txt"
    staged.parent.mkdir()
    staged.write_bytes(raw)
    _register(slot, tmp_path, [_entry(1, "notes.txt", staged.name, mime="text/plain", image=False,
                                      sha=hashlib.sha256(raw).hexdigest())], [], [])
    messages, calls = [SYSTEM, _owner()], []
    for line in (1, 2, 9):
        view = {"target": str(staged)}
        content = core_file_tools._read_source_text(staged, view)
        shown = core_file_tools._render_line_slice("notes.txt", content, max_lines=1, start_line=line, extent=view)
        assert view["source_revision"] != view["complete_sha256"], "raw bytes and normalized text have their own digests"
        messages += _read_exchange(f"line-{line}", staged.name, shown)
        calls.append({"tool": "read_file", "tool_call_id": f"line-{line}", "args": {"path": str(staged)}, "is_error": False,
                      "tool_result_meta": {"read_view": view}})
    _answered(slot, messages, usage)
    said = [_state_lines(_rows(slot, usage, {"tool_calls": chosen})) for chosen in (calls[2:], calls[:1], calls)]
    assert said == [["notes.txt: delivery not confirmed"], ["notes.txt: partly read (about 50%)"], []]
    changed = copy.deepcopy(calls[:2])  # the same windows, as read from other bytes than the upload's
    for call in changed:
        call["tool_result_meta"]["read_view"]["source_revision"] = hashlib.sha256(b"one\ntwo\n").hexdigest()
    assert _state_lines(_rows(slot, usage, {"tool_calls": changed})) == ["notes.txt: delivery not confirmed"]


def test_a_read_no_exposure_proved_is_unknown_never_a_claim(tmp_path):
    slot, usage = _slot(), {}
    _register(slot, tmp_path, [_entry(1, "notes.txt", "u1_notes.txt", mime="text/plain", image=False)], [],
              [(1, "not_selected_as_image")])
    messages = [SYSTEM, _owner(), *_read_exchange("call_1", "u1_notes.txt")]
    _answered(slot, messages, usage, exposed=[])  # the physical send did not carry the exchange as recorded
    trace = {"tool_calls": [_read_trace(tmp_path, "call_1", "u1_notes.txt", 0, 100, 100)]}
    assert _state_lines(_rows(slot, usage, trace)) == ["notes.txt: delivery not confirmed"]


def test_a_read_of_another_file_with_the_same_name_is_not_this_one(tmp_path):
    slot, usage = _slot(), {}
    _register(slot, tmp_path, [_entry(1, "notes.txt", "u1_notes.txt", mime="text/plain", image=False)], [],
              [(1, "not_selected_as_image")])
    messages = [SYSTEM, _owner(), *_read_exchange("call_1", "u1_notes.txt")]
    _answered(slot, messages, usage)
    elsewhere = tmp_path / "copy"
    trace = {"tool_calls": [_read_trace(elsewhere, "call_1", "u1_notes.txt", 0, 100, 100)]}
    assert _state_lines(_rows(slot, usage, trace)) == ["notes.txt: delivery not confirmed"]  # named, never proven read


def test_a_shell_command_naming_the_file_makes_its_delivery_unknown_not_unopened(tmp_path):
    slot, usage = _slot(), {}
    _register(slot, tmp_path, [_entry(1, "notes.txt", "u1_notes.txt", mime="text/plain", image=False)], [],
              [(1, "not_selected_as_image")])
    _answered(slot, [SYSTEM, _owner()], usage)
    trace = {"tool_calls": [{"tool": "run_command", "tool_call_id": "c", "args": {"cmd": "cat attachments/u1_notes.txt"},
                             "is_error": False, "tool_result_meta": {}}]}
    assert _state_lines(_rows(slot, usage, trace)) == ["notes.txt: delivery not confirmed"]


def test_media_follow_the_answered_requests_own_projection(tmp_path):
    slot, usage = _slot(), {}
    entries = [_entry(1, "clip.mp4", "u1_clip.mp4", mime="video/mp4", image=False, sha="sha-clip"),
               _entry(2, "talk.mp3", "u2_talk.mp3", mime="audio/mpeg", image=False, sha="sha-talk"),
               _entry(3, "old.mp4", "u3_old.mp4", mime="video/mp4", image=False, sha="sha-old")]
    blocks = [_media(tmp_path, "u1_clip.mp4"), _media(tmp_path, "u2_talk.mp3", kind="audio", mime="audio/mpeg",
                                                      sha="sha-talk"), _media(tmp_path, "u3_old.mp4", sha="sha-old")]
    files = _register(slot, tmp_path, entries, blocks, [(1, "media_original"), (2, "media_original"),
                                                        (3, "media_original")])
    occ = {fact["name"]: fact["occ"] for fact in files}
    assert occ["clip.mp4"] == _occurrence(blocks[0][MEDIA_REF_KEY])
    usage["_media_projection"] = {"model": "model-a", "parts": {
        occ["clip.mp4"]: {"bytes": "route-key"}, occ["talk.mp3"]: {"note": "raw why", "carried": False},
        occ["old.mp4"]: {"note": "raw why", "historical": True}}}
    usage["_media_withheld"] = {occ["talk.mp3"]: "with it the request would exceed the context window"}
    _answered(slot, [SYSTEM, _owner()], usage)
    rows = _rows(slot, usage)
    assert rows[0]["access"] == "original" and rows[0]["by"] == "model-a"
    assert _state_lines(rows) == ["talk.mp3: not shown to the model (the request was too large with it)",
                              "old.mp4: delivery not confirmed"]
    assert "raw why" not in json.dumps(rows) and "route-key" not in json.dumps(rows)


@pytest.mark.parametrize("old_delivery_observed", [True, False])
def test_media_a_later_request_left_out_say_so_even_for_the_model_that_saw_them(tmp_path, old_delivery_observed):
    slot, usage = _slot(), {}
    entries = [_entry(1, "clip.mp4", "u1_clip.mp4", mime="video/mp4", image=False, sha="sha-clip"),
               _entry(2, "old.mp4", "u2_old.mp4", mime="video/mp4", image=False, sha="sha-old")]
    files = _register(slot, tmp_path, entries, [_media(tmp_path, "u1_clip.mp4"), _media(tmp_path, "u2_old.mp4",
                                                                                        sha="sha-old")],
                      [(1, "media_original"), (2, "media_original")])
    clip, old = (fact["occ"] for fact in files)
    usage["_media_projection"] = {"parts": {clip: {"bytes": "route-key"}, **(
        {old: {"bytes": "route-key"}} if old_delivery_observed else {})}}
    _answered(slot, [SYSTEM, _owner()], usage)
    usage["_media_withheld"] = {clip: "with it the request would exceed the context window of model-a"}
    usage["_media_projection"] = {"parts": {clip: {"note": "withheld", "carried": True},
                                            old: {"note": "the wire has no form", "carried": True}}}
    _answered(slot, [SYSTEM, _owner(), {"role": "assistant", "content": "seen"}, _owner("more")], usage)
    assert _state_lines(_rows(slot, usage)) == [
        "clip.mp4: seen in an earlier request, not in the one that answered (the request was too large with it)",
        ("old.mp4: seen in an earlier request, not in the one that answered" if old_delivery_observed else
         "old.mp4: not shown to the model")]  # a carried projection alone is not an observation


def test_pages_the_answering_request_carried_come_before_a_whole_only_an_earlier_one_did(tmp_path):
    slot, usage = _slot(), {}
    source = str(tmp_path / "attachments" / "u1_deck.pdf")
    entry = _entry(1, "deck.pdf", "u1_deck.pdf", mime="application/pdf", image=False, sha="sha-deck")
    block = _media(tmp_path, "u1_deck.pdf", kind="file", mime="application/pdf", sha="sha-deck")
    [deck] = _register(slot, tmp_path, [entry], [block], [(1, "media_original")])
    usage["_media_projection"] = {"parts": {deck["occ"]: {"bytes": "route-key"}}}
    _answered(slot, [SYSTEM, _owner()], usage)
    assert _rows(slot, usage)[0]["access"] == "original"
    # The next request had no room for the whole document; two pages of its text and a picture of a third went instead.
    withheld = {deck["occ"]: {"note": "withheld", "carried": True, "reason_code": "request_too_large"}}
    messages = [SYSTEM, _owner(), *_read_exchange("text", "u1_deck.pdf")]
    trace = {"tool_calls": [{"tool": "extract_pdf_text", "tool_call_id": "text", "args": {"path": source}, "is_error": False,
                             "tool_result_meta": {"attachment_delivered": {
                                 "source_path": source, "source_sha256": "sha-deck", "access": "read", "by": "main",
                                 "coverage": {"pages": "1-2", "of": 8}}}}]}
    usage["_media_projection"] = {"parts": withheld}
    _answered(slot, messages, usage)
    assert _state_lines(_rows(slot, usage)) == [
        "deck.pdf: seen in an earlier request, not in the one that answered (the request was too large with it)"]
    separate = {"tool": "vlm_query", "tool_call_id": "v", "args": {}, "is_error": False, "tool_result_meta": {
        "attachment_delivered": {"source_path": source, "source_sha256": "sha-deck", "access": "sample", "other": True,
                                 "by": "vision-model", "coverage": {"pages": "7", "of": 8}}}}
    assert _state_lines(_rows(slot, usage, {"tool_calls": [separate]})) == [
        "deck.pdf: partly seen by vision-model (page 7 of 8), not by the model that answered"]
    assert aa._rank({"access": "sample", "other": True, "past": True}) > aa._rank({"access": "original", "later": True})
    assert _state_lines(_rows(slot, usage, trace)) == ["deck.pdf: partly read (pages 1–2 of 8)"]
    usage["_media_projection"] = {"parts": {**withheld, "page": {"bytes": "k", "tool_source": {
        "source_path": source, "source_sha256": "sha-deck", "access": "sample", "coverage": {"pages": "5", "of": 8}}}}}
    _answered(slot, messages, usage)
    assert _state_lines(_rows(slot, usage, trace)) == ["deck.pdf: partly seen (pages 1–2, 5 of 8)"]
    # A successor confirms nothing yet, and what an earlier request received whole tells more than those pages.
    later = aa.earlier_usage(json.loads(json.dumps(usage)), trace)
    assert _state_lines(_rows(types.SimpleNamespace(), later)) == [
        "deck.pdf: received earlier by model-a; delivery for this reply is unconfirmed"]


def _still(at=None, output=""):
    return {"times_sec": [at], "frames": 1, "picture": True, "sound": False, **({"output": output} if output else {})}


def test_sound_beside_many_stills_and_every_still_of_unknown_time_reach_the_receipt(tmp_path):
    slot, usage = _slot(), {}
    source = {"source_path": str(tmp_path / "attachments/u1_clip.mp4"), "source_sha256": "sha-clip", "access": "sample"}
    _register(slot, tmp_path, [_entry(1, "clip.mp4", "u1_clip.mp4", mime="video/mp4", image=False, sha="sha-clip")], [], [])
    parts = [*map(_still, range(20)), _still(3),  # one moment, looked at twice
             *(_still(output=f"cut_x/frame_{n}.jpg") for n in (1, 2, 3, 2)),  # three files of equal facts, one of them twice
             {"from_sec": 4, "to_sec": 6, "picture": True, "sound": False},
             {"from_sec": 0, "to_sec": 9.5, "picture": False, "sound": True}]
    usage["_media_projection"] = {"parts": {str(n): {"bytes": "k", "tool_source": {**source, "coverage": part}}
                                            for n, part in enumerate(parts)}}
    _answered(slot, [SYSTEM, _owner()], usage)
    [row] = _rows(slot, usage)
    assert row["part"] == {"pieces": [
        {"from_sec": 4.0, "to_sec": 6.0, "picture": True, "sound": False},
        {"from_sec": 0.0, "to_sec": 9.5, "picture": False, "sound": True},
        {"frames": 16, "times_sec": [float(at) for at in range(16)], "more": 4}, {"frames": 3}]}
    named = ", ".join(f"0:{at:02d}" for at in range(16))
    assert _state_lines([row]) == [f"clip.mp4: partly seen (picture without sound, 0:04–0:06; sound only, 0:00–0:09.5; "
                                   f"frames at {named}, and 4 more; 3 frames at unknown times)"]
    assert "cut_x" not in json.dumps(row), "what tells the stills apart stays with the private evidence"


def test_another_models_stills_of_unknown_time_are_counted_once_across_a_continuation(tmp_path):
    slot, usage = _slot(), {}
    source = str(tmp_path / "attachments" / "u1_clip.mp4")
    _register(slot, tmp_path, [_entry(1, "clip.mp4", "u1_clip.mp4", mime="video/mp4", image=False, sha="sha-clip")], [], [])
    _answered(slot, [SYSTEM, _owner()], usage)
    calls = [{"tool": "vlm_query", "tool_call_id": f"v{n}", "args": {}, "is_error": False, "tool_result_meta": {
        "attachment_delivered": {"source_path": source, "source_sha256": "sha-clip", "access": "sample", "other": True,
                                 "by": "vision-model", "coverage": _still(output=f"cut_x/frame_{n}.jpg")}}} for n in (1, 2, 3)]
    said = "clip.mp4: partly seen by vision-model ({}), not by the model that answered"
    assert _state_lines(_rows(slot, usage, {"tool_calls": calls[:1]})) == [said.format("1 frame at an unknown time")]
    later = aa.earlier_usage(json.loads(json.dumps(usage)), {"tool_calls": calls[:2]})
    for seen, count in ((calls[:2], 2), (calls, 3)):  # the restored trace says the first two again
        assert _state_lines(_rows(types.SimpleNamespace(), later, {"tool_calls": seen})) == [
            said.format(f"{count} frames at unknown times")]


def test_a_long_page_list_is_named_whole_or_says_how_many_pages_it_leaves_out(tmp_path):
    slot, usage = _slot(), {}
    names = {"notes.pdf": 50, "book.pdf": 400}  # every odd page of each: 25 page numbers, then 200
    _register(slot, tmp_path, [_entry(n, name, name, mime="application/pdf", image=False, sha=f"sha-{name}")
                               for n, name in enumerate(names, 1)], [], [])
    usage["_media_projection"] = {"parts": {name: {"bytes": "k", "tool_source": {
        "source_path": str(tmp_path / "attachments" / name), "source_sha256": f"sha-{name}", "access": "sample",
        "coverage": {"pages": ",".join(map(str, range(1, of, 2))), "of": of}}} for name, of in names.items()}}
    _answered(slot, [SYSTEM, _owner()], usage)
    notes, book = _rows(slot, usage)
    assert len(notes["part"]["pages"]) == 69 and notes["part"] == {"pages": ",".join(map(str, range(1, 50, 2))), "of": 50}
    shown, more = [int(page) for page in book["part"]["pages"].split(",")], book["part"]["more"]
    assert len(book["part"]["pages"]) <= words.PAGE_CHARS and 0 < more == 200 - len(shown)
    assert shown == list(range(1, 2 * len(shown), 2)), "whole page numbers from the start"
    assert _state_lines([book])[0].endswith(f" {shown[-1]} of 400, and {more} more)")
    assert words.stored([notes, book]) == [notes, book], "a record kept again keeps the same count"
    apart = [{"pages": "1,3", "of": 9, "more": 4}, {"pages": "2", "of": 9}]  # a shortened list cannot be joined
    assert aa._combined_parts(apart) == {"pieces": apart}


def test_a_tool_results_media_counts_once_its_bytes_went_with_an_answered_request(tmp_path):
    slot, usage = _slot(), {}
    entries = [_entry(1, "clip.mp4", "u1_clip.mp4", mime="video/mp4", image=False, sha="sha-clip", size=30 << 20)]
    files = _register(slot, tmp_path, entries, [], [(1, "media_original")])
    source = {"source_path": str(tmp_path / "attachments" / "u1_clip.mp4"), "source_sha256": "sha-clip",
              "access": "sample", "coverage": {"from_sec": 2, "to_sec": 6.5, "frames": 8}}
    usage["_media_projection"] = {"model": "claudexor::codex=model-a", "parts": {
        "cut-text": {"note": "bound as text", "tool_source": dict(source, coverage={"frames": 99})},
        "cut-other": {"bytes": "k", "tool_source": dict(source, source_path=str(tmp_path / "elsewhere.mp4"))},
        "cut": {"bytes": "k", "tool_source": source}}}
    _answered(slot, [SYSTEM, _owner()], usage)
    rows = _rows(slot, usage)
    assert rows == [{"n": 1, "name": "clip.mp4", "kind": "video", "access": "sample", "by": "model-a",
                     "part": {"from_sec": 2.0, "to_sec": 6.5, "frames": 8}}]
    assert _state_lines(rows) == ["clip.mp4: partly seen (8 frames, 0:02–0:06.5)"]
    assert str(tmp_path) not in json.dumps(rows) and "sha-clip" not in json.dumps(rows) and "occ" not in files[0]


@pytest.mark.parametrize("route, public", [
    ("claudexor::codex=gpt-6.2-sol", "gpt-6.2-sol"), ("claudexor@remote::agy=gemini-4-neon", "gemini-4-neon"),
    ("openai-compatible@my-server::qwen3", "qwen3"), ("anthropic::claude-opus-5-5", "claude-opus-5-5"),
    ("anthropic/claude-opus-5.5", "anthropic/claude-opus-5.5"), ("qwen4 (local)", "qwen4"), ("", "")])
def test_a_recipient_is_named_by_its_public_model_never_its_connection(route, public):
    assert aa._public_model(route) == public


def test_another_models_settled_sample_says_who_saw_which_part(tmp_path):
    slot, usage = _slot(), {}
    entries = [_entry(1, "clip.mp4", "u1_clip.mp4", mime="video/mp4", image=False, sha="sha-clip", size=30 << 20)]
    _register(slot, tmp_path, entries, [], [(1, "media_original")])
    _answered(slot, [SYSTEM, _owner()], usage)
    assert _state_lines(_rows(slot, usage)) == [
        "clip.mp4: not opened (over the 20 MB one request carries); only its path reached the model"]
    aa.observe_delivered(slot, source_path=str(tmp_path / "attachments" / "u1_clip.mp4"), source_sha256="sha-clip",
                         access="sample", by="vision-model",
                         coverage={"from_sec": 0, "to_sec": 4.5, "frames": 12, "sound": True})
    aa.observe_delivered(slot, source_path=str(tmp_path / "attachments" / "u1_clip.mp4"), source_sha256="other",
                         access="original", by="main")  # a digest that disagrees names no file
    assert _state_lines(_rows(slot, usage)) == [
        "clip.mp4: partly seen by vision-model (12 frames with sound, 0:00–0:04.5), not by the model that answered"]


def test_a_receipt_in_tool_meta_counts_for_another_model_and_needs_exposure_for_the_answering_one(tmp_path):
    slot, usage = _slot(), {}
    entries = [_entry(1, "doc.pdf", "u1_doc.pdf", mime="application/pdf", image=False, sha="sha-doc"),
               _entry(2, "deck.pdf", "u2_deck.pdf", mime="application/pdf", image=False, sha="sha-deck")]
    _register(slot, tmp_path, entries, [], [(1, "not_selected_as_image"), (2, "not_selected_as_image")])
    _answered(slot, [SYSTEM, _owner()], usage)
    source = str(tmp_path / "attachments" / "u1_doc.pdf")
    trace = {"tool_calls": [
        {"tool": "vlm_query", "tool_call_id": "v1", "args": {"file_path": source}, "is_error": False,
         "tool_result_meta": {"attachment_delivered": {"source_path": source, "access": "sample", "by": "vision-model",
                                                       "coverage": {"pages": "3,5-6", "of": 20}}}},
        {"tool": "pdf_view", "tool_call_id": "p1", "args": {"path": "attachments/u2_deck.pdf"}, "is_error": False,
         "tool_result_meta": {"attachment_delivered": [{"source_sha256": "sha-deck", "access": "sample", "by": "main",
                                                        "coverage": {"pages": "1-2", "of": 9}}]}}]}
    assert _state_lines(_rows(slot, usage, trace)) == [
        "doc.pdf: partly seen by vision-model (pages 3, 5–6 of 20), not by the model that answered",
        "deck.pdf: delivery not confirmed"]


def test_the_same_name_in_two_messages_is_told_apart_by_message_and_place(tmp_path):
    slot, usage = _slot(images=()), {}
    _register(slot, tmp_path, [_entry(1, "a.png", "u1_a.png")], [], [(1, "image_count_limit")], source="row:1")
    _answered(slot, [SYSTEM, _owner()], usage)
    _register(slot, tmp_path, [_entry(1, "a.png", "u2_a.png")], [], [(1, "image_count_limit")], source="row:2")
    _answered(slot, [SYSTEM, _owner(), {"role": "assistant", "content": "ok"}, _owner("again")], usage)
    rows = _rows(slot, usage)
    assert [(row["m"], row["n"], row.get("same_name")) for row in rows] == [(1, 1, True), (2, 1, True)]
    assert [line.split(":")[0] for line in words.lines(rows)] == ["a.png (message 1, #1)", "a.png (message 2, #1)"]


def test_a_presence_turn_and_inherited_files_have_no_rows(tmp_path):
    slot, usage = _slot(), {}
    _register(slot, tmp_path, [_entry(1, "a.png", "u1_a.png")], [], [(1, "image_count_limit")])
    _answered(slot, [SYSTEM, _owner()], usage)
    assert _rows(slot, usage, task={"id": "p", "_presence_turn": True}) == []
    assert aa.assembled_files({"task_contract": {"inherited_attachment_paths": []}}, [_entry(1, "a.png", "u1_a.png")],
                              [], {}, tmp_path) == []


def test_a_trimmed_manifest_path_stays_unknown_even_after_a_preceding_send_delivered_it(tmp_path):
    slot, usage = _slot(), {}
    _register(slot, tmp_path, [_entry(1, "voice.txt", "u001_voice.txt", mime="text/plain", image=False)], [], [])
    _answered(slot, [SYSTEM, _owner()], usage)
    assert _rows(slot, usage)[0]["access"] == "path"
    _answered(slot, [SYSTEM, _owner("after trim")], usage, paths=False)
    assert _rows(slot, usage) == [{"n": 1, "name": "voice.txt", "kind": "file", "access": "unknown"}]


def test_partial_wordless_delivery_keeps_the_media_under_the_host_failure_note(tmp_path):
    from ouroboros.loop_round_limits import _append_owner_mail_input

    rows = []
    block = _media(tmp_path, "clip.mp4")
    result = _append_owner_mail_input(rows, None, {}, [{"type": "text", "text": "(empty message)"}, block],
                                     "The other file could not be staged.", wordless=True)
    assert result == 0 and rows == [{"role": "user", "content": [
        {"type": "text", "text": "The other file could not be staged."}, block]}]


def test_a_digest_without_a_staged_path_never_credits_even_a_single_occurrence(tmp_path):
    slot, usage = _slot(), {}
    _register(slot, tmp_path, [_entry(1, "x.png", "u1_x.png", sha="same")], [], [])
    _answered(slot, [SYSTEM, _owner()], usage, paths=False)
    aa.observe_delivered(slot, source_sha256="same", access="original", by="vision-model")
    assert _rows(slot, usage)[0]["access"] == "unknown"


def test_a_sealed_send_attributes_only_its_delivered_pieces_and_reported_model(tmp_path):
    slot, usage = _slot(), {}
    _register(slot, tmp_path, [_entry(1, "clip.mp4", "u1_clip.mp4", mime="video/mp4", image=False, sha="sha-clip")], [], [])
    source = {"source_path": str(tmp_path / "attachments/u1_clip.mp4"), "source_sha256": "sha-clip", "access": "sample"}
    usage["_last_llm_call_meta"] = {"reported_model": "actual-responder", "physical_attempt_id": "2"}
    usage["_media_projection"] = {"parts": {
        "frame-a": {"bytes": "internal", "tool_source": {**source, "coverage": {"frames": 1, "times_sec": [4.416667]}}},
        "frame-b": {"bytes": "internal", "tool_source": {**source, "coverage": {"frames": 1, "times_sec": [5.3]}}},
        "not-carried": {"note": "no", "tool_source": {**source, "coverage": {"frames": 1, "times_sec": [5.58]}}},
        "audio": {"bytes": "internal", "tool_source": {**source, "coverage": {"from_sec": 4, "to_sec": 4.2, "sound": True}}},
    }}
    _answered(slot, [SYSTEM, _owner()], usage)
    row, = _rows(slot, usage)
    assert row == {"n": 1, "name": "clip.mp4", "kind": "video", "access": "sample", "by": "actual-responder",
                   "part": {"pieces": [{"from_sec": 4.0, "to_sec": 4.2, "sound": True},
                                      {"frames": 2, "times_sec": [4.416667, 5.3]}]}}
    line, = words.lines([row])
    assert line == ("clip.mp4: partly seen (sound only, 0:04–0:04.2; frames at 0:04.42, 0:05.3). "
                    "Ask about a shorter clip or a specific moment.")


def test_the_record_keeps_only_typed_rows():
    raw = [{"n": 1, "name": "a\x07.png", "kind": "image", "access": "omitted", "why": "made_up", "path": "/x",
            "by": "m", "other": True, "later": True},
           {"n": 5, "name": "e.png", "kind": "image", "access": "original", "why": "caption"},
           {"n": 2, "name": "b.mp4", "kind": "weird", "access": "sample", "by": "v", "other": True,
            "part": {"from_sec": 1.25, "to_sec": 3, "picture": True, "sound": False, "secret": 1}},
           {"n": 3, "name": "c", "access": "seen"}, {"n": "4", "name": "d", "access": "path"}, "junk"]
    assert words.stored(raw) == [
        {"n": 1, "name": "a .png", "kind": "image", "access": "omitted", "by": "m"},
        {"n": 5, "name": "e.png", "kind": "image", "access": "original"},
        {"n": 2, "name": "b.mp4", "kind": "file", "access": "sample", "by": "v", "other": True,
         "part": {"from_sec": 1.25, "to_sec": 3.0, "picture": True, "sound": False}}]
    assert words.stored([]) is None and words.stored("x") is None
    assert _state_lines(words.stored(raw)) == ["a .png: not shown to the model",
                                        "b.mp4: partly seen by v (picture without sound, 0:01.25–0:03), not by the "
                                        "model that answered"]


def test_what_a_record_leaves_out_is_counted_once_however_often_it_is_stored():
    """The rows and sentences of web/tests/chat_attachment_access.test.js "a bounded receipt counts the rest"."""
    spans = [{"from_sec": at, "to_sec": at + 1, "sound": True} for at in range(18)]
    rows = words.stored([
        {"n": 1, "name": "talk.mp3", "kind": "audio", "access": "sample", "part": {"pieces": spans}},
        {"n": 2, "name": "clip.mp4", "kind": "video", "access": "sample", "part": {"pieces": [
            {"times_sec": list(range(18)), "outputs": ["cut_x/a.jpg"]}, {"frames": 1},
            {"frames": 3, "from_sec": 1, "to_sec": 2}]}},
        {"n": 3, "name": "deck.pdf", "kind": "pdf", "access": "read", "part": {"pages": "1,3-4", "of": 90, "more": 12}},
        {"n": 4, "name": "old.mp4", "kind": "video", "access": "sample",  # an earlier record: two times unconfirmed
         "part": {"frames": 18, "times_sec": list(range(16))}}])
    assert len(rows[0]["part"]["pieces"]) == 16 and rows[0]["part"]["more"] == 2
    assert rows[1]["part"]["pieces"][0] == {"frames": 16, "times_sec": [float(at) for at in range(16)], "more": 2}
    assert words.stored(json.loads(json.dumps(rows))) == rows
    assert _state_lines(rows)[0].endswith("; sound only, 0:15–0:16; and 2 more)")
    named = ", ".join(f"0:{at:02d}" for at in range(16))
    assert _state_lines(rows)[1:] == [
        f"clip.mp4: partly seen (frames at {named}, and 2 more; 1 frame at an unknown time; 3 frames, 0:01–0:02)",
        "deck.pdf: partly read (pages 1, 3–4 of 90, and 12 more)",
        f"old.mp4: partly seen (frames at {named}, some frame times unconfirmed)"]


def test_the_ingress_record_keeps_the_rows_an_answer_carried(tmp_path):
    from supervisor.message_ingress import _chat_record

    rows = [{"n": 1, "name": "a.png", "kind": "image", "access": "path", "why": "image_count_limit", "limit": 5,
             "path": "/private"}, {"n": 2, "name": "b.png", "kind": "image", "access": "original", "later": True,
                                   "why": "images_off", "by": "model-a"}]
    _root, record = _chat_record("out", 1, 0, "An answer.", drive_root=tmp_path, message_meta={"attachment_access": rows})
    assert record["attachment_access"] == [{"n": 1, "name": "a.png", "kind": "image", "access": "path",
                                            "why": "image_count_limit", "limit": 5},
                                           {"n": 2, "name": "b.png", "kind": "image", "access": "original",
                                            "by": "model-a", "later": True, "why": "images_off"}]
    _root, owner = _chat_record("in", 1, 0, "Hi.", drive_root=tmp_path, message_meta={"attachment_access": rows})
    assert "attachment_access" not in owner


def test_the_browser_phrases_are_the_servers():
    browser = (REPO / "web" / "modules" / "chat_attachment_receipts.js").read_text(encoding="utf-8")
    declaration = re.search(r"^const ACCESS_PHRASES = (\{[\s\S]*?\n\});$", browser, re.MULTILINE)
    assert declaration is not None, "expected the browser's access phrase JSON literal"
    assert json.loads(declaration[1]) == words.PHRASES


def test_the_terminal_says_the_lines_under_an_answer():
    from ouroboros.cli_interactive_view import Terminal

    said = []
    term = types.SimpleNamespace(say=lambda text, tone="": said.append((text, tone)), width=lambda: 80,
                                 show_presence_source=lambda _row: None)
    row = {"role": "assistant", "text": "Done.", "attachment_access": [
        {"n": 1, "name": "a.png", "kind": "image", "access": "original"},
        {"n": 2, "name": "b.mp4", "kind": "video", "access": "omitted", "why": "request_too_large"}]}
    assert Terminal.show_message(term, row, "http://127.0.0.1") is True
    assert said[1:] == [("a.png: original received", "system"),
                        ("b.mp4: not shown to the model (the request was too large with it). "
                         "Ask about a shorter clip or a specific moment.", "system")]


def test_the_terminal_says_them_under_a_mirrored_project_answer_and_keeps_status_rows_quiet():
    """Main carries a Project's answer on a System row: its receipt follows the words, a status-only row has none."""
    from ouroboros.cli_interactive_view import Terminal

    said = []
    term = types.SimpleNamespace(say=lambda text, tone="": said.append((text, tone)), width=lambda: 80,
                                 show_presence_source=lambda _row: None)
    receipt = [{"n": 1, "name": "b.mp4", "kind": "video", "access": "omitted", "why": "request_too_large"}]
    mirror = {"role": "system", "system_type": "project_completion_summary", "project_name": "Launch",
              "completion_answer": "Done.", "text": "Launch · Done", "attachment_access": receipt}
    assert Terminal.show_message(term, mirror, "http://127.0.0.1") is True
    assert said == [("\nOuroboros · Launch: Done.", "mind"),
                    ("b.mp4: not shown to the model (the request was too large with it). "
                     "Ask about a shorter clip or a specific moment.", "system")]
    said.clear()
    pointer = {key: value for key, value in mirror.items() if key != "completion_answer"}
    for status in (pointer, {**mirror, "completion_answer": "  "},
                   {"role": "system", "text": "Restarted.", "attachment_access": receipt}):
        assert Terminal.show_message(term, status, "http://127.0.0.1") is True
    assert said == [("\nSystem: Launch · Done", "system"), ("\nSystem: Launch · Done", "system"),
                    ("\nSystem: Restarted.", "system")]


def _telegram_notifier():
    root = REPO / "skills" / "telegram"
    pkg = types.ModuleType("tg_access")
    pkg.__path__ = [str(root)]
    sys.modules["tg_access"] = pkg
    spec = importlib.util.spec_from_file_location("tg_access.plugin", root / "plugin.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return sys.modules["tg_access.lib.telegram_notifier"]


def test_telegram_adds_the_lines_to_the_answer_with_names_as_code():
    notifier = _telegram_notifier()
    rows = [{"n": 1, "name": "my`file.pdf", "kind": "pdf", "access": "read", "part": {"percent": 30}},
            {"n": 2, "name": "a.png", "kind": "image", "access": "original"}]
    assert notifier._access_text({"attachment_access": rows}, "Answer.", "") == (
        "Answer.\n\n`my'file.pdf`: partly read (about 30%). Try attaching only the pages you need.\n`a.png`: original received")
    assert notifier._access_text({"attachment_access": rows, "markdown": False}, "Answer.", "") == (
        "Answer.\n\nmy`file.pdf: partly read (about 30%). Try attaching only the pages you need.\na.png: original received")
    assert notifier._access_text({}, "Answer.", "") == "Answer."
    assert set(notifier._ACCESS.en) == set(words.PHRASES)


@pytest.mark.parametrize("seconds, said", [(0, "0:00"), (4.416667, "0:04.42"), (59.996, "1:00"), (3599.999, "1:00:00"),
                                           (0.004, "0:00"), (125, "2:05"), (3725.25, "1:02:05.25")])
def test_times_are_said_to_hundredths(seconds, said):
    assert words._clock(seconds) == said


def test_the_terminal_and_telegram_say_what_the_browser_says():
    """The rows and sentences of web/tests/chat_attachment_access.test.js, said by the server's own ``lines``."""
    rows = [
        {"n": 1, "name": "cat.png", "kind": "image", "access": "original", "by": "model-a"},
        {"n": 2, "name": "notes.txt", "kind": "file", "access": "read", "whole": True, "by": "model-a"},
        {"n": 3, "name": "plan.txt", "kind": "file", "access": "read", "part": {"percent": 40}, "by": "model-a"},
        {"n": 4, "name": "six.png", "kind": "image", "access": "path", "why": "image_count_limit", "limit": 5},
        {"n": 5, "name": "talk.mp3", "kind": "audio", "access": "omitted", "why": "request_too_large"},
        {"n": 6, "name": "clip.mp4", "kind": "video", "access": "sample", "by": "vision-model", "other": True,
         "part": {"from_sec": 0, "to_sec": 4.5, "frames": 12, "sound": True}},
        {"n": 7, "name": "doc.pdf", "kind": "pdf", "access": "sample", "by": "vision-model", "other": True,
         "part": {"pages": "3,5-6", "of": 20}},
        {"n": 8, "name": "cat.png", "kind": "image", "access": "original", "by": "model-a", "other": True},
        {"n": 9, "name": "odd.bin", "kind": "file", "access": "unknown"},
        {"n": 10, "name": "{state} {reason}", "kind": "file", "access": "omitted"},
        {"n": 11, "name": "deck.mp4", "kind": "video", "access": "original", "by": "model-a", "later": True,
         "why": "request_too_large"},
        {"n": 12, "name": "x.png", "kind": "image", "access": "original", "by": "model-b", "other": True, "later": True,
         "why": "caption"},
    ]
    assert _state_lines(rows) == [
        "plan.txt: partly read (about 40%)",
        "six.png: not opened (only the first 5 pictures of a message are shown); only its path reached the model",
        "talk.mp3: not shown to the model (the request was too large with it)",
        "clip.mp4: partly seen by vision-model (12 frames with sound, 0:00–0:04.5), not by the model that answered",
        "doc.pdf: partly seen by vision-model (pages 3, 5–6 of 20), not by the model that answered",
        "cat.png: seen by model-a, not by the model that answered",
        "odd.bin: delivery not confirmed",
        "{state} {reason}: not shown to the model",
        "deck.mp4: seen in an earlier request, not in the one that answered (the request was too large with it)",
        "x.png: seen by model-b, not by the model that answered (a description in words replaced it)",
    ]


def test_the_step_after_a_file_is_the_same_on_every_surface():
    """One table for the terminal, Telegram and the browser (web/tests/chat_attachment_access.test.js reads it too)."""
    cases = json.loads((REPO / "web/tests/fixtures/attachment_access_lines.json").read_text(encoding="utf-8"))
    notifier = _telegram_notifier()
    for n, case in enumerate(cases, 1):
        assert words.lines([{"n": n, **case["row"]}]) == [case["line"]]
        assert notifier._access_text({"attachment_access": [{"n": n, **case["row"]}], "markdown": False}, "A.", "") == (
            f"A.\n\n{case['line']}")


def test_advice_several_files_share_is_said_once_and_a_missing_address_has_its_own():
    """The rule web/tests/chat_attachment_access.test.js checks in the browser, by the server's own ``lines``."""
    whys = ("recipient_changed", "no_media_form", "recipient_missing", "recipient_missing")
    rows = [{"n": n, "name": f"{n}.mp4", "kind": "video", "access": "omitted", "why": why}
            for n, why in enumerate(whys, 1)]
    states, said = _state_lines(rows), words.lines(rows)
    assert all(words.PHRASES[f"why_{why}"] in state for why, state in zip(whys, states)), states
    choose, again = (f". {words.PHRASES[key]}" for key in ("next_model", "next_new_message"))
    assert [line.removeprefix(state) for line, state in zip(said, states)] == [choose, "", again, ""]

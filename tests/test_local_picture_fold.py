"""A picture row the built-in local server sent is proved by its own parts, so a fold takes it (#6598).

The local lane sends a picture row's caption and the marker that stands for its pixels as one string joined by a
blank line (``llm_local._build_local_candidate``). The send record names where that join put each part
(``wire_layout["picture_spans"]``, the way ``system_spans`` does for a system message), and the proof counts each
part by its own range (``context_compaction._source_atoms``), so the caption the proof asks for is there.
"""
from __future__ import annotations

import copy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from ouroboros import context_compaction as cc
from tests._context_reclaim_fixtures import _request

Picture = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
           "_caption": "[image: chart.png]", "_source_path": "/original/chart.png"}


def _rows():
    """One turn that looked at a picture: the call, its result, the picture's own row and the mind's answer."""
    return [
        {"role": "system", "content": "Identity"},
        {"role": "user", "content": "Inspect the image."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
         "function": {"name": "view_image", "arguments": '{"path": "chart.png"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "Image attached."},
        {"role": "user", "content": [{"type": "text", "text": "[image: chart.png]"}, copy.deepcopy(Picture)]},
        {"role": "assistant", "content": "The chart shows a rising line."},
    ]


def _picture_unit(rows):
    return next(unit for unit in cc.context_units(rows, scope="dialogue") if cc.unit_kind(rows, unit) == "user")


def _refs(exposed):
    return {(ref["unit_id"], ref["raw_sha256"]) for ref in exposed}


def _fold(tmp_path, rows, exposed):
    request = replace(_request(rows, 20_000), working_note="The picture was described.",
                      expected_view_revision=cc.context_reclaim_transcript_sha256(rows), keep_unit_ids=())
    return cc.compact_tool_history_llm(
        rows, request=request, observed_messages=rows, tool_schemas=[],
        fit_candidate=lambda *_: {"accepted": True}, drive_root=tmp_path, task_id="local-picture",
        exposed_units=exposed)


@pytest.mark.parametrize("strict", [False, True], ids=["ordinary", "strict"])
def test_the_built_in_server_proves_a_picture_rows_caption_by_its_own_part(strict):
    """The join made the row one string, and the whole string is one atom while the proof asks for the caption alone:
    the row stood behind the fold. Now the lane says where the join put each part, and the caption proves by its own
    range — on the ordinary copy and on the strict one, which bridges the row past but keeps it whole."""
    from ouroboros.llm import LLMClient

    rows = _rows()
    target, kwargs = LLMClient.__new__(LLMClient)._build_local_candidate(
        copy.deepcopy(rows), None, 4096, "auto", alternating=strict)
    spans = (target.get("wire_layout") or {}).get("picture_spans")
    unit = _picture_unit(rows)
    assert spans and list(spans) == [unit.start + (1 if strict else 0)]  # the strict copy bridges the row past
    sent = kwargs["messages"]
    assert (unit.unit_id, unit.raw_sha256) in _refs(cc.exposed_context_units(rows, sent, picture_spans=spans))
    assert (unit.unit_id, unit.raw_sha256) not in _refs(cc.exposed_context_units(rows, sent))  # the joined string alone


def test_a_fold_takes_the_picture_row_the_local_send_proved(tmp_path):
    """With the row proved shown, the fold's exposure gate lets it leave with its turn, as it does on every other
    lane: the caption no longer keeps the row behind."""
    from ouroboros.llm import LLMClient

    rows = _rows()
    target, kwargs = LLMClient.__new__(LLMClient)._build_local_candidate(
        copy.deepcopy(rows), None, 4096, "auto", alternating=False)
    exposed = cc.exposed_context_units(rows, kwargs["messages"],
                                       picture_spans=(target.get("wire_layout") or {}).get("picture_spans"))
    candidate, receipt = _fold(tmp_path, rows, exposed)
    assert receipt.status == "applied"
    assert all(row.get("content") != rows[4]["content"] for row in candidate)  # the picture row left with its turn


def test_a_picture_row_the_last_send_never_carried_still_stands(tmp_path):
    """The positive path: the proof is of a row's own parts, not of the row kind — a picture whose caption no send
    showed is no more proven than before, and the fold leaves it."""
    from ouroboros.llm import LLMClient

    rows = _rows()
    _target, kwargs = LLMClient.__new__(LLMClient)._build_local_candidate(
        copy.deepcopy(rows[:4]), None, 4096, "auto", alternating=False)  # the send dispatched before the attachment
    exposed = cc.exposed_context_units(rows, kwargs["messages"],
                                       picture_spans=(_target.get("wire_layout") or {}).get("picture_spans"))
    unit = _picture_unit(rows)
    assert (unit.unit_id, unit.raw_sha256) not in _refs(exposed)
    candidate, receipt = _fold(tmp_path, rows, exposed)
    assert receipt.status == "applied"
    assert any(row.get("role") == "user" and row.get("content") == rows[4]["content"] for row in candidate)


def test_a_role_order_retry_does_not_carry_the_build_time_picture_ranges():
    """The role-order repair rebuilds the refused copy's rows (``one_notice_rows`` + ``alternating_turns`` + the clock
    stamp): the bridge moves the picture row, so the build's part ranges no longer describe the retry's copy. The
    retry's layout drops them — the row falls back to the joined string it proved as before the fix (under-proof,
    never a mis-sliced one, ``local_role_order.role_order_retry``, #6598)."""
    from ouroboros import send_clock
    from ouroboros.llm import LLMClient
    from ouroboros.local_role_order import role_order_retry

    class Refused(Exception):  # the server's own 400 before generation
        status_code = 400

    rows = _rows()
    target, ordinary = LLMClient.__new__(LLMClient)._build_local_candidate(
        copy.deepcopy(rows), None, 4096, "auto", alternating=False)
    assert (target.get("wire_layout") or {}).get("picture_spans")  # the build recorded where the join put the parts
    with send_clock.MainSendClock(send_clock.SendClockPolicy()).bound():
        sent = send_clock.stamp_clock_note(ordinary, alternating=send_clock.alternating_layout(target),
                                           fresh_source=True)
        retry = role_order_retry(target, sent, sent, Refused())  # the refused body is the ladder's candidate
    assert retry is not None  # the picture row sits after a tool round: the repair bridges past it
    layout = target.get("wire_layout") or {}
    assert "picture_spans" not in layout  # the rebuilt rows hold ranges of their own no more
    assert layout.get("alternating_turns")  # the retry's own fact stands where the build left none
    joined = ordinary["messages"][4]["content"]  # the picture row, one string as the join made it
    assert any(row.get("content") == joined for row in retry["messages"])
    unit = _picture_unit(rows)
    assert (unit.unit_id, unit.raw_sha256) not in _refs(cc.exposed_context_units(rows, retry["messages"]))


def test_the_send_record_names_the_picture_rows_parts_and_its_atoms_prove_them(tmp_path):
    """The wiring the fold reads end to end: the lane's ``picture_spans`` ride the attempt's sealed layout into the
    send record (``llm_attempt._SEALED_LAYOUT``), the record's exposure atoms count each part by its own range, and
    the observation proves the row from them."""
    from ouroboros.llm import LLMClient
    from ouroboros.llm_attempt import _attempt_request
    from ouroboros.model_send_seal import persist_physical_candidate
    from ouroboros.observability import read_call_manifest_ref
    from ouroboros.tools.compact_context import record_context_view

    rows = _rows()
    target, kwargs = LLMClient.__new__(LLMClient)._build_local_candidate(
        copy.deepcopy(rows), None, 4096, "auto", alternating=False)
    request = _attempt_request(target, {"model": "mock-model", "messages": kwargs["messages"], "max_tokens": 64})
    assert (request.sealed_layout or {}).get("picture_spans") == (target.get("wire_layout") or {}).get("picture_spans")
    saved = persist_physical_candidate(tmp_path, task_id="local-picture", attempt_id="attempt-local",
                                       candidate={"messages": kwargs["messages"]},
                                       candidate_facts=dict(request.sealed_layout or {}))
    manifest = read_call_manifest_ref(tmp_path, saved["manifest_ref"], task_id="local-picture")
    assert manifest.get("picture_spans")  # the record says where the join put the parts
    ctx = SimpleNamespace(task_id="local-picture", drive_root=tmp_path, budget_drive_root=tmp_path)
    capture = SimpleNamespace(candidate_manifest_ref=saved["manifest_ref"], attempt_id="attempt-local")
    record_context_view(ctx, rows, [], physical_capture=capture)
    unit = _picture_unit(rows)
    assert (unit.unit_id, unit.raw_sha256) in _refs(ctx._last_context_observation["exposed_units"])

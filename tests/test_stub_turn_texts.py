"""The loopback model stubs' turn reader (``tests.system_e2e.harness.turn_texts``) on the product's real local wire.

Every request here is built by the product's own projection (``project_local_system_prefix``, #4571), so the reader is
pinned to the frame the product sends, not to a copy of it: the host context notice is cut by that frame, and nothing
else the call carries is lost or invented. The inputs the browser stands' marker-routed stubs read (``stand_inputs``)
are built by the product's own producers too: a Reply's source and my human's tagged live words.
"""

from __future__ import annotations

import io
import json
from types import SimpleNamespace

import pytest

from ouroboros.llm_messages import STABLE_PREFIX_BLOCKS_KEY, TURN_SEPARATOR, alternating_turns, project_local_system_prefix
from ouroboros.loop_messages import _owner_marked_content
from ouroboros.reply_source import reply_source_text
from tests.system_e2e.harness import NoticeFrameError, stand_inputs, turn_texts

OWN = "[STAND-TURN] write the release note"
SIBLING = "live work SIBLING-9K: tidy the archive"
AT = "row:1@2026-12-12T10:00:00+00:00#0123456789ab"  # an exact row address (``chat_chain.parse_address``)
IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}


def _wire(rows, activity=f"Works at hand:\n- {SIBLING}\nRecent activity:\n- owner: {OWN}"):
    """The body a local route sends: the system message, then the notice opening the first user row."""
    system = {"role": "system", "content": [{"type": "text", "text": "governance"}, {"type": "text", "text": activity}],
              STABLE_PREFIX_BLOCKS_KEY: 1}
    messages, moved, fact = project_local_system_prefix([system, *rows])
    assert moved == 1 and fact is not None
    return {"messages": messages}, fact


def _source(words, author="Ouroboros"):
    """The host row that brings a replied row's words beside the Reply (``reply_source.reply_source_text``)."""
    return {"role": "user", "content": reply_source_text({"address": AT, "author": author, "text": words})}


def _live(content):
    """My human's words reaching a running work, tagged as the product tags them (``_owner_marked_content``)."""
    return {"role": "user", "content": _owner_marked_content(content)}


def test_the_notice_is_cut_and_the_turn_keeps_its_own_words_once():
    body, fact = _wire([{"role": "user", "content": OWN}])
    assert fact["part"] == "lead" and SIBLING in body["messages"][1]["content"]
    assert turn_texts(body) == [OWN]  # the notice's recent activity repeats OWN: it counts once, the notice's copy is gone


@pytest.mark.parametrize("words", [
    "[SYSTEM NOTICE] is what I want explained",
    "[Host fact is the phrase I dictated",
    "[SYSTEM NOTICE]\nmy own words, typed like a host row",
])
def test_owner_words_that_begin_like_host_text_stay_whole(words):
    body, _ = _wire([{"role": "user", "content": words}, {"role": "assistant", "content": "ok"},
                     {"role": "user", "content": words}])
    assert turn_texts(body) == [words, words]


def test_a_foreign_marker_inside_the_notice_never_reaches_the_turn():
    body, _ = _wire([{"role": "user", "content": OWN}])
    assert not any("SIBLING-9K" in text for text in turn_texts(body))
    # control: without the reader the first user row starts with the notice and carries the sibling's marker first
    first = body["messages"][1]["content"]
    assert first.index("SIBLING-9K") < first.index(OWN, first.index("[END SYSTEM NOTICE]"))


def test_a_quoted_end_line_is_content_and_the_numbered_end_closes_the_notice():
    quoted = OWN + " (it ends at [END SYSTEM NOTICE])"
    body, fact = _wire([{"role": "user", "content": quoted}])
    assert fact["end"] == "[END SYSTEM NOTICE 2]"
    assert turn_texts(body) == [quoted]


def test_a_multipart_row_keeps_every_part_after_the_notice():
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    lead_body, lead = _wire([{"role": "user", "content": [{"type": "text", "text": OWN}, image,
                                                          {"type": "text", "text": "and this caption"}]}])
    own_body, own = _wire([{"role": "user", "content": [image, {"type": "text", "text": OWN}]}])
    assert (lead["part"], own["part"]) == ("lead", "own")
    assert turn_texts(lead_body) == [OWN + "\n\n" + "and this caption"]  # message_text joins parts, the image is ""
    assert turn_texts(own_body) == ["\n" + OWN]
    assert not any("SIBLING-9K" in text for text in turn_texts(lead_body) + turn_texts(own_body))


def test_a_missing_input_reads_as_no_turn():
    body, fact = _wire([{"role": "assistant", "content": "earlier answer"}])
    assert fact["part"] == "alone"
    assert turn_texts(body) == []


def test_a_repeated_context_row_later_in_the_call_is_not_the_notice():
    body, _ = _wire([{"role": "user", "content": OWN}])
    repeated = body["messages"][1]["content"]  # the whole first row, notice included, quoted again later
    body["messages"] += [{"role": "assistant", "content": "ok"}, {"role": "user", "content": repeated}]
    texts = turn_texts(body)
    assert texts[0] == OWN and texts[1] == repeated  # only the projected notice is cut; a later row stays whole


def test_a_cloud_call_without_a_notice_is_read_as_sent():
    body = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": OWN},
                         {"role": "user", "content": "[Host fact: a live call opened; not the owner's words]\n\nhi"}]}
    assert turn_texts(body) == [OWN, "[Host fact: a live call opened; not the owner's words]\n\nhi"]


def test_a_half_framed_notice_fails_loudly():
    body, _ = _wire([{"role": "user", "content": OWN}])
    text = body["messages"][1]["content"]
    for broken in (text.replace("\n[END SYSTEM NOTICE]\n\n", "\n"), text.replace("[END SYSTEM NOTICE]\n\n" + OWN, "[END SYSTEM NOTICE]" + OWN)):
        for reader in (turn_texts, stand_inputs):  # no actor is read from a wire whose notice cannot be cut
            with pytest.raises(NoticeFrameError):
                reader({"messages": [body["messages"][0], {"role": "user", "content": broken}]})


def test_a_paged_send_keeps_its_pages_out_and_the_turn_after_its_end_line():
    """A paged local send (``local_request_pages``): the notice's header opens the first message, each closed page is a
    message of its own and the turn's message holds the end line its first message named: the reader drops every page
    and keeps what follows the end line, the person's words and the host rows glued after them; a sibling's marker in
    the record never reaches the turn."""
    import hashlib

    from ouroboros.context_budget import bound_host_row
    from ouroboros.llm_messages import STABLE_HEAD_KEY
    from ouroboros.memory_view_parts import RoomLines, placed_pages

    lines = ["## This room", "", "### Open conversation since x", f"[a; User; row:1] {SIBLING}",
             "[b; Ouroboros; row:2] done", f"[c; User; row:3] {OWN} (it ends at [END SYSTEM NOTICE])", "",
             "### This room now", "open"]
    sink = RoomLines(lambda drawn, *how: drawn, {})
    for line in lines:
        sink.put(None, lambda line=line: [line], "room_row" if line.startswith("[") else "framing",
                 [{"person": "User" in line}], "whole")
    pages, room = {}, sink.text()
    placed_pages(pages, {**sink.pages, "at": 0}, [room], room)
    head = "Knowledge"
    system = {"role": "system", STABLE_PREFIX_BLOCKS_KEY: 1, "content": [
        {"type": "text", "text": "governance"},
        {"type": "text", "text": f"{head}\n\n{room}", STABLE_HEAD_KEY: {"chars": len(head), "pages": pages}}]}
    facts = bound_host_row("ouroboros_context_facts", "[CONTEXT_FACTS] round 1")
    own = "RW-ALPHA-9K: write the release note"
    messages, _moved, fact = project_local_system_prefix([system, {"role": "user", "content": own}, facts], layered=True)
    assert "pieces" in fact and fact["end"] == "[END SYSTEM NOTICE 2]" and len(messages) == 4
    assert hashlib.sha256(room.encode()).hexdigest() == pages["room_sha256"]
    assert turn_texts({"messages": messages}) == [own + "\n\n---\n\n" + facts["content"]]
    assert stand_inputs({"messages": messages}) == [("plain", own)]
    later = [*messages, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "[SYSTEM NOTICE continues: this room's record]\n\nmy own words"}]
    assert turn_texts({"messages": later})[-1].startswith("[SYSTEM NOTICE continues")  # once past the turn, rows stay whole


@pytest.mark.parametrize("own, other", [(0, 1), (1, 0)], ids=["alpha-call", "bravo-call"])
def test_the_scripted_stands_read_the_root_their_words_open_with(own, other, monkeypatch):
    """The room-work and batch4 stands find a root by the marker its words open with, whichever of the two roots they
    list first: the first listed name anywhere in the call read ALPHA for BRAVO's call that cites ALPHA's words."""
    from ouroboros.context import build_user_content
    from ouroboros.context_budget import PROGRAM_HISTORY_KIND, RETURN_FACTS_KIND, bound_host_row
    from ouroboros.memory_view_work import PROGRAM_HISTORY_HEAD
    from ouroboros.owner_hurry import HURRY_WORDS
    from ouroboros.project_naming import _NAMING_PROMPT
    from ouroboros.return_facts import HEADING
    from tests import _owner_controls_model as batch4
    from tests import _room_work_model as room

    stands = ((room.ScriptedModel(monkeypatch, holds=["RW-ALPHA-9K", "RW-BRAVO-9K"]), ["RW-ALPHA-9K", "RW-BRAVO-9K"],
               [room.TEXT[room.ALPHA], room.TEXT[room.BRAVO]]),
              (batch4._ScriptedModel(monkeypatch), ["ALPHA", "BRAVO"], [batch4._TEXT[batch4.ALPHA], batch4._TEXT[batch4.BRAVO]]))
    for model, names, texts in stands:
        original = {"role": "user", "content": texts[own]}
        earlier = {"role": "user", "content": texts[other]}
        answer = {"role": "assistant", "content": "OK"}
        citation = _source(texts[other] + TURN_SEPARATOR + _owner_marked_content(texts[other]), author="User")
        cited, _ = _wire([original, citation])
        assert model.marker(cited) == names[own], stand_inputs(cited)
        assert next(name for name in names if name in "\n".join(turn_texts(cited))) == names[0]  # the old reading
        wrapped = build_user_content({"text": texts[own], "metadata": {"objective_author": {"kind": "task", "task_id": "draft"}}})
        program = bound_host_row(PROGRAM_HISTORY_KIND, f"{PROGRAM_HISTORY_HEAD}\n{texts[other]}")
        facts = bound_host_row(RETURN_FACTS_KIND, f"{HEADING}\n{texts[other]}")
        joined, join_facts = alternating_turns([original, citation])
        assert join_facts["user_merges"] == 1
        shapes = [
            ([original], names[own]),
            ([earlier, answer, original, citation], names[own]),
            ([earlier, original], names[own]),
            ([earlier, answer, _live(texts[own]), citation], names[own]),
            ([earlier, answer, citation, _live([IMAGE, {"type": "text", "text": texts[own]}])], names[own]),
            ([original, answer, _live("go on"), {"role": "user", "content": HURRY_WORDS}], names[own]),
            ([original, program, answer, facts], names[own]),
            ([original, answer, {"role": "tool", "tool_call_id": "old", "content": texts[other]}], names[own]),
            ([original, answer, {"role": "user", "content": "unmarked separate turn"}, citation], "OTHER"),
            ([{"role": "user", "content": wrapped}], names[own]),
            ([{"role": "user", "content": _NAMING_PROMPT.format(request=texts[own])}, citation], "OTHER"),
            (joined, names[own]),
            ([{"role": "user", "content": "unmarked opening" + TURN_SEPARATOR + texts[own]}], "OTHER"),
        ]
        for index, (rows, expected) in enumerate(shapes):
            body, _ = _wire(rows)
            assert model.marker(body) == expected, (index, stand_inputs(body))


def test_batch4_continue_requires_the_successors_opening_not_a_quoted_work_order(monkeypatch):
    from ouroboros.owner_continue import work_order_text
    from tests import _owner_controls_model as batch4

    delta = batch4._TEXT[batch4.DELTA]
    order = work_order_text(batch4.DELTA, "interrupted", {"original": {"content": delta}})
    model = batch4._ScriptedModel(monkeypatch)
    body, _ = _wire([{"role": "user", "content": delta}, _source(order)])
    assert model.marker(body) == "DELTA"
    body, _ = _wire([{"role": "user", "content": order}])
    assert model.marker(body) == "SUCCESSOR"


def test_room_work_facts_show_the_unclassified_prompt_without_dumping_history(monkeypatch):
    from tests import _room_work_model as room

    model = room.ScriptedModel(monkeypatch, holds=["RW-ALPHA-9K", "RW-BRAVO-9K"])
    monkeypatch.setattr(room, "_reply", lambda *_: None)
    original = room.TEXT[room.ALPHA]
    newest = "An ordinary question longer than the old limit: " + "synthetic detail " * 6 + "EXACT TAIL."
    body, _ = _wire([{"role": "user", "content": original}, {"role": "assistant", "content": "OK"},
                     {"role": "user", "content": newest}, _source(room.TEXT[room.BRAVO])])
    raw = json.dumps({**body, "tools": [{"type": "function"}]}).encode()
    model.handle(SimpleNamespace(headers={"Content-Length": len(raw)}, rfile=io.BytesIO(raw)))
    assert model.calls == [("OTHER", True, {"inputs": [
        {"kind": "plain", "text": text, "chars": len(text), "clipped": False} for text in (original, newest)
    ], "omitted": 0})]

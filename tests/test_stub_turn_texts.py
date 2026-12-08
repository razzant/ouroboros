"""The loopback model stubs' turn reader (``tests.system_e2e.harness.turn_texts``) on the product's real local wire.

Every request here is built by the product's own projection (``project_local_system_prefix``, #4571), so the reader is
pinned to the frame the product sends, not to a copy of it: the host context notice is cut by that frame, and nothing
else the call carries is lost or invented.
"""

from __future__ import annotations

import pytest

from ouroboros.llm_messages import STABLE_PREFIX_BLOCKS_KEY, project_local_system_prefix
from tests.system_e2e.harness import NoticeFrameError, turn_texts

OWN = "[STAND-TURN] write the release note"
SIBLING = "live work SIBLING-9K: tidy the archive"


def _wire(rows, activity=f"Works at hand:\n- {SIBLING}\nRecent activity:\n- owner: {OWN}"):
    """The body a local route sends: the system message, then the notice opening the first user row."""
    system = {"role": "system", "content": [{"type": "text", "text": "governance"}, {"type": "text", "text": activity}],
              STABLE_PREFIX_BLOCKS_KEY: 1}
    messages, moved, fact = project_local_system_prefix([system, *rows])
    assert moved == 1 and fact is not None
    return {"messages": messages}, fact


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
        with pytest.raises(NoticeFrameError):
            turn_texts({"messages": [body["messages"][0], {"role": "user", "content": broken}]})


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
    messages, _moved, fact = project_local_system_prefix([system, {"role": "user", "content": OWN}, facts], layered=True)
    assert "pieces" in fact and fact["end"] == "[END SYSTEM NOTICE 2]" and len(messages) == 4
    assert hashlib.sha256(room.encode()).hexdigest() == pages["room_sha256"]
    assert turn_texts({"messages": messages}) == [OWN + "\n\n---\n\n" + facts["content"]]
    later = [*messages, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "[SYSTEM NOTICE continues: this room's record]\n\nmy own words"}]
    assert turn_texts({"messages": later})[-1].startswith("[SYSTEM NOTICE continues")  # once past the turn, rows stay whole

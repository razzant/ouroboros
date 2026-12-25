"""A local server's paged request (``local_request_pages``): the room's closed pages as user messages of their own, the
turn's changing rest last, the clock line joining it in the first round, the host's rows glued after the person's
words and never the owner's words; a reader joins C back by the insertion fact, never by text."""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import replace

import pytest

from ouroboros import local_model_checkpoints as checkpoints, local_model_server, send_clock as sc
from ouroboros.context_budget import (
    HOST_CONTEXT_KIND_KEY, OWNER_WORDS_KIND, PROGRAM_HISTORY_KIND, QUOTE_HANDLES_KIND, REPLY_CITATION_KIND,
    RETURN_FACTS_KIND, bound_host_row,
)
from ouroboros.llm_messages import (
    STABLE_HEAD_KEY, STABLE_PREFIX_BLOCKS_KEY, TURN_SEPARATOR, local_notice_head, project_local_system_prefix,
    project_wire_messages,
)
from ouroboros.local_request_pages import OPEN_LABEL, PAGE_HEAD, TURN_HEAD, notice_pieces, page_cuts
from ouroboros.memory_view_parts import RoomLines, placed_pages
from ouroboros.section_floor import room_pages
from tests.test_local_model_checkpoints import (  # noqa: F401 - fixture
    _cached, _fake_vendor_handler, _text as _reply_text, stand_in,
)

HEAD = "## Overview\nhead text"
DYNAMIC = "## Runtime context\nround facts"
LINES = [
    "## This room (Main [chat_id=1]) — head 0",
    "",
    "### Open conversation since 2026-12-06 00:05Z (verbatim: people and my replies)",
    "[t1; Ouroboros (task a); row:1] Setup complete.\n  Second line.",
    "[t2; User [source=web]; row:2] Привет! The record quotes [END SYSTEM NOTICE] here.",
    "[t3; Ouroboros (task b); row:3] Привет!\n  [Reply to You row:2 (message): Привет!]",
    "[t4; User [source=web]; row:4] Сколько будет 17×23?",
]
TAIL = ["", "### Task facts of this conversation (host)", "[t5; host; task b] Done.", "", "### This room now",
        "open …; people 2, mine 2"]
SAID = "Сколько будет 17×23?"


def _room(*extra):
    """The room text and its pages as ``memory_view.render_room`` records them: a page ends after each person's row."""
    lines = [*LINES, *extra, *TAIL]
    sink, persons = RoomLines(lambda drawn, *how: drawn, {}), {4, 6}
    for number, line in enumerate(lines):
        kind = "room_row" if 3 <= number < len(LINES) + len(extra) else "framing"
        sink.put(None, lambda line=line: [line], kind, [{"person": number in persons}], "whole")
    pages, body = {}, sink.text()
    return placed_pages(pages, {**sink.pages, "at": 0}, [body], body), pages


def _system(room, pages, head=HEAD):
    changing = "\n\n".join(part for part in (head, room, DYNAMIC) if part)
    declared = {"chars": len(head), **({"pages": pages} if pages else {})} if head else None
    tail = {"type": "text", "text": changing, **({STABLE_HEAD_KEY: declared} if declared else {})}
    return {"role": "system", STABLE_PREFIX_BLOCKS_KEY: 2,
            "content": [{"type": "text", "text": "A governance"}, {"type": "text", "text": "B identity"}, tail]}


MANIFEST = bound_host_row("capability_notice", "[SYSTEM NOTICE]\n[CAPABILITY_OMISSION_MANIFEST]\n- tools: x")
HANDLES = bound_host_row(QUOTE_HANDLES_KIND, "[Host fact: owner_quote_handles held by this turn]\n[\"row:4\"]")
FACTS = bound_host_row("ouroboros_context_facts", "[CONTEXT_FACTS] round 1")
OWNER = {"role": "user", HOST_CONTEXT_KIND_KEY: OWNER_WORDS_KIND, "content": "[Message from my human]: one more thing"}


def _text(content):
    return content if isinstance(content, str) else "".join(part["text"] for part in content)


def _c(messages):
    return messages[0]["content"][-1]["text"]


def test_a_page_closes_after_a_persons_own_row_and_never_inside_a_range_or_a_gist():
    """A page ends right after the last line a person's row drew as a row of its own; a range (F7a) or a work's gist
    that groups a person's row closes none, nor does an unattributed row, nor a row whose form drew no line."""
    sink = RoomLines(lambda drawn, *how: drawn, {})
    sink.put(None, lambda: ["## This room"], "framing")
    sink.put(None, lambda: ["[a; User] one"], "room_row", [{"person": True}], "whole")
    sink.put(None, lambda: ["[b; Ouroboros] two\n  continued"], "room_row", [{"person": False}], "whole")
    sink.put(None, lambda: ["[rows 3..5: 3 rows]"], "room_rows", [{"person": True}] * 3, "count")
    sink.put(None, lambda: ["[work gist]"], "work", [{"person": True}], "gist")
    sink.put(None, lambda: [], "room_row", [{"person": True}], "whole")  # a program body moved to data: no line
    sink.put(None, lambda: ["[c; GitHub event]"], "room_row", [{"kind": "human", "person": False}], "whole")
    sink.put(None, lambda: ["### Task facts"], "task_facts", [{"person": True}], "whole")
    text = sink.text()
    assert sink.pages == {"ends": [text.index("one") + 3], "lane_end": text.index("[c; GitHub event]") + 17}
    assert all(text[end] == "\n" for end in (*sink.pages["ends"], sink.pages["lane_end"]))
    quiet = RoomLines(lambda drawn, *how: drawn, {})
    quiet.put(None, lambda: ["[b; Ouroboros] only mine"], "room_row", [{"person": False}], "whole")
    assert quiet.text() and quiet.pages == {}  # no closed page, no record


def test_the_rooms_pages_are_placed_in_the_rendered_text_and_checked_before_use():
    """``render_room`` joins its parts by a blank line: the room's pages move by the parts before it, and the head
    declares them only for the room they were taken from (a handbook's note may follow it)."""
    room, pages = _room()
    found, inner = {}, RoomLines(lambda drawn, *how: drawn, {})
    for line in [*LINES[:5], *TAIL]:
        inner.put(None, lambda line=line: [line], "room_row", [{"person": "User" in line}], "whole")
    body = inner.text()
    text = placed_pages(found, {**inner.pages, "at": 2}, ["owner words", "", body], "owner words\n\n" + body)
    assert found["ends"] == [len("owner words\n\n") + end for end in inner.pages["ends"]]
    assert found["room_sha256"] == hashlib.sha256(text.encode()).hexdigest() and found["room_chars"] == len(text)
    assert room_pages(room, pages) == pages and room_pages(room + "\n\nThe handbook's note.", pages) == pages
    assert room_pages(room.replace("17×23", "17x23"), pages) is None and room_pages(room, {**pages, "ends": []}) is None


def test_the_paged_form_cuts_c_at_the_closed_pages_and_keeps_one_end_line():
    """Each closed page is a user message of its own after the first, which opens with the notice's header; the
    turn's message last holds the rest of C, the one end line, the person's words and the host rows glued after
    them. C comes back byte for byte from the pieces the fact names; a quoted end line takes a numbered one."""
    room, pages = _room()
    messages = [_system(room, pages), {"role": "user", "content": SAID}, MANIFEST, HANDLES, FACTS]
    paged, moved, notice = project_local_system_prefix(copy.deepcopy(messages), layered=True)
    assert moved == 1 and [row["role"] for row in paged] == ["system", "user", "user", "user"]
    end = notice["end"]
    assert end == "[END SYSTEM NOTICE 2]" and paged[0]["content"][-1]["text"] == HEAD
    first, page, last = (row["content"] for row in paged[1:])
    assert first.startswith(local_notice_head(end) + LINES[0]) and first.endswith(LINES[4])
    assert page == PAGE_HEAD + "\n".join(LINES[5:7]) and last.startswith(TURN_HEAD + "\n### Task facts")
    assert sum(text.count(end) for text in (first, page, last)) == 2  # the header names it, the turn's message ends with it
    assert last.count("\n" + end + "\n\n" + SAID + TURN_SEPARATOR) == 1
    assert last.endswith(TURN_SEPARATOR.join((MANIFEST["content"], HANDLES["content"], FACTS["content"])))
    found = notice_pieces(paged, notice)
    assert HEAD + "\n\n" + "\n".join(paged[i]["content"][a:b] for i, a, b in found["pieces"]) == _c(messages)
    assert [last[a:b] for a, b in found["glued"]] == [SAID, MANIFEST["content"], HANDLES["content"], FACTS["content"]]
    assert notice["joined_tail"] is True and notice["message"] == 3 and found["task"] == (3, notice["glued"][0][0])


def test_without_layered_the_projection_is_the_one_notice_it_was():
    room, pages = _room()
    messages = [_system(room, pages), {"role": "user", "content": SAID}, MANIFEST]
    rows, moved, notice = project_local_system_prefix(copy.deepcopy(messages))
    plain, _moved, plain_notice = project_local_system_prefix(copy.deepcopy([_system(room, None), *messages[1:]]))
    assert rows == plain and notice == plain_notice and "pieces" not in notice
    assert [row["role"] for row in rows] == ["system", "user", "user"] and rows[2] == MANIFEST


@pytest.mark.parametrize("stop", [OWNER, bound_host_row(REPLY_CITATION_KIND, "[Full source from X at row:9]\nwords"),
                                  {"role": "user", "content": "[Place: Kate] a peer's words, untyped"},
                                  bound_host_row(PROGRAM_HISTORY_KIND, "[Program history]\nan agent's body"),
                                  bound_host_row(RETURN_FACTS_KIND, "[Host fact] a returned work"),
                                  {"role": "user", "content": [{"type": "text", "text": "a list"}]},
                                  {**MANIFEST, "name": "peer"}, {**MANIFEST, "content": "a manifest an old merge grew"}])
def test_only_host_rows_are_glued_and_any_other_row_keeps_its_place(stop):
    """Only the host's own typed state rows are glued: the owner's or a principal's words, a cited source, an untyped
    row (a place's or a peer's words come so), program history, a returned work's facts, a list or a named row stops
    the glue: it and every row after it stay where they were, verbatim, and the clock line will not join the turn's
    message."""
    room, pages = _room()
    messages = [_system(room, pages), {"role": "user", "content": SAID}, MANIFEST, copy.deepcopy(stop), HANDLES]
    paged, _moved, notice = project_local_system_prefix(copy.deepcopy(messages), layered=True)
    assert paged[-2] == stop and paged[-1] == HANDLES and notice["joined_tail"] is False
    assert paged[-3]["content"].endswith(SAID + TURN_SEPARATOR + MANIFEST["content"])


def test_round_two_repeats_the_turns_message_and_round_three_round_two(monkeypatch):
    """The first round's clock line joins the turn's message as the next request's projection glues its kept row;
    from the second round on the line is a row of its own, as before."""
    room, pages = _room()
    clock = sc.MainSendClock(sc.SendClockPolicy("UTC"))
    canonical = [_system(room, pages), {"role": "user", "content": SAID}, MANIFEST, FACTS]
    call = {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}
    with clock.bound():
        one, _moved, notice = project_local_system_prefix(copy.deepcopy(canonical), layered=True)
        sent_one = sc.stamp_clock_note({"messages": one}, joined=sc.joined_tail_layout(
            {"wire_layout": {"notice": notice}}), fresh_source=True)["messages"]
        assert sent_one[-1]["content"].endswith(TURN_SEPARATOR + clock.notes[0]) and len(sent_one) == len(one)
        assert sc.split_clock_note({"messages": sent_one}, joined=True) == (clock.notes[0], {"messages": one})
        second = [*canonical, bound_host_row(sc.CLOCK_ROW_NAME, clock.notes[0]), call,
                  {"role": "tool", "tool_call_id": "c1", "content": "ok"}]
        two, _moved, notice_two = project_local_system_prefix(copy.deepcopy(second), layered=True)
        assert two[:len(sent_one)] == sent_one and notice_two["joined_tail"] is False
        sent_two = sc.stamp_clock_note({"messages": two}, joined=sc.joined_tail_layout(
            {"wire_layout": {"notice": notice_two}}), fresh_source=True)["messages"]
        assert sent_two[-1] == {"role": "user", "content": clock.notes[1]}
        third = [*second, bound_host_row(sc.CLOCK_ROW_NAME, clock.notes[1]), call,
                 {"role": "tool", "tool_call_id": "c1", "content": "ok"}]
        three = project_local_system_prefix(copy.deepcopy(third), layered=True)[0]
        assert project_wire_messages(three)[:len(sent_two)] == project_wire_messages(sent_two)  # as sent


@pytest.mark.parametrize("content", ["U", [{"type": "text", "text": "U", "cache_control": {"type": "ephemeral"}}]])
def test_the_line_ends_the_turns_text_as_a_sealed_copy_carries_it(content):
    """A sealed copy sends the turn's message as one text block: the line ends that block's text, so the next
    round's projection of the kept row reads the same; a retry takes the same line out and puts a new one in."""
    clock = sc.MainSendClock(sc.SendClockPolicy("UTC"))
    payload = {"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": copy.deepcopy(content)}]}
    with clock.bound():
        stamped = sc.stamp_clock_note(payload, joined=True, fresh_source=True)
        assert _text(stamped["messages"][-1]["content"]) == "U" + TURN_SEPARATOR + clock.notes[0]
        assert sc.split_clock_note(stamped, joined=True) == (clock.notes[0], payload)
        again = sc.stamp_clock_note(stamped, joined=True)  # a retry replaces its pending line, never stacks it
        assert _text(again["messages"][-1]["content"]).count(sc.CLOCK_NOTE_PREFIX) == 1
        twin = sc.stamp_clock_note(payload, joined=True, same_line_as=again)
        assert twin == again and sc.split_clock_note(again, joined=False)[0] is None


def test_a_line_after_an_image_is_a_row_of_its_own():
    clock = sc.MainSendClock(sc.SendClockPolicy("UTC"))
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,QQ=="}}
    payload = {"messages": [{"role": "user", "content": [{"type": "text", "text": "look"}, image]}]}
    with clock.bound():
        stamped = sc.stamp_clock_note(payload, joined=True, fresh_source=True)
        assert stamped["messages"][-1] == {"role": "user", "content": clock.notes[0]}
        assert sc.split_clock_note(stamped, joined=True)[1] == payload


def test_pages_that_no_longer_describe_c_take_the_one_notice():
    """A changed room, an end that is not at a newline, missing pages or the person's words in parts: one notice."""
    room, pages = _room()
    cases = [_system(room.replace("Setup", "Start"), pages), _system(room, {**pages, "ends": [pages["ends"][0] + 1]}),
             _system(room, None), _system(room, {**pages, "lane_end": len(room)})]
    for system in cases:
        _rows, _moved, notice = project_local_system_prefix([system, {"role": "user", "content": SAID}], layered=True)
        assert "pieces" not in notice
    parts = [{"type": "text", "text": SAID}]
    _rows, _moved, notice = project_local_system_prefix([_system(room, pages), {"role": "user", "content": parts}],
                                                        layered=True)
    assert "pieces" not in notice
    assert page_cuts("x" * len(room), pages) is None


def test_rows_after_the_last_page_go_under_a_label_in_the_turns_message():
    room, pages = _room("[t5; Ouroboros (task c); row:5] A reply nobody answered yet.")
    paged, _moved, notice = project_local_system_prefix([_system(room, pages), {"role": "user", "content": SAID}],
                                                        layered=True)
    assert paged[-1]["content"].startswith(TURN_HEAD + OPEN_LABEL + "[t5; Ouroboros (task c); row:5]")
    found = notice_pieces(paged, notice)
    assert HEAD + "\n\n" + "\n".join(paged[i]["content"][a:b] for i, a, b in found["pieces"]) == _c(
        [_system(room, pages)])


def _lanes(canonical):
    """What every local lane sends for ``canonical``: the paged projection, the person's own server on /v1, native
    Ollama and the built-in model, each with the insertion fact its sender stamped."""
    from ouroboros.llm import LLMClient
    from ouroboros.llm_ollama_wire import native_messages
    from ouroboros.llm_openai_compatible import project_route_system

    local, _moved, notice = project_local_system_prefix(copy.deepcopy(canonical), layered=True)
    routed = {"provider": "openai-compatible", "base_url": "http://127.0.0.1:8080/v1"}
    v1 = project_route_system(routed, copy.deepcopy(canonical), layered=True)
    client = LLMClient.__new__(LLMClient)
    target, built = client._build_local_candidate(copy.deepcopy(canonical), None, 512, "auto", paged=True)
    assert built["extra_body"][local_model_server.TURN_START_FIELD] == notice["message"]
    counted = client._build_local_candidate(copy.deepcopy(canonical), None, 512, "auto")[0]  # a count: the one notice
    assert "pieces" not in counted["wire_layout"]["notice"]
    return {"blocks": (local, notice, None), "/v1": (v1, routed["wire_layout"]["notice"],
                                                     routed["wire_layout"]["system_spans"]),
            "Ollama": (native_messages(local, notice=notice), notice, None),
            "built-in": (built["messages"], target["wire_layout"]["notice"], None)}


def test_the_assembly_trace_locates_c_across_the_pages_on_every_lane():
    from ouroboros.context_assembly_trace import layout_witnesses, located_text, prepared_inventory, verified_layout
    from ouroboros.context_fit import ContextCore, _governance_blocks
    from ouroboros.section_floor import HostSection, _system_blocks

    room, pages = _room()
    core = ContextCore(base_prompt="Guide", bible_md="Constitution", body_map="Map text", development_md="Handbook",
                       semi_stable_text="", dynamic_text="", user_content_json="null", development_required=True,
                       semi_stable_sections=(HostSection("identity", "Identity text"),),
                       dynamic_head_sections=(HostSection("knowledge_index", "Knowledge"),),
                       dynamic_sections=(HostSection("recent_tools", "Tools ran"),))
    governance = _governance_blocks(None, core, mode="max")
    layout = []
    blocks = _system_blocks(core, governance, "Story", room, "max", pages=pages, trace=lambda live: layout.extend(
        layout_witnesses(core, governance, {}, (), live, story_whole=True, room_pieces=[])))
    assert blocks[-1][STABLE_HEAD_KEY]["pages"] == pages
    canonical = [{"role": "system", "content": blocks, STABLE_PREFIX_BLOCKS_KEY: len(blocks) - 1},
                 {"role": "user", "content": SAID}]
    for lane, (messages, fact, spans) in _lanes(canonical).items():
        candidate = {"messages": messages}
        found = verified_layout(candidate, layout, notice=fact, spans=spans)
        assert found[-1]["status"] == "located" and len(found[-1]["continued_pieces"]) == 3, (lane, found[-1])
        assert located_text(candidate, found[-1]) == blocks[-1]["text"], lane
        assert verified_layout(candidate, layout, spans=spans)[-1]["status"] == "position_unverified", lane
        assert prepared_inventory(candidate, found)["fields"][0]["items_with_origin"] >= 4, lane


def test_the_turns_words_and_its_glued_rows_are_found_in_its_message():
    from types import SimpleNamespace

    from ouroboros.context_assembly_trace import bind_contribution_input, note_contribution, verified_contributions
    from ouroboros.physical_attempt_context import PhysicalAttemptContext

    room, pages = _room()
    task, facts = {"role": "user", "content": SAID}, copy.deepcopy(FACTS)
    canonical = [_system(room, pages), task, facts]
    slot = SimpleNamespace()
    note_contribution(slot, task, "attachment_manifest", form="opening_input", observation={"manifest_items": 1})
    fit = PhysicalAttemptContext("owner_max", "max", "cold_estimate", "", "", None, None, False, False)
    fit = bind_contribution_input(fit, {"messages": canonical}, canonical, slot)
    for lane, (messages, fact, _spans) in _lanes(canonical).items():
        entries = verified_contributions({"messages": messages}, fit.contribution_input, notice=fact)["entries"]
        note = next(row for row in entries if row["family"] == "attachment_manifest")
        assert (note["status"], note.get("path")) == ("carrier_located", f"$.messages[{fact['message']}]"), lane


def test_a_strict_route_and_a_go_template_take_the_one_notice_decided_before_the_copy(monkeypatch):
    from ouroboros import llm_ollama_wire, local_role_order
    from ouroboros.local_request_pages import paged_route_system

    room, pages = _room()
    canonical = [_system(room, pages), {"role": "user", "content": SAID}, MANIFEST]
    target = {"provider": "openai-compatible", "base_url": "http://127.0.0.1:8080/v1"}
    paged = paged_route_system(target, copy.deepcopy(canonical), None, 512)
    assert "pieces" in target["wire_layout"]["notice"] and len(paged) == 4
    monkeypatch.setattr(local_role_order, "alternating_route", lambda *_a: True)
    one = paged_route_system(target, copy.deepcopy(canonical), None, 512)
    assert "pieces" not in target["wire_layout"]["notice"] and len(one) == 3
    monkeypatch.undo()
    go = {"provider": "openai-compatible", "ollama_record": {"template_source": "ollama_go"}}
    llm_ollama_wire.native_copy(go, copy.deepcopy(canonical), paged=True)
    assert "pieces" not in go["wire_layout"]["notice"]
    gguf = {"provider": "openai-compatible", "ollama_record": {"template_source": llm_ollama_wire.GGUF_TEMPLATE}}
    llm_ollama_wire.native_copy(gguf, copy.deepcopy(canonical), paged=True)
    assert "pieces" in gguf["wire_layout"]["notice"]


@pytest.mark.parametrize("window,kept", [(200_000, True), (12_000, False)])
def test_the_frames_take_room_above_the_replys_floor_never_the_floor(window, kept):
    """The paged copy is sent only while the admission's own check passes it: the window less the reply's reserve at
    its floor holds its input, with no estimate slack. The fit priced the one notice, so no frame was paid by memory."""
    from ouroboros import usage_accounting as ua
    from ouroboros.llm_attempt import pages_fit

    nano = ua.PhysicalAttemptContext(profile="owner_nano", rendered_mode="nano", measurement_basis="cold_estimate",
                                     route_fp="local", round_id="x:round:1", target_total_tokens=85_000,
                                     capacity_total_tokens=window, context_target_miss=False, automatic_pass_used=False)
    payload = {"messages": [{"role": "user", "content": "word " * 9_000}], "max_tokens": 4_096}  # ~11k tokens
    with ua.bind_physical_attempt_context(nano):
        assert pages_fit({"provider": "openai-compatible"}, payload) is kept
    assert pages_fit({"provider": "openai-compatible"}, payload) is True  # no window known: nothing to price


@pytest.mark.parametrize("body,start", [({"ouroboros_turn_start": 3}, 3), ({"extra_body": {"ouroboros_turn_start": 2}}, 2),
                                        ({"ouroboros_turn_start": 1}, None), ({"ouroboros_turn_start": "3"}, None),
                                        ({"ouroboros_turn_start": True}, None), ({}, None), ("not a body", None)])
def test_the_built_in_server_reads_the_senders_turn_start(body, start):
    assert local_model_server.turn_start(body) == start


def test_a_paged_turn_leaves_its_last_message_s_start_for_the_next_turn(stand_in):  # noqa: F811 - the fixture
    """With its sender's turn start the built-in model saves ``T`` where the turn's last message starts; the next
    turn, one page longer, restores it and reads only the new page and the rest. A request without one has no ``T``."""
    stand = stand_in
    system = {"role": "system", "content": "You are the built-in model. " * 4}
    turn = lambda *pages, last: [system, *({"role": "user", "content": p} for p in pages),
                                 {"role": "user", "content": last}]
    def chat(llama, messages, start=None):  # the stand-in's own chat, the sender's turn start bound beside
        llama.formatter, llama._chat_handlers = stand.formatter, {"fixture": _fake_vendor_handler(
            local_model_server.formatter_with_request_arguments(stand.formatter))}
        with local_model_server._bound_template_arguments({}, start):
            return llama.create_chat_completion(messages=messages)

    model = stand.Llama()
    chat(model, turn("page one", last="rest one"), 2)
    cache = getattr(model, checkpoints._CACHE_ATTRIBUTE)
    assert cache.valid_slots().keys() == {"H0", "G", "T"} and cache.slots["T"].n_tokens > cache.slots["H0"].n_tokens
    kept = cache.slots["T"].n_tokens
    reply = chat(model, turn("page one", "page two", last="rest two"), 3)
    assert cache.last["reason"] == "slot:T" and _cached(reply) == kept
    assert _reply_text(reply) == _reply_text(chat(stand.Llama(), turn("page one", "page two", last="rest two")))
    plain = stand.Llama()
    chat(plain, turn("page one", last="rest one"))
    assert getattr(plain, checkpoints._CACHE_ATTRIBUTE).valid_slots().keys() == {"H0", "G"}


def test_a_strict_route_and_a_size_recovery_retry_take_no_pages_and_a_single_send_keeps_its_form():
    """A strict template known before the copy and a size recovery's retry (an automatic pass: the one notice first,
    before any memory is changed) each take the one notice; a single send (a timeout's repeat of a paged copy among
    them, which must be that very copy) takes the form the same gates give."""
    from ouroboros import transport_custody, usage_accounting as ua
    from ouroboros.local_request_pages import pages_allowed

    assert pages_allowed(False) and not pages_allowed(True)
    with transport_custody.single_physical_send(lambda _reservation: None):
        assert transport_custody.single_physical_send_active() and pages_allowed(False)
    retry = ua.PhysicalAttemptContext(profile="owner_nano", rendered_mode="nano", measurement_basis="cold_estimate",
                                      route_fp="local", round_id="x:round:1", target_total_tokens=85_000,
                                      capacity_total_tokens=80_000, context_target_miss=False, automatic_pass_used=True)
    with ua.bind_physical_attempt_context(retry):
        assert not pages_allowed(False)


def test_a_refused_paged_copy_is_retried_as_its_one_notice_first():
    from types import SimpleNamespace

    from ouroboros.local_request_pages import ONE_NOTICE_STEP, note_paged, paged_capture
    from ouroboros.loop_model_call import _strict_context_shrink_predicate

    from ouroboros.context_anchor import retry_smaller

    note_paged("a" * 64)
    assert paged_capture(SimpleNamespace(candidate_raw_sha256="a" * 64)) and ONE_NOTICE_STEP == "one_notice"
    assert not paged_capture(SimpleNamespace(candidate_raw_sha256="b" * 64)) and not paged_capture(SimpleNamespace())
    # Its one notice may be the larger in bytes (the host rows leave the turn's message): still its smaller copy in
    # size recovery's own comparison; any other (an exhausted reply's, on any server) goes by bytes (Astra pc2-r4).
    note_paged("c" * 64)
    failed = SimpleNamespace(candidate_raw_sha256="c" * 64, candidate_context_size_bytes=190_114)
    single = SimpleNamespace(candidate_context_size_bytes=190_169, sealed_layout={"local_notice": {"message": 1}})
    paged = SimpleNamespace(candidate_context_size_bytes=190_169, sealed_layout={"local_notice": {"pieces": []}})
    assert retry_smaller(failed, single, one_notice=True) and not retry_smaller(failed, paged, one_notice=True)
    assert not retry_smaller(failed, single)
    unpaged = SimpleNamespace(candidate_raw_sha256="b" * 64, candidate_context_size_bytes=190_114)
    assert not retry_smaller(unpaged, single, one_notice=True)
    # Whatever step comes first: a refused reply barely above the reserve resent at it (#4392) is that same view's one
    # notice, its host rows growing it more bytes than the reply shrank in tokens; output recovery still goes by bytes.
    sent = dict(candidate_measurement_kind="canonical_json_v1", provider="local", model="m",
                physical_context=SimpleNamespace(round_id="x:round:1"))
    refused = SimpleNamespace(**sent, max_completion_tokens=65_537, candidate_raw_sha256="c" * 64,
                              candidate_context_size_bytes=1_053)
    retry = SimpleNamespace(**sent, max_completion_tokens=65_512, candidate_raw_sha256="d" * 64,
                            candidate_context_size_bytes=1_108, sealed_layout={"local_notice": {"message": 1}})
    assert _strict_context_shrink_predicate(refused)(retry)
    assert not _strict_context_shrink_predicate(refused, same_round=False)(retry)


def test_a_paged_copys_other_form_is_its_one_notices_alternating_copy():
    """What a strict template is sent after refusing a paged copy, and the digest the forced final admits beside it,
    is the alternating copy of the one notice of the same source, not the pages folded into one turn; the sender's
    turn start goes with the pages."""
    from ouroboros.llm_messages import alternating_turns

    room, pages = _room()
    canonical = [_system(room, pages), {"role": "user", "content": SAID}, MANIFEST, HANDLES, FACTS]
    paged, _moved, notice = project_local_system_prefix(copy.deepcopy(canonical), layered=True)
    single, _moved, single_notice = project_local_system_prefix(copy.deepcopy(canonical))
    target = {"provider": "local", "wire_layout": {"notice": notice}}
    payload = {"model": "local-model", "messages": project_wire_messages(paged),
               "extra_body": {local_model_server.TURN_START_FIELD: notice["message"]}}
    other = sc.alternating_form(payload, target)
    assert other["messages"] == alternating_turns(project_wire_messages(single))[0] and "extra_body" not in other
    with_effort = {**payload, "extra_body": {**payload["extra_body"], "chat_template_kwargs": {"enable_thinking": True}}}
    assert sc.alternating_form(with_effort, target)["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}}


def _nano(window):
    from ouroboros import usage_accounting as ua

    return ua.PhysicalAttemptContext(profile="owner_nano", rendered_mode="nano", measurement_basis="cold_estimate",
                                     route_fp="local", round_id="x:round:1", target_total_tokens=85_000,
                                     capacity_total_tokens=window, context_target_miss=False, automatic_pass_used=False)


def test_a_paged_copy_gets_the_reply_its_one_notice_gets_and_never_less():
    """The frames take nothing from the reply: a paged copy is sized as its one notice (the estimate's slack holds
    them above the floor), and on an exact count, which has no slack, it goes only while the whole ceiling fits beside
    it; else the typed overflow its sender answers with the one notice."""
    from ouroboros import usage_accounting as ua
    from ouroboros.context_budget import LocalContextTooLargeError
    from ouroboros.llm_attempt import bound_reply_allowance

    room, pages = _room()
    canonical = [_system(room, pages), {"role": "user", "content": SAID}, MANIFEST, HANDLES, FACTS]
    copies = {}
    for layered in (True, False):
        rows, _moved, notice = project_local_system_prefix(copy.deepcopy(canonical), layered=layered)
        copies[layered] = ({"provider": "openai-compatible", "wire_layout": {"notice": notice}},
                           {"model": "m", "messages": project_wire_messages(rows), "max_tokens": 65_536})
    with ua.bind_physical_attempt_context(_nano(20_000)):  # above the floor and below the ceiling: the window decides
        paged, single = (bound_reply_allowance(*copies[layered])["max_tokens"] for layered in (True, False))
    assert 8_192 < paged == single < 65_536
    target, payload = copies[True]
    for window, fits, mode in ((80_000, True, "nano"), (30_000, False, "nano"), (80_000, True, "max"),
                               (30_000, False, "max")):  # the built-in model counts exactly: no slack to spend
        measured = {"supported": True, "input_is_exact": True, "input_tokens": 12_000, "context_window": window,
                    "native_input_sha256": local_model_server.input_fingerprint({**payload, "max_tokens": 20_000})}
        built_in = {**target, "provider": "local", "local_input_measurement": measured}
        with ua.bind_physical_attempt_context(replace(_nano(window), rendered_mode=mode)):
            if fits:
                assert bound_reply_allowance(built_in, {**payload, "max_tokens": 20_000})["max_tokens"] == 20_000
            else:
                with pytest.raises(LocalContextTooLargeError):
                    bound_reply_allowance(built_in, {**payload, "max_tokens": 20_000})


def test_raised_projected_reply_prices_one_notice_but_admits_the_whole_copy(monkeypatch):
    from ouroboros import context_fit, llm_attempt as attempts, response_limits, usage_accounting as ua
    from ouroboros.request_wire_recovery import request_wire_call_scope
    from tests._context_fit_fixtures import _proven

    def count(payload, _fallback):
        return 98_330 if any("[SYSTEM NOTICE continues" in row["content"] for row in payload["messages"]) else 98_300

    monkeypatch.setattr(context_fit, "bounded_prompt_tokens_for_payload", count)
    monkeypatch.setattr(response_limits, "response_limit_for_target", lambda _target: response_limits.ResponseLimit(
        262_144, "asserted", "owner_ack"))
    room, pages = _room()
    canonical = [_system(room, pages), {"role": "user", "content": SAID}, MANIFEST]
    final = []
    for layered in (False, True):
        rows, _, notice = project_local_system_prefix(copy.deepcopy(canonical), layered=layered)
        target = {"provider": "openai-compatible", "keyless": True, "base_url": "http://127.0.0.1:8080/v1",
                  "resolved_model": "m", "wire_layout": {"notice": notice}}
        body = {"model": "m", "messages": project_wire_messages(rows), "max_tokens": 262_144}
        ctx = _proven(262_144, window_observation_fp=attempts.recipient_scope(target))
        with ua.bind_physical_attempt_context(ctx), request_wire_call_scope():
            candidate = attempts._finalized_physical_candidate(target, body, "chat.completions")
            request = attempts._attempt_request(target, candidate)
        assert candidate["messages"] == body["messages"]
        assert request.prompt_tokens_bounded_estimate == (98_330 if layered else 98_300)
        final.append(request.max_completion_tokens)
    assert final == [131_076, 131_076]  # paged framing alone would have taken 30 reply tokens


def test_a_page_never_ends_behind_blank_text_a_template_would_trim():
    """A template trims each message's text: a person's row ending in spaces keeps them only inside a message, so no
    page ends there; the page runs on to the next end."""
    for first, kept in (("[t1; User; row:1] one", 2), ("[t1; User; row:1] one  ", 1)):
        body = "\n".join(("### Open conversation", first, "[t2; User; row:2] two", "open tail"))
        ends = [body.index("\n", body.index("one")), body.index("\n", body.index("two"))]
        pages = {"room_chars": len(body), "room_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
                 "ends": ends, "lane_end": ends[-1]}
        ranges, _open = page_cuts(body, pages)
        assert len(ranges) == kept + 1 and ranges[-2][1] == ends[-1] and all(
            not body[stop - 1].isspace() for _start, stop in ranges[:-1])


def test_the_held_quote_handles_stand_in_a_bound_row_no_words_join(monkeypatch):
    """The handles row is its own row bound to its text even after an unsent untyped tail, and no later words join it:
    the paged form may glue it, a fold keeps the newest whole beside my human's words, and a cut spends it last, with
    those words."""
    from types import SimpleNamespace

    from ouroboros import loop_messages, transcript_prefix
    from ouroboros.context_budget import host_row_intact, owner_context_rows
    from ouroboros.context_renewal import _cut_tier
    from ouroboros.local_request_pages import gluable

    monkeypatch.setattr(transcript_prefix, "unsent_in_previous_send", lambda _slot, _row: True)
    rows = [{"role": "user", "content": "a peer's words"}]
    loop_messages._append_or_merge_user_message(rows, HANDLES["content"], slot=SimpleNamespace(),
                                                kind=QUOTE_HANDLES_KIND, bound=True)
    loop_messages._append_or_merge_user_message(rows, "later words", slot=SimpleNamespace())
    assert rows == [{"role": "user", "content": "a peer's words"}, HANDLES, {"role": "user", "content": "later words"}]
    assert gluable(rows[1]) and host_row_intact(rows[1]) and owner_context_rows(rows) == {1}
    assert _cut_tier(rows, [1], set()) == 5


def test_a_views_price_leaves_out_its_pages_declaration():
    from ouroboros.section_floor import visible_json_chars

    room, pages = _room()
    declared, plain = (json.dumps(_system(room, page)["content"], ensure_ascii=False, sort_keys=True)
                       for page in (pages, None))
    assert len(declared) > len(plain) and visible_json_chars(declared) == len(plain) == visible_json_chars(plain)


def test_a_paged_copy_its_exact_count_finds_short_is_counted_again_as_its_one_notice(monkeypatch):
    """The built-in model chooses the form by its estimate before counting; a cold estimate can let through a paged
    copy whose exact count leaves the reply less than its ceiling. Its sender then counts the one notice in the same
    slot and sends that, its reply whole: no frame takes reply room, and a refusal's facts would carry no frame."""
    from ouroboros import usage_accounting as ua
    from ouroboros.llm import LLMClient
    from tests.test_context_local_density import _exact, _instance

    counted = []

    def tokens(payload):
        counted.append(any("[SYSTEM NOTICE continues" in json.dumps(row.get("content"), ensure_ascii=False)
                           for row in payload["messages"]))
        return 70_000 if counted[-1] else 55_000  # the paged copy leaves 10 000 of a 20 000 ceiling; the one notice all

    _instance(monkeypatch, _exact(tokens, window=80_000), window=80_000)
    room, pages = _room()
    canonical = [_system(room, pages), {"role": "user", "content": SAID}, MANIFEST, HANDLES, FACTS]
    with ua.bind_physical_attempt_context(_nano(80_000)):
        target, candidate = LLMClient()._prepared_local_candidate(
            copy.deepcopy(canonical), None, 65_536, "auto", None, "", held=True, base_url="http://127.0.0.1:1/v1",
            paged=True)
    assert counted == [True, False] and "pieces" not in target["wire_layout"]["notice"]
    assert candidate["max_tokens"] == 20_000 and local_model_server.TURN_START_FIELD not in json.dumps(candidate)


def test_the_built_in_models_pages_are_checked_against_the_reply_its_route_would_send(monkeypatch):
    """Before its count the built-in model's paged copy is checked with the whole reply ceiling its send would carry,
    its route's own reply limit applied: a copy that fits beside a 4 096-token reply is not taken for one that a
    20 000-token default would not fit."""
    from ouroboros import response_limits, usage_accounting as ua
    from ouroboros.llm_attempt import pages_fit

    payload = {"messages": [{"role": "user", "content": "word " * 50_000}], "max_tokens": 20_000}  # ~62k tokens
    with ua.bind_physical_attempt_context(_nano(80_000)):
        assert not pages_fit({"provider": "local"}, payload, whole=True)
        limit = response_limits.ResponseLimit(max_output_tokens=4_096, status="confirmed", source="route_refusal")
        monkeypatch.setattr(response_limits, "response_limit_for_target", lambda _target: limit)
        assert pages_fit({"provider": "local"}, payload, whole=True)


def test_a_max_asked_back_goes_as_its_one_notice_on_every_lane(monkeypatch):
    """Astra pc2-r4, pc2-r5: a Max asked back from a temporary Low is checked at its send seam with the whole reply
    and the work's room by the final copy's count (``loop_routes.max_unfit``), which the paged choice cannot know
    before the copy is built (the clock line and the send's own packing came after it: 406 tokens short on ``/v1``,
    and on Ollama a one notice 2 tokens larger than its pages). Such a send takes no pages on any lane, as before the
    pages, so frames never keep it out; an ordinary Max, a Low and a call with no Max asked back keep their pages."""
    from ouroboros import llm_ollama_wire, usage_accounting as ua
    from ouroboros.local_request_pages import pages_allowed, paged_route_system

    def asked(work):
        def predicate(_request):
            return True
        predicate.start_room = lambda: work
        return predicate

    room, pages = _room()
    canonical = [_system(room, pages), {"role": "user", "content": SAID}, MANIFEST]
    max_ = replace(_nano(200_000), rendered_mode="max", profile="owner_max")
    for context, predicate, kept in ((max_, asked(10_000), False), (max_, asked(0), False), (max_, None, True),
                                     (max_, asked(None), True), (replace(max_, rendered_mode="low"), asked(10_000), True)):
        with ua.bind_physical_attempt_context(context, candidate_predicate=predicate):
            assert pages_allowed(False) is kept
            target = {"provider": "openai-compatible", "base_url": "http://127.0.0.1:8080/v1"}
            paged_route_system(target, copy.deepcopy(canonical), None, 512)
            assert ("pieces" in target["wire_layout"]["notice"]) is kept
            gguf = {"provider": "openai-compatible",
                    "ollama_record": {"template_source": llm_ollama_wire.GGUF_TEMPLATE}}
            llm_ollama_wire.native_copy(gguf, copy.deepcopy(canonical), paged=True)
            assert ("pieces" in gguf["wire_layout"]["notice"]) is kept


def test_a_max_asked_back_on_the_built_in_model_is_counted_once_as_its_one_notice(monkeypatch):
    """The built-in model's sender asks the same question before it counts: a Max asked back is counted once, as its
    one notice, with its whole reply; an ordinary Max keeps its pages."""
    from ouroboros import usage_accounting as ua
    from ouroboros.llm import LLMClient
    from tests.test_context_local_density import _exact, _instance

    counted = []

    def tokens(payload):
        counted.append(any("[SYSTEM NOTICE continues" in json.dumps(row.get("content"), ensure_ascii=False)
                           for row in payload["messages"]))
        return 20_000

    def asked(_request):
        return True
    asked.start_room = lambda: 10_000

    _instance(monkeypatch, _exact(tokens, window=80_000), window=80_000)
    room, pages = _room()
    canonical = [_system(room, pages), {"role": "user", "content": SAID}, MANIFEST, HANDLES, FACTS]
    max_ = replace(_nano(80_000), rendered_mode="max", profile="owner_max")
    for predicate, paged in ((asked, False), (None, True)):
        counted.clear()
        with ua.bind_physical_attempt_context(max_, candidate_predicate=predicate):
            target, _candidate = LLMClient()._prepared_local_candidate(
                copy.deepcopy(canonical), None, 4_096, "auto", None, "", held=True,
                base_url="http://127.0.0.1:1/v1", paged=True)
        assert counted == [paged] and ("pieces" in target["wire_layout"]["notice"]) is paged


def test_a_turn_keeps_the_one_notice_it_sent_and_the_next_turn_pages_again():
    """AGY Neon pc2-aud Z1, at the note: a one notice that reached a local server holds its turn's form on that route
    (``note_sent_form``); a paged send, a cloud send, another turn and (Astra pc2-r7 No. 3) another server the turn
    reaches mark nothing there and keep their pages."""
    from types import SimpleNamespace

    from ouroboros import usage_accounting as ua
    from ouroboros.local_request_pages import note_sent_form, pages_allowed

    def sent(round_id, notice, route="local"):
        return SimpleNamespace(sealed_layout={} if notice is None else {"local_notice": notice},
                               physical_context=SimpleNamespace(round_id=round_id, route_fp=route))

    def allowed(round_id, route="local"):
        with ua.bind_physical_attempt_context(replace(_nano(200_000), round_id=round_id, route_fp=route)):
            return pages_allowed(False)

    note_sent_form(sent("exec_z1a:round:1", {"message": 1, "pieces": [[1, 0, 10]]}))  # pages went: nothing to hold
    note_sent_form(sent("exec_z1b:round:1", None))  # a cloud send carries no notice
    note_sent_form(sent("exec_z1b:round:1", {"message": 3, "part": "alone"}))  # or Gemini's, behind its closing turn
    note_sent_form(sent("", {"message": 1, "part": "lead"}))  # a helper's send names no turn
    assert allowed("exec_z1a:round:2") and allowed("exec_z1b:round:2")
    note_sent_form(sent("exec_z1a:round:2", {"message": 1, "part": "lead"}, route="go"))  # another server's one notice
    assert allowed("exec_z1a:round:3") and not allowed("exec_z1a:round:3", route="go")
    note_sent_form(sent("exec_z1a:round:3", {"message": 1, "part": "lead"}))  # its one notice went here
    assert not allowed("exec_z1a:round:4") and allowed("exec_z1c:round:1") and allowed("exec_z1b:round:3")


def test_a_one_notice_holds_its_turn_only_once_its_server_got_it(tmp_path):
    """Astra pc2-r7 No. 2: the form a turn keeps is the one its server got (``reached_form`` around the physical
    attempt in ``llm_attempt._execute_candidate``). A one notice refused after its admission but before the transport
    (here the attempt limit; a row withdrawn in the model's queue ends the same way, ``released``) leaves the turn's
    pages free; one its server answered holds them for the rest of the turn on that route."""
    from contextlib import nullcontext

    from ouroboros import llm_attempt as attempts, usage_accounting as ua
    from ouroboros.local_request_pages import pages_allowed
    from tests.test_physical_candidate_capture import _Response, _scope

    turn = replace(_nano(80_000), round_id="exec_r7:round:1", route_fp="gguf")

    def one_notice(limit):
        target = {"provider": "openai-compatible", "usage_model": "fixture", "base_url": "http://127.0.0.1:8080/v1",
                  "wire_layout": {"notice": {"message": 1, "part": "lead"}}}
        candidate = attempts._physical_candidate({"model": "fixture", "messages": [{"role": "user", "content": SAID}]})
        with ua.usage_scope(_scope(tmp_path)), ua.bind_physical_attempt_context(turn):
            request = attempts._attempt_request(target, candidate)
            with ua.physical_attempt_limit(0) if limit else nullcontext():
                attempts._execute_candidate(request, _Response, attempts._candidate_before_dispatch(candidate, request))
        return request

    def allowed():
        with ua.bind_physical_attempt_context(replace(turn, round_id="exec_r7:round:2")):
            return pages_allowed(False)

    with pytest.raises(ua.PhysicalAttemptLimitExceeded):
        one_notice(limit=True)
    assert ua.last_physical_attempt_capture().state == "released" and allowed()
    assert one_notice(limit=False).sealed_layout["local_notice"] == {"message": 1, "part": "lead"} and not allowed()


def test_a_joined_send_predicate_still_names_a_max_asked_back(monkeypatch):
    """AGY Neon pc2-aud Z2: where a call joins its own candidate check to the round's fit predicate, the joined check
    still names the Max asked back (``start_room``), so that send takes no pages either."""
    from ouroboros import loop_llm_call

    seen = []

    def bind(_context, *, candidate_predicate=None):
        seen.append(candidate_predicate)
        raise RuntimeError("bound")

    def fit(_request):
        return True
    fit.start_room = lambda: 10_000

    monkeypatch.setattr(loop_llm_call, "bind_physical_attempt_context", bind)
    with pytest.raises(RuntimeError, match="bound"):
        loop_llm_call._send_main_candidate(None, {}, model="m", use_local=True, deadline_ts=None,
                                           physical_context=None, candidate_predicate=lambda _r: True,
                                           physical_fit_predicate=fit)
    assert seen and seen[0].start_room is fit.start_room and seen[0](object()) is True


def test_ollama_prices_its_pages_with_the_catalogue_it_will_carry(monkeypatch):
    """AGY Neon pc2-aud Z3: a ``none`` choice and a withheld catalogue send no tools, so the paged copy's check prices
    none; an ``auto`` catalogue that goes is priced with it."""
    from ouroboros import llm_attempt, llm_ollama_wire

    priced = []
    monkeypatch.setattr(llm_attempt, "pages_fit", lambda _target, payload, **_kw: priced.append(payload["tools"]) or True)
    monkeypatch.setattr(llm_attempt, "bound_reply_allowance", lambda _target, payload: payload)
    room, pages = _room()
    canonical = [_system(room, pages), {"role": "user", "content": SAID}, MANIFEST]
    tools = [{"type": "function", "function": {"name": "read_file", "description": "Read a file.",
                                               "parameters": {"type": "object", "properties": {}}}}]
    for choice, optional, takes, carried in (("auto", False, True, True), ("none", False, True, False),
                                              ("auto", True, False, False)):
        target = {"provider": "openai-compatible", "resolved_model": "m", "ollama_tools": takes,
                  "ollama_record": {"template_source": llm_ollama_wire.GGUF_TEMPLATE}}
        llm_ollama_wire.payload_for(target, copy.deepcopy(canonical), tools, None, 512, choice, None, stream=False,
                                    response_format=None, window=80_000, tools_optional=optional)
        assert bool(priced[-1]) is carried

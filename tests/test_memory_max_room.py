"""The Max room of a start: one fact beside the resident Body Map, its cause and the words that carry it."""
from ouroboros.memory_view_job import canonical_view
import dataclasses
import json
import math
import re

from types import SimpleNamespace

import pytest

from ouroboros import capability_evidence as ce, context_fit as cf, memory_floor as mf, memory_view as mv
from ouroboros.context_view_facts import memory_facts
from ouroboros.llm_messages import project_wire_messages
from ouroboros.tool_policy import select_tool_schemas
from tests import _memory_view_synthetic as syn


PARTS = "## Body map (parts and addresses)\n" + "- A chapter: `docs/architecture/01-chapter.md`\n" * 30


def _core(*, pages=40, page_chars=4_000, map_chars=40_000, root=None):
    """``map_chars``: the Body Map's characters. With ``root`` the core has a reader of the Map's full text (the
    retained capture), so a lowered frame stands it at its parts and addresses."""
    snap = syn.snapshot(role="consciousness", story=syn.pages(pages, page_chars), room_facts=syn.room(lane2=3))
    snap = dataclasses.replace(snap, spec=dataclasses.replace(snap.spec, work_room_levels=2))
    return cf.ContextCore("Required core", "Constitution", "b" * map_chars, "", "Identity",
                          "f" * 1_000, '"Assignment"', body_map_parts=PARTS, memory_view=canonical_view(snap),
                          section_root=str(root or ""), section_task_id="room01" if root else "")


def _start(core, window, monkeypatch):
    monkeypatch.setattr(cf, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    return cf.build_context_fit_plan(None, core, {"id": "room01", "usage_category": "consciousness"},
        preferred_mode="max", route_resolver=lambda *_a, **_kw: (
            {"provider": "test", "model": "test"}, ce.CapabilityEvidence(window, "confirmed", "metadata", "room-route")))


def _fact(plan):
    return plan.projection(plan.initial_mode).memory_facts["max_room"]


def _crowded_window(held):
    """A window whose Max frame leaves half of my memory's ordinary forms: the Body Map fits, the memory does not."""
    fixed = sum(tokens for _name, tokens in held["parts"]) + held["schemas"]
    return math.ceil(((held["story"] + held["room"]) / 2 + held["reserve"] + fixed) / (1 - held["levels"] / 8))


def test_a_roomy_window_holds_max_and_names_the_measured_parts(monkeypatch):
    plan = _start(_core(), 2_000_000, monkeypatch)
    fact = _fact(plan)
    assert plan.initial_mode == "max" and fact["cause"] == "held" and fact["cuts"] == []
    assert fact["headroom"] == fact["window"] - fact["need"] > 0 and "short" not in fact
    assert fact["levels"] == 2 and fact["window"] == 2_000_000 and fact["floor_need"] <= fact["zero_need"] < fact["need"]
    assert fact["unfolded"] and fact["unfolded"] <= fact["story"]  # 40 pages, none in a part or account yet
    assert dict(fact["parts"])["body map"] > dict(fact["parts"])["runtime facts"] and "tool schemas" not in dict(fact["parts"])
    assert "books" not in dict(fact["parts"])
    line = memory_facts(plan, "max")  # every start, Max held too: the measure part by part, no advice
    assert line.startswith(f"Max room in this captured build: window 2,000,000; the gate's need {fact['need']:,}, headroom "
                           f"{2_000_000 - fact['need']:,}; the ordinary need {fact['need']:,}; with no memory ")  # no telling priced
    assert (f"; mine: my memory at the gate's level {fact['story'] + fact['room']:,}; what the request itself carries: tool "
            f"schemas {fact['schemas']:,}, runtime facts {dict(fact['parts'])['runtime facts']:,}; my human's: body map "
            f"{dict(fact['parts'])['body map']:,}, reply reserve {fact['reserve']:,}, work room {fact['work']:,}; core ") in line
    assert f"story {fact['story']:,} (40 pages no part or account holds yet, {fact['unfolded']:,} tokens, most in " in line
    assert f"beside a Max room of {fact['allowance']:,}; Max held;" in line
    assert "; marks in view 0" in line and "drafts awaiting" not in line and "reduced forms" not in line


def test_a_story_whose_conversations_could_not_be_read_gives_way_like_any_other(monkeypatch):
    """The story is drawn over an unread dialogue too, so a window it does not fit takes its shorter forms and the same
    mode as with the whole view, never a lower one and never a refused start."""
    core = _core()
    whole = core.memory_view
    short = dataclasses.replace(whole, conversations=(), room={"room_id": "room01", "label": "Main"}, store_status={
        "state": "dialogue_unreadable", "reason": "StoreBusy: busy", "held": ["marks", "story"]})
    window = _crowded_window(_fact(_start(core, 2_000_000, monkeypatch)))
    for tight, mode in ((window, "low"), (window // 2, "nano")):
        plans = [_start(dataclasses.replace(core, memory_view=canonical_view(view)), tight, monkeypatch) for view in (whole, short)]
        assert [plan.initial_mode for plan in plans] == [mode, mode]
        steps = [plan.projection(mode).memory_facts["floor"]["steps"] for plan in plans]
        # The unread room weighs less, so no more of the story goes than there.
        assert steps[1] and all(step.startswith("F5") and 0 < taken <= steps[0][step] for step, taken in steps[1].items())


def test_the_measure_reads_each_host_section_by_whose_part_and_adds_up(monkeypatch):
    """The split by whose part reads the host's sections by id (``memory_floor.max_room_fact``): knowledge, the source
    registry, scratchpad and held note heads are mine; runtime facts, skills (their lines and always-in-context bodies,
    review round 1, Astra 2) and subagents what the request itself carries; the body map my human's; core and the
    assignment alone. With the tool schemas and memory they are the start's
    whole need at density 1, and a calibrated density is named beside them: the needs apply it, the parts do not."""
    from ouroboros.section_floor import HostSection

    stable = (HostSection("stable_0", "Identity " * 50), HostSection("subagents", "s" * 800),
              HostSection("always_on_skills", "a" * 700))
    head = (HostSection("knowledge_index", "k" * 1_200),)
    dynamic = (HostSection("runtime", "f" * 1_000), HostSection("registry", "r" * 600), HostSection("scratchpad", "p" * 400),
               HostSection("installed_skills", "i" * 300), HostSection("held_note:plans", "h" * 500))
    core = dataclasses.replace(_core(), semi_stable_text="\n\n".join(stable), semi_stable_sections=stable,
                               dynamic_head_text="\n\n".join(head), dynamic_head_sections=head,
                               dynamic_text="\n\n".join(dynamic), dynamic_sections=dynamic)
    plan, tok = _start(core, 2_000_000, monkeypatch), mf.view_tokens
    fact = _fact(plan)
    parts = dict(fact["parts"])
    assert (parts["knowledge"], parts["source registry"], parts["scratchpad"], parts["held note heads"]) == (
        tok("k" * 1_200), tok("r" * 600), tok("p" * 400), tok("h" * 500))
    assert parts["skills and subagents"] == tok("s" * 800) + tok("i" * 300) + tok("a" * 700)
    assert parts["runtime facts"] == tok(core.dynamic_text) - tok("r" * 600) - tok("p" * 400) - tok("i" * 300) - tok("h" * 500)
    assert parts["core"] == (tok(core.base_prompt) + tok(core.bible_md) + tok(core.semi_stable_text) - tok("s" * 800)
                             - tok("a" * 700))
    assert sum(parts.values()) + fact["schemas"] + fact["story"] + fact["room"] + fact["reserve"] + fact["work"] == fact["need"]
    line = memory_facts(plan, "max")
    assert (f"mine: my memory at the gate's level {fact['story'] + fact['room']:,}, knowledge {parts['knowledge']:,}, source "
            f"registry {parts['source registry']:,}, scratchpad {parts['scratchpad']:,}, held note heads "
            f"{parts['held note heads']:,}; what the request itself carries: tool schemas {fact['schemas']:,}, runtime facts "
            f"{parts['runtime facts']:,}, skills and subagents {parts['skills and subagents']:,};") in line
    assert fact["density"] == 1.0 and "parts before density" not in line
    monkeypatch.setattr(cf, "_route_calibration_ratio", lambda *_a, **_kw: 1.3)
    dense = cf.build_context_fit_plan(None, core, {"id": "room01", "usage_category": "consciousness"},
        preferred_mode="max", route_resolver=lambda *_a, **_kw: (
            {"provider": "test", "model": "test"}, ce.CapabilityEvidence(2_000_000, "confirmed", "metadata", "room-route")))
    # Review round 2 (Astra advisory): the clause names what it covers; reply reserve and work room are window tokens
    assert _fact(dense)["density"] == 1.3 and "; parts before density 1.30 except reply reserve and work room; " in (
        memory_facts(dense, "max"))


def test_the_design_bible_is_charged_by_its_served_form_never_as_my_knowledge():
    """The DESIGN slice riding the changing block's head (``design_bible``, C13) is my human's book: charged by the
    form the request carries — its whole excerpt, its shorter address form when the start relocated it, nothing when
    no book rides the head — never as my knowledge, and the split keeps the start's numbers exactly as they were."""
    from ouroboros.section_floor import HostSection, rendered_texts

    design = HostSection("design_bible", "## Design bible\n\n" + "d" * 2_400)
    index = HostSection("knowledge_index", "k" * 1_200)

    def core(head):
        return dataclasses.replace(_core(), dynamic_head_text="\n\n".join(head), dynamic_head_sections=head)

    def measure(c, addressed):
        return mf.max_room_fact(None, rendered_texts(c, addressed), (), story=100, fixed=4_000, schemas=500,
                                window=100_000, reserve=1_000, work=2_000, ratio=1.0, allowance=5_000,
                                addressed=addressed)

    tok, short = mf.view_tokens, "## Design bible\n\nDESIGN.md (navigation map) only."
    whole = core((index, design))
    full, relocated, absent = (measure(whole, {}), measure(whole, {"design_bible": short}),
                               measure(core((index,)), {}))
    parts = [dict(fact["parts"]) for fact in (full, relocated, absent)]
    # The whole excerpt is its own part beside knowledge: the split moves its tokens, it never mints or drops them
    assert parts[0]["design bible"] == tok(design) and parts[0]["knowledge"] == tok(whole.dynamic_head_text) - tok(design)
    assert parts[0]["knowledge"] + parts[0]["design bible"] == tok(whole.dynamic_head_text)
    # The served form is what is charged: a start that relocated the slice charges the address form's tokens
    assert parts[1]["design bible"] == tok(short)
    assert parts[1]["knowledge"] + parts[1]["design bible"] == tok(rendered_texts(whole, {"design_bible": short}).dynamic_head_text)
    # No book riding the head: no part, no charge; knowledge keeps the head's whole price
    assert "design bible" not in parts[2] and parts[2]["knowledge"] == tok("\n\n".join((index,)))
    # The split moves nothing: the start's needs are the same numbers they were without it
    assert full["zero_need"] == relocated["zero_need"] == absent["zero_need"]
    assert full["need"] == full["zero_need"] + 100 == relocated["need"]
    # And it is named as my human's, never mine: the measure's own whose-grouping carries it
    line = mf.measure_text(full, parts=True)
    assert "design bible" in line.split("my human's")[1].split(";")[0] and "design bible" not in line.split("my human's")[0].split("mine:")[-1]


def test_the_world_map_is_charged_to_core_by_its_served_form_never_to_knowledge():
    """WORLD rides the changing block after its declared head: whole or at its headings it is my core's by the form the
    request carries, never knowledge or runtime facts. The expected tokens are counted by hand, ``(escaped characters + 5) // 4``."""
    from ouroboros.section_floor import HostSection, rendered_texts

    world = HostSection("world", "W" * 8_000, "H" * 40)
    head = (HostSection("knowledge_index", "k" * 1_200),)
    core = dataclasses.replace(_core(), dynamic_head_text="\n\n".join(head), dynamic_head_sections=head,
                               dynamic_text=world.full_text, dynamic_sections=(world,))

    def measure(addressed):  # as ``context_fit`` calls it: the texts as rendered and the same forms
        return mf.max_room_fact(None, rendered_texts(core, addressed), (), story=100, fixed=4_000, schemas=500,
                                window=100_000, reserve=1_000, work=2_000, ratio=1.0, allowance=5_000,
                                addressed=addressed)

    whole, headings = measure({}), measure({"world": world.operative_view})
    parts = [dict(fact["parts"]) for fact in (whole, headings)]
    # SYSTEM 13 characters, BIBLE 12, the stable block 8: 4 + 4 + 3; WORLD 2,001 whole, 11 at its headings
    assert [part["core"] for part in parts] == [11 + 2_001, 11 + 11]
    assert [part["knowledge"] for part in parts] == [301, 301]
    assert [part["runtime facts"] for part in parts] == [0, 0]  # WORLD is core's, never the changing block's remainder
    # What WORLD gave up at one fixed size is the remainder's: the split adds up and no need moves
    assert [part["assignment"] for part in parts] == [1_187, 1_187 + 2_001 - 11]
    assert [sum(part.values()) for part in parts] == [4_000 - 500] * 2
    assert [(fact["zero_need"], fact["need"]) for fact in (whole, headings)] == [(7_000, 7_100)] * 2


def test_memory_or_schemas_that_take_the_max_room_are_measured_without_advice(tmp_path, monkeypatch):
    core = _core(root=tmp_path)
    held = _fact(_start(core, 2_000_000, monkeypatch))
    plan = _start(core, _crowded_window(held), monkeypatch)
    fact = _fact(plan)
    assert plan.initial_mode == "low" and fact["cause"] == "crowded" and fact["cuts"] == []
    assert fact["floor_need"] <= fact["window"] and fact["short"] == fact["need"] - fact["window"] > 0
    gate = fact["telling_need"]  # the gate's need, printed beside the ordinary one (owner 21.11.2026)
    assert fact["zero_need"] <= fact["window"] < gate <= fact["need"] and 0 < fact["telling"] <= fact["story"] + fact["room"]
    shown = plan.low_projection.system_content_json
    assert (f"Low for this window; my human's mode is Max. The body map, my memory at the gate's level and the "
            f"work's room need {gate:,}; the window holds {fact['window']:,}; short by {gate - fact['window']:,}. Only the "
            "window cuts my memory here; Low's own target does not bind. The host's measure of this start: window "
            f"{fact['window']:,}; the gate's need {gate:,}, short by ") in shown and "b" * 40_000 not in shown
    # The lowered frame stands the Map at its parts and addresses before any of my memory goes below a telling.
    assert "- A chapter: `docs/architecture/01-chapter.md`" in shown
    assert any(row["section_id"] == "body_map" for row in plan.low_projection.memory_facts["host_sections_addressed"])
    assert f"; the ordinary need {fact['need']:,}; with no memory {fact['zero_need']:,}; mine: " in shown
    assert f"; mine: my memory at the gate's level {fact['telling']:,}; what the request itself carries: " in shown
    assert not any(words in shown for words in ("may bring the books back", "Folding memory", "Max with chapter maps"))
    assert f"(pages no part or account holds yet {fact['unfolded']:,})" in shown
    assert not any(words in shown for words in ("failure", "crowds the books out", "cannot make room", "did not fit beside", "Low with"))
    line = memory_facts(plan, "low")
    assert f"beside a Max room of {fact['allowance']:,}; Low for this window, cause memory; " in line
    from ouroboros.context_view_facts import mode_words
    assert mode_words(plan, "low") == ("low for this window (my human's mode: max); cause memory; "
                                       f"short {gate - fact['window']:,}")
    assert not any(words in line for words in ("may bring", "Folding", "failure"))
    # The fact rides in the receipt the task trace keeps, and a selection keeps the start's frame.
    assert mf.trace_facts(plan.low_projection.memory_facts)["max_room"] == fact
    selected = mf.select_view(plan, "low", [])
    assert selected.low_projection.memory_facts["max_room"] == fact
    assert "The host's measure of this start" in selected.low_projection.system_content_json


def test_a_max_start_the_window_took_to_nano_is_named_nano_in_its_facts(tmp_path, monkeypatch):
    """Review round 1 (Astra 4): the owner's shape at 92K leaves even the Low frame no room, so its Max start runs in
    Nano; its captured facts name Nano for this window, never the Low words, while a start the window took
    to Low keeps them."""
    from tests import _memory_scale_fixture as scale

    nano = scale.build(tmp_path, monkeypatch)
    assert nano.initial_mode == "nano" and _fact(nano)["cause"] in ("crowded", "route")
    line = memory_facts(nano, "nano")
    assert f"; Nano for this window, cause {mf.lowered_cause(_fact(nano))}" in line and "Low for" not in line
    core = _core()
    low = _start(core, _crowded_window(_fact(_start(core, 2_000_000, monkeypatch))), monkeypatch)
    assert low.initial_mode == "low" and "; Low for this window, cause memory; " in memory_facts(low, "low")
    # Review round 2 (Astra 4): a Low start a smaller route later takes to Nano names its captured build's mode.
    crowded = next(plan for plan in (scale.build(tmp_path, monkeypatch, window=window) for window in (
        300_000, 200_000, 150_000, 120_000, 100_000)) if plan.initial_mode == "low"
        and mf.crowded_by_memory(plan.projection("low").memory_facts.get("max_room")))
    record = nano.window_record  # as ``loop_model_call`` rebinds: the smaller route's own record
    taken = dataclasses.replace(crowded, window_record=record, window_tokens=record.total_equivalent).reproject_for_route(
        window_tokens=record.total_equivalent, known_window=True, ratio=1.0, output_reserve=crowded.output_reserve_tokens,
        tool_schemas=scale.tools(), start_mode="low", current_messages=crowded.messages_for("low"))
    assert taken.initial_mode == "nano" and taken.start == crowded.start == ("low", "memory")
    line = memory_facts(taken, "nano")
    assert "; Low for this window, cause memory; " in line and "Nano for" not in line


def test_reprojected_restore_names_its_captured_build_not_an_unknown_original_start(monkeypatch):
    built = _start(_core(), 2_000_000, monkeypatch)
    restored = cf.restored_start(built, None)
    moved = restored.reproject_for_route(window_tokens=128_600, known_window=True, ratio=1.0,
        output_reserve=built.output_reserve_tokens, tool_schemas=[], start_mode=restored.initial_mode, admitted=True)
    assert moved.start == cf.UNKNOWN_START
    assert _fact(moved) == _fact(built)  # the retained room belongs to the capture, not the new route
    assert moved.window_tokens == 128_600
    text = memory_facts(moved, moved.initial_mode)
    assert "Max room in this captured build: window 2,000,000" in text
    assert "Max room at the start" not in text


def test_a_route_whose_window_cannot_hold_the_max_floor_is_a_disclosed_fact(tmp_path, monkeypatch):
    # A Body Map larger than this route's window beside my core: Max cannot be sent, the lowered frame (the Map at
    # its parts) can, so the start runs in Low for this window and the shortfall is the route's fact.
    plan = _start(_core(pages=1, page_chars=100, map_chars=900_000, root=tmp_path), 200_000, monkeypatch)
    fact = _fact(plan)
    assert plan.initial_mode == "low" and fact["cause"] == "route" and fact["floor_need"] > fact["window"]
    assert fact["parts"][0][0] == "body map"  # largest first
    assert fact["telling_need"] >= fact["zero_need"] >= fact["floor_need"]  # the gate's need is printed for every cause
    shown = plan.low_projection.system_content_json
    assert ("Low for this window; my human's mode is Max. With no memory and no tool schemas, the body map beside "
            f"the rest of this start (my core, the host's sections and the assignment) and the work's room need "
            f"{fact['floor_need']:,}; the window holds 200,000; short by "
            f"{fact['floor_need'] - 200_000:,}, a disclosed fact of this route: folding my memory or dropping tool schemas "
            "cannot make room here.") in shown and "may bring" not in shown
    line = memory_facts(plan, "low")
    assert ("; Low for this window, cause route, a disclosed fact of this route: folding memory or dropping "
            "tool schemas cannot make room here") in line
    from ouroboros.context_view_facts import mode_words
    assert mode_words(plan, "low").startswith("low for this window (my human's mode: max); cause route; short ")


def test_a_directly_required_book_at_the_max_boundary_never_lowers_the_start(monkeypatch):
    """The first window holding this start's Max, where the required handbook's own room note once chose Low alone
    (Astra's counterexample): the book joins that Max with its room told after every choice, never inside one."""
    core = dataclasses.replace(_core(), development_md="# Development\n\n## Review\n\n" + "rule " * 2_000)
    lo, hi = 100_000, 2_000_000
    while lo < hi:
        mid = (lo + hi) // 2
        try:
            lo, hi = (lo, mid) if _start(core, mid, monkeypatch).initial_mode == "max" else (mid + 1, hi)
        except cf.MinimumViewUnfit:
            lo = mid + 1
    plain, held = (_start(dataclasses.replace(core, development_required=flag), hi, monkeypatch) for flag in (False, True))
    assert plain.initial_mode == held.initial_mode == "max"
    assert held.max_projection.memory_facts["floor"] == plain.max_projection.memory_facts["floor"]
    blocks = [block["text"] for block in json.loads(held.max_projection.system_content_json)]
    assert any(text.startswith("## DEVELOPMENT.md\n") for text in blocks)
    book = math.ceil(held.core.required_book_tokens() * held.max_projection.calibration_ratio)
    assert book > 0 and (f"Start room at planning was smaller than the {_fact(held)['work']:,} tokens requested: "
                         f"this task's directly required handbook takes {book:,} tokens.") in blocks[-1]
    assert "requested remain." not in blocks[-1]


WIDE = [{"type": "function", "function": {"name": "read_file", "description": "Read a fixture.", "parameters": {
    "type": "object", "properties": {f"field_{i}": {"type": "string", "description": "A fixture value."} for i in range(4000)}}}}]
# Small schemas a custom catalog can carry (``openai_chat_custom``: one this wide exceeds its description limit).
SMALL = [{"type": "function", "function": {"name": f"tool_{i}", "description": "Do one small fixture thing.", "parameters": {
    "type": "object", "properties": {"path": {"type": "string", "description": "A path."}}, "required": ["path"]}}}
    for i in range(60)]


def _wide_start(window, monkeypatch, *, provider="test", effort="", tools=WIDE):
    """A start whose call schemas outweigh its memory: one schema of 4,000 fields beside a whole small book."""
    snap = syn.snapshot(room_facts=syn.room("1"), conversations=[], story=syn.pages(1, 300))
    snap = dataclasses.replace(snap, spec=dataclasses.replace(snap.spec, work_room_levels=2))
    core = cf.ContextCore("Core", "BIBLE", "# Architecture\n\n" + "Full book. " * 2000, "", "Identity", "Facts",
                          '"Assignment"', memory_view=canonical_view(snap))
    monkeypatch.setattr(cf, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    return cf.build_context_fit_plan(None, core, {"id": "wide01", "chat_id": 1}, preferred_mode="max", tool_schemas=tools,
        reasoning_effort=effort, route_resolver=lambda *_a, **_kw: (
            {"provider": provider, "model": "test"}, ce.CapabilityEvidence(window, "confirmed", "metadata", "wide-route")))


def test_the_first_window_holding_max_is_where_the_request_it_sends_fits(monkeypatch):
    """Max holds exactly where the request this start sends (messages and schemas in the one count a round measures,
    nothing host-only), its reply reserve and work room fit; one token of window less stays Low. 15.11.2026: the
    schemas, priced apart with separator spaces, read about 5,000 tokens over this request and started it Low."""
    lo, hi = 150_000, 260_000
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if _wide_start(mid, monkeypatch).initial_mode == "max" else (mid + 1, hi)
    held, short = _wide_start(hi, monkeypatch), _wide_start(hi - 1, monkeypatch)
    fact, over = _fact(held), _fact(short)
    sent = list(select_tool_schemas(WIDE, context_mode="max").schemas)
    messages = held.messages_for("max")
    request = cf.estimate_context_prompt_tokens(messages, sent)
    assert request == cf.estimate_context_prompt_tokens(project_wire_messages(messages), sent)  # the wire's count
    assert held.initial_mode == "max" and fact["need"] == request + fact["reserve"] + fact["work"] <= hi
    assert held.projected_tokens_with_tools("max", sent) == request  # density 1: a route's projection reads the same
    assert fact["schemas"] == cf.tool_schema_tokens(sent) == math.ceil(len(json.dumps(
        sent, ensure_ascii=False, sort_keys=True, separators=(",", ":"))) / 4)
    assert short.initial_mode == "low" and over["cause"] == "crowded" and over["need"] > over["window"] == hi - 1
    assert short.core == held.core and short.output_reserve_tokens == held.output_reserve_tokens  # one window apart


def test_a_direct_openai_reasoning_start_measures_the_shape_it_sends(monkeypatch):
    """Direct OpenAI with reasoning sends the schemas as its custom catalog (``openai_chat_dispatch``): a start told
    that effort measures the longer shape the first round will send and names it as the schemas' part."""
    plain = _wide_start(2_000_000, monkeypatch, provider="openai", tools=SMALL)
    reasoning = _wide_start(2_000_000, monkeypatch, provider="openai", effort="high", tools=SMALL)
    sent = list(select_tool_schemas(SMALL, context_mode="max").schemas)
    assert plain.max_projection.system_content_json == reasoning.max_projection.system_content_json  # the same view
    for plan, effort in ((plain, ""), (reasoning, "high")):
        fact, shape = _fact(plan), {"provider": "openai", "reasoning_effort": effort}
        assert fact["need"] == cf.estimate_context_prompt_tokens(plan.messages_for("max"), sent, **shape) + (
            fact["reserve"] + fact["work"])
        assert fact["schemas"] == cf.tool_schema_tokens(sent, **shape)
    assert _fact(reasoning)["schemas"] > _fact(plain)["schemas"] and _fact(reasoning)["need"] > _fact(plain)["need"]


def test_the_connections_map_is_a_part_of_its_own_beside_the_assignment(monkeypatch):
    """The connections map Max shows beside the core (``section_floor._system_blocks``) is its own measured part; the
    assignment part keeps only the task's messages. 15.11.2026: a real map of 213,668 characters read as assignment."""
    connections = ("## Connections\n\n" + "- mcp_fixture: one server's tool line\n" * 400, "## Connections\n\nmcp_fixture")
    bare = _start(_core(), 2_000_000, monkeypatch)
    mapped = _start(dataclasses.replace(_core(), connections=connections), 2_000_000, monkeypatch)
    bare_parts, mapped_parts = dict(_fact(bare)["parts"]), dict(_fact(mapped)["parts"])
    assert bare.initial_mode == mapped.initial_mode == "max" and "connections" not in bare_parts
    assert any(connections[0] in block["text"] for block in json.loads(mapped.max_projection.system_content_json))
    assert mapped_parts["connections"] == mf.view_tokens(connections[0]) > 2_000
    assert abs(mapped_parts["assignment"] - bare_parts["assignment"]) <= 1  # the map's separator and rounding only
    assert f"connections {mapped_parts['connections']:,}" in memory_facts(mapped, "max")


def test_no_fact_without_a_known_window_or_the_owners_max(tmp_path, monkeypatch):
    from tests.test_memory_view_modes import _built

    _core_, build = _built(tmp_path, monkeypatch, ratio=1)
    unknown = build(1, status="failed")
    assert unknown.initial_mode == "max" and "max_room" not in unknown.max_projection.memory_facts
    assert "Max room" not in memory_facts(unknown, "max")
    for owner in ("low", "nano"):
        chosen = build(1_000_000, preferred=owner)
        assert "max_room" not in chosen.projection(owner).memory_facts


@pytest.mark.parametrize("mode,floor_need,cause", [("max", 900, "held"), ("low", 900, "crowded"),
                                                    ("low", 1_001, "route")])
def test_the_settled_fact_names_cause_cuts_and_gap(mode, floor_need, cause):
    # floor_need <= window < zero_need: tool schemas tipped this start, which is crowded, never the route's fact
    fact = {"window": 1_000, "allowance": 0, "floor_need": floor_need, "schemas": 200, "zero_need": 1_100,
            "need": 1_230, "story": 60, "room": 70, "unfolded": 20, "levels": 1, "room_id": "1", "reserve": 10,
            "work": 125, "folds": 0, "parts": [["books", 600], ["core", 40]]}  # a measure recorded before 26.11.2026
    facts = {"floor": {"steps": {"F1": 2, "F6w": 5, "F6a": 1, "F2": 4}}}
    settled = mf.with_max_room(facts, fact, mode)["max_room"]
    assert settled["cause"] == cause and settled["short"] == 230 and "headroom" not in settled
    assert settled["cuts"] == (["F6w", "F2", "F6a"] if cause == "held" else [])  # the ladder's order, F6a last
    assert mf.with_max_room(facts, None, mode) == facts
    # Memory took the Max room only when everything else fits: here the tool schemas tip it (zero_need > window).
    assert not mf.crowded_by_memory(settled) and not mf.crowded_by_memory(None)
    assert mf.crowded_by_memory({**settled, "zero_need": 1_000}) is (cause == "crowded")
    words = mf.lowered_line("low", "max", fact) + mf.measure_text(fact, parts=True)
    assert mf.lowered_cause(fact) == ("route" if floor_need > fact["window"] else "request")  # by its numbers alone
    assert ("the window holds 1,000; short by 1" if floor_need > 1_000 else "need 1,100; the window holds 1,000; short by 100") in words
    assert "; the ordinary need 1,230; with no memory 1,100; mine: my memory at the gate's level 130; " in words
    assert not any(word in words for word in ("must", "should", "please", "failure", "may bring"))  # measures only


def test_three_causes_name_what_took_the_max_room(tmp_path, monkeypatch):
    """Owner 21.11.2026 and the consilium of 22.11 (P7): a measure, not blame. ``memory`` when the request would fit
    with no memory, ``request`` when the Body Map fits without the tool schemas but not with them (F1 #7-#9),
    ``route`` when even that does not fit; each start records its own, and ``window`` stays for other narrowings."""
    core = _core()
    memory = _start(core, _crowded_window(_fact(_start(core, 2_000_000, monkeypatch))), monkeypatch)
    route = _start(_core(pages=1, page_chars=100, map_chars=900_000, root=tmp_path), 200_000, monkeypatch)
    roomy = _fact(_wide_start(2_000_000, monkeypatch))  # two eighths of work room: the request band's middle
    request = _wide_start((4 * (roomy["floor_need"] - roomy["work"]) + 2 * roomy["schemas"]) // 3, monkeypatch)
    from ouroboros.context_view_facts import mode_words
    for plan, cause in ((memory, "memory"), (request, "request"), (route, "route")):
        fact = _fact(plan)
        assert plan.start == ("low", cause) and mf.start_cause(plan.low_projection.memory_facts) == cause
        assert mf.lowered_cause(fact) == cause and fact["telling_need"] > fact["window"]
        # Review round 1 (Astra 5, Carbon 2): the facts row's shortfall names its basis, and only beside its own cause:
        # a cold restore's capture that lost its Max for another cause than the recorded one names none.
        basis = {"memory": "", "request": " with no memory", "route": " with no memory and no tool schemas"}[cause]
        said = f"low for this window (my human's mode: max); cause {cause}"
        assert mode_words(plan, "low") == f"{said}; short {mf.lowered_need(fact)[1] - fact['window']:,}{basis}"
        other = "memory" if cause == "route" else "route"
        assert mode_words(dataclasses.replace(plan, start=("low", other)), "low") == said.replace(cause, other)
    fact = _fact(request)
    assert fact["floor_need"] <= fact["window"] < fact["zero_need"]
    assert (f"With no memory, the body map, what the request itself carries and the work's room need {fact['zero_need']:,}; "
            f"the window holds {fact['window']:,}; short by {fact['zero_need'] - fact['window']:,}.") in (
        request.low_projection.system_content_json)
    assert cf.carried_start(["low", "request"]) == ("low", "request") and cf.carried_start(["max", "unmeasured"]) == (
        "max", "unmeasured")


def test_a_start_without_a_known_window_asks_once_more_and_is_never_a_held_max(monkeypatch):
    """F1 #10: a start whose route named no window was recorded as a held Max. Before its first send it asks the
    route's window evidence once more; a window then known is walked like any answer, and one still unknown is a Max
    not measured, never held. No bound is guessed and the Low episode is left alone (no Max room). Review round 2
    (Astra 2): that second answer is used unless it failed, one that read the route without a window too."""
    monkeypatch.setattr(cf, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    unknown = SimpleNamespace(route_fp="r", status="failed", stale=True, window_tokens=0)
    known = ce.CapabilityEvidence(2_000_000, "confirmed", "metadata", "room-route")

    def build(*answers):
        asked = []

        def resolver(*_a, **_kw):
            asked.append(1)
            answer = answers[min(len(asked), len(answers)) - 1]
            if isinstance(answer, Exception):
                raise answer
            return {"provider": "test", "model": "test"}, answer
        plan = cf.build_context_fit_plan(None, _core(), {"id": "room01", "usage_category": "consciousness"},
                                         preferred_mode="max", route_resolver=resolver)
        return plan, len(asked)

    plan, asked = build(unknown)
    assert asked == 2 and plan.initial_mode == "max" and plan.start == ("max", "unmeasured")
    assert "max_room" not in plan.max_projection.memory_facts
    from ouroboros.context_view_facts import mode_words
    assert mode_words(plan, "max") == "max (window not known: Max not measured)"
    learned, asked = build(unknown, known)
    assert asked == 2 and learned.start == ("max", "") and _fact(learned)["cause"] == "held"
    assert mode_words(learned, "max") == "max"
    # A second answer that read the route without a window (an account, a reply limit) is used, still unmeasured ...
    read = ce.CapabilityEvidence(0, "unprobeable", "none", "r2", account_fingerprint="acct",
                                 response_limit={"max_output_tokens": 4_096})
    adopted, asked = build(unknown, read)
    assert asked == 2 and adopted.start == ("max", "unmeasured") and (adopted.route_fp, adopted.status) == ("r2", "unprobeable")
    assert adopted.output_reserve_tokens == 4_096 < plan.output_reserve_tokens
    # ... and a second ask that failed, answered or raised, keeps the first: its route and evidence, never the failed read's.
    for failed in (SimpleNamespace(route_fp="r3", status="failed", stale=True, window_tokens=0), RuntimeError("read failed")):
        kept, asked = build(unknown, failed)
        assert asked == 2 and kept.start == ("max", "unmeasured") and kept.route_fp == "r" and kept.model == "test"
        assert kept.output_reserve_tokens == plan.output_reserve_tokens
    held, asked = build(known)
    assert asked == 1 and held.start == ("max", "")  # a known window is asked once


def test_max_rebound_onto_an_unknown_window_is_not_measured_as_its_window_text_says(tmp_path, monkeypatch):
    """Review round 2 (Carbon 1, Opus 1, Astra 3): a route rebind onto a window nothing names drops the plan's window
    record (``reproject_for_route``); the facts row's mode reads the window as its window text does
    (``context_view_facts.row_window``), so a held start and an unmeasured start rebound there both say Max is not
    measured, and rebound onto a known window both say Max. A window learned later keeps the start."""
    from ouroboros import context, loop
    from ouroboros.context_view_facts import mode_words, window_fact
    from ouroboros.tools.registry import ToolRegistry

    monkeypatch.setattr(cf, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    unknown = SimpleNamespace(route_fp="rebind-unknown", status="failed", stale=True, window_tokens=0)
    known = ce.CapabilityEvidence(2_000_000, "confirmed", "metadata", "rebind-known")

    def start(evidence):
        return cf.build_context_fit_plan(None, _core(), {"id": "room01", "usage_category": "consciousness"},
            preferred_mode="max", route_resolver=lambda *_a, **_kw: ({"provider": "test", "model": "test"}, evidence))

    def rebind(plan, evidence):
        tools = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
        tools._ctx.task_id = "rebind"
        monkeypatch.setattr(context, "_context_fit_route", lambda *_a, **_kw: ({"provider": "test", "model": "test"}, evidence))
        return loop._rebind_context_fit_plan(plan, tools, plan.messages_for("max"), model="test", use_local=False,
                                             tool_schemas=[])[0]

    held, unmeasured = start(known), start(unknown)
    assert held.start == ("max", "") and unmeasured.start == ("max", "unmeasured")
    for plan in (held, unmeasured):
        moved, back = rebind(plan, unknown), rebind(plan, known)
        assert (moved.initial_mode, moved.start, back.initial_mode, back.start) == ("max", plan.start, "max", plan.start)
        assert mode_words(moved, "max") == "max (window not known: Max not measured)"
        assert window_fact(moved, moved.output_reserve_tokens).startswith("window unknown;")  # the two labels agree
        assert mode_words(back, "max") == "max"
        assert window_fact(back, back.output_reserve_tokens).startswith("window 2,000,000 total:")


@pytest.mark.parametrize("ask", ["direct", "beside the build", "at the usual point"])
def test_an_unknown_window_whose_read_failed_is_read_anew_not_from_its_record(monkeypatch, ask):
    """Review round 1 (Carbon 1): the second ask of a start whose route named no window reads the route anew when the
    first read failed, live (``read`` failed) or as the probe's ten-minute record of that failure (``status`` failed),
    whichever way the fit asks: its own resolver, a question answered beside the build (a Claudexor route) or one asked
    at the usual point (another route). A route with no metadata source (unprobeable, no failed read) is not read
    again: its record is its answer."""
    monkeypatch.setattr(cf, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    monkeypatch.setattr(cf, "_route_key", lambda _task: "engine-route" if ask == "beside the build" else None)
    task = {"id": "room01", "usage_category": "consciousness"}
    for status, read, again in (("failed", "", True), ("unprobeable", "failed", True), ("unprobeable", "", False)):
        asked = []

        def resolver(asked_task, *, allow_fetch, status=status, read=read):
            asked.append(bool(asked_task.get("route_read_again")))
            return {"provider": "test", "model": "test"}, ce.CapabilityEvidence(0, status, "none", "r", read=read)
        route = resolver if ask == "direct" else cf.RouteQuestion(task, resolver)
        plan = cf.build_context_fit_plan(None, _core(), task, preferred_mode="max", route_resolver=route)
        assert plan.start == ("max", "unmeasured") and asked == [False, again], (status, read)


_VERDICTS = re.compile(r"\b(too|should|must|consider|warning|critical|huge|tiny|enough|healthy|bad|good|over budget|"
                       r"needs folding|fold more)\b", re.IGNORECASE)


def test_the_gate_s_shortest_telling_by_kind_sums_to_its_figure_and_rides_the_facts_row_alone(monkeypatch):
    """What keeps Max out, by kind: the gate's telling split over the drawn parts sums to the figure the gate
    priced; the facts row (the changing tail) names it, the floor note in the room block stays as it was, and the
    start's Max room fact keeps its fields (no new field rides the event)."""
    from ouroboros.context_view_facts import heaviest_rooms, kind_chars, telling_parts

    core = _core()
    held = _fact(_start(core, 2_000_000, monkeypatch))
    plan = _start(core, _crowded_window(held), monkeypatch)
    fact = _fact(plan)
    parts = telling_parts(core.memory_view, fact["telling"])
    assert sum(tokens for _kind, tokens in parts) == fact["telling"] and all(tokens > 0 for _kind, tokens in parts)
    assert {"pages whole", "the floor note"} <= {kind for kind, _tokens in parts}  # named as drawn, no assumed reason
    assert "telling_parts" not in fact and "telling_parts" not in held
    kinds = ", ".join(f"{kind} {tokens:,}" for kind, tokens in parts)
    line = memory_facts(plan, "low")
    rooms = heaviest_rooms(kind_chars(core.memory_view)[2])
    assert rooms.startswith("Main [chat_id=1] ") and (
        f"; mine: my memory at the gate's level {fact['telling']:,} ({kinds}; by room: {rooms}; every room: "
        "compact_context(inspect=true)); what the request ") in line
    assert f"; mine: my memory at the gate's level {held['story'] + held['room']:,}; what" in memory_facts(
        _start(core, 2_000_000, monkeypatch), "max")  # a held Max priced no telling: nothing itemized
    shown = plan.low_projection.system_content_json
    assert f"my memory at the gate's level {fact['telling']:,}; what the request" in shown and kinds not in shown
    assert not _VERDICTS.search(line.split(" | ")[0])
    inactive = dataclasses.replace(core.memory_view, store_status={"state": "importing"})
    assert telling_parts(inactive, fact["telling"]) == []  # an inactive memory prints no composition


def test_the_telling_by_kind_names_each_drawn_part_once_as_the_renderer_drew_it():
    """Against the renderer's own composition: every part of both blocks lands in exactly one kind (each block's kinds
    sum to its characters, nothing clamped), my human's immune and governing words in this room are named as theirs,
    a wordless reaction is no one's words, and a work's line and a task's gist line are each counted once."""
    from ouroboros.memory_form_facts import memory_composition
    from ouroboros.context_view_facts import kind_chars

    room = syn.work_room()
    room["lane1"] = [*room["lane1"], {**syn.spoken(90, "human", 0), "kind": "place_fact", "owner_side": False},
                     {**syn.spoken(91, "human", 300), "owner_side": False}]  # a row whose speaker is not recorded as mine
    snap = syn.snapshot(room_facts=room, story=syn.told_story(), mark_count=2,
                        conversations=[syn.conversation(i, words=3, owner=i == 1) for i in range(2)])
    level = mf.telling_level(snap)
    blocks = memory_composition(snap, level)["blocks"]
    story, room_kinds, _rooms = kind_chars(snap)
    assert sum(story.values()) == blocks["story"]["json_chars"] == mv.story_chars(snap, level)
    assert sum(room_kinds.values()) == blocks["room"]["json_chars"]

    def drawn(kind, test=lambda _row: True):
        return sum(row["json_chars"] for row in blocks["room"]["parts"] if row["kind"] == kind and test(row))
    owner = drawn("room_row", lambda row: any(src.get("owner_side") for src in row["sources"]))
    immune = [row for row in syn.work_room()["lane1"] if row.get("immune")]
    assert immune and owner >= len(immune[0]["line"])  # an immune row of my human is drawn whole and named as theirs
    assert room_kinds["my human's words in this room"] >= owner  # plus the blank line each joins with, never another kind
    assert room_kinds["reactions in this room"] >= drawn("room_row", lambda row: all(
        src.get("kind") == "place_fact" for src in row["sources"])) > 0
    assert room_kinds.get("finished works standing as lines", 0) >= drawn("work")
    assert room_kinds.get("task gist lines", 0) >= drawn("task_gist")  # counted once: the kinds sum to the block
    assert not any("other rows" in kind for kind in room_kinds) and room_kinds["my replies"] > 0
    assert room_kinds["words here not recorded as mine or my human's"] > 0 and not any("people" in kind for kind in room_kinds)


def test_the_composition_rides_the_facts_row_drawn_once_per_core_and_never_the_prefix(monkeypatch):
    """The composition is part of the integrating focus's memory facts, a host row of the changing tail: drawn once
    per captured core, the projection's system content byte-identical; a failed draw drops the composition alone."""
    import ouroboros.context_view_facts as facts

    core = _core()
    plan = _start(core, _crowded_window(_fact(_start(core, 2_000_000, monkeypatch))), monkeypatch)
    before = plan.low_projection.system_content_json
    built = []
    real = facts.kind_chars
    monkeypatch.setattr(facts, "kind_chars", lambda *a, **k: (built.append(1), real(*a, **k))[1])
    line = memory_facts(plan, "low")
    assert "my memory at the gate's level " in line and "pages whole " in line and " | " not in line
    assert memory_facts(plan, "low") == line and built == [1]  # once per core
    assert plan.low_projection.system_content_json == before and "pages whole " not in before
    failed = []
    monkeypatch.setattr(facts, "kind_chars", lambda *a, **k: (failed.append(1), (_ for _ in ()).throw(KeyError("draw"))))
    other = _start(_core(), _crowded_window(_fact(_start(core, 2_000_000, monkeypatch))), monkeypatch)
    bare = memory_facts(other, "low")  # another core keeps nothing of the first; its failed draw drops only the kinds
    assert bare.startswith("Max room in this captured build: ") and "pages whole " not in bare
    assert memory_facts(other, "low") == bare and failed == [1]  # the failure is remembered for its core


def test_two_windows_over_one_core_draw_its_telling_once_and_each_splits_its_own_figure(monkeypatch):
    """The view's own characters by kind are kept on the captured core: two starts and a real rebind over one core draw
    the telling level once (``view_compositions``), while each line splits its own projection's telling figure."""
    from ouroboros.context_timing import measured_sections, section_spans

    core = _core()
    held = _fact(_start(core, 2_000_000, monkeypatch))
    wide, narrow = _crowded_window(held), _crowded_window(held) - 3_000
    with measured_sections():
        plans = [_start(core, window, monkeypatch) for window in (wide, narrow)]
        plans.append(plans[0].reproject_for_route(window_tokens=narrow - 1_000, known_window=True, ratio=1.0,
                                                  output_reserve=plans[0].output_reserve_tokens, tool_schemas=None))
        lines = [memory_facts(plan, plan.initial_mode) for plan in plans]
        work = section_spans()["work"]
    assert work.get("view_compositions") == 1 and not work.get("view_compositions_again")
    for line, plan in zip(lines, plans):
        telling = _fact(plan)["telling"]
        kinds = line.split(f"my memory at the gate's level {telling:,} (")[1].split("; by room: ")[0]
        assert sum(int(n.replace(",", "")) for n in re.findall(r" (\d[\d,]*)(?=, [a-z]|$)", kinds)) == telling


# --- the gate's telling by room -------------------------------------------------------------------

def _rooms(snapshot):
    """The ledger's rows by room id, proven to add up: each block's kinds to its drawn characters, the rooms of each kind
    to that kind, all rows to the two blocks; the heaviest room first, what no one room owns last."""
    from ouroboros.context_view_facts import kind_chars, telling_parts

    level, (story, room, rows) = mf.telling_level(snapshot), kind_chars(snapshot)
    assert (sum(story.values()), sum(room.values())) == (mv.story_chars(snapshot, level), mv.room_chars(snapshot, level))
    whole = mf.tokens_of(sum(story.values())) + mf.tokens_of(sum(room.values()))
    assert telling_parts(snapshot, whole, (story, room, rows)) == [[kind, tokens] for kind, tokens in sorted(
        {kind: sum(row["kinds"].get(kind, 0) for row in rows) for row in rows for kind in row["kinds"]}.items(),
        key=lambda item: (-item[1], item[0]))]
    assert sum(row["estimated_tokens"] for row in rows) == whole
    own = [row for row in rows if row["room_id"] is not None]
    assert rows[:len(own)] == own == sorted(own, key=lambda row: (-row["estimated_tokens"], row["room_id"]))
    assert all(row["estimated_tokens"] == sum(row["kinds"].values()) for row in rows)
    return {row["room_id"]: row for row in rows}


def _his(row):
    return sum(tokens for kind, tokens in row["kinds"].items() if kind.startswith("my human's words"))


def _shared_place(first, second):
    """Two threads of one place as the capture groups them: one conversation, each room with its own rows."""
    return {**first, "key": "github:me:repo", "label": "Repo", "rooms": [*first["rooms"], *second["rooms"]]}


def test_a_room_with_a_part_over_its_pages_keeps_both_and_names_the_heaviest_record():
    story = syn.placed_pages(3, 900)
    story[0].update(kind="part", id="part-0", revision="part-0@2", text="October in one part. " + syn.prose(900))
    story[0].pop("lead_rule")
    story[2].update(room_id="2001", label="Harbor [chat_id=2001]")
    story.append({**syn.placed_pages(1, 300)[0], "id": "telling-9", "kind": "telling", "scope": "across", "room_id": "2001",
                  "label": "My telling across rooms", "holds": {"rows": 3, "notes": 0, "rooms": 2, "records": 0}})
    here = syn.room("1", under=2, notes=1)
    here["sealed_by"] = [{"id": "page-far", "revision": "page-far", "room_id": "2001", "label": "Harbor [chat_id=2001]"}]
    rooms = _rooms(syn.snapshot(story=story, room_facts=here))
    assert set(rooms) == {"1", "2001", None}
    assert rooms["2001"]["label"] == "Harbor [chat_id=2001]"  # its own name, not that of a telling across rooms kept there
    assert set(rooms["2001"]["kinds"]) == {"pages standing as leads", "tellings"}  # the line naming its page stands in Main
    assert rooms["1"]["kinds"]["this room's records"] > 0 and rooms["1"]["kinds"]["parts"] > 0 and rooms["1"]["kinds"]["my notes"] > 0
    heaviest = rooms["1"]["heaviest_record"]
    assert heaviest["id"] == "part-0" and heaviest["read"] == {
        "tool": "memory_read", "arguments": {"node_id": "part-0", "revision": "part-0@2"}}


def test_this_room_says_what_stands_untold_in_it_by_day_and_in_words_its_heaviest_days_first():
    """Where the weight of this room's talk lies in time: its rows, and a finished work once, with a reply here or without, by
    the UTC day it began, as the renderer drew them. A note, a Project's opening and words a page already sealed are dated
    too and are not untold."""
    from ouroboros.context_view_facts import heaviest_rooms, kind_chars

    def on(day, i, kind, text, at="T23:59:00+00:00", **facts):
        return {**syn.said(i, kind, text, **facts), "ts": f"2026-12-{day}{at}"}
    work = {"work_id": "w1", "gist": {"summary": "The count is ready.", "address": "row:1@g", "room_id": "1", "ts": ""}}
    lane = [on(25, 0, "ouroboros", "Kept."), on(26, 1, "ouroboros", "Counting. " * 90, **work), on(27, 2, "ouroboros", "Long. " * 900),
            on(27, 3, "ouroboros", "Counted. " * 90, **work), on(28, 4, "human", "Go on.", owner_side=True),
            on(29, 5, "ouroboros", "More. " * 300, at="T01:00:00+03:00"), on(29, 6, "ouroboros", "Undated.", at=" ?")]
    here = syn.room("1", lane1=lane, origins=1, notes=1)
    here["notes"][0]["ts"] = "2026-12-24T10:00:00+00:00"
    here["lane2"] = [{**syn.task_line(0), "ts": "2026-12-22T09:00:00+00:00", "gist": {**work["gist"], "summary": "Elsewhere it ended."}}]
    here["project_words"] = [{**on(23, 7, "human", "Sealed already. " * 50, owner_side=True), "short": "an address"}]
    snap = syn.snapshot(room_facts=here, story=syn.placed_pages(2, 900), mark_count=2, conversations=[syn.conversation(1, words=2, owner=True)])
    rooms = _rooms(snap)
    days = rooms["1"]["untold_by_day"]
    assert list(days) == ["2026-12-28", "2026-12-27", "2026-12-26", "2026-12-25", "2026-12-22"]  # the newest first
    for day, drawn in (("2026-12-28", [lane[4], lane[5]]), ("2026-12-27", [lane[2]]), ("2026-12-25", [lane[0]])):
        assert abs(days[day] - mf.tokens_of(sum(mv.json_chars(row["line"]) + 2 for row in drawn))) <= 1  # and its line break
    assert mf.tokens_of(mv.json_chars(lane[1]["line"])) > days["2026-12-26"] > 0  # the work stands once, by its gist
    said = heaviest_rooms(kind_chars(snap)[2])
    assert (f"; untold {sum(days.values()):,}, most on 2026-12-27 {days['2026-12-27']:,}, 2026-12-28 {days['2026-12-28']:,}, "
            f"2026-12-22 {days['2026-12-22']:,}; ") in said and "2026-12-26" not in said
    assert not any("untold_by_day" in row for room, row in rooms.items() if room != "1")  # a far room's parts are not all dated
    assert "untold" not in heaviest_rooms(kind_chars(syn.snapshot(room_facts=syn.room("1", notes=1), story=syn.placed_pages(2, 900)))[2])
    away = syn.room("777", label="Harbor", lane1=[on(28, 0, "ouroboros", "Done.")])  # not the heaviest room, and it says its own days
    said = heaviest_rooms(kind_chars(syn.snapshot(room_facts=away, story=syn.placed_pages(40, 900)))[2])
    assert re.fullmatch(r"Main .+, Harbor \[chat_id=777\] \d+ \(untold \d+, most on 2026-12-28 \d+\)", said)


def test_threads_of_one_place_keep_their_own_rows_and_share_the_lines_that_name_both():
    """Two rooms of one conversation, and a thread beside the very thread this focus sits in."""
    both = _shared_place(syn.conversation(1, words=2, owner=True), syn.conversation(2, words=1, owner=True))
    here = syn.room("777", label="Place telegram c7", lane1=[syn.said(0, "human", "Here.", "777", owner_side=True)])
    rooms = _rooms(syn.snapshot(room_facts=here, conversations=[both]))
    assert set(rooms) == {"777", "2001", "2002", None}
    assert _his(rooms["2001"]) > _his(rooms["2002"]) > 0 and _his(rooms["777"]) > 0
    assert rooms[None]["kinds"]["far conversations as lines"] > 0  # the line that names both threads is neither's
    alone = _rooms(syn.snapshot(room_facts=here, conversations=[syn.conversation(1, words=2, owner=True)]))
    assert alone["2001"]["kinds"]["far conversations as lines"] > 0  # an only room owns its conversation's line


def test_a_works_line_that_names_no_room_belongs_to_its_conversation_only_where_that_has_one():
    group = syn.conversation(1, words=3, word_chars=900)
    [item] = group["rooms"]
    for word in item["words"]:  # my untold replies: the conversation stands as its line, its works by their gists
        word.update(kind="ouroboros", rank=1)
    row = "row:2001@2026-10-30T00:09:00+00:00#bbbbbbbbbbbb"
    item["tasks"] = [{"task": "t1", "line": f"[{row}; host; task t1] completed; rows 3", "pos": 20_100, "last_pos": 20_109, "chars": 900,
                      "first": row, "last": row, "ts": "2026-10-30T00:09:00+00:00",
                      "gist": {"summary": "The list is ready. More follows.", "address": row, "room_id": "2001", "ts": ""}}]
    alone = _rooms(syn.snapshot(room_facts=syn.room("1"), conversations=[group]))
    assert alone["2001"]["kinds"]["far works' gists"] > 0 and "far works' gists" not in alone[None]["kinds"]
    shared = _rooms(syn.snapshot(room_facts=syn.room("1"), conversations=[_shared_place(group, syn.conversation(2))]))
    assert shared[None]["kinds"]["far works' gists"] > 0 and not {"2001", "2002"} & set(shared)  # neither owns a line of its own


def test_a_gap_and_a_visitors_quotation_are_neither_a_record_to_open_first_nor_my_humans_words():
    """A gap is no record to open first, whether the story names it or this room's page alone draws it (a view without story)."""
    gap = {**syn.pointers(1, 1)[0], "gap": "the old writer kept no rows of this period"}
    mine = {**gap, "id": "gap-here", "room_id": "1", "label": "Main"}
    here = syn.room("1", legacy=1, legacy_chars=100)
    here["legacy"].append({**here["legacy"][0], "id": "gap-here", "text": "No rows were kept. " * 40})
    page = {**syn.placed_pages(1, 900, "3001")[0], "label": "Visitor [chat_id=3001]", "quotes": [
        {"speaker": "human", "address": "row:3001@2026-12-01T00:00:00+00:00#a", "text": "I need the parcel by Friday. " * 9}]}
    rooms = _rooms(syn.snapshot(room_facts=here, story=[gap, mine, page]))
    assert rooms["1000"]["kinds"] == {"old story": rooms["1000"]["estimated_tokens"]} and "heaviest_record" not in rooms["1000"]
    assert rooms["1"]["heaviest_record"]["id"] == here["legacy"][0]["id"]
    for named in (gap["gap"], ""):  # with no story the page's own mark says it; without the mark the longest text is a record
        here["legacy"][1]["gap"] = named
        assert _rooms(syn.snapshot(room_facts=here))["1"]["heaviest_record"]["id"] == here["legacy"][0 if named else 1]["id"]
    assert _his(rooms["3001"]) == 0 and rooms["3001"]["heaviest_record"]["id"] == page["id"]
    assert rooms["3001"]["estimated_tokens"] > mf.tokens_of(len(page["quotes"][0]["text"]))  # the quotation stands in its record


def test_a_projects_sealed_words_are_my_humans_there_and_a_notice_of_a_gap_is_not():
    room = syn.room("2001", label="Harbor [chat_id=2001]", lane1=[syn.said(0, "ouroboros", "Done.", "2001")])
    sealed = syn.said(1, "human", "Ship it on Friday. " * 20, "2001", owner_side=True)
    notice = {"line": "[Host fact: a retained opening of this project could not be verified] " * 4, "gap": True}
    room["project_words"] = [notice, {**notice}]
    assert _his(_rooms(syn.snapshot(room_facts=room))["2001"]) == 0  # nothing of theirs is here, only the host's notices
    room["project_words"] = [{**sealed, "short": "an address"}, notice]
    rooms = _rooms(syn.snapshot(room_facts=room))
    assert abs(_his(rooms["2001"]) - mf.tokens_of(mv.json_chars(sealed["line"]))) <= 2
    assert rooms["2001"]["label"] == "Harbor [chat_id=2001]"


def test_a_room_all_of_whose_records_are_retold_is_no_row_and_the_memory_without_a_room_has_no_chat_id():
    story = [{**page, "room_id": room, "label": label, **told} for page, room, label, told in zip(syn.placed_pages(3, 900), (
        "3001", "1", "legacy"), ("Quiet [chat_id=3001]", "Main", "Unknown provenance"), ({"told_by": "page-001"}, {}, {"kind": "legacy"}))]
    rooms = _rooms(syn.snapshot(room_facts=syn.room("1"), story=story))
    assert set(rooms) == {"1", "legacy", None} and rooms["legacy"]["label"] == "Unknown provenance"


def test_a_childs_list_of_older_pages_over_two_rooms_is_no_rooms_and_their_quotes_stay_with_their_records():
    story = syn.placed_pages(4, 900)
    for page in story[:2]:
        page.update(room_id="2001", label="Harbor [chat_id=2001]")
    story[0]["quotes"] = [{"speaker": "human", "address": "row:2001@q", "text": "Keep this word for word. " * 12}]
    parent = syn.snapshot(story=story)
    listed = next(ident for step, ident, *_ in mf.degradable_elements(parent) if step == "F5a")
    level = mf._elements(parent).level({("F5a", listed), *(("F5", page["id"]) for page in story)})
    child = dataclasses.replace(syn.snapshot(role="child", story=story, room_facts=syn.room("1"), owner_words=syn.OWNER_WORDS),
                                story_floor=mf.carried_story_floor(mf.story_floor_of(syn.held_plan(parent, level), "max")))
    rooms, older = _rooms(child), "pages by opening, address or count"
    assert rooms["2001"]["kinds"] == {older: rooms["2001"]["estimated_tokens"]}
    assert rooms["2001"]["estimated_tokens"] >= mf.tokens_of(len(story[0]["quotes"][0]["text"]))
    assert older not in rooms["1"]["kinds"] and rooms[None]["kinds"][older] > 0
    assert rooms[None]["kinds"]["my human's words for this work"] > 0


def test_a_start_never_asks_for_the_rooms_so_only_its_facts_row_carries_them(monkeypatch):
    """The system text, the mode, the tools and every form of a start are byte for byte the same with the ledger as where
    asking for it fails the build: only the facts row, after the fit, tells the rooms."""
    import ouroboros.context_view_facts as facts
    from tests import _memory_scale_fixture as scale

    window = _crowded_window(_fact(_start(_core(), 2_000_000, monkeypatch)))

    def started():
        return cf.build_context_fit_plan(None, _core(), {"id": "room01", "usage_category": "consciousness"}, preferred_mode="max",
            tool_schemas=scale.tools(), route_resolver=lambda *_a, **_kw: ({"provider": "test", "model": "test"},
                                                                         ce.CapabilityEvidence(window, "confirmed", "metadata", "room-route")))
    told = started()
    line = memory_facts(told, told.initial_mode)
    with monkeypatch.context() as patch:
        patch.setattr(facts, "kind_chars", lambda *_a, **_k: pytest.fail("a start asked for the ledger"))
        silent = started()
    assert (told.start, told.initial_mode) == (silent.start, silent.initial_mode)
    for mode in mf.MODES:
        assert told.start_schema_names(mode) == silent.start_schema_names(mode) and told.start_schema_names(told.initial_mode)
        assert json.dumps(told.messages_for(mode)) == json.dumps(silent.messages_for(mode))
        assert told.projection(mode).memory_facts == silent.projection(mode).memory_facts
        assert told.projection(mode).estimated_tokens == silent.projection(mode).estimated_tokens
    assert "; by room: Main [chat_id=1] " in line and "; by room: " not in json.dumps(told.messages_for(told.initial_mode))


@pytest.mark.parametrize("mode,window,pages", [("low", 90_000, 40), ("nano", 45_000, 40), ("nano", 0, 100)],
                         ids=["low", "nano", "nano-and-no-known-window"])  # Nano keeps a smaller reply reserve
def test_a_mode_my_human_chose_gets_the_same_split_once_its_view_goes_below_my_tellings(mode, window, pages, monkeypatch):
    """No Max room is priced where my human's own mode is Low or Nano, nor where no window is known. The same ledger then
    says what my memory weighs, by kind and by room, exactly where this view stands by less than my telling; a view that
    keeps every telling says no more than its two sizes, and neither names a gate."""
    from ouroboros.context_view_facts import kind_chars

    def started(window, pages=40):
        core = _core(pages=pages)
        return core, cf.build_context_fit_plan(None, core, {"id": "room01", "usage_category": "consciousness"}, preferred_mode=mode,
            route_resolver=lambda *_a, **_kw: ({"provider": "test", "model": "test"}, ce.CapabilityEvidence(
                window, "confirmed", "metadata", "room-route")))
    monkeypatch.setattr(cf, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    roomy, tight = started(2_000_000), started(window, pages)
    for core, plan in (roomy, tight):
        receipt = plan.projection(plan.initial_mode).memory_facts
        below = bool(mf.untold_forms(core.memory_view, mf.kept_level(core.memory_view, receipt), mf.TELLING_STAGES))
        line = memory_facts(plan, plan.initial_mode)
        assert line.startswith("memory: story ") and "the gate" not in line and "max_room" not in receipt
        assert ("; my shortest tellings by kind: " in line) is below
        if below:
            story, room, _rooms_ = kind_chars(core.memory_view)
            whole = mf.tokens_of(sum(story.values())) + mf.tokens_of(sum(room.values()))
            kinds = line.split("; my shortest tellings by kind: ")[1].split("; by room: ")[0]
            assert sum(int(n.replace(",", "")) for n in re.findall(r" (\d[\d,]*)(?=, [a-z]|$)", kinds)) == whole
            assert "; every room: compact_context(inspect=true)" in line
    assert "; my shortest tellings by kind: " in memory_facts(tight[1], tight[1].initial_mode)


def test_a_failure_after_the_ledger_drops_the_composition_and_never_the_facts_row(monkeypatch):
    import ouroboros.context_view_facts as facts

    plan = _start(_core(), _crowded_window(_fact(_start(_core(), 2_000_000, monkeypatch))), monkeypatch)
    for name in ("telling_parts", "heaviest_rooms"):
        with monkeypatch.context() as patch:
            patch.setattr(facts, name, lambda *_a, **_k: (_ for _ in ()).throw(KeyError(name)))
            line = memory_facts(plan, "low")
        assert line.startswith("Max room in this captured build: ") and "by room" not in line and "pages whole " not in line
    assert "; by room: Main [chat_id=1] " in memory_facts(plan, "low")


def test_the_words_of_the_table_name_the_reader_that_lists_every_untold_row(tmp_path):
    """A far room whose replies a finish read and folded, stored in another order than sent: the reader the table's words
    name lists all five rows, by runs whose own readers return them."""
    from ouroboros import dialogue_store as ds
    from ouroboros.context_view_facts import ROOMS_BASIS
    from ouroboros.tools.registry import ToolContext, ToolRegistry
    from tests import _memory_inventory_shared as shared

    rooms, far = shared.world(tmp_path), 87436
    for minute, text, direction, extra in ((2, "First in storage.", "out", {"delegation_role": "root"}),
                                           (1, "First by send time.", "out", {"delegation_role": "root"}),
                                           (3, "Last in both orders.", "out", {"delegation_role": "root"}),
                                           (4, "Finished.", "system", {"type": "task_summary", "fold_read": True,
                                            "summary_kind": "terminal_root_projection", "wake_summary": "The three replies settled."})):
        ds.append(tmp_path, "chat", shared.msg(f"2026-09-10T00:0{minute}:00Z", text, chat_id=far, direction=direction,
                                              source="presence:test", task_id="fold0001", **extra))
    ds.append(tmp_path, "chat", shared.msg("2026-09-10T00:00:00Z", "Imported arrival.", chat_id=far, source="presence:test",
                                          type="place_arrival", historical_import={"authorship": "platform_account"}))
    snapshot = mv.capture_memory_view(tmp_path, {"id": "look0001", "chat_id": rooms["beta"]},
                                      dataclasses.replace(mv.ROLE_DEFAULTS["integrator"], room_id=str(rooms["beta"])))
    assert _rooms(snapshot)[str(far)]["estimated_tokens"] > 0
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    registry._ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="look0001", current_chat_id=rooms["beta"])
    [printed] = re.findall(r"memory_read\(room_id='…', members=true\)", ROOMS_BASIS)
    listed = registry.execute("memory_read", {"room_id": str(far), "members": True})
    assert printed and "untold rows: 5 in " in listed
    shown = "".join(registry.execute("memory_read", {"room_id": str(far), "rows": True, "from": first, "to": last}) for first, last in
                    set(re.findall(r"rows=true, from='([^']+)', to='([^']+)'", listed)))
    assert all(text in shown for text in ("First in storage.", "First by send time.", "Last in both orders.", "Finished.", "Imported arrival."))


def test_the_heaviest_record_opens_by_the_reader_the_ledger_prints(tmp_path):
    from ouroboros.context_view_facts import heaviest_rooms, kind_chars
    from ouroboros.tools.registry import ToolContext, ToolRegistry
    from tests.test_memory_view_room import MAIN_TASK, _install, _view

    rooms, _rows = _install(tmp_path)
    snapshot, _text = _view(tmp_path, MAIN_TASK)
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    registry._ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="look0001", current_chat_id=1)
    listed = _rooms(snapshot)
    assert {"1", str(rooms["alpha"]), str(rooms["beta"])} <= set(listed)
    record = listed["1"]["heaviest_record"]
    assert f"memory_read(node_id='{record['id']}')" in heaviest_rooms(kind_chars(snapshot)[2])
    assert "Old Main talk." in registry.execute("memory_read", {"node_id": record["id"]})
    assert "Old Main talk." in registry.execute(record["read"]["tool"], record["read"]["arguments"])


def test_the_mode_says_since_when_this_conversation_stands_whole_and_never_calls_itself_temporary():
    """The line called a Low of many weeks temporary and said nothing of what it left standing. In any mode it now gives
    the time after which every untold row of this conversation is whole, and only where one of them is not."""
    from ouroboros.context_view_facts import mode_words
    from ouroboros.memory_forms import mark_reply_protection
    lane = [syn.spoken(n, "ouroboros", 900) for n in range(6)]
    snapshot = syn.snapshot(room_facts=syn.room(lane1=lane))

    def said(*short, preferred="max", mode="low"):
        level = mf.level_with(snapshot, mv.FULL_VIEW, [f"F2:{lane[n]['address']}" for n in short])
        facts = mf.view_facts(snapshot, level, window_tokens=200_000, mode=mode, allowances={})
        return mode_words(SimpleNamespace(preferred_mode=preferred, projection=lambda _mode: SimpleNamespace(memory_facts=facts)), mode)
    after = "; this input aside, the untold talk here is whole from its 2026-09-08 00:0{}Z row on"
    assert said().startswith("low for this window (my human's mode: max)") and "whole" not in said()
    assert said(0, 2) == said() + after.format(3)
    assert said(1, preferred="low") == "low" + after.format(2) and said(preferred="low") == "low"
    assert said(5) == said() + "; this input aside, even the newest row of the untold talk here is short"
    # The message a wake answers is left aside, since its own frame carries it: another message there is not, nor is a
    # reply of mine filed under the same id.
    newest, lane[5]["ref"] = said(5), "chat 7 / Ev1"
    for facts, event, aside in (({"kind": "human"}, "Ev2", False), ({"kind": "ouroboros"}, "Ev1", False), ({"kind": "human"}, "Ev1", True)):
        lane[5].pop("program_source", None)
        lane[5].update(facts)
        mark_reply_protection(lane, {"chat_id": 7, "metadata": {"client_message_id": event}})
        assert said(5) == (said() if aside else newest)
    assert said(4, 5) == newest and said(2, 5) == said(2)
    # My human's own message opens a turn under its id too: it stands whole in the room, so it is counted there.
    lane[5].update(owner_side=True, answered=False)
    mark_reply_protection(lane, {"chat_id": 7, "metadata": {"client_message_id": "Ev1"}})
    assert lane[5]["immune"] and not lane[5]["answered"] and said(4) == said() + after.format(5)
    lane[5].update(kind="ouroboros", owner_side=False)
    # A program's late note stands by its address in every view, so it hides nothing of the talk around it: a start that held
    # hours of it whole said that it began at the newest such note. A short reply still ends it, before the note or after it.
    whole = said()
    lane[3].update(kind="program", program_source="late_result")
    assert said() == whole and "untold talk" not in whole
    assert said(0) == whole + after.format(1) and said(2) == said(0, 2) == whole + after.format(4) and said(4) == whole + after.format(5)
    # A saved start from before the fact was kept says nothing of it.
    old = SimpleNamespace(preferred_mode="low", projection=lambda _mode: SimpleNamespace(memory_facts={"floor": {}}))
    assert mode_words(old, "low") == "low"

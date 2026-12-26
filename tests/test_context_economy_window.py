"""An economy target versus the physical window, at the consumers of #1727, #1728 and #1527.

Owner decisions: 2026-10-11 1A (a read the mind chose answers to the real window; the economy
rests on its own folding) and 2A (while the request fits, the shown history is not re-cut);
2026-10-13 A (an unknown window is not replaced by the target for a chosen read) and A (Nano
delivers the task text while it physically fits). Each case runs the production consumer -- the
batch delivery the loop calls, the facts line, the route rebind, the account reprepare, the cold restore,
the refusal rung and the plan builder, and the whole loop up to a fake Claudexor gateway's received requests --
on synthetic data; no provider, model or installation data is read, and no provider cache is claimed.
"""
from __future__ import annotations

from ouroboros.memory_view_job import canonical_view
import copy
import dataclasses
import json
import math
from types import SimpleNamespace

import pytest

from ouroboros import artifacts
from ouroboros.capability_evidence import utc_now_iso
from ouroboros.context_budget import RECLAIM_LOW_WATER_DIVISOR
from ouroboros.memory_inventory import VIEW_TRACE_KEY
from ouroboros.tools.tool_result import ToolResult
from tests import _memory_inventory_shared as shared
from tests._native_model_testing import run_simulated_model_loop as _run
from tests._tool_result_delivery_shared import measured_fit
from tests._usage_store_testing import attempt_rows_in_start_order
from tests.test_llm_claudexor import MODEL, ROUTE, result
from tests.test_llm_claudexor import setup as gateway_fixture
from tests.test_model_wait import live_wait as wait_fixture
from tests.test_subscription_main_wait import main_call as main_call_fixture
from tests.test_tool_result_delivery import _ctx, _deliver, _row, _source_ref, _view_json
from tests._context_fit_fixtures import _built, _built_with_map_parts, _rebind, _refusal_ctx

# The production send: the real loop, rebind, LLMClient, Claudexor serializer and physical ledger before a fake gateway.
setup, live_wait, main_call = gateway_fixture, wait_fixture, main_call_fixture
TARGET, RESERVE = 40_000, 5_000
OWNER = {"role": "user", "content": "Owner, while the batch ran: keep the old API alive. " * 60}
_LONG_TAIL_CONTENT = "LATER REAL MATERIAL " * 30_000
_GIANT_LINE_COUNT = 20_000
_GIANT_MODULE_OF = "".join(f"row {n:07d} of the giant module: payload payload payload\n" for n in range(_GIANT_LINE_COUNT)) \
    + "LAST LINE: keep the old API alive\n"
_GIANT_MODULE_COLON = "".join(f"row {n:07d}: payload payload payload payload payload\n" for n in range(_GIANT_LINE_COUNT)) \
    + "LAST LINE: keep the old API alive\n"


def _batch(tmp_path, *, window, read_args=None, read_chars=240_000):
    """A completed mixed batch through ``process_tool_results``: a page the call asked for, an unasked
    producer-wrapped build log, a tiny unasked result and owner words that arrived meanwhile."""
    ctx = _ctx(tmp_path)
    ctx._pending_owner_dialogue = [dict(OWNER)]
    page = "".join(f"line {n:06d} of the module\n" for n in range(read_chars // 25))
    log = "build step " * 8_000
    typed = ToolResult(status="ok", code="OK", text=log + "\n[host] slow build", producer_text=log,
                       host_annotations=("[host] slow build",))
    rows = [_row("read", "read_file", page, args=read_args or {"path": "m.py", "start_line": 1, "max_lines": 10_000}),
            _row("make", "run_command", typed.text, args={"cmd": ["make"]}, typed=typed),
            _row("tiny", "run_command", "ok", args={"cmd": ["true"]})]
    candidates = []
    measure = measured_fit(window=window, target=TARGET, reserve=RESERVE)

    def fit(messages, schemas):  # the round's Main measurement; records each complete candidate it saw
        candidates.append(copy.deepcopy(messages))
        return measure(messages, schemas)

    messages, trace = _deliver(ctx, rows, fit, messages=[{"role": "user", "content": "Assignment: read m.py."}])
    return ctx, page, messages, trace, candidates, measure


def test_a_chosen_page_above_the_target_inside_a_known_window_arrives_whole(tmp_path):
    ctx, page, messages, trace, calls, fit = _batch(tmp_path, window=200_000)
    receipt = trace["tool_result_delivery"][0]
    assert messages[1]["content"] == page and "result_partial" not in trace["tool_calls"][0]  # byte-identical
    assert receipt["status"] == "projected" and receipt["capacity_tokens"] == 200_000
    assert receipt["boundary_tokens"] == TARGET and receipt["target_excess_tokens"] > 0
    assert receipt["requested_room_tokens"] > receipt["free_tokens"]
    # The unasked log keeps the economy: no target room is left after the page, so it shows by address.
    log = _view_json(messages[2]["content"])
    assert log["shown_ranges"] == [] and trace["tool_calls"][1]["result_source_status"] == "ready"
    assert "[host] slow build" in messages[2]["content"] and "PRODUCER_RESULT_SOURCE_JSON=" in messages[2]["content"]
    assert messages[3]["content"] == "ok"  # anti-growth: a tiny result is never replaced by a longer envelope
    # One complete candidate: owner words and the producer footer were measured with the bodies, and the
    # published transcript (the owner words after the tool block) is a measured candidate that fits.
    assert messages[4] == OWNER and all(OWNER in candidate for candidate in calls)
    published = [{key: row[key] for key in ("role", "tool_call_id", "content")} for row in messages[1:4]]
    assert published in [candidate[1:4] for candidate in calls]
    assert fit(messages, [])["estimated_input_tokens"] + RESERVE <= 200_000
    assert artifacts.read_actor_source_bytes(tmp_path, ctx.task_id, _source_ref(messages[2]["content"])).decode()


def test_only_the_window_cuts_a_chosen_page_and_an_unfit_minimum_stays_named(tmp_path):
    ctx, page, messages, trace, calls, fit = _batch(tmp_path, window=30_000)
    receipt = trace["tool_result_delivery"][0]
    view = _view_json(messages[1]["content"])
    assert receipt["status"] == "projected" and view["shown_ranges"] and view["omitted_ranges"]
    assert trace["tool_calls"][0]["result_source_view"]["requested"] is True
    stored = artifacts.read_actor_source_bytes(tmp_path, ctx.task_id, _source_ref(messages[1]["content"])).decode()
    assert stored == page and fit(messages, [])["estimated_input_tokens"] + RESERVE <= 30_000
    (tmp_path / "tiny").mkdir()
    _ctx2, _page2, _messages2, trace2, _calls2, _fit2 = _batch(tmp_path / "tiny", window=600)
    assert trace2["tool_result_delivery"][0]["status"] == "minimum_view_unfit"


def test_an_unknown_window_keeps_the_chosen_form_and_the_unasked_economy(tmp_path):
    ctx, page, messages, trace, calls, _fit = _batch(tmp_path, window=None)
    receipt = trace["tool_result_delivery"][0]
    assert receipt["status"] == "capacity_unknown" and receipt["capacity_tokens"] is None  # never a fit or unfit claim
    assert messages[1]["content"] == page  # not pre-cut by the target
    assert _view_json(messages[2]["content"])["shown_ranges"] == []
    eighth = math.ceil(TARGET / RECLAIM_LOW_WATER_DIVISOR)
    assert receipt["unsolicited_allowance_tokens"] <= eighth and receipt["unsolicited_body_tokens"] <= eighth
    # A named head/tail view is honoured exactly, however far past the target.
    text = "H" * 150_000 + "MIDDLE" + "T" * 150_000
    rows = [_row("view", "run_command", text, args={"cmd": ["x"], "view_head_chars": 150_000, "view_tail_chars": 50_000})]
    (tmp_path / "view").mkdir()
    messages2, trace2 = _deliver(_ctx(tmp_path / "view"), rows, measured_fit(target=TARGET, reserve=RESERVE))
    assert _view_json(messages2[0]["content"])["shown_ranges"] == [[0, 150_000], [len(text) - 50_000, len(text)]]
    assert trace2["tool_result_delivery"][0]["status"] == "capacity_unknown"


PLAIN, ESCAPED = "ordinary module source line\n", '\t"\\'  # one and two serialized chars per char


def _mixed(tmp_path, page, log, *, window):
    """A chosen page beside an unasked log of another density, priced by the real request serializer."""
    rows = [_row("read", "read_file", page, args={"path": "m.py", "start_line": 1, "max_lines": 10_000}),
            _row("make", "run_command", log, args={"cmd": ["make"]})]
    fit = measured_fit(window=window, target=TARGET, reserve=RESERVE)
    messages, trace = _deliver(_ctx(tmp_path), rows, fit)
    return messages, trace["tool_result_delivery"][0], fit(messages, [])["estimated_input_tokens"] + RESERVE


@pytest.mark.parametrize("window", [65_000, None])
def test_a_plain_chosen_page_stays_whole_beside_a_heavily_escaped_unasked_log(tmp_path, window):
    """Review rl-20261013T122953: one batch-average density, raised by the escaped log, cut a page that fits
    the window whole beside the log's address (57,542 of 65,000 tokens with the reserve)."""
    page, log = PLAIN * 7_200, ESCAPED * 120_000
    messages, receipt, sent = _mixed(tmp_path, page, log, window=window)
    assert messages[0]["content"] == page  # byte-identical
    assert _view_json(messages[1]["content"])["shown_ranges"] == []  # the page left no target room for the log
    assert receipt["unsolicited_body_tokens"] == 0 and TARGET < sent <= 65_000
    assert receipt["status"] == ("projected" if window else "capacity_unknown")


def test_an_escaped_unasked_log_keeps_its_eighth_beside_a_plain_chosen_page(tmp_path):
    """At the batch average the log looked inside its eighth and arrived whole; measured beside the
    chosen page its real cost is over the eighth, so it is cut to it while the page stays whole."""
    page, log = PLAIN * 2_860, ESCAPED * 4_000
    messages, receipt, sent = _mixed(tmp_path, page, log, window=200_000)
    eighth = math.ceil(TARGET / RECLAIM_LOW_WATER_DIVISOR)
    assert messages[0]["content"] == page and sent <= TARGET
    assert receipt["whole_tokens"] - receipt["chosen_tokens"] > eighth  # the whole log
    assert _view_json(messages[1]["content"])["shown_ranges"]  # a head and tail, not the address alone
    assert 0 < receipt["unsolicited_body_tokens"] <= receipt["unsolicited_allowance_tokens"] == eighth


@pytest.mark.parametrize("page, log", [(PLAIN * 14_300, ESCAPED * 120_000), (ESCAPED * 100_000, PLAIN * 12_000)],
                         ids=["plain-page", "escaped-page"])
def test_a_chosen_page_the_window_cannot_hold_fills_it_at_its_own_density(tmp_path, page, log):
    messages, receipt, sent = _mixed(tmp_path, page, log, window=65_000)
    assert receipt["status"] == "projected" and _view_json(messages[0]["content"])["omitted_ranges"]
    assert 65_000 * 0.97 <= sent <= 65_000  # no start allowance is reapplied after a chosen read
    assert _view_json(messages[0]["content"])["facts"]["cut_reason"] == "chosen_body_exceeds_usable_input"
    assert _view_json(messages[1]["content"])["shown_ranges"] == []


def _facts(monkeypatch, **usage):
    from ouroboros import pricing
    from ouroboros.loop_messages import context_facts_line

    monkeypatch.setattr(pricing, "get_pricing", lambda **_kw: {})
    ctx = SimpleNamespace(accumulated_usage=usage, round_idx=3, active_context_mode="low", active_model="m",
                          messages=[{"role": "system", "content": "S"}, {"role": "user", "content": "go"}],
                          tool_schemas=[], context_fit_plan=SimpleNamespace(provider=""))
    return context_facts_line(ctx)


def test_the_facts_line_names_window_room_and_target_excess_apart(monkeypatch):
    # A measured input: this conversation's round 2 was accepted at 290,000 tokens (``context_anchor``).
    base = {"_context_prompt_estimate": 300_000, "_context_reply_allowance_tokens": 65_536,
            "_context_response_reserve_tokens": 65_536, "_context_target_total_tokens": 250_000,
            "_context_anchor_input_tokens": 290_000, "_context_anchor_round": 2}
    line = _facts(monkeypatch, **base, _context_capacity_total_tokens=500_000)
    assert "free ~134,464" in line and "over target 50,000" in line and "fit reserve" not in line
    assert "round 2 accepted 290,000, +10,000 since" in line
    unknown = _facts(monkeypatch, **base, _context_capacity_total_tokens=None)
    assert "window unknown" in unknown and "free unknown" in unknown and "over target 50,000" in unknown
    nano = _facts(monkeypatch, **{**base, "_context_prompt_estimate": 60_000, "_context_response_reserve_tokens": 8_192,
                                  "_context_target_total_tokens": 85_000}, _context_capacity_total_tokens=200_000)
    assert "planned reply cap 65,536 (fit reserve 8,192) | predicted free ~131,808 |" in nano
    assert "target room 16,808 (fit reserve 8,192)" in nano
    cold = _facts(monkeypatch, **{**base, "_context_anchor_input_tokens": None}, _context_capacity_total_tokens=500_000)
    assert "predicted free ~134,464" in cold and "cold chars/4 estimate" in cold
    assert "planned reply cap 65,536 | predicted free" in cold
    witness = _facts(monkeypatch, **{**base, "_context_anchor_input_tokens": None,
                                   "_context_measurement_basis": "fresh_model_usage"},
                     _context_capacity_total_tokens=500_000)
    assert "predicted free ~134,464" in witness and "fresh same-model" in witness
    # A size refusal's own density counts every candidate its passes change: an estimate, never a stated count.
    refused = _facts(monkeypatch, **base, _context_measurement_basis="refused_input", _context_capacity_total_tokens=500_000)
    assert ("input ~300,000 before this line (host estimate at the density of the size-refused request: its "
            "provider-stated input over its estimate)") in refused and "input of this refused request" not in refused


def test_the_facts_line_states_the_time_a_work_stood_in_the_installs_own_queue(monkeypatch):
    """The mind starts the parallel works that fill a model's queue, so it reads what the queue cost this work so
    far (``loop_transport.slot_wait_note`` counts it); a work that never queued reads nothing about it."""
    queued = _facts(monkeypatch, _slot_waited_sec=750.0)
    assert "| waited 12.5 min so far in line under this install's Requests at once per model limit |" in queued
    for seconds, words in ((0.6, "waited 1 s so far"), (2.4, "waited 2 s so far"), (59.4, "waited 59 s so far")):
        short = _facts(monkeypatch, _slot_waited_sec=seconds)  # a wait under a minute is seconds, never "0.0 min"
        assert f"| {words} in line under this install's" in short and " 0.0 min" not in short
    for usage in ({}, {"_slot_waited_sec": 0.0}):
        assert "Requests at once per model" not in _facts(monkeypatch, **usage)


# --- #1728: a technical rebind keeps the sent view while it fits -----------------------------------

def _wire(monkeypatch, messages):
    """The OpenRouter send copy of ``messages``: its leading system items are the cacheable prefix."""
    from ouroboros.llm import LLMClient

    monkeypatch.setattr(LLMClient, "_SUPPORTED_PARAMS_FETCHED", True, raising=False)
    monkeypatch.setattr("ouroboros.pricing._fetch_live_rows", lambda *_a, **_kw: {})
    monkeypatch.setenv("OPENROUTER_API_KEY", "unused")
    client = LLMClient(api_key="unused")
    target = client._resolve_remote_target("openai/gpt-6-sol")
    payload = client._build_remote_kwargs(target, copy.deepcopy(messages), "high", 512, "auto", None, [], skip_capability_fetch=True)
    return [m for m in payload["messages"] if m["role"] == "system"]


@pytest.mark.parametrize('book_chars,excess,expected,deeper', [
    (240_000, -1_000, 'max', False), (240_000, 5_000, 'max', False),
    (240_000, 45_000, 'low', False), (240_000, 98_000, 'low', True), (0, 98_000, 'max', True),
], ids=['fitting', 'tellings-pay', 'maps-pay', 'remainder-after-maps', 'nothing-from-maps'])
def test_a_max_rebind_charges_tellings_then_maps_at_the_admitted_line(tmp_path, monkeypatch, book_chars, excess, expected, deeper):
    from ouroboros import context_fit as cf, memory_floor as mf, memory_view as mv
    from ouroboros.memory_forms import stage_of
    from tests._memory_view_synthetic import pages, room, said, snapshot

    # The Low frame's saving is the Body Map at its parts (a Map of ``book_chars`` whole); without a Map, nothing.
    core, build = (_built_with_map_parts(tmp_path / 'w', monkeypatch, headings=book_chars // 1_030,
                                         body="Its facts in detail. " * 48, ratio=1) if book_chars
                   else _built(tmp_path / 'w', monkeypatch, books=0, ratio=1))
    initial = build(1_000_000)
    owner = said(1, 'human', 'Keep my requirement verbatim; this is governing.', owner_side=True, immune=True)
    story = [{**page, **({'lead_rule': True} if i < 16 else {})} for i, page in enumerate(pages(48, 12_000))]
    memory = snapshot(story=story, room_facts=room(lane1=[owner]))
    core = dataclasses.replace(core, memory_view=canonical_view(memory))
    books = {m: cf._governance_blocks(None, core, mode=m) for m in ('max', 'low')}
    view, _ = cf._view_projections(core, books, initial.user_content_json, preferred='max', tool_schemas=[],
        window_tokens=0, known_window=False, output_reserve=initial.output_reserve_tokens, ratio=1)
    plan = dataclasses.replace(initial, core=core, max_projection=dataclasses.replace(initial.max_projection,
        system_content_json=json.dumps(view['max'][0]), memory_facts=view['max'][1]))
    messages = [*plan.messages_for('max'), {'role': 'user', 'content': 'Owner append, beyond the captured memory.'}]
    tail = copy.deepcopy(messages[1:])
    raw = cf.estimate_context_prompt_tokens(messages, [])
    window = raw + 8_192 - excess
    rebound, mode, event = _rebind(monkeypatch, tmp_path / 'tight', plan, messages, window=window, start_mode='max')

    assert mode == expected and rebound.preferred_mode == 'max' and rebound.start == plan.start
    assert event['effective_mode'] == expected and event['view_kept'] is (excess < 0)
    assert messages[1:] == tail
    if excess < 0:
        assert messages[0] == plan.max_projection.system_message()
        return
    free = window - 8_192 - cf.estimate_context_prompt_tokens(messages, [])
    room_needed = math.ceil(window / RECLAIM_LOW_WATER_DIVISOR)
    assert free >= room_needed
    facts = rebound.projection(mode).memory_facts
    assert facts['floor']['target_tokens'] is None and not facts['floor']['by_budget']
    level = mf.kept_level(memory, facts)
    deep = [ident for step, ids in level.addressed for ident in ids
            if stage_of(memory, step, ident) not in mf.TELLING_STAGES]
    assert bool(deep) is deeper
    assert owner['line'] in mv.render_room(memory, level)
    if expected == 'low' and not deeper:  # maps pay most of the goal; do not adopt the discarded Max trial's 16 cuts
        assert 0 < sum(dict(level.steps).values()) < 16
        assert free < room_needed + 3_100  # one 12k-char record's step, rounded on the actual envelope
    if deeper:
        older = sorted({ident for ident in deep if ident.startswith('page-')})
        assert 0 < len(older) < 32 and older == [f'page-{i:03}' for i in range(16, 16 + len(older))]


def _long_tail(plan):
    return plan.messages_for("low") + [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "big", "type": "function", "function": {
            "name": "read_file", "arguments": json.dumps({"path": "big.py", "start_line": 1, "max_lines": 9_000})}}]},
        {"role": "tool", "tool_call_id": "big", "content": _LONG_TAIL_CONTENT}]  # ~150K: past the Low target



def _short_book_plan(monkeypatch, story, *, development_md="", required=False):
    from ouroboros import capability_evidence as ce, context_fit as cf
    from tests._memory_view_synthetic import room, snapshot

    monkeypatch.setattr(cf, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    memory = snapshot(story=story, room_facts=room("1"))
    return cf.build_context_fit_plan(None, cf.ContextCore(
        "Core", "BIBLE", "", development_md, "Identity", "Facts", '"Assignment"',
        memory_view=canonical_view(memory), development_required=required), {"id": "short-books", "chat_id": 1},
        preferred_mode="max", tool_schemas=[], route_resolver=lambda *_a, **_kw: (
            {"model": "original", "provider": "p"}, ce.CapabilityEvidence(1_000_000, "confirmed", "metadata", "home")))


def test_an_unrestricted_rebind_can_restore_detail_spent_only_in_the_telling_trial(tmp_path, monkeypatch):
    from ouroboros.context_budget import NANO_MIN_HEADROOM_TOKENS as HEADROOM
    from ouroboros.context_fit import estimate_context_prompt_tokens as price
    from tests._memory_view_synthetic import pages

    short = [{**page, "lead_rule": True} for page in pages(2, 8_000)]
    long = {**pages(1, 0)[0], "id": "long-page", "text": "Untold record. " + "Unretold evidence " * 4_000}
    plan = _short_book_plan(monkeypatch, [*short, long])
    messages = [*plan.messages_for("max"), OWNER]
    raw = price(messages, [])
    window = raw + HEADROOM - 8_000  # even both tellings together cannot pay the excess
    tail = copy.deepcopy(messages[1:])
    rebound, mode, _event = _rebind(monkeypatch, tmp_path / "tight", plan, messages, window=window, start_mode="max")
    cuts = {ident for _step, ident in _addressed(rebound, mode)}
    after = price(messages, [])
    print({"before": raw, "after": after, "admitted": window - HEADROOM, "cuts": sorted(cuts)})
    assert mode == "max" and messages[1:] == tail
    assert long["id"] in cuts and {page["id"] for page in short}.isdisjoint(cuts)
    assert window - HEADROOM - after >= math.ceil(window / RECLAIM_LOW_WATER_DIVISOR)


def test_nano_cannot_buy_room_by_leaving_its_required_handbook_off_the_scale(tmp_path, monkeypatch):
    from ouroboros.context_budget import NANO_MIN_HEADROOM_TOKENS as HEADROOM
    from ouroboros.context_fit import estimate_context_prompt_tokens as price
    from tests._memory_view_synthetic import pages

    # A task that requires the handbook carries it whole as its own block in every mode, Max included: Nano's
    # price counts it as Max's does (``required_book_tokens`` is the same in every mode).
    plan = _short_book_plan(monkeypatch, pages(1, 800), required=True,
                            development_md="# Development\n\n## Review\n\n" + "Required handbook. " * 12_000)
    messages = [*plan.messages_for("max"), OWNER]
    raw = price(messages, [])
    window = raw + HEADROOM - 4_000  # not the additive charge of a handbook (Max already carried it)
    assert plan.core.required_book_tokens() > 0
    assert all("Required handbook." in plan.projection(m).system_content_json for m in ("max", "nano"))
    rebound, mode, _event = _rebind(monkeypatch, tmp_path / "tight", plan, messages, window=window, start_mode="max")
    sizes = {m: price(rebound.reproject_transcript(messages, m), []) for m in ("max", "nano")}
    print({"before": raw, "candidates": sizes, "admitted": window - HEADROOM, "selected": mode})
    assert mode == "max" and sizes["max"] <= sizes["nano"]  # Nano buys nothing: the handbook is on its scale too
    assert "Required handbook." in json.dumps(rebound.reproject_transcript(messages, "nano"))
    assert "Required handbook." in rebound.projection(mode).system_content_json and messages[-1] == OWNER


def test_a_rebind_keeps_the_sent_view_on_a_smaller_fitting_window_and_unfolds_nothing(tmp_path, monkeypatch):

    _core, plan = _built(tmp_path / "w", monkeypatch)
    low = plan(1_000_000, preferred="low", tool_schemas=[])
    messages = _long_tail(low)
    sent, wire = copy.deepcopy(messages[0]), _wire(monkeypatch, messages)
    # Another account on a smaller window with another density: the request still fits, so nothing is re-cut.
    rebound, mode, event = _rebind(monkeypatch, tmp_path / "a", low, messages, window=400_000, ratio=1.2)
    assert mode == "low" and messages[0] == sent and _wire(monkeypatch, messages) == wire and event["view_kept"] is True
    assert rebound.projection("low").memory_facts == low.projection("low").memory_facts
    assert rebound.window_tokens == 400_000 and rebound.projection("low").calibration_ratio == 1.2
    assert rebound.projection("low").estimated_tokens > low.projection("low").estimated_tokens  # the real tail, measured
    # A shorter tail on a larger window, then an unknown one: still the same bytes, no unfolding.
    messages[:] = messages[:2]
    for window, status in ((2_000_000, "asserted"), (0, "failed")):
        again, _mode, event = _rebind(monkeypatch, tmp_path / f"b{window}", rebound, messages, window=window, status=status)
        assert messages[0] == sent and event["view_kept"] is True
        assert again.projection("low").memory_facts == low.projection("low").memory_facts


def test_a_rebind_narrows_a_view_the_window_cannot_hold_from_its_own_level_and_takes_its_room(tmp_path, monkeypatch):
    """A view that fits its new window is kept byte for byte (the tests around this one). A view the window cannot
    hold is written again anyway, so with its excess it is asked a wall's slack, one eighth of the window, and not
    left at the window's very edge, where the next tool result would meet the same wall (owner, 30 Sep 2026: a fold
    returns to the room line). Nothing unfolds, no owner target is applied again, and the tail is never touched."""

    _core, plan = _built(tmp_path / "w", monkeypatch)
    low = plan(1_000_000, preferred="low", tool_schemas=[])
    messages = _long_tail(low)
    measured = low.reproject_for_route(window_tokens=1_000_000, known_window=True, ratio=1.0, output_reserve=65_536,
                                       tool_schemas=[], start_mode="low", current_messages=messages)
    tight = measured.projection("low").estimated_tokens + 8_192 - 1  # one token past the stated total less the reply floor
    old = low.projection("low").memory_facts["floor"]
    rebound, mode, event = _rebind(monkeypatch, tmp_path / "n", low, messages, window=tight)
    floor = rebound.projection("low").memory_facts["floor"]
    assert mode == "low" and event["view_kept"] is False and messages[0] == rebound.projection("low").system_message()
    assert all(floor["steps"].get(step, 0) >= count for step, count in old["steps"].items())  # nothing unfolds
    assert rebound.projection("low").memory_facts["host_sections_addressed"]  # host views pay before memory detail
    assert floor["by_budget"] == old["by_budget"] and floor["budget_allowance_tokens"] is None  # no target refold
    # One eighth of the window is asked for the work as a wall's pass asks its slack (never a start's margin): memory's
    # detail and ordinary host forms pay it, and where they cannot make all of it they give what they hold.
    most = low.reproject_for_route(window_tokens=1_000_000, known_window=True, ratio=1.0, output_reserve=65_536,
                                   tool_schemas=[], start_mode="low", current_messages=_long_tail(low), slack_tokens=10**7)
    shed = measured.projection("low").estimated_tokens - rebound.projection("low").estimated_tokens
    assert shed >= math.ceil(tight / 8) or floor["steps"] == most.projection("low").memory_facts["floor"]["steps"]
    assert floor["allowance_tokens"] == floor["physical_allowance_tokens"]  # a held view borrows no start margin
    assert sum(floor["steps"].values()) > sum(old["steps"].values())  # memory's detail made that room
    assert messages[1:] == _long_tail(low)[1:]  # the actual tail is never touched


@pytest.mark.parametrize("same_route", [True, False])
def test_a_rebind_uses_only_the_exact_routes_accepted_lower_bound(tmp_path, monkeypatch, same_route):
    """Acceptance keeps the window known, raises its lower bound and never crosses accounts."""
    from ouroboros.context_anchor import record_input_anchor
    from ouroboros import capability_evidence as ce

    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path / "evidence")
    _core, plan = _built(tmp_path / "w", monkeypatch)
    low = plan(1_000_000, preferred="low", tool_schemas=[])
    messages = _long_tail(low)
    measured = low.reproject_for_route(window_tokens=1_000_000, known_window=True, ratio=1.0, output_reserve=65_536,
                                       tool_schemas=[], start_mode="low", current_messages=messages)
    tight = measured.projection("low").estimated_tokens + 8_192 - 1  # one token past what this stated total admits
    accepted = tight + 80_000
    usage = {"_last_round_cache_usage": {"prompt_tokens": accepted, "provider": "p"},
             "_context_raw_input_tokens": accepted}
    record_input_anchor(usage, SimpleNamespace(model="m2", provider="p", output_reserve_tokens=65_536,
        route_fp=f"r-{tight}" if same_route else "another-account"), round_idx=7, estimate_tokens=accepted)
    old = low.projection("low").memory_facts["floor"]
    rebound, mode, event = _rebind(monkeypatch, tmp_path / "n", low, messages, window=tight, usage=usage)
    assert mode == "low" and event["view_kept"] is same_route
    # An accepted input above the stated total replaces it as an input bound; the reply stays beside it.
    assert rebound.window_tokens == (accepted + 65_536 if same_route else tight)
    steps = rebound.projection("low").memory_facts["floor"]["steps"]
    assert all(steps.get(step, 0) >= count for step, count in old["steps"].items())  # nothing unfolds
    assert (steps == old["steps"]) is same_route  # the account that must narrow takes its work room with it
    assert bool(rebound.projection("low").memory_facts.get("host_sections_addressed")) is not same_route


@pytest.mark.parametrize("route,prepared,slack", [
    ("same", 30_000, 15_000), ("same", -5_000, -2_500), ("same", -5_000, -10_000)],
    ids=["caption-added", "image-withheld", "image-withheld-narrow"])
def test_a_rebind_keeps_a_view_exactly_when_the_rounds_carried_input_fits_it(tmp_path, monkeypatch, route, prepared,
                                                                             slack):
    """Review rl-20261104T011620, on a hand-written anchor (no VLM, caption model or provider runs): the accepted
    send's preparation put ``prepared`` estimator tokens between its bytes (B = U) and its transcript's P, as a
    caption longer than the image proxy (+30,000) or a withheld image or shorter caption (-5,000) would. The rebind
    sized the view at P' * U / B: it kept a Low view the round's own U + (P' - P) * U / B overfilled by 15,006, or
    lowered Low to Nano where that estimate fits. A view is kept exactly when the round's measurement of it fits; an
    added caption stays tokens at U / B, never a density. This window holds a Low start, so a view over it narrows its
    memory and stays Low: what is left over the line is the transcript's, for the round's own passes. Another account's
    anchor, an estimator window (raw, as the round) and an unknown window change nothing."""
    from ouroboros import capability_evidence as ce, loop
    from ouroboros.context_anchor import record_input_anchor

    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path / "evidence")
    _core, plan = _built(tmp_path / "w", monkeypatch)
    low = plan(1_000_000, preferred="low", tool_schemas=[])
    messages = _long_tail(low)
    shown = copy.deepcopy(messages)
    raw = low.reproject_for_route(window_tokens=1_000_000, known_window=True, ratio=1.0, output_reserve=65_536, tool_schemas=[],
                                  start_mode="low", current_messages=messages).projection("low").estimated_tokens
    # Between the shown bytes and the input carried, on a total that holds the reply too: there Nano's smaller
    # reserve is real room (a total nothing has proved admits the same input in every mode).
    window = 0 if route == "unknown" else raw + 65_536 + slack
    usage = {"_last_round_cache_usage": {"prompt_tokens": raw + prepared, "provider": "p"}, "_context_raw_input_tokens": raw}
    record_input_anchor(usage, SimpleNamespace(model="m2", provider="p", output_reserve_tokens=65_536, route_fp=(
        "another-account" if route == "another-account" else f"r-{window}")), round_idx=7, estimate_tokens=raw + prepared)
    rebound, mode, event = _rebind(monkeypatch, tmp_path / "n", low, messages, window=window, usage=usage,
                                   status="failed" if route == "unknown" else "asserted", holds_reply=True,
                                   facts={"basis": "estimator"} if route == "estimator" else None)

    def round_fit(transcript, rendered):  # the loop's own measurement of a round on the rebound route
        return loop._measure_round_main_fit(SimpleNamespace(
            context_fit_plan=rebound, active_context_mode=rendered, active_model="m2", messages=transcript, tool_schemas=[],
            active_effort="", accumulated_usage=copy.deepcopy(usage), tools=SimpleNamespace(_ctx=None), round_idx=8),
            automatic_pass_used=False)

    kept, sent = round_fit(shown, "low"), round_fit(messages, mode)
    assert kept.predicted_capacity_miss is (route == "same" and prepared > slack)
    assert event["view_kept"] is not kept.predicted_capacity_miss and mode == "low"
    assert (sent.measurement.estimated_input_tokens < kept.measurement.estimated_input_tokens) is kept.predicted_capacity_miss
    assert (sent.measurement.capacity_total_tokens is None) is (route == "unknown")
    if route == "same":
        # Preparation changes the input by a signed offset, not the learned tokenizer density.
        assert rebound.projection(mode).calibration_ratio == sent.measurement.measurement_density == 1.0


_FIXTURE_TOOLS = [{"type": "function", "function": {"name": f"fixture_{n}", "description": "Read a fixture.", "parameters": {
    "type": "object", "properties": {"path": {"type": "string", "description": "A path."}}, "required": ["path"]}}}
    for n in range(60)]  # direct OpenAI with reasoning sends them as its custom catalog: a longer request


@pytest.mark.parametrize("switch,before,after,provider,rebinds,kept", [
    ("model", "none", "high", "openai", True, False), ("model", "high", "none", "openai", True, True),
    ("effort", "none", "high", "openai", True, False), ("effort", "high", "none", "openai", False, True),
    ("effort", "low", "high", "openai", False, True), ("effort", "none", "high", "openrouter", False, True)],
    ids=["model-opens-ladder", "model-drops-ladder", "effort-opens-ladder", "effort-drops-ladder", "effort-same-ladder",
         "effort-no-ladder"])
def test_a_route_handover_fits_the_view_in_the_effort_its_next_send_carries(tmp_path, monkeypatch, switch, before,
                                                                           after, provider, rebinds, kept):
    """A route handover fits the view in the effort its next send carries. Using the old effort cuts a fitting
    high -> none view, while none -> high can leave an oversized request. Effort alone rebinds only when it opens
    direct OpenAI's longer custom ladder (context_measurement._request_shapes); other effort changes leave the route's
    question, shown view and seams untouched. Each case ends with the round's own measurement inside the window."""
    from ouroboros import capability_evidence as ce
    from ouroboros import context, loop_routes, route_choice
    from ouroboros import context_fit as cf
    from ouroboros.context_measurement import measure_main_fit
    from ouroboros.tools.registry import ToolRegistry
    from ouroboros.transcript_prefix import ORIGINS_ATTR
    from tests import _memory_view_synthetic as syn

    sol, astra = "openai::gpt-6-sol", "openai::gpt-6-astra"
    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path / "evidence")
    monkeypatch.setattr(cf, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    monkeypatch.setattr(route_choice, "round_route", lambda *_a, **_kw: None)  # no Settings follow
    # Isolate the wire-shape handover from the separate book decision: the authored tellings can pay its slack.
    snap = syn.snapshot(room_facts=syn.room("1"), conversations=[],
                        story=[{**page, "lead_rule": True} for page in syn.pages(10, 12_000)])
    core = cf.ContextCore("Core", "BIBLE", "# Architecture\n\n" + "Whole source book. " * 2_000, "", "Identity", "Facts",
                          json.dumps("Assignment. " + "Retained evidence. " * 14_000),
                          memory_view=canonical_view(snap))

    def stated(window):  # the route's stated metadata total
        return ce.CapabilityEvidence(window, "confirmed", "metadata", f"f1-{window}")

    plan = cf.build_context_fit_plan(None, core, {"id": "f1", "chat_id": 1}, preferred_mode="max",
                                     tool_schemas=_FIXTURE_TOOLS, reasoning_effort=before,
                                     route_resolver=lambda *_a, **_kw: ({"provider": provider, "model": sol}, stated(2_000_000)))
    messages = plan.messages_for("max")
    raw = {effort: cf.estimate_context_prompt_tokens(messages, _FIXTURE_TOOLS, provider="openai", reasoning_effort=effort)
           for effort in ("none", "high")}
    tight, questions = raw["none"] + 8_192 + (raw["high"] - raw["none"]) // 2, []  # admits only the canonical request
    monkeypatch.setattr(context, "_context_fit_route", lambda task, **_kw: questions.append(task["model"]) or (
        {"provider": provider, "model": task["model"]}, stated(tight)))
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    ctx = registry._ctx
    ctx.task_id, ctx.event_queue, ctx._accumulated_usage = "f1", None, {}
    ctx.active_model, ctx.active_use_local, ctx.active_effort = sol, False, before
    route, mode = (sol, False, before), plan.initial_mode
    if switch == "effort":  # the previous round moved to this route in its own effort: its window, its view
        ctx.active_model_override = astra
        *route, plan, mode = loop_routes.bind_round_route(registry, messages, route, plan, mode, "max", _FIXTURE_TOOLS)
    ctx.active_model_override, ctx.active_effort_override = astra if switch == "model" else None, after
    shown, seams, questions[:] = copy.deepcopy(messages[0]), len(getattr(ctx, ORIGINS_ATTR, None) or []), []
    model, _local, effort, rebound, mode = loop_routes.bind_round_route(registry, messages, tuple(route), plan, mode,
                                                                        "max", _FIXTURE_TOOLS)
    fit = measure_main_fit(rebound, messages, _FIXTURE_TOOLS, profile="owner_max", rendered_mode=mode, round_id="f1",
                           reasoning_effort=effort).measurement
    assert raw["high"] > raw["none"] and (model, effort, mode) == (astra, after, "max")
    assert fit.capacity_deficit_tokens == 0  # the request this round sends fits its window
    assert (questions == [astra]) is rebinds and (messages[0] == shown) is kept
    assert bool((getattr(ctx, ORIGINS_ATTR, None) or [])[seams:]) is rebinds  # only a rebind names a view seam


@pytest.mark.parametrize("holds_reply,after", [(False, "low"), (True, "low"), (None, "nano")],
                         ids=["unproved-total", "total-holds-reply", "no-low-start"])
def test_a_held_low_view_steps_down_to_nano_only_where_the_window_holds_no_low_start(tmp_path, monkeypatch, holds_reply, after):
    """A Low view the work holds meets a window that cannot hold its transcript even with the shortest memory. That window
    holds a Low start of this work, so what overfills it is the work's length: the view stays Low and the round's own
    passes take bodies, on a total that holds the reply too, where Nano's smaller reserve would be room (owner,
    23.12.2026), and on one nothing has proved, where it would not even be that (review round 2). Only a window that holds
    no Low start steps the view down, as before."""

    _core, plan = _built(tmp_path / "w", monkeypatch)
    low = plan(1_000_000, preferred="low", tool_schemas=[])
    messages = _long_tail(low)
    raw = low.reproject_for_route(window_tokens=1_000_000, known_window=True, ratio=1.0, output_reserve=65_536, tool_schemas=[],
                                  start_mode="low", current_messages=messages).projection("low").estimated_tokens
    # The line each reading admits is 10,000 under the shown bytes: more than this view's memory can give.
    window = 80_000 if holds_reply is None else raw + (65_536 if holds_reply else 8_192) - 10_000
    rebound, mode, event = _rebind(monkeypatch, tmp_path / "n", low, messages, window=window, holds_reply=holds_reply is not False)
    assert mode == after and event["view_kept"] is False and rebound.low_start is (after == "low")


def test_only_a_main_reading_keeps_low_where_nano_admits_no_more(tmp_path, monkeypatch):
    """The guard above reads Main's admitted frame. A caller with a frame of its own (voice: a working reserve above
    both modes' reply reserves, so Nano admits no more input than Low) steps the held view down as it always did."""

    _core, plan = _built(tmp_path / "w", monkeypatch)
    low = dataclasses.replace(plan(1_000_000, preferred="low", tool_schemas=[]), working_reserve_tokens=70_000)
    messages = _long_tail(low)

    def fitted(window, **flags):
        return low.reproject_for_route(window_tokens=window, known_window=True, ratio=1.0, output_reserve=65_536,
                                       tool_schemas=[], start_mode="low", current_messages=messages, **flags)

    window = fitted(10_000_000).projection("low").estimated_tokens + 70_000 - 10_000  # 10,000 over what memory can give
    assert fitted(window).initial_mode == "nano" and fitted(window, admitted=True).initial_mode == "low"


@pytest.mark.parametrize("owner,ran,mode", [
    ("low", None, "low"), ("max", "nano", "low"), ("max", "unknown", "max")],
    ids=["owner-low", "max-task-local-nano", "unknown-mode"])
def test_a_cold_restore_sends_the_new_capture_at_its_own_level_not_refolded_to_the_restored_tail(tmp_path, monkeypatch,
                                                                                                  owner, ran, mode):
    """The production owner-wait cold restore (the saved route restored onto the task, then its rebind). The new
    capture is sent in the mode the task ran in, never above the owner's current one: a task-local Low under the owner's
    Max is not raised back to Max; a saved value that names no mode leaves the owner's. A window's Nano saved before the
    restart (an update's too) goes on in Low where this route holds a Low start: that view is drawn here, not relabelled."""
    import ouroboros.context
    import ouroboros.loop
    from ouroboros import context_fit
    from ouroboros.owner_wait import resume_native_loop
    from ouroboros.tools.registry import ToolRegistry

    _core, plan = _built(tmp_path / "w", monkeypatch)
    fresh = plan(1_000_000, preferred=owner, tool_schemas=[])  # the restarted task's new capture
    restored = [{"role": "system", "content": "THE VIEW SENT BEFORE THE RESTART"}, *_long_tail(fresh)[1:]]
    registry = ToolRegistry(repo_dir=tmp_path / "r", drive_root=tmp_path / "r")
    registry._ctx.context_fit_plan, registry._ctx.owner_wait_resume = fresh, {}
    registry._ctx.owner_wait_callback = lambda *_a: None
    evidence = SimpleNamespace(route_fp="r", status="asserted", stale=False, window_tokens=1_000_000)
    monkeypatch.setattr(ouroboros.context, "_context_fit_route", lambda *_a, **_kw: ({"model": "m", "provider": "p"}, evidence))
    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    monkeypatch.setattr(ouroboros.loop, "get_context_mode", lambda: owner)
    state = {"messages": copy.deepcopy(restored), "trace": {}, "usage": {}, "seen": [], "owner_directives": [],
             "route": {"active_model": "m", "active_effort": "high", "active_use_local": False, "active_context_mode": ran},
             "delivery": {}, "acceptance": {}, "context_model_role": "main",
             "tool_schemas": [], "round_idx": 3}
    messages = []
    *_route, active, _round, rebound = resume_native_loop(registry, state, messages, {}, {}, set())
    assert active == mode == registry._ctx.active_context_mode == rebound.initial_mode
    assert messages[1:len(restored)] == restored[1:]  # the restored tail, then the restart notice
    # One resident Body Map in every mode (no mode has books of its own to give back): the new capture's Map rides.
    assert any(fresh.core.body_map[:200] in block["text"] for block in messages[0]["content"])
    if ran == "nano":
        assert rebound.projection("low").memory_facts["floor"]["mode"] == "low" and "Nano" not in json.dumps(messages[0])
        assert messages[0] == rebound.projection("low").system_message()
    else:
        assert messages[0] == fresh.projection(mode).system_message()  # the new capture, never the old bytes
        assert rebound.projection(mode).memory_facts == fresh.projection(mode).memory_facts


def test_a_cold_restore_keeps_the_tasks_own_start_not_the_restore_fit(tmp_path, monkeypatch):
    """A task that started in Max and was rebound to Low is parked and cold-restored where the new capture's own fit
    starts Low (``ContextFitPlan.start`` of a fresh plan). The continuation serializer carries the task's start beside
    its model role, an exact Resume's checkpoint keeps the source's (written before the rebind), and the restore lays
    it onto the new plan before every rebind: the restored task still started in Max, so its Low is ``after_start``.
    A source written before the start was carried (an old checkpoint right after Update) has no known start: it is
    ``UNKNOWN_START`` through every later checkpoint and restore and its Low names no cause; nothing is reread and the
    restore's own fit never becomes the task's start."""
    import ouroboros.context
    import ouroboros.loop
    from ouroboros import context_fit, owner_wait, working_checkpoint
    from ouroboros.context_fit import UNKNOWN_START
    from ouroboros.context_measurement import mode_cause
    from ouroboros.owner_wait import resume_native_loop
    from ouroboros.tools.registry import ToolRegistry

    _core, plan = _built(tmp_path / "w", monkeypatch)
    started = plan(1_000_000, tool_schemas=[])  # the source task's own start
    fresh = next(candidate for window in (200_000, 150_000, 120_000, 100_000, 90_000, 80_000, 70_000, 60_000)
                 if (candidate := plan(window, tool_schemas=[])).initial_mode == "low" and candidate.start[1])
    assert started.start == ("max", "") and fresh.start[0] == "low" and fresh.start[1]
    source = ToolRegistry(repo_dir=tmp_path / "s", drive_root=tmp_path / "s")
    source._ctx.context_fit_plan = dataclasses.replace(started, initial_mode="low")  # rebound to Low after its start
    saved = json.loads(json.dumps(owner_wait.continuation_state(source._ctx, [], {}, {}, 3, [], set())))
    assert saved["context_start"] == ["max", ""]
    evidence = SimpleNamespace(route_fp="r", status="asserted", stale=False, window_tokens=1_000_000)
    monkeypatch.setattr(ouroboros.context, "_context_fit_route", lambda *_a, **_kw: ({"model": "m", "provider": "p"}, evidence))
    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    monkeypatch.setattr(ouroboros.loop, "get_context_mode", lambda: "max")
    for name, carried, expected, cause in (("carried", saved["context_start"], ("max", ""), "after_start"),
                                           ("legacy", None, UNKNOWN_START, "")):
        registry = ToolRegistry(repo_dir=tmp_path / name, drive_root=tmp_path / name)
        registry._ctx.context_fit_plan, registry._ctx.owner_wait_resume = fresh, {}
        registry._ctx.owner_wait_callback, registry._ctx.task_id = (lambda *_a: None), "restored-" + name
        state = {"messages": copy.deepcopy(_long_tail(fresh)), "trace": {}, "usage": {}, "seen": [],
                 "owner_directives": [], "delivery": {}, "acceptance": {}, "context_model_role": "main",
                 "route": {"active_model": "m", "active_effort": "high", "active_use_local": False,
                           "active_context_mode": "low"}, "tool_schemas": [], "round_idx": 3,
                 **({"context_start": carried} if carried is not None else {})}
        # An exact Resume's checkpoint is written before the rebind: it keeps the source's start, not the new fit's.
        working_checkpoint.save_resumed(registry, state, copy.deepcopy(state["messages"]), {}, {}, set())
        _bytes, written = working_checkpoint.read_working(working_checkpoint._root(registry._ctx), "restored-" + name,
                                                          int(getattr(registry._ctx, "task_attempt", None) or 1))
        assert written["context_start"] == list(expected), name
        *_route, active, _round, rebound = resume_native_loop(registry, state, [], {}, {}, set())
        assert active == "low" == rebound.initial_mode and rebound.start == expected != fresh.start, name
        assert registry._ctx.context_fit_plan.start == expected and mode_cause(rebound, "low") == cause, name
        from ouroboros.context_view_facts import memory_facts

        line = memory_facts(rebound, active)
        room = rebound.projection(active).memory_facts["max_room"]
        assert room == fresh.projection(fresh.initial_mode).memory_facts["max_room"]
        assert room != started.projection("max").memory_facts["max_room"]
        assert f"Max room in this captured build: window {room['window']:,}" in line
        assert "Max room at the start" not in line  # the known/unknown historical start above is still separate
        # The next checkpoint carries what the restore holds; a second cold restore keeps it, unknown included.
        again = json.loads(json.dumps(owner_wait.continuation_state(registry._ctx, [], {}, {}, 4, [], set())))
        assert again["context_start"] == list(expected), name
        assert context_fit.restored_start(fresh, again["context_start"]).start == expected, name
    for malformed in (["", ""], ["huge", ""], ["low", "after_start"], ["low"], "max", {"mode": "max"}):
        assert context_fit.restored_start(fresh, malformed).start == UNKNOWN_START, malformed


def _native(main_call, monkeypatch, tmp_path, *, task_text="hi", owner_mode="low", view=None, books=0, holds_reply=(), said=""):
    """The owner's ``owner_mode`` on the fixture's real Claudexor Main call with a captured core (``view``: another
    memory snapshot in it; ``books``: a real Body Map of about that many characters whole, with its short parts and
    addresses, ``_reference_book_fixtures.booked``): ``(ctx, gateway, tools, events, plan(window), windows)``. ``windows`` maps an account
    to the window its evidence reports (0: unknown);
    the primary pins account-a, its configured fallback account-b, and every production rebind reads it.
    ``said``: one more reply of mine in Main, words my memory can give up for a tight request.
    ``holds_reply``: accounts whose stated total is known to hold the reply too (as after a size refusal), so a request
    under way reads it less the whole reserve; any other stated total is read less the reply floor."""
    from ouroboros import capability_evidence as ce, context, loop_transport
    from ouroboros.density_identity import target_scope
    from ouroboros.llm_routing import resolve_target
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
    from ouroboros.tool_policy import initial_tool_schemas
    from tests._memory_view_context import world
    from tests.test_model_wait_controls import _loop_tools

    ctx, gateway, owner, events, _decide, _observations = main_call
    for key, value in {"OUROBOROS_CONTEXT_MODE": owner_mode, "OUROBOROS_TASK_REVIEW_MODE": "off",
                       "OUROBOROS_SAFETY_MODE": "off", "OUROBOROS_MAX_ROUNDS": "4", "MCP_ENABLED": "false",
                       "OUROBOROS_MODEL": MODEL, "OUROBOROS_MODEL_FALLBACKS": MODEL,
                       MODEL_ACCOUNTS_KEY: json.dumps({"main": "account-a", "fallback": ["account-b"]})}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("USE_LOCAL_MAIN", raising=False)
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda *_a, **_kw: pytest.fail("no probe"))
    windows = {}

    def options(account):
        return dict(source_id="codex", credential_profile_id=account, account_fingerprint=f"fingerprint-{account[-1]}")

    def evidence(account, window):
        fp = ce.route_fingerprint(provider="claudexor", model=MODEL, base_url="", options=options(account))
        return SimpleNamespace(route_fp=fp, status="confirmed" if window else "unprobeable",
                               stale=False, window_tokens=window, source_id="codex",
                               source="local_health" if account in holds_reply else "advertised", ts=utc_now_iso(),
                               credential_profile_id=account, account_fingerprint=f"fingerprint-{account[-1]}")

    def route(task, **_kw):  # the account a production rebind asks for: explicit, the role's pin, or observed
        explicit = task.get("credential_profile_id")
        account = (explicit if explicit is not None else "account-b" if task["model_role"] == "fallback:0"
                   else "account-a") or (task.get("model_route") or {}).get("credentialProfileId") or "account-a"
        return {"model": MODEL, "provider": "claudexor", "options": options(account),
                "density_scope": target_scope(resolve_target(MODEL))}, evidence(account, windows[account])

    monkeypatch.setattr(context, "_context_fit_route", route)
    tools = _loop_tools(ctx, owner)
    tools._ctx.task_metadata = {"model_role": "main"}
    tools._ctx.model_wait_context = owner
    env, memory, _rooms = world(tmp_path / "w")
    if said:
        shared.append(memory.drive_root / "logs" / "chat.jsonl",
                      shared.msg("2026-09-03T00:10:00+00:00", said, direction="out", task_id="t4"))
    task = {"type": "task", "text": task_text, "id": "tmain", "chat_id": 1}
    core = context._capture_context_core(env, memory, task, None, None)
    core = core if view is None else dataclasses.replace(core, memory_view=__import__('ouroboros.memory_view', fromlist=['x']).snapshot_from_json(view))
    if books:  # the pressure whole books made before the Map was resident: a Map whose frame a window may lower
        from tests._reference_book_fixtures import booked

        core = booked(core, tmp_path / "w", headings=max(1, books // 1_030), body="Its facts in detail. " * 48)
    schemas = initial_tool_schemas(tools, context_mode=owner_mode)

    def plan(window):
        built = context._build_context_fit_plan(env, core, task, preferred_mode=owner_mode, tool_schemas=schemas,
            route_resolver=lambda *_a, **_kw: ({"model": MODEL, "provider": "claudexor", "options": options("account-a"),
                                               "density_scope": target_scope(resolve_target(MODEL))},
                                               evidence("account-a", window)))
        return dataclasses.replace(built, model_role="main", model_route=copy.deepcopy(ROUTE))

    return ctx, gateway, tools, events, plan, windows


def _unobserved_upstream(monkeypatch):
    """A primary's lost answer takes one upstream observation before its configured fallback; here it misses."""
    from ouroboros import loop_transport

    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", lambda *_a: False)
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda *_a, **_kw: {})


def _drained(events):
    """The task's logged events, in order, from the loop's event queue."""
    rows = []
    while not events.empty():
        rows.append(events.get_nowait().get("data") or {})
    return rows


def _answer(route, message):
    row = result(route=route)
    row["message"] = message
    return row


@pytest.mark.parametrize("primary,fallback", [("tight", "roomy"), ("roomy", "tight")], ids=["to-larger", "to-smaller"])
def test_a_fallback_and_its_return_resend_the_shown_history_byte_for_byte_on_the_wire(main_call, monkeypatch, tmp_path,
                                                                                        primary, fallback):
    """#1728 on the production send. The primary's outcome is unknown, its upstream unobserved; its fallback
    answers on another account and window and calls switch_model back; the primary answers. While each request fits,
    every request the gateway receives repeats the previous one byte for byte -- the leading system items,
    the [SYSTEM NOTICE] with the memory rooms and their floor note, the task, every turn -- and only appends;
    the request-local clock row alone is replaced. A larger window unfolds nothing, and a smaller one that
    still holds the request re-cuts nothing. A kept floor note names the window its view was cut for; the
    round's facts line names the acting one."""
    from ouroboros.send_clock import CLOCK_NOTE_PREFIX
    from ouroboros.tool_policy import initial_tool_schemas
    from ouroboros.memory_view import snapshot_json
    from tests import _memory_view_synthetic as syn

    ctx, gateway, tools, events, plan, windows = _native(main_call, monkeypatch, tmp_path,
                                                       view=snapshot_json(syn.actor("main")))
    _unobserved_upstream(monkeypatch)
    roomy = plan(900_000)
    full = roomy.projected_tokens_with_tools("low", initial_tool_schemas(tools, context_mode="low"))
    width = {"roomy": 900_000, "tight": max(180_000, full + roomy.output_reserve_tokens + 8_000)}
    assert "### Physical floor" in plan(width["tight"]).low_projection.system_content_json  # its view was narrowed
    windows.update({"account-a": width[primary], "account-b": width[fallback]})
    built = plan(width[primary])
    ctx.messages[:] = [*built.messages_for("low"), result()["message"],
                       {"role": "tool", "tool_call_id": "a", "content": "verified read A"},
                       {"role": "tool", "tool_call_id": "b", "content": "completed review B"}]
    back = {"id": "return-primary", "type": "function", "function": {
        "name": "switch_model", "arguments": json.dumps({"primary": "return"})}}
    gateway.results = [result(outcome="unknown", route=ROUTE),
                       _answer({**ROUTE, "credentialProfileId": "account-b", "accountFingerprint": "fingerprint-b"},
                               {"role": "assistant", "content": "Returning.", "tool_calls": [back]}),
                       _answer(ROUTE, {"role": "assistant", "content": "Primary answered after return."})]
    gateway.dispatch = ["unknown", "response_received", "response_received"]
    text, _usage, _trace = _run(ctx, tools, events, built)

    payloads = [payload for payload, _key in gateway.uploads]
    assert text == "Primary answered after return." and len(payloads) == len(gateway.creates) == 3
    # A round's frame: the line its request is admitted at (a stated total less the reply floor) plus the reply reserve.
    assert [row["physical_context"]["capacity_total_tokens"] for row in attempt_rows_in_start_order(ctx.drive_root)] == [
        width[name] - 8_192 + roomy.output_reserve_tokens for name in (primary, fallback, primary)]
    for earlier, later in zip(payloads, payloads[1:]):
        assert earlier["messages"][-1]["content"].startswith(CLOCK_NOTE_PREFIX)
        assert later["messages"][:len(earlier["messages"]) - 1] == earlier["messages"][:-1]  # resent, then appended
        assert later["tools"] == earlier["tools"] and later["options"]["cacheKey"] == earlier["options"]["cacheKey"]
    sent = payloads[1]["messages"]
    notice = next(row["content"] for row in sent if str(row["content"]).startswith("[SYSTEM NOTICE]"))
    facts = [row["content"] for row in sent if str(row["content"]).startswith("[CONTEXT_FACTS]")]
    assert f"window {width[fallback]:,}" in facts[-1] and "250,000" in facts[-1]  # the acting route, fresh
    assert ("### Physical floor" in notice) == bool(built.low_projection.memory_facts["floor"]["steps"])
    rebound = [row for row in _drained(events) if row.get("checkpoint_kind") == "context_fit_route_rebound"]
    assert [(row["window_tokens"], row["view_kept"]) for row in rebound] == [(width[fallback], True), (width[primary], True)]


def _addressed(plan, mode):
    """Sources reduced in a projection, independent of opening/address subforms (R11).

    Physical address forms supersede openings without restoring the source's text.
    Compare source identities across hops, while _unfolded checks the actual words.
    """
    from ouroboros import memory_floor as mf

    level = mf.kept_level(plan.core.memory_view, plan.projection(mode).memory_facts)
    return {(step, ident.removeprefix("bare:")) for step, ids in level.addressed for ident in ids}


def _unfolded(plan, addressed, message):
    """The elements of ``addressed`` whose whole text ``message`` shows again. A retold room (F3) is never
    one text in a view (its records interleave in story order): its floor fact count answers for it."""
    from ouroboros import memory_floor as mf

    sent = json.dumps(message, ensure_ascii=False)
    return [(step, ident) for step, ident, whole, _short in mf.floor_elements(plan.core.memory_view)
            if (step, ident) in addressed and whole and json.dumps(whole, ensure_ascii=False)[1:-1] in sent]  # a list
    # form (F5a, F6a, F7a, F8a) has no whole text of its own: it is a form of elements already addressed


def _shown_low(main_call, monkeypatch, tmp_path, cut, holds_reply=True):
    """The owner's Low view on account-a, with the window or the Low target setting its one start budget
    (``budget``: this room's retold records about five times as long):
    ``(ctx, tools, events, windows, built)``. Account-b reports a 100,000-token window that holds the reply too
    (``holds_reply``: False for one whose total nothing has proved)."""
    from ouroboros.memory_view import snapshot_json
    from ouroboros.tool_policy import initial_tool_schemas
    from tests import _memory_view_synthetic as syn

    actor = syn.actor("main")
    if cut == "budget":
        actor = dataclasses.replace(actor, room={**actor.room, "legacy": syn.room("1", legacy=23, legacy_chars=40_000)[
            "legacy"]})
    ctx, _gateway, tools, events, plan, windows = _native(main_call, monkeypatch, tmp_path, view=snapshot_json(actor),
                                                          holds_reply=("account-b", "account-c") if holds_reply else ())
    # The window cut takes the narrowest window that still holds a cut Low view, measured from the real prompt and
    # tool schemas: their growth must never flip this start to Nano (a fixed 150,000 did after #3403). It stays below
    # the Low target, where the target and not the window would set the start budget.
    from ouroboros.context_budget import OWNER_LOW_TARGET_TOKENS

    width = 1_000_000 if cut != "window" else next(
        (width for width in range(150_000, OWNER_LOW_TARGET_TOKENS, 10_000) if (shown := plan(width)).initial_mode
         == "low" and set(shown.low_projection.memory_facts["floor"]["steps"]) - {"F1"}), None)
    assert width is not None, "no window below the Low target holds a cut Low view: the window case would test the target"
    windows.update({"account-a": width, "account-b": 100_000})
    built = plan(windows["account-a"])
    shown_floor = built.low_projection.memory_facts["floor"]
    assert built.initial_mode == "low" and set(shown_floor["steps"]) - {"F1"}
    assert (shown_floor["by_budget"] > 0) is (cut == "budget")  # a window below Low's target owns its cut (3A)
    ctx.tools, ctx.context_fit_plan, ctx.active_context_mode = tools, built, "low"
    ctx.tool_schemas = initial_tool_schemas(tools, context_mode="low")
    ctx.messages[:] = [*built.messages_for("low"), result()["message"],  # the shown Low view, then the round's tail
                       {"role": "tool", "tool_call_id": "a", "content": "verified read A"},
                       {"role": "tool", "tool_call_id": "b", "content": "completed review B"}]
    tools._ctx.context_fit_plan, tools._ctx.messages, tools._ctx.active_context_mode = built, ctx.messages, "low"
    tools._ctx.event_queue = events
    from ouroboros.memory_view import render_room, render_story
    whole_view = {"story": render_story(actor), "room": render_room(actor)}  # the unfloored source, not an unsent mode
    addressed = _addressed(built, "low")
    assert addressed and not _unfolded(built, addressed, ctx.messages[0])
    from ouroboros.memory_floor import _LIST_FORMS
    assert set(_unfolded(built, addressed, whole_view)) == {pair for pair in addressed if pair[0] != "F3"
                                                            and pair[0] not in _LIST_FORMS}
    return ctx, tools, events, windows, built


def _reprepare_onto(ctx, account):
    """The production reprepare of the waiting Main call onto ``account`` (an owner's or a rotation's choice)."""
    from ouroboros import loop
    from ouroboros import usage_accounting as ua
    from ouroboros.loop_model_call import _reprepare_waiting_main

    physical = loop._physical_context_for_fit(loop._measure_round_main_fit(ctx, automatic_pass_used=False))
    with ua.bind_physical_attempt_context(physical):
        return _reprepare_waiting_main(ctx, {"messages": copy.deepcopy(ctx.messages), "model": MODEL, "model_role": "main",
                                             "tools": ctx.tool_schemas, "model_account_override": account})


@pytest.mark.parametrize("cut", ["window", "budget"])
def test_an_account_reprepare_that_selects_nano_narrows_the_shown_low_view_and_keeps_its_provenance(
        main_call, monkeypatch, tmp_path, cut):
    """#1728 across modes, on the production reprepare of a waiting Main call. The owner's Low view was cut for
    one account's window -- by that window alone, or by the Low budget too (a window below Low's target owns its
    cut, 3A). The call moves to another account
    whose window cannot hold Low even with my shortest memory, so Nano is selected: it narrows the view the
    task showed by that window alone, never the Nano view prepared at startup and never sent. Every address
    stays an address, the budget that took some of them is still the Low budget, and the tail is untouched."""
    from ouroboros.context_budget import OWNER_LOW_TARGET_TOKENS

    ctx, tools, events, _windows, built = _shown_low(main_call, monkeypatch, tmp_path, cut)
    shown_floor = built.low_projection.memory_facts["floor"]
    tail, addressed = copy.deepcopy(ctx.messages[1:]), _addressed(built, "low")
    prepared = _reprepare_onto(ctx, "account-b")

    after = ctx.context_fit_plan
    # The narrower window's legitimate narrowing: Low cannot hold even my shortest memory there, Nano fits.
    assert ctx.active_context_mode == tools._ctx.active_context_mode == after.initial_mode == "nano"
    assert ctx.accumulated_usage["_context_capacity_total_tokens"] == 100_000
    assert ctx.accumulated_usage["_context_capacity_deficit_tokens"] == 0
    assert ctx.messages[0] == after.projection("nano").system_message() and ctx.messages[1:len(tail) + 1] == tail
    assert prepared.kwargs["messages"][0]["content"] == ctx.messages[0]["content"]
    assert prepared.kwargs["tools"] == ctx.tool_schemas
    assert "github_read" not in {row["function"]["name"] for row in prepared.kwargs["tools"]}
    # Narrowed from the shown level: every address stays one and no whole text of one comes back.
    assert addressed <= _addressed(after, "nano") and not _unfolded(after, addressed, ctx.messages[0])
    floor = after.projection("nano").memory_facts["floor"]
    assert floor["mode_switch"] == {"from": "low", "to": "nano"} and floor["budget_allowance_tokens"] is None
    # Provenance: what the Low budget took stays the Low budget's, never a Nano budget's; no budget, no target.
    # A window below Low's target took its cut alone: no budget names it before or after (3A).
    assert floor["by_budget"] == shown_floor["by_budget"]
    assert floor["target_tokens"] == (OWNER_LOW_TARGET_TOKENS if cut == "budget" else None)
    sent = json.dumps(ctx.messages[0], ensure_ascii=False)
    assert ("the Low mode budget (250000 tokens)." in sent) is (cut == "budget") and "Nano mode budget" not in sent
    assert "for the window (100000 tokens)" in sent
    assert "cannot hold Low with even the shortest view of my memory; this task runs in Nano." in sent  # began in Low
    rebound = [row for row in _drained(events) if row.get("checkpoint_kind") == "context_fit_route_rebound"]
    assert [(row["effective_mode"], row["window_tokens"], row["view_kept"]) for row in rebound] == [
        ("nano", 100_000, False)]


@pytest.mark.parametrize("second", ["tighter_account", "size_refusal"])
def test_a_second_narrowing_in_nano_still_names_what_the_low_budget_took(main_call, monkeypatch, tmp_path, second):
    """#1728 provenance across hops. After the budget case's move to Nano, Nano is the shown mode and a second
    narrowing comes: a tighter account on the production reprepare, or the provider's actual size refusal on
    the production memory rung. Nano narrows its own shown view; what the Low budget took is still counted,
    with the Low target, and named as the Low budget's -- never a Nano budget's -- and nothing unfolds."""
    from ouroboros import loop
    from ouroboros import memory_floor as mf
    from ouroboros.context_budget import NANO_MIN_HEADROOM_TOKENS, OWNER_LOW_TARGET_TOKENS
    from ouroboros.loop_round_limits import _coarsen_memory_view

    ctx, _tools, events, windows, built = _shown_low(main_call, monkeypatch, tmp_path, "budget")
    by_budget = built.low_projection.memory_facts["floor"]["by_budget"]
    _reprepare_onto(ctx, "account-b")
    first = ctx.context_fit_plan
    assert ctx.active_context_mode == "nano" and first.projection("nano").memory_facts["floor"]["by_budget"] == by_budget
    addressed = _addressed(first, "nano")
    _drained(events)
    if second == "tighter_account":  # 5,000 tokens short of the request Nano now sends
        window = windows["account-c"] = (first.projected_tokens_with_tools("nano", ctx.tool_schemas)
                                         + NANO_MIN_HEADROOM_TOKENS - 5_000)
        _reprepare_onto(ctx, "account-c")
        kinds = [(row.get("checkpoint_kind"), row.get("view_kept")) for row in _drained(events)]
        assert ("context_fit_route_rebound", False) in kinds
    else:  # the same route refuses the request by 5,000 tokens
        window, fit = 100_000, loop._measure_round_main_fit(ctx, automatic_pass_used=False)
        # The first move could pay from the schemas rather than exhausting the memory. A new refusal can take
        # more of the latter, but not relabel what the old Low budget took.
        assert _coarsen_memory_view(ctx, fit, saving=5_000) is True
    after = ctx.context_fit_plan
    floor = after.projection("nano").memory_facts["floor"]
    assert ctx.active_context_mode == "nano" and ctx.messages[0] == after.projection("nano").system_message()
    assert addressed < _addressed(after, "nano")
    assert not _unfolded(after, addressed, ctx.messages[0])
    assert floor["by_budget"] == by_budget and floor["target_tokens"] == OWNER_LOW_TARGET_TOKENS
    sent = json.dumps(ctx.messages[0], ensure_ascii=False)
    assert (f"Nano cuts for the window ({window} tokens) and the Low mode budget (250000 tokens)."
            in sent) and "Nano mode budget" not in sent
    assert "cannot hold Low with even the shortest view of my memory; this task runs in Nano." in sent
    assert ctx.tools._ctx.memory_view_facts == mf.trace_facts(after.projection("nano").memory_facts)  # the view sent


def test_a_selected_lower_view_with_an_unsent_ones_counts_still_carries_the_shown_budget(main_call, monkeypatch, tmp_path):
    """Unsent book forms share the start's memory choices. Selecting Nano later preserves the shown
    Low budget provenance, including when another projection already has the same floor counts."""
    from ouroboros.context_budget import OWNER_LOW_TARGET_TOKENS

    ctx, _tools, _events, _windows, built = _shown_low(main_call, monkeypatch, tmp_path, "budget")
    frame = dict(window_tokens=100_000, known_window=True, ratio=1.0, output_reserve=built.output_reserve_tokens,
                 tool_schemas=ctx.tool_schemas, current_messages=ctx.messages)
    unsent = built.reproject_for_route(**frame, start_mode="nano").nano_projection.memory_facts["floor"]
    assert unsent["by_budget"] == built.low_projection.memory_facts["floor"]["by_budget"]
    assert unsent["mode_switch"] == {"from": "low", "to": "nano"}
    prepared = built.reproject_for_route(**frame, start_mode="nano")
    moved = dataclasses.replace(built, nano_projection=prepared.nano_projection).reproject_for_route(
        **frame, start_mode="low")
    floor = moved.projection("nano").memory_facts["floor"]
    assert moved.initial_mode == "nano"
    assert _addressed(built, "low") <= _addressed(moved, "nano")
    assert floor["by_budget"] == built.low_projection.memory_facts["floor"]["by_budget"]
    assert floor["target_tokens"] == OWNER_LOW_TARGET_TOKENS
    assert "and the Low mode budget (250000 tokens)." in moved.projection("nano").system_content_json


@pytest.mark.parametrize("fallback", ["roomy", "tight"])
def test_an_owner_max_task_in_task_local_low_rebinds_a_fallback_and_its_return_from_low(main_call, monkeypatch, tmp_path,
                                                                                       fallback):
    """#1728 on the production send with the owner's Max: the task already runs task-local Low (an earlier
    overflow lowered it). The primary's outcome is unknown, its upstream unobserved; its fallback answers on another
    account and calls switch_model back; the primary answers. Both rebinds start from the mode the task shows. On a
    window that holds Low every request repeats the previous one byte for byte and Max's whole Map never returns;
    on one that cannot hold Low even with my shortest memory, Nano narrows the shown Low view, and the primary's
    roomier window, which holds a Low start, takes the work back into Low by itself, never into Max."""
    from ouroboros.memory_view import snapshot_json
    from ouroboros.send_clock import CLOCK_NOTE_PREFIX
    from ouroboros.tool_policy import initial_tool_schemas
    from tests import _memory_view_synthetic as syn

    ctx, gateway, tools, events, plan, windows = _native(main_call, monkeypatch, tmp_path, owner_mode="max",
                                                         view=snapshot_json(syn.actor("main")), books=200_000,
                                                         holds_reply=("account-b",))
    _unobserved_upstream(monkeypatch)
    # The primary holds the Low view it shows with room for this scenario's turns. Every request carries the real
    # tool schemas, so the window is measured from them: their growth must never decide what a return re-cuts.
    floor = plan(150_000)
    primary = max(150_000, floor.projected_tokens_with_tools("low", initial_tool_schemas(tools, context_mode="max"))
                  + floor.output_reserve_tokens + 8_000)
    windows.update({"account-a": primary, "account-b": {"roomy": 900_000, "tight": 100_000}[fallback]})
    built = dataclasses.replace(plan(primary), initial_mode="low")  # the owner's Max plan, task-local Low shown
    low = built.messages_for("low")[0]
    assert built.preferred_mode == "max" and low != built.messages_for("max")[0]
    ctx.messages[:] = [*built.messages_for("low"), result()["message"],
                       {"role": "tool", "tool_call_id": "a", "content": "verified read A"},
                       {"role": "tool", "tool_call_id": "b", "content": "completed review B"}]
    back = {"id": "return-primary", "type": "function", "function": {
        "name": "switch_model", "arguments": json.dumps({"primary": "return"})}}
    gateway.results = [result(outcome="unknown", route=ROUTE),
                       _answer({**ROUTE, "credentialProfileId": "account-b", "accountFingerprint": "fingerprint-b"},
                               {"role": "assistant", "content": "Returning.", "tool_calls": [back]}),
                       _answer(ROUTE, {"role": "assistant", "content": "Primary answered after return."})]
    gateway.dispatch = ["unknown", "response_received", "response_received"]
    from ouroboros import loop

    plans, rebind = [], loop._rebind_context_fit_plan
    monkeypatch.setattr(loop, "_rebind_context_fit_plan", lambda *a, **kw: plans.append(rebind(*a, **kw)) or plans[-1])
    text, _usage, _trace = _run(ctx, tools, events, built)

    payloads = [payload["messages"] for payload, _key in gateway.uploads]
    assert text == "Primary answered after return." and len(payloads) == 3
    rebound = [row for row in _drained(events) if row.get("checkpoint_kind") == "context_fit_route_rebound"]
    away = {"roomy": "low", "tight": "nano"}[fallback]
    assert [(row["preferred_mode"], row["effective_mode"], row["books"], row["view_kept"]) for row in rebound] == [
        ("max", away, "body_map", fallback == "roomy"), ("max", "low", "body_map", fallback == "roomy")]  # a Low for the window is Low (21.11)
    assert tools._ctx.active_context_mode == "low" and tools._ctx.context_fit_plan.preferred_mode == "max"
    assert tools._ctx.messages[0] == tools._ctx.context_fit_plan.projection("low").system_message()
    assert ["cannot hold Max with even the shortest view of my memory; this task runs in Nano." in json.dumps(payload, ensure_ascii=False)
            for payload in payloads] == [False, fallback == "tight", False]
    notices = [next(i for i, row in enumerate(payload) if str(row["content"]).startswith("[SYSTEM NOTICE]")) for payload in payloads]
    for (earlier, at), (later, then) in zip(zip(payloads, notices), zip(payloads[1:], notices[1:])):
        assert earlier[-1]["content"].startswith(CLOCK_NOTE_PREFIX)
        kept = [row for row in earlier[at + 1:-1] if not str(row["content"]).startswith("[CONTEXT_FACTS]")]
        assert [row for row in later[then + 1:] if row in kept] == kept  # the work's own rows resent as they were, under either view
        assert later[:len(earlier) - 1] == earlier[:-1] or fallback == "tight"  # with the same view the whole request is
        assert (later[:then + 1] == earlier[:at + 1]) is (fallback == "roomy")  # only the shown view (system items, notice) changed
    if fallback == "tight":  # the fallback's Nano narrows the Low it was shown
        [nano] = [plan for plan, mode in plans if mode == "nano"]
        addressed = _addressed(built, "low")
        assert addressed <= _addressed(nano, "nano") and not _unfolded(built, addressed, nano.projection("nano").system_message())


# --- the floor's memory step still narrows when the estimate fits -----------------------------------



@pytest.mark.parametrize("entry", ["input-rebind", "total-refusal-floor"])
def test_a_running_nano_rescue_prices_and_publishes_one_permitted_schema_set(tmp_path, monkeypatch, entry):
    from ouroboros import capability_evidence as ce, context, context_fit as cf, loop
    from ouroboros.context_window import WindowLimit, WindowRecord
    from ouroboros.loop_round_limits import _coarsen_memory_view
    from ouroboros.transcript_prefix import SCOPED_SANCTION_ATTR
    from tests._memory_view_synthetic import pages

    def tool(name, description="Fixture tool."):
        return {"type": "function", "function": {"name": name, "description": description}}

    needed = [tool(name) for name in ("finish_task", "called_in_history", "loaded_before_wall")]
    full = [*needed, tool("unneeded_catalog", "Unneeded ordinary schema. " * 4_000)]
    plan = _short_book_plan(monkeypatch, pages(1, 2_000))
    ctx = _refusal_ctx(tmp_path, dataclasses.replace(plan, initial_mode="low"))
    ctx.active_context_mode = "low"
    ctx.messages[:] = plan.messages_for("low")
    ctx.messages.extend([{"role": "assistant", "content": None, "tool_calls": [{"id": "prior", "type": "function",
        "function": {"name": "called_in_history", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "prior", "content": "Attributable tool output"}, OWNER])
    tail = copy.deepcopy(ctx.messages[1:])
    ctx.tools.schemas = lambda: copy.deepcopy(full)
    ctx.tools._ctx.drive_logs = lambda: tmp_path / "logs"
    ctx.tools._ctx._actor_loaded_tool_names = {"loaded_before_wall"}
    ctx.tools._ctx.active_model = plan.model
    ctx.tools._ctx.primary_route = {"model": plan.model, "use_local": False, "role": "main"}
    ctx.tool_schemas[:] = copy.deepcopy(full)
    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    monkeypatch.setattr(ce, "resolve_main_token_density", lambda *_a, **_kw: (1.0, "cold_estimate"))
    events = []
    monkeypatch.setattr(loop, "_emit_checkpoint_event", lambda *_a, **_kw: events.append(_a[-1]))
    before = cf.estimate_context_prompt_tokens(ctx.messages, ctx.tool_schemas)
    if entry == "input-rebind":  # reserve changes cannot help under an input cap
        width = before // 2
        evidence = ce.CapabilityEvidence(width, "confirmed", "metadata", "fixture", window_kind="input")
        monkeypatch.setattr(context, "_context_fit_route", lambda *_a, **_kw: (
            {"model": "other", "provider": "p"}, evidence))
        ctx.context_fit_plan, ctx.active_context_mode = loop._rebind_context_fit_plan(ctx.context_fit_plan,
            ctx.tools, ctx.messages, model="other", use_local=False, start_mode="low", tool_schemas=ctx.tool_schemas)
    else:  # a proved total pays the reply reserve; even the old code would pick Nano, but never drop the fat schema
        width = plan.output_reserve_tokens + before // 2
        limit = WindowLimit(width, "total", "local_health", utc_now_iso())
        window = WindowRecord("home", total=limit, reserve=plan.output_reserve_tokens, declared=(limit,))
        ctx.context_fit_plan = dataclasses.replace(ctx.context_fit_plan, provider="local", window_record=window, window_tokens=width)
        fit = cf.measure_main_fit(ctx.context_fit_plan, ctx.messages, ctx.tool_schemas, profile="task_local_low",
                                  rendered_mode="low", round_id="e:round:1")
        assert fit.predicted_capacity_miss and _coarsen_memory_view(ctx, fit, telling_floor=True)
    after = cf.measure_main_fit(ctx.context_fit_plan, ctx.messages, ctx.tool_schemas, profile="task_local_nano",
                                rendered_mode=ctx.active_context_mode, round_id="e:round:1").measurement
    print({"entry": entry, "before": before, "after": after.raw_input_tokens,
           "mode": ctx.active_context_mode, "schemas": [s["function"]["name"] for s in ctx.tool_schemas]})
    assert ctx.active_context_mode == ctx.tools._ctx.active_context_mode == "nano"
    assert ctx.tool_schemas == needed and ctx.messages[1:] == tail
    assert after.capacity_deficit_tokens == 0
    assert set(getattr(ctx.tools._ctx, SCOPED_SANCTION_ATTR, ())) == {"system", "tools"}
    assert len([row for row in events if row["checkpoint_kind"] in {
        "context_fit_route_rebound", "context_memory_coarsened"}]) == 1
    if entry == "input-rebind":
        loaded, refreshed = tool("loaded_on_nano"), tool("unneeded_catalog", "Changed while Nano was acting.")
        ctx.tool_schemas.append(loaded)
        ctx.tools._ctx._actor_loaded_tool_names.add("loaded_on_nano")
        ctx.tools.schemas = lambda: [needed[0], needed[1], loaded, refreshed]  # one earlier choice was revoked
        ctx.tools._ctx.active_model = "other"
        monkeypatch.setattr(context, "_context_fit_route", lambda task, **kw: (
            {"model": task["model"], "provider": "p"}, ce.CapabilityEvidence(500_000, "confirmed", "metadata", "home")))
        back, mode = loop._rebind_context_fit_plan(ctx.context_fit_plan, ctx.tools, ctx.messages, model=plan.model,
            use_local=False, start_mode="nano", tool_schemas=ctx.tool_schemas)
        assert mode == "low" and ctx.messages[0] == plan.projection("low").system_message()
        assert ctx.tool_schemas == [needed[0], needed[1], loaded, refreshed]
        assert ctx.messages[1:] == tail and back.model == plan.model


def test_a_running_nano_keeps_its_eighth_on_an_input_cap(tmp_path, monkeypatch):
    from ouroboros import capability_evidence as ce, context, context_fit as cf, loop
    from ouroboros.provider_models import PROVIDER_TOOL_SCHEMA_LIMITS
    from tests._memory_view_synthetic import pages

    plan = _short_book_plan(monkeypatch, [{**page, "lead_rule": True} for page in pages(6, 16_000)])
    plan = dataclasses.replace(plan, initial_mode="low")
    ctx = _refusal_ctx(tmp_path, plan)
    rows = [*plan.messages_for("low"), OWNER]
    compact = [{"type": "function", "function": {"name": "finish_task", "description": "Finish."}}]
    fat = {"type": "function", "function": {"name": "fat_default", "description": "d" * 140_000}}
    tail = {"type": "function", "function": {"name": "ordinary_tail", "description": "Do other work."}}
    schemas = [*compact, fat, tail]
    raw = cf.estimate_context_prompt_tokens(plan.reproject_transcript(rows, "nano"), compact)
    width = raw + 800  # a Nano fits whole but owes slack; Low cannot fit even without memory
    monkeypatch.setitem(PROVIDER_TOOL_SCHEMA_LIMITS, "openai", 2)  # discarded Low alone would omit ordinary_tail
    model = "openai::narrow"
    monkeypatch.setattr(context, "_context_fit_route", lambda *_a, **_kw: (
        {"model": model, "provider": "openai"}, ce.CapabilityEvidence(width, "confirmed", "metadata", "small", window_kind="input")))
    ctx.tools.schemas = lambda: copy.deepcopy(schemas)
    ctx.tools.callable_rows = lambda *_: []
    ctx.tools._ctx.drive_logs = lambda: tmp_path / "logs"
    rebound, mode = loop._rebind_context_fit_plan(plan, ctx.tools, rows, model=model, use_local=False,
                                                 start_mode="low", tool_schemas=schemas)
    assert mode == "nano" and schemas == compact
    assert OWNER in rows and not any("Not loaded for now:" in str(row.get("content")) for row in rows)
    assert not getattr(ctx.tools._ctx, "_route_left_out_tool_names", None)
    free = width - cf.estimate_context_prompt_tokens(rows, schemas)
    assert free >= math.ceil(width / RECLAIM_LOW_WATER_DIVISOR), (width, raw, free, rebound.projection(mode).memory_facts)


def test_memory_floor_prices_the_refreshed_facts_before_spending_the_return_eighth(tmp_path, monkeypatch):
    from ouroboros import capability_evidence as ce, loop
    from ouroboros.context_fit import estimate_context_prompt_tokens
    from ouroboros.context_window import WindowLimit, WindowRecord
    from ouroboros.loop_round_limits import _coarsen_memory_view
    from tests._memory_view_synthetic import pages

    width, reserve = 120_000, 65_536
    slack = math.ceil(width / RECLAIM_LOW_WATER_DIVISOR)
    limit = WindowLimit(width, 'input', 'refusal')
    start = _short_book_plan(monkeypatch, pages(2, 2_000))
    start = dataclasses.replace(start, window_record=WindowRecord('test', input=limit, declared=(limit,), reserve=reserve),
                                window_tokens=width + reserve, status='confirmed', stale=False)
    ctx = _refusal_ctx(tmp_path, start)
    ctx.active_model, ctx.active_effort, ctx.accumulated_usage = start.model, '', {}
    monkeypatch.setattr(ce, 'canonical_evidence_root', lambda: tmp_path)
    monkeypatch.setattr(ce, 'resolve_main_token_density', lambda *_a, **_kw: (1.0, 'cold_estimate'))
    monkeypatch.setattr(loop, '_emit_checkpoint_event', lambda *_a, **_kw: None)
    sample = {'role': 'user', 'content': 'Refreshed facts on the selected frame. ' * 95}
    def append_facts(call):
        call.messages.append(sample)
        return True
    monkeypatch.setattr('ouroboros.loop_messages.append_context_facts', append_facts)
    seen = []

    def project(plan, **kwargs):
        wanted = kwargs['slack_tokens']
        seen.append(wanted)
        bare_rows = [{'role': 'system', 'content': ''}, *ctx.messages[1:]]
        empty_price = estimate_context_prompt_tokens(bare_rows, [])
        payload = 's' * (4 * (width - wanted - empty_price))
        selected = dataclasses.replace(plan.max_projection, system_content_json=json.dumps(payload))
        return dataclasses.replace(plan, max_projection=selected)

    # The floor offers two precisely priced authored forms; the ordinary estimator prices the real transcript.
    monkeypatch.setattr(type(start), 'reproject_for_route', project)
    fit = loop._measure_round_main_fit(ctx, automatic_pass_used=False)
    assert _coarsen_memory_view(ctx, fit, saving=0, slack=slack, telling_floor=True)
    assert len(seen) == 2 and seen[0] == slack < seen[1]
    assert sample not in ctx.messages  # only the selected send's own facts are later appended
    assert width - estimate_context_prompt_tokens([*ctx.messages, sample], []) >= slack


def _facts_priced_floor(tmp_path, monkeypatch, record):
    """A refused round's floor on a 20,000-token memory whose walk ``size(refused_tokens, slack_tokens)`` decides: the
    request it would send before its facts row (the real estimator prices it and that row), the fit's own measure."""
    from ouroboros import capability_evidence as ce, loop
    from ouroboros.context_fit import estimate_context_prompt_tokens
    from tests._memory_view_synthetic import pages

    start = _short_book_plan(monkeypatch, pages(10, 8_000))
    start = dataclasses.replace(start, window_record=record, window_tokens=record.input.tokens + record.reserve if record
                                else 0, status='confirmed' if record else 'unprobeable', stale=False)
    ctx = _refusal_ctx(tmp_path, start)
    ctx.active_model, ctx.active_effort, ctx.accumulated_usage = start.model, '', {}
    monkeypatch.setattr(ce, 'canonical_evidence_root', lambda: tmp_path)
    monkeypatch.setattr(ce, 'resolve_main_token_density', lambda *_a, **_kw: (1.0, 'cold_estimate'))
    monkeypatch.setattr(loop, '_emit_checkpoint_event', lambda *_a, **_kw: None)
    sample = {'role': 'user', 'content': 'Refreshed facts on the selected frame. ' * 95}
    monkeypatch.setattr('ouroboros.loop_messages.append_context_facts', lambda call: call.messages.append(sample) or True)
    fit = loop._measure_round_main_fit(ctx, automatic_pass_used=False)
    seen, current = [], fit.measurement.estimated_input_tokens

    def walk(size):
        def project(plan, **kwargs):
            seen.append(kwargs['slack_tokens'])
            bare = estimate_context_prompt_tokens([{'role': 'system', 'content': ''}, *ctx.messages[1:]], [])
            payload = 's' * (4 * (size(kwargs['refused_tokens'], kwargs['slack_tokens']) - bare))
            return dataclasses.replace(plan, max_projection=dataclasses.replace(
                plan.max_projection, system_content_json=json.dumps(payload)))
        monkeypatch.setattr(type(start), 'reproject_for_route', project)

    return SimpleNamespace(ctx=ctx, fit=fit, seen=seen, current=current, walk=walk,
                           sent=lambda: estimate_context_prompt_tokens([*ctx.messages, sample], []))


@pytest.mark.parametrize("measured", [True, False], ids=["measured-line", "unmeasured-control"])
def test_a_zero_excess_refusal_prices_the_facts_row_against_its_own_line_with_no_window_known(tmp_path, monkeypatch, measured):
    """#4207 (review r1): 250,000 input and an 8,000 reply refused against an ambiguous 272,000 measure no excess, only
    the return-after-fold slack, and teach no window. The refused request is still the line the retry must clear by
    that slack with its facts row in it: the floor prices the whole candidate and asks again. With no measured line
    and no window nothing bounds the retry, and the slack alone is asked (the control)."""
    from ouroboros.loop_round_limits import _coarsen_memory_view

    floor = _facts_priced_floor(tmp_path, monkeypatch, None)
    assert floor.fit.measurement.capacity_total_tokens is None
    slack = 1_000
    floor.walk(lambda refused, room: floor.current - refused - room)  # memory pays exactly what it is asked
    assert _coarsen_memory_view(floor.ctx, floor.fit, saving=0, slack=slack, telling_floor=True, measured=measured)
    cleared = floor.current - floor.sent() >= slack
    assert (len(floor.seen), cleared) == ((2, True) if measured else (1, False)), (floor.seen, floor.current, floor.sent())


def test_a_dominant_window_excess_still_leaves_room_for_the_facts_row(tmp_path, monkeypatch):
    """#4207 (review r1), the other end: the request stands past a known window by more than the refusal measured with
    its slack, so the walk lands on the window's line (the fit's deficit is that excess) and the facts row crosses it.
    Asking the slack and that row again changes nothing while the window's excess dominates; the second ask carries it,
    and the retry goes out with its facts row and the slack inside the window."""
    from ouroboros.context_window import WindowLimit, WindowRecord
    from ouroboros.loop_round_limits import _coarsen_memory_view

    width = 12_000
    limit = WindowLimit(width, 'input', 'refusal')
    floor = _facts_priced_floor(tmp_path, monkeypatch, WindowRecord('test', input=limit, declared=(limit,), reserve=65_536))
    slack, saving = math.ceil(width / RECLAIM_LOW_WATER_DIVISOR), 1_000
    excess = floor.current - saving - width
    assert excess > slack + 2_000  # the window's excess dominates the refusal's own ask
    floor.walk(lambda refused, room: min(width, floor.current - refused - room))  # the deficit: the larger ask
    assert _coarsen_memory_view(floor.ctx, floor.fit, saving=saving, slack=slack, telling_floor=True, measured=True)
    assert len(floor.seen) == 2 and floor.seen[1] > floor.seen[0] + excess
    assert width - floor.sent() >= slack


def test_an_actual_refusal_narrows_memory_even_when_the_estimate_fits(tmp_path, monkeypatch):
    from ouroboros import config, loop
    from ouroboros import memory_floor as mf
    from ouroboros.context_fit import measure_main_fit
    from ouroboros.loop_round_limits import _coarsen_memory_view

    # With review or delegation history from other tests, host sections alone can pay the second deficit.
    # Capture an empty history so this request exercises memory narrowing.
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(config.DATA_DIR))
    core, plan = _built(tmp_path / "w", monkeypatch, books=0, page_chars=4_000)
    built = plan(10_000_000)  # a startup view with every element whole
    events = []
    monkeypatch.setattr(loop, "_emit_checkpoint_event", lambda *_a, **_kw: events.append(_a[-1]))
    ctx = _refusal_ctx(tmp_path, built)
    fit = measure_main_fit(built, ctx.messages, [], profile="owner_max", rendered_mode="max",
                           round_id="e:round:1")
    assert fit.measurement.capacity_deficit_tokens == 0  # the estimate says it fits; the provider refused
    assert built.projection("max").memory_facts["floor"]["steps"] == {}
    assert _coarsen_memory_view(ctx, fit) is True  # still a strict narrowing: at least one element
    first = ctx.context_fit_plan.projection("max")
    assert first.memory_facts["host_sections_addressed"] and first.memory_facts["floor"]["steps"] == {}
    assert first.estimated_tokens < built.projection("max").estimated_tokens
    assert ctx.messages[0] == first.system_message() and ctx.tools._ctx.context_fit_plan is ctx.context_fit_plan
    assert [e["checkpoint_kind"] for e in events] == ["context_memory_coarsened"]
    # A measured deficit is saved in full, from the level the refused view showed: nothing it addressed comes back.
    snapshot = core.memory_view

    def addresses(projection):
        return {(step, ident) for step, ids in mf.kept_level(snapshot, projection.memory_facts).addressed for ident in ids}

    kept = addresses(first)
    left = sum(whole - short for step, ident, whole, short in mf.degradable_elements(snapshot) if (step, ident) not in kept)
    # degradable_elements counts overlapping rungs (e.g. F6g + F6a) and ignores the Physical floor header added on the
    # first memory step, so a quarter of that gross sum is a realizable mid-ladder deficit that leaves room for `everything`.
    deficit = max(1, left // 4)
    assert _coarsen_memory_view(ctx, fit, saving=deficit) is True  # the measured target, from the level shown
    second = ctx.context_fit_plan.projection("max")
    shown = {row["section_id"] for row in first.memory_facts["host_sections_addressed"]}
    hosts = {row["section_id"]: row["tokens_saved"] for row in second.memory_facts["host_sections_addressed"]}
    narrowed = addresses(second)
    assert shown <= hosts.keys()  # the earlier host sections stay addressed
    assert sum(hosts[section] for section in hosts.keys() - shown) < deficit
    assert kept < narrowed
    assert second.memory_facts["floor"]["steps"]  # the shortage report records the memory step too
    assert first.estimated_tokens - second.estimated_tokens >= deficit - 2  # estimator rounding of the rendered view
    assert second.memory_facts["floor"]["allowance_tokens"] == second.memory_facts["floor"]["physical_allowance_tokens"]
    # Each narrowing is the fact the task keeps (read back as a memory shortage); a rung that changes nothing keeps it.
    tool_ctx, trace = ctx.tools._ctx, ctx.tools._ctx._execution_trace
    assert tool_ctx.memory_view_facts == trace[VIEW_TRACE_KEY] == mf.trace_facts(second.memory_facts)
    # The rung spends a saving on host producers before memory: everything is both.
    everything = (sum(whole for _step, _ident, whole, _short in mf.degradable_elements(snapshot))
                  + sum(mf.view_tokens(part) for part in (*core.semi_stable_sections, *core.dynamic_head_sections,
                                                          *core.dynamic_sections)))
    assert _coarsen_memory_view(ctx, fit, saving=everything) is True
    third = ctx.context_fit_plan.projection("max")
    exhausted = addresses(third)
    assert third.estimated_tokens < second.estimated_tokens
    assert hosts.keys() <= {row["section_id"] for row in third.memory_facts["host_sections_addressed"]}
    assert mf.normalized(narrowed | exhausted) == exhausted  # a page address can supersede its opening
    assert any(step == "F3" for step, _ in exhausted - narrowed)  # the last pass reaches retold rooms, not just the page
    receipt = tool_ctx.memory_view_facts
    assert receipt == trace[VIEW_TRACE_KEY] == mf.trace_facts(third.memory_facts)
    assert _coarsen_memory_view(ctx, fit, saving=everything) is False  # every element is already an address
    assert tool_ctx.memory_view_facts is receipt and trace[VIEW_TRACE_KEY] == receipt


def test_a_fold_that_only_shortens_the_program_data_row_still_narrows_the_view(tmp_path, monkeypatch):
    """A request holds memory twice: the system text and the one program data row after the assignment. A view whose
    data row is shorter narrows it though its system text reads the same (the plan counts it so: ``narrowed``); the
    same view again narrows nothing. The shorter row is the chosen opening form of one harmless note, its author kept."""
    from ouroboros import capability_evidence as ce, context_fit as cf, loop, memory_view as mv
    from ouroboros.chat_chain import row_address
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, PROGRAM_HISTORY_KIND
    from ouroboros.dialogue_provenance import recorded_author, row_author
    from ouroboros.loop_round_limits import _coarsen_memory_view
    from ouroboros.memory_floor import select_view
    from ouroboros.memory_inventory import row_meta
    from tests import _memory_view_synthetic as syn

    words = " ".join(["The shelf holds four books."] * 20)  # one harmless note, longer than its opening
    row = {"chat_id": 1, "direction": "in", "role": "system", "ts": "2026-01-02T09:00:00+00:00",
           "system_type": "agent_note_received", "text": "Program message received.",
           "declared_author": recorded_author("Example librarian"), "agent_note_text": words}
    addr = row_address(row)
    note = mv._spoken((addr, row_meta(row), 1), row_author(row), {addr["row_sha256"]: row})
    owner = {**syn.spoken(2, "human", 55), "owner_side": True}
    core = cf.ContextCore("Core", "BIBLE", "", "", "Identity", "Facts", json.dumps("How many books?"),
                          memory_view=canonical_view(syn.snapshot(room_facts=syn.room(lane1=[note, owner]))))
    monkeypatch.setattr(cf, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    monkeypatch.setattr(ce, "resolve_main_token_density", lambda *_a, **_kw: (1.0, "cold_estimate"))
    monkeypatch.setattr(loop, "_emit_checkpoint_event", lambda *_a, **_kw: None)
    shown = cf.build_context_fit_plan(None, core, {"id": "library"}, preferred_mode="max", tool_schemas=[],
        route_resolver=lambda *_a, **_kw: ({"provider": "fixture", "model": "fixture"},
            SimpleNamespace(route_fp="", status="confirmed", stale=False, window_tokens=500_000)))
    whole_data = shown.max_projection.room_data
    opened_data = select_view(shown, "max", [f"F7p:{note['address']}"]).max_projection.room_data
    assert shown.initial_mode == "max" and words in whole_data and words not in opened_data
    assert "Example librarian" in opened_data and len(opened_data) < len(whole_data)
    ctx = _refusal_ctx(tmp_path, shown)
    fit = cf.measure_main_fit(shown, ctx.messages, [], profile="owner_max", rendered_mode="max", round_id="e:round:1")
    # A real step also rewrites the floor's receipt, so today the system text moves with the data; the guard must not rest on it.
    monkeypatch.setattr(type(shown), "reproject_for_route", lambda self, **_kw: dataclasses.replace(
        self, max_projection=dataclasses.replace(self.max_projection, room_data=opened_data)))

    def data_rows():
        return [item["content"] for item in ctx.messages if item.get(HOST_CONTEXT_KIND_KEY) == PROGRAM_HISTORY_KIND]

    priced = cf.estimate_context_prompt_tokens(ctx.messages, [])
    assert data_rows() == [whole_data]
    assert _coarsen_memory_view(ctx, fit) is True
    assert data_rows() == [opened_data] and ctx.messages[0] == shown.max_projection.system_message()
    assert ctx.context_fit_plan.projection("max").room_data == opened_data
    assert cf.estimate_context_prompt_tokens(ctx.messages, []) < priced
    assert _coarsen_memory_view(ctx, fit) is False  # the same view again narrows nothing


def test_memory_pays_a_presend_overflow_it_can_answer_and_max_keeps_its_body_map(main_call, monkeypatch, tmp_path):
    """06.11, the other side of the low fold below: when memory's detail can pay what the owner's words passed the
    window's send ceiling by (20,000 past the stated number less the reply floor), memory alone narrows and Max
    keeps its Body Map whole (29.10, for the books it then carried)."""
    from ouroboros.context_budget import NANO_MIN_HEADROOM_TOKENS
    from ouroboros import memory_floor as mf
    from ouroboros.context_fit import bounded_prompt_tokens_for_payload
    from ouroboros.memory_forms import stage_of
    from ouroboros.memory_view import snapshot_json
    from ouroboros.send_clock import CLOCK_NOTE_PREFIX
    from ouroboros.tool_policy import initial_tool_schemas
    from tests import _memory_view_synthetic as syn

    # A memory whose detail holds more than the pass must shed: the reply reserve the wall restores, the 20,000 and
    # the return-after-fold eighth.
    tellings = [{**page, "lead_rule": True} for page in syn.pages(40, 20_000)]
    memory = syn.snapshot(room_facts=syn.room("1", legacy=23, legacy_chars=8_400, lane2=19), story=tellings,
                          conversations=[syn.conversation(i) for i in range(12)], mark_count=12)
    ctx, gateway, tools, events, plan, windows = _native(main_call, monkeypatch, tmp_path, owner_mode="max",
                                                         view=snapshot_json(memory), books=120_000)
    roomy = plan(10_000_000)
    full = roomy.projected_tokens_with_tools("max", initial_tool_schemas(tools, context_mode="max"))
    windows["account-a"] = window = math.ceil((full + roomy.output_reserve_tokens) * 4 / 3) + 4_000
    built = plan(window)
    words = "Owner, while you worked: keep the old API alive. "
    owner = {"role": "user", "content": words * math.ceil((window - full - NANO_MIN_HEADROOM_TOKENS + 20_000) * 4 / len(words))}
    ctx.messages[:] = [*built.messages_for("max"), owner]
    (ctx.drive_root / 'fixture.txt').write_text('This next tool reply fits in the room returned by the first pass.')
    read = {"id": "short-read", "type": "function", "function": {"name": "read_file", "arguments": json.dumps(
        {"path": "fixture.txt"})}}
    gateway.results = [_answer(ROUTE, {"role": "assistant", "content": "Checking.", "tool_calls": [read]}),
                       _answer(ROUTE, {"role": "assistant", "content": "Kept."})]
    gateway.dispatch = ["response_received"] * 2
    tools._ctx.memory_view_facts = mf.trace_facts(built.projection("max").memory_facts)
    text, _usage, _trace = _run(ctx, tools, events, built)
    rows = _drained(events)
    assert text == "Kept." and len(gateway.creates) == 2 and tools._ctx.active_context_mode == "max"
    assert [row.get("effective_mode") for row in rows if row.get("checkpoint_kind") == "context_memory_coarsened"] == ["max"]
    assert "context_fit_low_retry" not in [row.get("checkpoint_kind") for row in rows]
    first, second = [payload for payload, _ in gateway.uploads]
    assert first['tools'] == second['tools']
    held, next_rows = ([m for m in sent['messages'] if not str(m['content']).startswith(CLOCK_NOTE_PREFIX)]
                       for sent in (first, second))
    # OpenAI-family transport marks the latest user/tool row for cache; the logical prefix stays untouched.
    assert [{k: v for k, v in row.items() if k != 'cache_control'} for row in held] == [
        {k: v for k, v in row.items() if k != 'cache_control'} for row in next_rows[:len(held)]]
    assert window - NANO_MIN_HEADROOM_TOKENS - bounded_prompt_tokens_for_payload(first, 0) >= math.ceil(
        window / RECLAIM_LOW_WATER_DIVISOR)
    level = mf.kept_level(memory, tools._ctx.memory_view_facts)
    assert all(stage_of(memory, step, ident) in mf.TELLING_STAGES for step, ids in level.addressed for ident in ids)


@pytest.mark.parametrize('maps_only', [False, True], ids=['maps-and-tellings', 'maps-alone'])
def test_a_presend_low_fold_publishes_only_the_necessary_concessions(main_call, monkeypatch, tmp_path, maps_only):
    """The production pre-send floor sends the owner tail intact and names what it actually shortened."""
    from ouroboros import context_fit, memory_floor as mf
    from ouroboros.memory_inventory import shortage_from_trace
    from ouroboros.memory_view import snapshot_json
    from ouroboros.tool_policy import initial_tool_schemas
    from tests import _memory_view_synthetic as syn
    from ouroboros import loop_model_call
    from ouroboros.context_window import _start_form
    from tests._reference_book_fixtures import map_saving

    attempts = []
    attach = loop_model_call.with_attempt_prefix

    def inspect_prefix(*args, **kwargs):
        physical = attach(*args, **kwargs)
        if physical is not None:
            attempts.append(physical)
        return physical

    monkeypatch.setattr(loop_model_call, 'with_attempt_prefix', inspect_prefix)
    ctx, gateway, tools, events, plan, windows = _native(main_call, monkeypatch, tmp_path, owner_mode="max",
                                                         view=snapshot_json(syn.actor("main")),
                                                         books=800_000 if maps_only else 400_000)
    roomy = plan(10_000_000)
    full = roomy.projected_tokens_with_tools("max", initial_tool_schemas(tools, context_mode="max"))
    # A window that holds Max with all of my memory and both working margins.
    windows["account-a"] = window = math.ceil((full + roomy.output_reserve_tokens) * 4 / 3) + 4_000
    built = plan(window)
    assert built.initial_mode == "max" and not built.projection("max").memory_facts["floor"]["steps"]  # startup: whole
    words = "Owner, while you worked: keep the old API alive. "
    # The owner's words pass the line this request is admitted at (the stated window less the reply floor) by
    # 90,000: more than my memory's detail can give (06.11: memory pays in the
    # first pass), so its floor steps the Body Map to its parts, the physical fact BIBLE P1 names; no second pass runs.
    owner = {"role": "user", "content": words * math.ceil((window - full - 8_192 + 90_000) * 4 / len(words))}
    ctx.messages[:] = [*built.messages_for("max"), owner]
    full_low = built.reproject_transcript(ctx.messages, "low")  # the Low frame, its Map still whole
    assert context_fit.estimate_context_prompt_tokens(full_low, initial_tool_schemas(tools, context_mode="low")) - \
        map_saving(built.core) + 8_192 <= window  # with the Map at its parts the original, uncut memory would be admitted
    first = copy.deepcopy(ctx.messages)
    gateway.results = [_answer(ROUTE, {"role": "assistant", "content": "Kept."})]
    gateway.dispatch = ["response_received"]
    tools._ctx.memory_view_facts = mf.trace_facts(built.projection("max").memory_facts)  # as the start records it
    text, _usage, trace = _run(ctx, tools, events, built)

    [low] = [payload["messages"] for payload, _key in gateway.uploads]
    rows = _drained(events)
    kinds = [row.get("checkpoint_kind") for row in rows]
    assert text == "Kept." and len(gateway.creates) == 1 and tools._ctx.active_context_mode == "low"
    # The Max trial did not make enough room; the same pass uses maps. Its checkpoint says what reached the wire.
    checkpoint = 'context_fit_low_retry' if maps_only else 'context_memory_coarsened'
    assert [(row.get("effective_mode"), row.get("books")) for row in rows  # a Low for the window is Low (21.11)
            if row.get("checkpoint_kind") == checkpoint] == [("low", "body_map")]
    assert ('context_memory_coarsened' if maps_only else 'context_fit_low_retry') not in kinds
    assert _start_form(attempts[-1]) == 'maps'
    origins = attempts[-1].prefix['origins']
    assert ('memory_coarsened' in origins) is not maps_only and origins.count('low_retry') == 1
    from ouroboros.transcript_prefix import message_digest
    assert {message_digest(first[1]), message_digest(owner)} <= {message_digest(row) for row in low}
    if maps_only:
        assert tools._ctx.memory_view_facts['floor']['runs'] == built.max_projection.memory_facts['floor']['runs']
        return

    def shows(sent, whole):
        return json.dumps(whole, ensure_ascii=False)[1:-1] in json.dumps(sent, ensure_ascii=False)

    elements = mf.floor_elements(built.core.memory_view)
    # List forms reuse the source group's text for pricing. Its disappearance
    # does not assert that this particular list form (rather than a row) was used.
    narrowed = {(step, ident) for step, ident, whole, _short in elements
                if step not in (*mf._LIST_FORMS, "F6a") and shows(first, whole) and not shows(low, whole)}
    # The deficit took more than one rung: beside the task lines here the room records (F4); this room's replies,
    # folded before them, came back in the walk's give-back, which the coarser F4 cuts left room for (both pinned in
    # test_memory_view_floor).
    folded = {step for step, _ident in narrowed}
    assert "F1" in folded and folded - {"F1"}
    # Max sends [the Body Map whole, memory's shared head, my story, rooms notice, turns...]; Low [the Map at its
    # parts, the same head and story, rooms notice, ...]: the notice is the first item after the leading system ones.
    assert len(json.dumps(low[0])) < len(json.dumps(first[0]))
    note = next(row["content"] for row in low if row["role"] != "system")
    assert f"Low cuts for the window ({window} tokens)." in note  # Low, temporarily, for the window (owner 21.11)
    assert "does not hold all of my memory" not in note and "cannot hold" not in note
    # The task's trace keeps the fact of the Low view sent, not the whole Max view of its start: a writer reads
    # what the request actually showed only by address.
    sent_fact = mf.trace_facts(tools._ctx.context_fit_plan.projection("low").memory_facts)
    assert trace[VIEW_TRACE_KEY] == tools._ctx.memory_view_facts == sent_fact
    assert sent_fact["floor"]["mode"] == "low" and sent_fact["floor"]["steps"].keys() >= folded
    rows = sent_fact["floor"]["steps"].keys() & {"F2", "F7"}  # this room's rows by address name the shortage, else its
    assert shortage_from_trace(trace).kind == ("open_rows" if rows else "narrative")  # old narrative; never the notes
    # A later fitting route keeps this historical note and every address without reasserting a new shortage.
    after = tools._ctx.context_fit_plan
    rebound = after.reproject_for_route(window_tokens=window * 2, known_window=True, ratio=1.0,
        output_reserve=after.output_reserve_tokens, tool_schemas=initial_tool_schemas(tools, context_mode="low"),
        start_mode="low", current_messages=ctx.messages)
    assert rebound.initial_mode == "low" and rebound.preferred_mode == "max"
    assert rebound.low_projection.system_content_json == after.low_projection.system_content_json
    assert rebound.low_projection.memory_facts == after.low_projection.memory_facts
    assert _addressed(rebound, "low") == _addressed(after, "low")


@pytest.mark.parametrize("owner_mode", ["low", "nano"])
def test_a_chosen_read_above_target_reaches_the_model_inside_the_known_window(
        main_call, monkeypatch, tmp_path, owner_mode):
    """A real requested read crosses batch delivery and the next physical admission unchanged."""
    from ouroboros.context_anchor import REFUSED_INPUTS_KEY
    from ouroboros.context_budget import OWNER_LOW_TARGET_TOKENS

    task_text = "Read giant.txt whole and report its LAST line verbatim. Keep the old API alive."
    ctx, gateway, tools, events, plan, windows = _native(
        main_call, monkeypatch, tmp_path, task_text=task_text, owner_mode=owner_mode)
    windows["account-a"] = 1_000_000
    built = plan(windows["account-a"])
    ctx.messages[:] = built.messages_for(owner_mode)
    giant = _GIANT_MODULE_OF
    (ctx.drive_root / "giant.txt").write_text(giant, encoding="utf-8")
    read = {"id": "chosen-read", "type": "function", "function": {"name": "read_file", "arguments": json.dumps(
        {"path": "giant.txt", "start_line": 1, "max_lines": 30_000})}}
    gateway.results = [
        _answer(ROUTE, {"role": "assistant", "content": "Reading it.", "tool_calls": [read]}),
        _answer(ROUTE, {"role": "assistant", "content": "LAST LINE: keep the old API alive"})]
    gateway.dispatch = ["response_received"] * 2
    text, usage, trace = _run(ctx, tools, events, built)

    assert text == "LAST LINE: keep the old API alive" and len(gateway.creates) == 2
    assert OWNER_LOW_TARGET_TOKENS < usage["_context_prompt_estimate"] < 1_000_000 - built.output_reserve_tokens
    second = gateway.uploads[1][0]["messages"]
    shown = next(row["content"] for row in second if row.get("tool_call_id") == "chosen-read")
    header, *rows = shown.rstrip("\n").split("\n")
    assert f"lines 1–{_GIANT_LINE_COUNT + 1} of {_GIANT_LINE_COUNT + 1}" in header
    assert "".join(row.split("\t", 1)[1] + "\n" for row in rows) == giant
    assert all(any(task_text in json.dumps(row, ensure_ascii=False) for row in payload["messages"])
               for payload, _key in gateway.uploads)
    assert [call["tool"] for call in trace["tool_calls"]] == ["read_file"]
    assert not usage.get(REFUSED_INPUTS_KEY)
    assert not any(row.get("checkpoint_kind") == "context_reclaim_emergency" for row in _drained(events))
    assert tools._ctx.active_context_mode == owner_mode


# Max's whole body fits with room to spare: 400K left tens of tokens, which the facts row's measure by part spends.
@pytest.mark.parametrize("owner_mode,window", [("low", 300_000), ("nano", 300_000), ("max", 410_000)])
def test_a_window_bounded_chosen_read_survives_next_host_rows_and_source_shrink(
        main_call, monkeypatch, tmp_path, owner_mode, window):
    import functools

    from ouroboros.context_anchor import REFUSED_INPUTS_KEY
    from ouroboros.context_fit import bounded_prompt_tokens_for_payload
    from ouroboros.send_clock import CLOCK_NOTE_PREFIX

    ctx, gateway, tools, events, plan, windows = _native(main_call, monkeypatch, tmp_path, owner_mode=owner_mode,
                                                       task_text="Read giant.txt whole, including its last line.",
                                                       said="What I found there, one line after another. " * 40)
    windows.update({"account-a": window, "account-b": 1_000_000})
    built = plan(window)
    ctx.messages[:] = built.messages_for(owner_mode)
    giant = _GIANT_MODULE_COLON
    path = ctx.drive_root / "giant.txt"
    path.write_text(giant, encoding="utf-8")
    read_file, originals = tools._entries["read_file"].handler, []

    @functools.wraps(read_file)
    def shrinking_source(*args, **kwargs):
        answer = read_file(*args, **kwargs)
        originals.append(str(answer))
        path.write_text("The source has since shrunk.\n", encoding="utf-8")
        return answer

    tools.override_handler("read_file", shrinking_source)
    read = {"id": "chosen-read", "type": "function", "function": {"name": "read_file", "arguments": json.dumps(
        {"path": "giant.txt", "start_line": 1, "max_lines": 30_000})}}
    gateway.results = [
        _answer(ROUTE, {"role": "assistant", "content": "Reading.", "tool_calls": [read]}),
        _answer(ROUTE, {"role": "assistant", "content": "Read the bounded view."})]
    gateway.dispatch = ["response_received"] * 2
    text, usage, trace = _run(ctx, tools, events, built)
    assert text == "Read the bounded view." and len(gateway.creates) == 2
    sent = gateway.uploads[1][0]
    shown = next(row["content"] for row in sent["messages"] if row.get("tool_call_id") == "chosen-read")
    if window < 400_000:
        view = _view_json(shown)
        assert view["shown_ranges"] and view["omitted_ranges"]
        assert view["facts"]["cut_reason"] == "chosen_body_exceeds_usable_input"
        assert artifacts.read_actor_source_bytes(ctx.drive_root, ctx.task_id, _source_ref(shown)).decode() == originals[0]
    else:
        assert shown == originals[0]  # the body alone fits: the surrounding request must recover first
    assert "row 0000000" in shown and "LAST LINE: keep the old API alive" in shown
    assert len(originals) == 1 and len(path.read_text()) < 100
    assert any(str(row.get("content", "")).startswith("[CONTEXT_FACTS]") for row in sent["messages"])
    assert any(str(row.get("content", "")).startswith(CLOCK_NOTE_PREFIX) for row in sent["messages"])
    deliveries = trace.get("tool_result_delivery") or []
    active_window = windows[sent["account"]["profileId"]]
    # The delivery sizes a chosen body against the line this request is admitted at (the stated window less the reply
    # floor; Nano's reserve is that floor). On the 300K window the bounded view fills it, so the host rows added after
    # it pass that line and the candidate recovers before the send, as it always did; on the 410K window the whole
    # body and those rows fit under it: the delivery is complete (it leaves no receipt) and nothing is refused.
    assert bounded_prompt_tokens_for_payload(sent, 0) + 8_192 <= active_window
    assert bool(deliveries) is (window < 400_000)
    assert all(row["whole_tokens"] + row["reserve_tokens"] > window for row in deliveries)
    assert not usage.get(REFUSED_INPUTS_KEY)
    assert gateway.uploads[0][0]["account"] == {"mode": "pin", "profileId": "account-a"}
    refused = any(row.get("checkpoint_kind") == "context_fit_refused" for row in _drained(events))
    assert refused is (window < 400_000)


@pytest.mark.parametrize("changed", [0, 4, 16], ids=["facts-and-clock", "four-works-changed", "sixteen-works-changed"])
def test_an_unasked_output_past_the_window_goes_out_at_once_and_max_keeps_its_view(
        main_call, monkeypatch, tmp_path, changed):
    """A Max conversation with less than the window's eighth left gets more output than fits. Its view leaves the next
    request's own rows their room, the row of running works that changed meanwhile among them, so that request is sent
    as built: no refusal before the send, no recovery pass, and the system text stays byte for byte what the provider
    cached. Pricing that row tells it to nobody: the mind still reads it in the request."""
    from ouroboros import loop, peer_roster
    from ouroboros.tool_policy import initial_tool_schemas
    from tests.test_peer_roster_changes import _roster

    works = {**_roster(16), "queue_snapshot": {"status": "fresh"}}
    monkeypatch.setattr(peer_roster, "independent_roots", lambda _root: copy.deepcopy(works))

    ctx, gateway, tools, events, plan, windows = _native(main_call, monkeypatch, tmp_path, owner_mode="max", books=60_000)
    windows.update({"account-a": 410_000, "account-b": 1_000_000})
    built, schemas = plan(410_000), initial_tool_schemas(tools, context_mode="max")

    def measured(rows):
        return loop._measure_main_context_view(built, rows, schemas, "max", "high", "round:0")

    start = measured(built.messages_for("max"))
    room = start["capacity_total_tokens"] - start["response_reserve_tokens"] - start["estimated_input_tokens"]
    ctx.messages[:] = [*built.messages_for("max"), {"role": "user", "content": "Earlier words. " * ((room - 40_000) * 4 // 15)}]

    def recent_tasks(*_a, **_kw):
        for row in works["roots"][:changed]:
            row.update(status="pending", title=f"{row['task_id']} now waits for its turn. " * 8)
        return "".join(f"step {n:06d} compiled\n" for n in range(25_000))

    tools.override_handler("recent_tasks", recent_tasks)
    first = _answer(ROUTE, {"role": "assistant", "content": "Looking.", "tool_calls": [
        {"id": "log", "type": "function", "function": {"name": "recent_tasks", "arguments": "{}"}}]})
    first["usage"]["input_tokens"] = measured(ctx.messages)["raw_input_tokens"]  # a provider's count anchors the next round
    gateway.results = [first, _answer(ROUTE, {"role": "assistant", "content": "Seen."})]
    gateway.dispatch = ["response_received"] * 2
    text, _usage, _trace = _run(ctx, tools, events, built)
    assert text == "Seen." and len(gateway.creates) == 2
    before, after = (payload["messages"] for payload, _key in gateway.uploads)
    shown = next(row["content"] for row in after if row.get("tool_call_id") == "log")
    assert _view_json(shown)["delivery"]["limiters"] == ["physical_pressure"]
    assert not {"context_fit_refused", "context_reclaim_emergency"} & {row.get("checkpoint_kind") for row in _drained(events)}
    assert ["now waits for its turn." in str(row.get("content")) for row in after].count(True) == bool(changed)
    assert tools._ctx.active_context_mode == "max"
    assert [row for row in before if row["role"] == "system"] == [row for row in after if row["role"] == "system"]


@pytest.mark.parametrize("twice", [False, True], ids=["its-nano-answers", "its-nano-is-refused-too"])
def test_a_chosen_read_on_an_unknown_window_stays_whole_after_an_unmeasured_engine_refusal(
        main_call, monkeypatch, tmp_path, twice):
    """Claudexor's private engine message is no provider-authored numeric limit. With no usable-input fact neither it
    nor an estimate cuts a chosen body nobody has seen: the same model is asked in Nano, the body whole there. Only a
    refusal of that request too sends the body to its address, still on this model, and no other one is asked."""
    import functools

    from ouroboros.context_budget import OWNER_LOW_TARGET_TOKENS

    task_text = "Read giant.txt whole and report its LAST line verbatim. Keep the old API alive."
    ctx, gateway, tools, events, plan, windows = _native(main_call, monkeypatch, tmp_path, task_text=task_text)
    windows.update({"account-a": 0, "account-b": 1_000_000})
    built = plan(0)
    ctx.messages[:] = built.messages_for("low")
    giant = _GIANT_MODULE_OF
    (ctx.drive_root / "giant.txt").write_text(giant, encoding="utf-8")
    runs, read_file = [], tools._entries["read_file"].handler

    @functools.wraps(read_file)
    def counted(*args, **kwargs):  # the tool's effect, counted where the registry executes it
        runs.append(args)
        return read_file(*args, **kwargs)

    tools.override_handler("read_file", counted)
    read = {"id": "giant-read", "type": "function", "function": {"name": "read_file", "arguments": json.dumps(
        {"path": "giant.txt", "start_line": 1, "max_lines": 30_000})}}
    gateway.results = [
        _answer(ROUTE, {"role": "assistant", "content": "Reading it.", "tool_calls": [read]}),
        *[result(outcome="failed", problem={"code": "context_length_exceeded", "message": "This model's maximum context "
                 "length is 272000 tokens. However, your messages resulted in 352113 tokens."}) for _ in range(1 + twice)],
        _answer(ROUTE, {"role": "assistant", "content": "LAST LINE: keep the old API alive"})]
    gateway.dispatch = ["response_received"] * (3 + twice)
    text, _usage, trace = _run(ctx, tools, events, built)

    sends = [payload["messages"] for payload, _key in gateway.uploads]
    refused, nano = sends[1:3]
    delivery = trace["tool_result_delivery"][0]
    shown = next(row["content"] for row in refused if row.get("tool_call_id") == "giant-read")
    # The chosen page went out whole although the target's room could not hold it, and the unknown was named.
    assert delivery["status"] == "capacity_unknown" and delivery["whole_tokens"] > OWNER_LOW_TARGET_TOKENS
    assert delivery["whole_tokens"] - delivery["minimum_tokens"] > delivery["free_tokens"]
    header, *rows = shown.rstrip("\n").split("\n")  # the numbered view, row by row: the file itself, unchanged
    assert f"lines 1–{_GIANT_LINE_COUNT + 1} of {_GIANT_LINE_COUNT + 1}" in header \
        and "".join(row.split("\t", 1)[1] + "\n" for row in rows) == giant
    # The pre-send measurement saw the target deficit (no window to fit) and concealed nothing for it.
    # Static "window unknown" stays carried from round 1 (5A); round 2 reports live "free unknown" and "over target".
    facts_rows = [row["content"] for row in refused if str(row["content"]).startswith("[CONTEXT_FACTS]")]
    assert any("window unknown" in row for row in facts_rows)
    assert "free unknown" in facts_rows[-1] and "over target" in facts_rows[-1]
    # No fact justified cutting the chosen body: it is whole in the model's own Nano too, and only a refusal there moves it.
    assert text == "LAST LINE: keep the old API alive" and len(gateway.creates) == 3 + twice
    assert [payload["account"]["profileId"] for payload, _key in gateway.uploads] == ["account-a"] * (3 + twice)
    assert any("| mode nano |" in str(row["content"]) for row in nano)
    assert next(row["content"] for row in nano if row.get("tool_call_id") == "giant-read") == shown
    # The owner's operative words are the same bytes in every send.
    task = [[row for row in sent if task_text in json.dumps(row, ensure_ascii=False)] for sent in sends]
    assert all(rows == task[0] for rows in task) and len(task[0]) == 1
    # The body is in every request until then, and in the last one its exact address instead.
    assert [rows[0].split("\t", 1)[1] in json.dumps(sent, ensure_ascii=False) for sent in sends] == [False, True, True] + [False] * twice
    assert [json.dumps(sent).count("Late source-only rescue") for sent in sends] == [0, 0, 0] + [1] * twice
    assert len(runs) == 1 and [call["tool"] for call in trace["tool_calls"]] == ["read_file"]


# --- #1527: Nano sends the task text while the request physically fits --------------------------------

def test_a_short_nano_task_stays_text_when_the_fixed_part_alone_exceeds_the_target(tmp_path, monkeypatch):
    from ouroboros import context, context_fit
    from ouroboros.context_budget import OWNER_NANO_TARGET_TOKENS
    from tests._memory_view_context import world

    env, memory, _rooms = world(tmp_path)
    # A few paragraphs: longer than the pointer that replaced it before (#1527), tiny beside the fixed part.
    words = "Rename the helper in billing, keep every caller working and report the diff. " * 40 + "FINAL: no new files."
    task = {"type": "task", "text": words, "id": "tmain", "chat_id": 1}
    core = context._capture_context_core(env, memory, task, None, None)
    heavy = [{"type": "function", "function": {"name": "enable_tools", "description": "d" * 400_000,
                                               "parameters": {"type": "object", "properties": {}}}}]
    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    built = context._build_context_fit_plan(env, core, task, preferred_mode="nano", tool_schemas=heavy,
        route_resolver=lambda *_a, **_kw: ({"model": "m", "provider": "p"}, SimpleNamespace(
            route_fp="r", status="asserted", stale=False, window_tokens=1_000_000)))
    first = built.messages_for(built.initial_mode)
    assert built.initial_mode == "nano" and built.nano_projection.user_content_json is None
    assert context_fit.tool_schema_tokens(heavy) > OWNER_NANO_TARGET_TOKENS  # the target is out of reach anyway
    assert "FINAL: no new files." in json.dumps(first[1]["content"]) and "[Exact task input source]" not in json.dumps(first)
    assert len(words) > 2_000  # the pointer would have been "shorter", and bought nothing

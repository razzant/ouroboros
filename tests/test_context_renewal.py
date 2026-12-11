"""The refusal path's floor: the same task continues in a fresh view (owner Q1=A, 17.10.2026)."""

from __future__ import annotations

import json
import pathlib
from dataclasses import replace
from types import SimpleNamespace

import pytest

from ouroboros import context_compaction as cc
from ouroboros.artifacts import read_actor_source_bytes
from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, OWNER_WORDS_KIND, bound_host_row
from ouroboros.context_renewal import RENEWAL_RECORD_NAME, renew_after_refusal, renewal_seed
from ouroboros.loop_messages import CONTEXT_FACTS_NAME
from ouroboros.main_context_authority import PREDECESSOR_NOTES_NAME
from tests._noted_transcript_fixture import DEEP_CALL, FEEDBACK, LEGACY_FACTS, NOTE, OWNER_LATER, _noted
from tests.test_context_attention_mind import _owner, _tool, _transcript
from tests.test_context_reclaim_materializer import _request


def test_the_seed_keeps_people_notes_and_recent_reasoning_and_addresses_the_rest(tmp_path):
    with pytest.raises(RecursionError):  # the fixture witnesses the decoder's depth refusal, not a truncation error
        json.loads(DEEP_CALL[0]["tool_calls"][0]["function"]["arguments"])
    messages = _noted(tmp_path)
    seed, left = renewal_seed(messages)
    texts = [json.dumps(row.get("content"), ensure_ascii=False) for row in seed]
    assert seed[0] == messages[0] and seed[1] == messages[1]  # the system view and the assignment
    assert _owner(OWNER_LATER) in seed and any(NOTE in text for text in texts)  # people's words and my note
    assert any(row.get(HOST_CONTEXT_KIND_KEY) == PREDECESSOR_NOTES_NAME for row in seed)
    assert {"role": "assistant", "content": "My reasoning since the note."} in seed
    assert {"role": "user", "content": "A plain notice delivered before typing."} in seed
    assert FEEDBACK in seed and LEGACY_FACTS in seed  # delivered messages stay; an unbound row stays whole
    assert {"role": "assistant", "content": "Checking the flag parser next."} in seed  # my words beside a call
    assert not any(row.get("role") == "tool" or row.get("tool_calls") for row in seed)  # bodies by address
    facts = [row for row in seed if row.get(HOST_CONTEXT_KIND_KEY) == CONTEXT_FACTS_NAME]
    assert facts == [LEGACY_FACTS]  # bound host state is sent afresh next round
    assert left["tool_rows"] >= 4 and left["host_rows"] >= 1
    # A lane's history bytes beside a call may hold its reasoning: the seed keeps the reply's visible view, even "".
    from ouroboros.llm_messages import DISPLAY_KEY
    lane = [row for n, (raw, visible) in enumerate((("<think>PLAN-X</think>\nSaving the note.", "Saving the note."),
                                                    ("<think>PLAN-Y</think>", "")))
            for row in ({"role": "assistant", "content": raw, DISPLAY_KEY: {"text": visible, "reasoning": "PLAN"},
                         "tool_calls": [{"id": f"lane-{n}", "function": {"name": "note_fixture", "arguments": "{}"}}]},
                        {"role": "tool", "tool_call_id": f"lane-{n}", "content": "saved"})]
    renewed, _left = renewal_seed(messages + lane)
    assert renewed[-1] == {"role": "assistant", "content": "Saving the note."} and "PLAN-" not in json.dumps(renewed)


def test_renewal_publishes_the_seed_with_an_exact_source_and_continues_the_same_task(tmp_path):
    messages = _noted(tmp_path)
    original = json.loads(json.dumps(messages))
    events = []
    tools = SimpleNamespace(_ctx=SimpleNamespace(messages=messages))
    # The fallback walked after the passes failed for its own reason (a dead id, an exhausted pool with
    # waits disallowed): the size refusal this round earned still renews the view (review r1, 17.10).
    limit_ctx = SimpleNamespace(messages=messages, accumulated_usage={
        "_last_llm_error_kind": "bad_request", "resource_refusal": {"reason": "quota"},
        "_context_refusal_round": 12}, drive_root=tmp_path, drive_logs=tmp_path / "logs", task_id="renewal",
        round_idx=12, event_queue=None, tool_schemas=[])
    import ouroboros.loop as loop
    loop_emit = loop._emit_checkpoint_event
    loop._emit_checkpoint_event = lambda *_a, **_kw: events.append(_a[-1])
    try:
        assert renew_after_refusal(limit_ctx, tools) is True
    finally:
        loop._emit_checkpoint_event = loop_emit
    record = messages[-1]
    assert record[HOST_CONTEXT_KIND_KEY] == RENEWAL_RECORD_NAME and "nothing summarized" in record["content"]
    # Review r1 (17.10): every call since my newest note is indexed with its facts, shown or never shown.
    index = record["content"].split("Tool units since my newest note")[1]
    assert "three.py" in index and "cli.py" in index and "never shown to me" in index
    assert "one.py" not in index  # covered by the note, not since it
    assert tools._ctx.messages is messages and len(messages) < len(original)  # published in place, same task
    source = json.loads(record["content"].rsplit("rows: ", 1)[1].split("\n", 1)[0].rstrip("."))
    assert json.loads(read_actor_source_bytes(pathlib.Path(tmp_path), "renewal", source)) == original
    assert events and events[0]["checkpoint_kind"] == "context_view_renewed" and events[0]["owner_visible"]
    assert "context-size recovery" in messages[-1]["content"]
    assert "provider refused" not in messages[-1]["content"]


def test_renewal_projects_fragment_only_cut_prose_and_keeps_the_exact_source(tmp_path):
    from ouroboros.context_renewal import renewal_view
    from ouroboros.llm_messages import DISPLAY_KEY
    from ouroboros.loop_output_exhaustion import unfinished_reply

    messages = [{"role": "user", "content": "Write a note."}]
    unrelated = {"role": "assistant", "content": [{"text": "Ordinary block reply."}]}
    messages.append(unrelated)
    ctx = SimpleNamespace(messages=messages, accumulated_usage={}, tools=SimpleNamespace(_ctx=SimpleNamespace(
        _round_response_facts={"finish_reason_present": True, "finish_reason": "length"})))
    blocks = [{"text": "PRIVATE-THOUGHT " * 1000, "thought": True}, {"text": "Keeping the note."}]
    reply = {"role": "assistant", "content": blocks, "reasoning": "PRIVATE-ROUTE-FIELD",
             "tool_calls": [{"id": "fixture-fragment", "function": None}]}
    assert unfinished_reply(ctx, reply) is None
    cut_row = messages[2]
    assert cut_row["content"] == blocks and cut_row[DISPLAY_KEY]["text"] == "Keeping the note."
    assert cut_row["reasoning"] == "PRIVATE-ROUTE-FIELD" and "tool_calls" not in cut_row

    seed, receipt = renewal_view(messages, observation={}, drive_root=tmp_path, task_id="renewal",
                                 measure=lambda rows: len(json.dumps(rows)))
    assert seed[1] is unrelated
    assert seed[2] == {"role": "assistant", "content": "Keeping the note."}
    assert "PRIVATE-" not in json.dumps(seed)
    assert receipt["projected_replies"] == 1 and receipt["tool_rows"] == 0
    assert json.loads(read_actor_source_bytes(tmp_path, "renewal", receipt["source"])) == messages
    assert messages[2] is cut_row and cut_row["content"] == blocks


def test_the_passes_address_records_since_the_newest_note_stay_in_the_seed(tmp_path):
    """Review r1 (17.10): a refusal pass's records of what left the view since my newest note stay;
    an older address record (before the note) leaves with the rest."""
    from ouroboros.context_budget import ContextReclaimRequest
    from ouroboros.context_source_view import emergency_address_view

    messages = _noted(tmp_path)
    request = ContextReclaimRequest(route_fp="r", round_id="r:1", transcript_sha256=cc.context_reclaim_transcript_sha256(
        messages), measurement_basis="cold_estimate", measurement_density=1.0, reclaim_goal_tokens=2**31 - 1)
    addressed, receipt = emergency_address_view(messages, request, rung="unseen_bodies", observation={},
                                                drive_root=tmp_path, task_id="renewal")
    assert receipt.status == "applied"
    newest = max(i for i, row in enumerate(addressed) if cc._capsule_metadata(row)[0]
                 and (cc._capsule_metadata(row)[1] or {}).get("authorship") == "actor")
    records = [row for i, row in enumerate(addressed) if i > newest and cc._capsule_metadata(row)[0]]
    assert records  # the pass replaced units after the note by address records
    seed, _left = renewal_seed(addressed)
    assert all(record in seed for record in records)


def test_renewal_is_not_attempted_when_it_cannot_help_or_the_failure_is_not_size(tmp_path):
    def ctx(messages, kind="context_overflow", refused_round=3):
        return SimpleNamespace(messages=messages, accumulated_usage={
            "_last_llm_error_kind": kind, "_context_refusal_round": refused_round}, drive_root=tmp_path,
            drive_logs=tmp_path / "logs", task_id="renewal", round_idx=3, event_queue=None, tool_schemas=[])

    tools = SimpleNamespace(_ctx=SimpleNamespace())
    # No size refusal in this round (an earlier round's stamp, or none): another failure renews nothing.
    assert renew_after_refusal(ctx(_noted(tmp_path), kind="provider_unavailable", refused_round=2), tools) is False
    assert renew_after_refusal(ctx(_noted(tmp_path), refused_round=None), tools) is False
    only_host = [{"role": "system", "content": "S"}, {"role": "user", "content": "go"},
                 bound_host_row(CONTEXT_FACTS_NAME, "[CONTEXT_FACTS] round 1"),
                 {"role": "user", HOST_CONTEXT_KIND_KEY: OWNER_WORDS_KIND, "content": "A"}]
    before = list(only_host)
    assert renew_after_refusal(ctx(only_host), tools) is False and only_host == before  # nothing substantive leaves


def _review_row(n):
    """A current review-decisions row of its own copy, as the review producer writes it."""
    from ouroboros.review_history_view import _index_message

    return _index_message({"open": "e" * 12000}, "commit", f"/copy-{n}")


def _refused(tmp_path, messages):
    """The size terminal's usage after a refusal no renewal could help: what ``_cannot_help`` captured."""
    usage = {"_last_llm_error_kind": "context_overflow", "_context_refusal_round": 3}
    limit = SimpleNamespace(messages=messages, accumulated_usage=usage, drive_root=tmp_path, drive_logs=tmp_path / "logs",
                            task_id="renewal", round_idx=3, event_queue=None, tool_schemas=[])
    assert renew_after_refusal(limit, SimpleNamespace(_ctx=SimpleNamespace())) is False
    return usage


def test_the_size_terminal_names_the_kinds_and_the_largest_unit_once(tmp_path):
    """When renewal cannot help, the terminal names what fills the view by kind and its largest single unit by id,
    as the facts row does (Astra rev1 C1, 27.11: the kinds alone dropped the unit base had named). Review decisions
    never leave the window, so nothing here can leave; raw estimates, each part said once: after the kinds while its
    kind holds other parts, beside its kind when it is the only one, and a uniquely named block not repeated."""
    from ouroboros import loop_transport

    def terminal(messages):
        return loop_transport.provider_terminal_fallback_text(_refused(tmp_path, messages), round_idx=3, is_context_overflow=True,
                                                              is_transport_wait=False, waited_sec=0.0, is_deadline_exhausted=False)

    head = [{"role": "system", "content": "S"}, {"role": "user", "content": "go"}, *(_review_row(n) for n in range(4))]
    long_reply, short = {"role": "assistant", "content": "My long analysis. " * 1500}, {"role": "assistant", "content": "Short."}
    unit = next(u for u in cc.context_units([*head, long_reply], scope="dialogue") if u.start == len(head))
    text = terminal([*head, long_reply, short, _owner(OWNER_LATER)])
    assert "largest parts: review decisions ×4 ~" in text and ", my replies ×2 ~" in text
    import re

    single = re.search(rf"; largest single {re.escape(unit.unit_id)} ~([\d,]+) by raw estimate of the current view\)", text)
    assert single is not None and 0 < int(single[1].replace(",", "")) < unit.context_size_tokens
    text = terminal([*head, long_reply, _owner(OWNER_LATER)])
    assert f", my replies ({unit.unit_id}) ~{single[1]}" in text and "largest single" not in text
    core = [{"role": "system", "content": "Complete required core. " * 6000}, *head[1:], _owner(OWNER_LATER)]
    text = terminal(core)
    label = "system block (origin unrecorded)"
    assert f"(largest parts: {label} ~" in text and "largest single" not in text and text.count(label) == 1


# The size terminal's frame as f4cd41056 wrote it: a same-task working checkpoint carries it across an Update or a rollback.
# Its first-block label is the one that revision wrote ("core and books"); a row saved by this body says
# "core and body map" (``NEW_REFUSAL_FRAME``). Both are plain [label, tokens] pairs and both read.
BASE_REFUSAL_FRAME = [["unit:2:2:47f4248f4c33a6e7", 890], ["core and books", 16], ["assignment", 16]]
NEW_REFUSAL_FRAME = [["unit:2:2:47f4248f4c33a6e7", 890], ["core and body map", 16], ["assignment", 16]]


def _base_refusal_frame_facts(usage, round_idx):
    """f4cd41056's ``context_view_facts.refusal_frame_facts``, frozen: the reader a rollback brings back."""
    from ouroboros.context_anchor import REFUSED_INPUTS_KEY
    from ouroboros.context_view_facts import size_refusal

    slot = size_refusal(usage, round_idx)
    refused = int((usage.get(REFUSED_INPUTS_KEY) or {}).get(slot.get("key") or "") or 0) if slot else 0
    parts = ", ".join(f"{label} ~{int(tokens):,}" for label, tokens in usage.get("_context_refusal_frame") or [])
    return "; ".join(fact for fact in (f"smallest refused request ~{refused:,} tokens" if refused else "",
                                       f"largest parts: {parts} by raw estimate of the current view" if parts else "") if fact)


def test_the_size_terminal_frame_reads_across_an_update_and_a_rollback(tmp_path):
    """The refusal frame rides a same-task working checkpoint (Astra rev3 C4, 27.11), so it stays the [label, tokens]
    pairs both versions read: the base's frame reads here, and a frame written here, restored as a checkpoint restores
    it, reads through the base's own reader with its largest single unit as one more labelled pair."""
    from ouroboros.context_view_facts import refusal_frame_facts

    for frame, label in ((BASE_REFUSAL_FRAME, "core and books"), (NEW_REFUSAL_FRAME, "core and body map")):
        assert refusal_frame_facts({"_context_refusal_frame": frame}, 3) == (  # an old row keeps its own word
            f"largest parts: unit:2:2:47f4248f4c33a6e7 ~890, {label} ~16, assignment ~16 by raw estimate of the current view")
        assert _base_refusal_frame_facts({"_context_refusal_frame": frame}, 3).count(f"{label} ~16") == 1  # and a rollback reads both
    head = [{"role": "system", "content": "S"}, {"role": "user", "content": "go"}, *(_review_row(n) for n in range(4))]
    long_reply = {"role": "assistant", "content": "My long analysis. " * 1500}
    unit = next(u for u in cc.context_units([*head, long_reply], scope="dialogue") if u.start == len(head))
    restored = json.loads(json.dumps(_refused(tmp_path, [*head, long_reply, {"role": "assistant", "content": "Short."}])))
    frame = restored["_context_refusal_frame"]
    assert all(type(pair) is list and len(pair) == 2 for pair in frame)
    # The first dialogue unit's contribution excludes the common request envelope.
    options = dict(ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    tokens = (len(json.dumps(long_reply, **options)) + 3) // 4
    standalone = (len(json.dumps({"messages": [long_reply], "tools": []}, **options)) + 3) // 4
    assert unit.context_size_tokens == standalone > tokens
    assert [pair for pair in frame if unit.unit_id in pair[0]] == [[f"largest single {unit.unit_id}", tokens]]
    single = f"largest single {unit.unit_id} ~{tokens:,} by raw estimate of the current view"
    base = _base_refusal_frame_facts(restored, 3)
    assert base.startswith("largest parts: review decisions ×4 ~") and base.endswith(f", {single}")
    assert refusal_frame_facts(restored, 3).endswith(f"; {single}")


def test_a_source_the_mind_restored_stays_whole_across_renewal(tmp_path):
    """Chosen sources stay, before or after a note; unasked work can still leave."""
    messages = _transcript()
    request = replace(_request(messages, 0), working_note=NOTE,
                      expected_view_revision=cc.context_reclaim_transcript_sha256(messages), keep_unit_ids=())
    folded, receipt = cc.compact_tool_history_llm(messages, request=request, observed_messages=messages,
        tool_schemas=[], drive_root=tmp_path, task_id="renewal", fit_candidate=lambda _m, _t: {"accepted": True})
    ref = next(dict(item) for item in receipt.source_refs if "unit_id" in item)
    restored, _refs = cc._restored_source_views(
        [ref], drive_root=tmp_path, task_id="renewal", request=replace(request, route_fp="actor"))
    note_at = max(i for i, row in enumerate(folded) if cc._capsule_metadata(row)[0]
                  and (cc._capsule_metadata(row)[1] or {}).get("authorship") == "actor")
    for at in (note_at, len(folded)):
        rows = [*folded[:at], *restored, *folded[at:], _owner(OWNER_LATER)]
        for extra in ([], _tool("unasked", "Disposable body. " * 1000)):
            seed, left = renewal_seed([*rows, *extra])
            assert left["restored_sources"] == 0 and restored[0] in seed and _owner(OWNER_LATER) in seed
            assert any(NOTE in json.dumps(row.get("content"), ensure_ascii=False) for row in seed)
            assert (left["tool_rows"] > 0) is bool(extra)
            assert not any(row.get("tool_call_id") == "unasked" for row in seed)
            from ouroboros.context_renewal import restored_sources
            assert restored_sources(seed) == [{key: ref[key] for key in ("checkpoint_ref", "unit_id", "raw_sha256")}]
            from ouroboros.context_renewal import physical_window_cut
            from ouroboros.context_fit import estimate_context_prompt_tokens
            expanded = [*rows[:2], {"role":"assistant", "content":"old whole reply "*10000}, *rows[2:]]
            cut, record = physical_window_cut(expanded, drive_root=tmp_path, task_id="renewal",
                measure=estimate_context_prompt_tokens, usable=estimate_context_prompt_tokens(rows)+1500)
            assert record and restored[0] in cut



def test_a_second_renewal_keeps_the_first_renewals_index_until_a_newer_note(tmp_path):
    """Review r2 (18.10): a second renewal without a newer note dropped the first record, and with it the
    facts of the calls it had indexed; they stay until the mind writes a newer note."""
    messages = _noted(tmp_path)
    first = bound_host_row(RENEWAL_RECORD_NAME, "[Host record: working view renewed] ... three.py ...")
    seed, _left = renewal_seed([*messages, first, *_tool("five", "more " * 500)])
    assert first in seed


@pytest.mark.parametrize(("provider", "effort"), [("openai", "high"), ("openai", "none"), ("openrouter", "high")])
def test_renewal_and_presend_measure_the_same_provider_effort_shape(tmp_path, monkeypatch, provider, effort):
    import copy

    from ouroboros import capability_evidence as ce, context_fit as cf, loop
    from ouroboros.loop_messages import append_context_facts
    from ouroboros.context_renewal import renewal_view
    from ouroboros.context_window import WindowLimit, WindowRecord
    from ouroboros.loop_model_call import _measure_round_main_fit
    from ouroboros.context_view_facts import largest_parts, largest_parts_text, refusal_frame_facts
    from ouroboros.loop_round_limits import _RoundLimitContext

    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    monkeypatch.setattr(cf, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    schemas = [{"type": "function", "function": {"name": f"tool_{i}", "description": "Read a fixture path.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}
        for i in range(60)]
    core = cf.ContextCore("Core", "BIBLE", "", "", "Identity", "Facts", '"Assignment"')
    plan = cf.build_context_fit_plan(None, core, {"id": "renewal"}, preferred_mode="max",
        tool_schemas=schemas, reasoning_effort=effort, route_resolver=lambda *_a, **_kw: (
            {"provider": provider, "model": provider + "::fixture"},
            SimpleNamespace(route_fp="fixture-route", status="confirmed", stale=False, window_tokens=1_000_000)))
    messages = [*plan.messages_for("max"), {"role": "assistant", "content": "Earlier progress. " * 4000},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "read1", "type": "function",
            "function": {"name": "tool_1", "arguments": '{"path":"fixture.txt"}'}}]},
        {"role": "tool", "tool_call_id": "read1", "content": "unasked fixture result " * 6000},
        {"role": "user", HOST_CONTEXT_KIND_KEY: OWNER_WORDS_KIND, "content": "Keep going with the current plan."}]
    original = json.loads(json.dumps(messages))
    canonical = lambda rows: cf.estimate_context_prompt_tokens(rows, schemas)
    seed, record = renewal_view(messages, observation=None, drive_root=tmp_path, task_id="renewal", measure=canonical)
    assert record and len(seed) < len(messages)
    tools = SimpleNamespace(_ctx=SimpleNamespace(messages=messages, context_fit_plan=plan))
    ctx = SimpleNamespace(messages=messages, accumulated_usage={}, drive_root=tmp_path,
        drive_logs=tmp_path / "logs", task_id="renewal", round_idx=12, event_queue=None, tool_schemas=schemas,
        context_fit_plan=plan, active_model=plan.model, active_context_mode="max", active_effort=effort, tools=tools)

    def sent(rows):  # ``rows`` as the next round's send carries them, sealed, the facts row its dispatch appends
        nxt = SimpleNamespace(**{**vars(ctx), "messages": copy.deepcopy(rows), "round_idx": ctx.round_idx + 1,
                                 "accumulated_usage": dict(ctx.accumulated_usage)})
        nxt.tools = SimpleNamespace(_ctx=SimpleNamespace(**{**vars(tools._ctx), "messages": nxt.messages}))
        loop.seal_task_transcript(nxt.messages)
        append_context_facts(nxt)
        return nxt
    # A fixed input window holds the canonical seed as that send carries it, but not OpenAI reasoning's longer custom
    # catalog.
    usable = canonical(sent(seed).messages) + 100
    input_limit = WindowLimit(usable, "input", "metadata")
    ctx.context_fit_plan = tools._ctx.context_fit_plan = plan = replace(plan, window_tokens=usable,
        window_record=WindowRecord(plan.route_fp, input=input_limit, declared=(input_limit,)))
    before = _measure_round_main_fit(ctx, automatic_pass_used=True).measurement
    assert before.capacity_deficit_tokens > 0
    ctx.accumulated_usage["_context_refusal_round"] = ctx.round_idx
    events = []
    monkeypatch.setattr(loop, "_emit_checkpoint_event", lambda *_a, **_kw: events.append(_a[-1]))
    assert renew_after_refusal(ctx, tools)
    after = _measure_round_main_fit(ctx, automatic_pass_used=True).measurement
    assert _measure_round_main_fit(sent(messages), automatic_pass_used=True).measurement.capacity_deficit_tokens == 0
    cut = any(row.get(HOST_CONTEXT_KIND_KEY) == "context_physical_cut" for row in messages)
    parts = largest_parts_text(largest_parts(ctx, measured=True))
    schema_shape = cf.tool_schema_tokens(schemas, provider=provider, reasoning_effort=effort)
    print("RENEWAL_PRESEND_SHAPE", {"provider": provider, "effort": effort,
        "canonical_seed": canonical(seed), "usable": usable, "actual_after": after.estimated_input_tokens,
        "deficit_after": after.capacity_deficit_tokens, "cut": cut,
        "parts": parts, "schema_shape": schema_shape})
    assert after.capacity_total_tokens == before.capacity_total_tokens
    assert after.response_reserve_tokens == before.response_reserve_tokens
    assert after.measurement_density == before.measurement_density == 1.0
    assert after.capacity_deficit_tokens == 0
    import re  # the diagnostic names only the catalog segment, in the same shape
    assert re.search(rf"tool schemas ~{schema_shape:,}(?!,?\d)", parts), parts
    assert cut is (provider == "openai" and effort == "high")
    assert [r["content"] for r in messages[:2]] == [r["content"] for r in original[:2]]
    assert original[-1]["content"] in [r.get("content") for r in messages]
    if not cut:
        assert [(r["role"], r.get("content")) for r in messages] == [
            (r["role"], r.get("content")) for r in seed]  # publication also seals the last row
    assert json.loads(read_actor_source_bytes(tmp_path, "renewal", events[0]["source"])) == original
    # The size terminal prices the same catalog in the same shape (Astra rev3 C6, 27.11): through the real wrapper, with
    # the plan the renewal measured with and the round's effort, a reply sized between the two shapes ranks after the
    # schemas exactly where this route's effort lengthens them.
    reply = {"role": "assistant", "content": "Earlier evidence. " * 1000}
    reply_tokens = cf.estimate_context_prompt_tokens([reply])
    assert cf.tool_schema_tokens(schemas) < reply_tokens < cf.tool_schema_tokens(schemas, provider="openai", reasoning_effort="high")
    limit = _RoundLimitContext([*original[:2], reply], None, plan.model, effort, 0, tmp_path / "logs", "renewal", 12, None,
                               {"_context_refusal_round": 12}, "task", False, None, drive_root=tmp_path, tool_schemas=schemas)
    assert renew_after_refusal(limit, SimpleNamespace(_ctx=SimpleNamespace(context_fit_plan=plan))) is False
    frame = refusal_frame_facts(limit.accumulated_usage, 12)
    assert re.search(rf"tool schemas ~{schema_shape:,}(?!,?\d)", frame), frame
    assert frame.startswith("largest parts: tool schemas") is (schema_shape > reply_tokens), frame


def test_content_blocks_beside_a_call_show_their_words_and_public_parts_never_their_route_reasoning():
    """An assistant's content blocks beside a call show, in a restored source view and in a renewed view, what a reader
    outside the reply's route may read: its words and public blocks, without the reasoning blocks and signatures a
    route switch drops or its thought parts. Neighbouring visual and user data stay as they are, and the raw rows, the
    same route's send copy included, keep every byte for exact replay and restore (#4028)."""
    from ouroboros.llm_messages import project_wire_messages

    private = ("THINK-PRIVATE", "SIGNATURE-PRIVATE", "REDACTED-PRIVATE", "REASONING-BLOCK-PRIVATE",
               "THOUGHT-PART-PRIVATE")
    call = {"id": "blocks-1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}}
    blocks = [{"type": "thinking", "thinking": "THINK-PRIVATE", "signature": "SIGNATURE-PRIVATE"},
              {"type": "redacted_thinking", "data": "REDACTED-PRIVATE"},
              {"type": "reasoning", "text": "REASONING-BLOCK-PRIVATE"},
              {"type": "text", "text": "Reading a.py next.", "signature": "SIGNATURE-PRIVATE"},
              {"thought": True, "text": "THOUGHT-PART-PRIVATE"},  # a thought part is display reasoning, never words
              {"text": " Then the tests."}]  # an untyped part is visible text, never dropped as reasoning
    rows = [{"role": "assistant", "content": blocks, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "blocks-1", "content": [
                {"type": "text", "text": "file body"},
                {"type": "image_url", "image_url": {"url": "https://fixture.invalid/screen.png"}, "_caption": "SCREEN"}]}]
    pasted = {"role": "user", "content": [{"type": "text", "text": 'Pasted: {"signature": "USER-DATA"}'},
                                          {"type": "reasoning", "text": "USER-REASONING-DATA"},
                                          {"thought": True, "text": "USER-THOUGHT-DATA"}]}
    original = json.loads(json.dumps(rows))
    [unit] = cc.context_units(rows, scope="tool")
    assert unit.raw_sha256 == cc._sha256(cc._canonical_bytes(original))  # the exact source a restore reads
    assert not [secret for secret in private if secret in unit.source_text]
    assert all(shown in unit.source_text for shown in ("Reading a.py next.", " Then the tests.", "read_file",
                                                        "file body", '"text":"SCREEN","type":"image_descriptor"'))
    assert project_wire_messages(rows)[0]["content"] == blocks and rows == original  # its own route replays them
    assert cc._visible_row(pasted) == pasted  # another row's data is data, whatever its names
    seed, left = renewal_seed([{"role": "system", "content": "core"}, {"role": "user", "content": "task"},
                               *rows, pasted])
    assert {"role": "assistant", "content": "Reading a.py next. Then the tests."} in seed and pasted in seed
    assert left["tool_rows"] == 2 and not [secret for secret in private if secret in json.dumps(seed)]

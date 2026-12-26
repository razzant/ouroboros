"""The one message-side cache boundary across real rounds and every lane (#596, #1186).

``context_fit.seal_task_transcript`` marks the newest user or tool row with text, in
the loop's order: seal, then this round's facts row, then the consumed clock line and
the answer. Only a marker-carrying send copy renders the mark; every other lane sends
canonical bytes. Each check reads the payload the lane itself builds."""

from __future__ import annotations

import copy
import json

import pytest

from ouroboros import context_compaction as cc
from ouroboros.context_budget import (
    HOST_CONTEXT_KIND_KEY,
    HOST_TEXT_SHA_KEY,
    OWNER_WORDS_KIND,
    bound_host_row,
    host_row_intact,
)
from ouroboros.context_fit import seal_task_transcript
from ouroboros.context_source_view import _obsolete_host_rows
from ouroboros.llm import LLMClient
from ouroboros.llm_claudexor import _request as claudexor_request
from ouroboros.llm_messages import COMMON_HEAD_KEY, SHARED_HEAD_KEY, STABLE_PREFIX_BLOCKS_KEY, whole_system_blocks
from ouroboros.loop_messages import CONTEXT_FACTS_NAME
from ouroboros.send_clock import CLOCK_ROW_NAME
from ouroboros.tool_result_record import TOOL_RESULT_RECORD_KEY, make_tool_result_record, read_tool_result_record
from tests.test_review_prompt_caching import _openrouter_target, _send_direct_anthropic

_TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "read",
                                            "parameters": {"type": "object", "properties": {}}}}]
_IMAGE = [{"type": "text", "text": "screenshot"},
          {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]
# Per round: owner words drained before it, then the answer's tool outputs (None: a text answer).
_ROUNDS = (
    (None, ["one result"]),
    (None, ["batch a", "", "batch c"]),  # a batch with an empty output inside it
    (None, None),                        # tool-free: the clock line and an answer (#1186)
    ("And the docs?", None),             # owner words, then another answer
    (None, [""]),                        # an empty output is never the anchor
    (None, [_IMAGE]),                    # nor an opaque one
    (None, ["after the gap"]),
    (None, None),
)
# The newest user/tool row with text when each round seals: the task, a tool result with no
# lag, the end of the batch, owner words, a clock line past an answer, past empty/opaque results.
_EXPECTED = (1, 5, 11, 15, 17, 20, 24, 30)
_MARKED = ("anthropic", "openrouter-anthropic", "openrouter-openai")
_PLAIN = ("openrouter-grok", "openai", "claudexor", "local", "gigachat")
_OPENROUTER = {"openrouter-anthropic": "anthropic/claude-fable-5", "openrouter-openai": "openai/gpt-6.1-sol",
               "openrouter-grok": "x-ai/grok-4.7", "openrouter-gemini": "google/gemini-3.5-flash"}
_DIRECT = {"openai": {"provider": "openai", "resolved_model": "gpt-5.5", "usage_model": "openai/gpt-5.5",
                      "supports_openrouter_extensions": False},
           "openai-compatible": {"provider": "openai-compatible", "resolved_model": "kimi-k3",
                                 "usage_model": "openai-compatible/kimi-k3", "base_url": "https://gateway.example/v1",
                                 "supports_openrouter_extensions": False, "supports_generation_cost": False}}


def _system(book: bool, whole_story: bool | None = None, common: str = "") -> dict:
    """``whole_story`` given: resident memory declares its shared head, "identity and ", as the context builder does;
    ``common`` given: the changing block declares that opening of it as every work's own."""
    stable = ["governance " * 900, *(["## DEVELOPMENT.md\nrules"] if book else []), "identity and story"]
    system = {"role": "system", STABLE_PREFIX_BLOCKS_KEY: len(stable), "content": [
        *({"type": "text", "text": text, "cache_control": {"type": "ephemeral"}} for text in stable),
        {"type": "text", "text": "runtime facts"}]}
    if whole_story is not None:
        system["content"][-2][SHARED_HEAD_KEY] = {"chars": len("identity and "), "story_whole": whole_story}
    if common:
        system["content"][-1][COMMON_HEAD_KEY] = {"chars": len(common)}
    return system


def _rounds(book: bool):
    """Yield ``(round, sealed transcript as sent, the same rows never sealed)`` per round."""
    messages = [_system(book), {"role": "user", "content": "task: compare the reports"}]
    shadow = copy.deepcopy(messages)

    def add(row):
        messages.append(row)
        shadow.append(copy.deepcopy(row))

    for number, (owner, outputs) in enumerate(_ROUNDS, start=1):
        if owner:
            add({"role": "user", HOST_CONTEXT_KIND_KEY: OWNER_WORDS_KIND, "content": owner})
        seal_task_transcript(messages)
        add(bound_host_row(CONTEXT_FACTS_NAME, f"[facts] round {number}"))
        yield number, messages, shadow
        add(bound_host_row(CLOCK_ROW_NAME, f"[Host clock at this request: 2026-10-21T00:0{number}:00Z UTC]"))
        if outputs is None:
            add({"role": "assistant", "content": f"answer {number}"})
            continue
        calls = [f"call-{number}-{index}" for index in range(len(outputs))]
        add({"role": "assistant", "content": "", "tool_calls": [
            {"id": call, "type": "function", "function": {"name": "read_file", "arguments": "{}"}} for call in calls]})
        for call, output in zip(calls, outputs):
            row = {"role": "tool", "tool_call_id": call, "content": copy.deepcopy(output)}
            if isinstance(output, str):
                row[TOOL_RESULT_RECORD_KEY] = make_tool_result_record(
                    {"tool_call_id": call, "invocation_id": f"inv-{call}"}, output, facts={"status": "ok"})
            add(row)


def _unmarked(messages: list) -> list:
    return [{key: value for key, value in m.items() if key != "cache_control"} for m in messages]


def _payload(lane: str, messages: list, monkeypatch, layout: dict | None = None) -> dict:
    """The request ``lane`` itself builds; ``layout`` takes the shape its sender recorded for the send."""
    client = LLMClient(api_key="unused")
    if lane == "anthropic":
        payload, usage = _send_direct_anthropic(monkeypatch, messages, _TOOLS)  # the JSON requests posts
        assert usage.get("prompt_cache_breakpoints_reduced") is None
        (layout if layout is not None else {}).update(usage.get("wire_layout") or {})
        return payload
    if lane == "claudexor":
        return claudexor_request({"source": "codex", "resolved_model": "model"}, messages, None,
                                 {"model_account_override": ""})
    if lane == "local":
        return client._build_local_candidate(messages, _TOOLS, 512, "auto")[1]
    if lane == "gigachat":
        return {"messages": LLMClient._gigachat_messages(messages)}
    target = _openrouter_target(_OPENROUTER[lane]) if lane in _OPENROUTER else copy.deepcopy(_DIRECT[lane])
    payload = client._build_remote_kwargs(target, messages, "high", 512, "auto", None, _TOOLS,
                                          skip_capability_fetch=True)
    client._normalize_payload_cache_ttl(target, payload)
    assert client._cache_breakpoint_tls.pending is None
    (layout if layout is not None else {}).update(target.get("wire_layout") or {})
    return payload


def _marked_texts(payload: dict) -> list:
    """Every message-side block marker's text, nested tool results included."""
    found = []
    for message in payload.get("messages") or []:
        assert "cache_control" not in message, "the host-only row mark never reaches a wire"
        for block in message["content"] if message.get("role") != "system" and isinstance(
                message.get("content"), list) else ():
            nested = block.get("content") if isinstance(block, dict) and block.get("type") == "tool_result" else None
            for holder in (block, *(nested if isinstance(nested, list) else ())):
                if isinstance(holder, dict) and "cache_control" in holder:
                    found.append(holder.get("text"))
    return found


def _blocks(payload: dict) -> tuple:
    """``(wire order without markers, positions of message-side markers)``. A string and its one
    text block count as one form: the moving tool-result seal has always relied on that."""
    out, marks = [], []
    for message in payload["messages"]:
        content = message.get("content")
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else list(content or [])
        for part in [*parts, *({"type": "tool_call", **call} for call in message.get("tool_calls") or [])]:
            nested = part.get("content") if part.get("type") == "tool_result" else None
            nested = nested if isinstance(nested, list) else []
            if message["role"] != "system" and any("cache_control" in holder for holder in (part, *nested)):
                marks.append(len(out))
            part = {key: value for key, value in part.items() if key != "cache_control"}
            if nested and all(block.get("type") == "text" for block in nested):
                part["content"] = "".join(block["text"] for block in nested)
            out.append(json.dumps([message["role"], message.get("tool_call_id"), part], sort_keys=True))
    return out, marks


def _wire(payload: dict) -> list:
    return [json.dumps(message, sort_keys=True, ensure_ascii=False) for message in payload["messages"]]


def _expected_text(row: dict) -> str:
    content = row["content"]
    return content if isinstance(content, str) else [b["text"] for b in content if b.get("type") == "text"][-1]


@pytest.mark.parametrize("book", [False, True], ids=["no-handbook", "handbook"])
def test_each_round_seals_the_newest_text_row_and_only_marker_lanes_render_it(monkeypatch, book):
    seen, observed = {lane: [] for lane in (*_MARKED, *_PLAIN)}, []
    for number, messages, shadow in _rounds(book):
        expected = _EXPECTED[number - 1]
        assert [i for i, m in enumerate(messages) if "cache_control" in m] == [expected], number
        assert _unmarked(messages) == shadow, "the seal never changes canonical content"
        # A view authored over the last observed send still binds: the move is presentation only.
        assert cc._view_source_messages(messages[:len(observed)]) == cc._view_source_messages(observed)
        observed = copy.deepcopy(messages)
        hosts = [i for i, m in enumerate(messages) if HOST_TEXT_SHA_KEY in m]
        assert all(host_row_intact(messages[i]) for i in hosts)
        newest = {max(i for i in hosts if messages[i][HOST_CONTEXT_KIND_KEY] == kind)
                  for kind in {messages[i][HOST_CONTEXT_KIND_KEY] for i in hosts}}
        assert _obsolete_host_rows(messages) == set(hosts) - newest
        assert all(read_tool_result_record(m)["state"] == "recorded" for m in messages if TOOL_RESULT_RECORD_KEY in m)
        for lane in seen:
            payload = _payload(lane, messages, monkeypatch)
            seen[lane].append(payload)
            if lane in _MARKED:
                assert _marked_texts(payload) == [_expected_text(messages[expected])], (lane, number)
            else:
                assert "cache_control" not in json.dumps(payload["messages"]), lane
                assert _wire(payload) == _wire(_payload(lane, _unmarked(messages), monkeypatch)), lane
            if lane in ("anthropic", "openrouter-anthropic"):
                tools = payload["tools"]
                assert len(LLMClient._payload_cache_breakpoints(payload)) == 4
                assert "cache_control" not in tools[-1], "starting context takes the spare slot before schemas"
                system = payload.get("system", payload["messages"][0].get("content"))
                assert ("cache_control" in system[-1]) == (not book), "declared endpoints and rolling are preserved"
    for lane, payloads in seen.items():
        for previous, current in zip(payloads, payloads[1:]):
            if lane in _MARKED:
                (before, [mark]), (after, [moved]) = _blocks(previous), _blocks(current)
                assert after[:mark + 1] == before[:mark + 1], "the last request's cached prefix is repeated"
                assert moved > mark, "the boundary advances every round"
            else:
                assert _wire(current)[:len(_wire(previous))] == _wire(previous), "byte-for-byte extension"


def test_native_replay_stays_exact_and_unmarked_while_the_boundary_follows(monkeypatch):
    from ouroboros.anthropic_native_custody import anthropic_replay_scope
    from tests.test_anthropic_native_custody import _canonical_message, _raw_content, _target, _tool_results

    target = _target()
    messages = [{"role": "user", "content": "task"}, _canonical_message(target), *_tool_results()]
    seal_task_transcript(messages, min_prefix_tokens=0)
    assert [i for i, m in enumerate(messages) if "cache_control" in m] == [3]
    client = LLMClient(api_key="unused")
    with anthropic_replay_scope():
        _system, physical = client._build_anthropic_messages(messages, target)
        client._normalize_payload_cache_ttl(target, {"messages": physical})
    assert physical[1] == {"role": "assistant", "content": _raw_content()}, "native replay stays byte-exact"
    results = physical[2]["content"]
    assert [block["tool_use_id"] for block in results] == ["tool-A", "tool-B"]
    assert results[0]["content"] == "result-A" and results[1]["content"][0]["text"] == "result-B"
    assert "cache_control" in results[1]["content"][0]
    lone = [{"role": "user", "content": "task"}, _canonical_message(target)]
    seal_task_transcript(lone, min_prefix_tokens=0)
    assert [i for i, m in enumerate(lone) if "cache_control" in m] == [0], "an assistant turn is never the anchor"


def test_an_unchanged_reprepare_reuses_its_facts_row_beside_the_mark(tmp_path, monkeypatch):
    from ouroboros import loop
    from ouroboros.loop_messages import append_context_facts
    from tests.test_loop_compaction import _ctx, _fit

    monkeypatch.setattr(loop, "_measure_round_main_fit", lambda *_args, **_kwargs: _fit())
    monkeypatch.setattr(loop, "_wrapup_global_remaining", lambda: None)
    ctx = _ctx(tmp_path)
    for round_idx in (1, 2):
        ctx.round_idx = round_idx
        seal_task_transcript(ctx.messages, min_prefix_tokens=0)
        assert append_context_facts(ctx) is True
        facts = ctx.messages[-1]
        assert append_context_facts(ctx) is False and ctx.messages[-1] is facts, "one facts row per round"
        # A free same-round redial reseals at loop entry without rewriting the history.
        seal_task_transcript(ctx.messages, min_prefix_tokens=0)
        assert append_context_facts(ctx) is False and ctx.messages[-1] is facts
        assert isinstance(facts["content"], str) and host_row_intact(facts)
        ctx.messages += [bound_host_row(CLOCK_ROW_NAME, f"[Host clock at this request: round {round_idx}]"),
                         {"role": "assistant", "content": f"answer {round_idx}"}]
    seal_task_transcript(ctx.messages, min_prefix_tokens=0)
    marked = [m for m in ctx.messages if "cache_control" in m]
    assert len(marked) == 1 and marked[0][HOST_CONTEXT_KIND_KEY] == CLOCK_ROW_NAME and host_row_intact(marked[0])
    rows = [i for i, m in enumerate(ctx.messages)
            if m.get(HOST_CONTEXT_KIND_KEY) in (CONTEXT_FACTS_NAME, CLOCK_ROW_NAME)]
    assert _obsolete_host_rows(ctx.messages) == set(rows[:2])  # the first round's facts and clock rows


def test_an_old_sealed_transcript_keeps_its_marker_free_wire_and_affinity():
    """A checkpoint written by the old in-place seal resumes: marker-free lanes send the bytes
    they sent before, the sticky session holds, and one row mark replaces the old markers."""
    marker = {"type": "ephemeral"}
    call = {"id": "t0", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
    legacy = [_system(book=False),
              {"role": "user", "content": [{"type": "text", "text": "task", "cache_control": marker}]},
              {"role": "assistant", "content": "", "tool_calls": [call]},
              {"role": "tool", "tool_call_id": "t0",
               "content": [{"type": "text", "text": "old seal", "cache_control": marker}]}]
    resumed = copy.deepcopy(legacy)
    seal_task_transcript(resumed)
    assert resumed[1]["content"] == [{"type": "text", "text": "task"}] and resumed[3]["content"] == "old seal"
    assert [i for i, m in enumerate(resumed) if "cache_control" in m] == [3]
    for lane in ("openrouter-grok", "openai", "claudexor"):
        assert _wire(_payload(lane, resumed, None)) == _wire(_payload(lane, legacy, None)), lane
    for model in ("anthropic/claude-fable-5", "x-ai/grok-4.7"):
        assert LLMClient._openrouter_session_identity(model, resumed) == LLMClient._openrouter_session_identity(
            model, legacy)
    assert _marked_texts(_payload("openrouter-anthropic", resumed, None)) == ["old seal"]


def test_user_send_copy_block_shapes_survive_boundary_moves_without_changing_callers():
    """OpenRouter may coalesce adjacent strings differently from explicit blocks.
    Preserve the representation, not just concatenated text, as the marker moves."""
    messages = [_system(False), {"role": "user", "content": "owner words"},
                {"role": "user", "content": "host facts"}]
    originals = copy.deepcopy(messages)
    snapshots = []
    for number in range(3):
        seal_task_transcript(messages)
        snapshots.append(_payload("openrouter-anthropic", messages, None))
        messages.extend([{"role": "assistant", "content": "ACK"},
                         {"role": "user", "content": f"next facts {number}"},
                         {"role": "user", "content": f"next question {number}"}])
    def without_markers(rows):
        return [{**m, "content": [{k: v for k, v in b.items() if k != "cache_control"}
                                  for b in m["content"]]}
                if isinstance(m.get("content"), list) else m for m in rows]
    for previous, current in zip(snapshots, snapshots[1:]):
        assert without_markers(current["messages"][:len(previous["messages"])]) == without_markers(previous["messages"])
    # No semantic/canonical wrapping, and no change to an independent review caller, whose prompt declares no start.
    assert _unmarked(messages[:len(originals)]) == originals
    caller = [{key: value for key, value in originals[0].items() if key != STABLE_PREFIX_BLOCKS_KEY}, *originals[1:]]
    unsealed = _payload("openrouter-anthropic", caller, None)
    assert unsealed["messages"][-1]["content"] == "host facts"


def _without_marks(value):
    """What a request, or a part of one, says: every cache marker gone, wherever it stands."""
    if isinstance(value, dict):
        return {key: _without_marks(item) for key, item in value.items() if key != "cache_control"}
    return [_without_marks(item) for item in value] if isinstance(value, list) else value


@pytest.mark.parametrize("lane", ["openrouter-anthropic", "openai-compatible"])
def test_a_request_without_the_rolling_mark_keeps_the_transcripts_row_shapes(monkeypatch, lane):
    """A size-refused retry with no room for another round goes out without the rolling mark
    (``loop_messages.seal_refused_retry``, its attempt naming ``bare_retry``). Its rows keep the shape the marked
    requests gave them, so neither that retry nor the request after it sends an unchanged row in another form
    (review r1, A1). Any other request without a mark sends what it sent before, a declared start or not."""
    from ouroboros.usage_accounting import bind_physical_attempt_context
    from tests.test_prefix_attempt_fact import _physical

    messages = [_system(False), {"role": "user", "content": "owner words"}, {"role": "assistant", "content": "ACK"},
                {"role": "user", "content": "host facts"}]
    seal_task_transcript(messages)
    marked = _payload(lane, messages, monkeypatch)
    for row in messages:
        row.pop("cache_control", None)
    with bind_physical_attempt_context(_physical(prefix={"departs": "append", "bare_retry": True})):
        bare = _payload(lane, messages, monkeypatch)
    assert _without_marks(bare["messages"]) == _without_marks(marked["messages"])
    assert isinstance(bare["messages"][-1]["content"], list)
    caller = [{key: value for key, value in messages[0].items() if key != STABLE_PREFIX_BLOCKS_KEY}, *messages[1:]]
    assert _payload(lane, caller, monkeypatch)["messages"][-1]["content"] == "host facts"
    assert _payload(lane, messages, monkeypatch)["messages"][1:] == _payload(lane, caller, monkeypatch)["messages"][1:]


@pytest.mark.parametrize("lane", ["anthropic", "openrouter-anthropic"])
@pytest.mark.parametrize("shape,expected", [
    ("spare", True), ("head", True), ("whole-story", True), ("handbook", False), ("handbook-head", False),
    ("unsealed", False), ("unsealed-head", False), ("empty-tail", False), ("undeclared", False), ("all-stable", False),
])
def test_system_context_endpoint_respects_declared_budget_and_uncached_inputs(monkeypatch, lane, shape, expected):
    """The allocator changes cache metadata and never the input's bytes. C takes the spare breakpoint beside the
    transcript's own. Where resident memory declares its shared head, that block goes as its head and its story and
    keeps its one breakpoint where another work still agrees with it, whether or not this request marks its transcript:
    the head's end for a narrowed story, its own end for a whole one."""
    declares = {"head": False, "whole-story": True, "handbook-head": False, "unsealed-head": False}.get(shape)
    messages = [_system(shape.startswith("handbook"), declares), {"role": "user", "content": "task"}]
    if shape == "empty-tail":
        messages[0]["content"][-1]["text"] = ""
    if shape == "undeclared":
        messages[0].pop(STABLE_PREFIX_BLOCKS_KEY)
    if shape == "all-stable":
        messages[0][STABLE_PREFIX_BLOCKS_KEY] = len(messages[0]["content"])
    if not shape.startswith("unsealed"):
        seal_task_transcript(messages)
    original = copy.deepcopy(messages)
    actual = _payload(lane, messages, monkeypatch)
    with monkeypatch.context() as baseline:
        baseline.setattr(LLMClient, "_cache_declared_system_context", lambda *_a: {})
        before = _payload(lane, messages, monkeypatch)

    def as_input(payload):  # the request less its cache metadata; the system's text as one run of bytes
        payload = _without_marks(payload)
        blocks = payload.get("system", payload["messages"][0].get("content"))
        blocks[:] = ["".join(block["text"] for block in blocks)]
        return payload

    assert as_input(actual) == as_input(before), "only cache metadata changes, never input bytes or routing"
    assert messages == original, "canonical messages and their declarations stay intact"
    leaked = SHARED_HEAD_KEY in json.dumps(actual)  # a bare bool: a failure must not draw the whole payload
    assert not leaked, "the declaration is the host's own"
    system = actual.get("system", actual["messages"][0].get("content"))
    split = shape in {"head", "whole-story", "unsealed-head"}
    if split:
        assert [block["text"] for block in system] == ["governance " * 900, "identity and ", "story", "runtime facts"]
        assert ["cache_control" in block for block in system] == [True, shape != "whole-story", shape == "whole-story",
                                                                  expected]
        assert len(LLMClient._payload_cache_breakpoints(actual)) == len(LLMClient._payload_cache_breakpoints(before)) + (
            0 if "cache_control" in before["tools"][-1] else expected)  # C takes the slot the tool list would
    else:
        assert _without_marks(actual) == _without_marks(before), "and every block boundary stays where it was"
    tail = next((b for b in system if b.get("text") == "runtime facts"), {})
    assert ("cache_control" in tail) == expected
    assert len(LLMClient._payload_cache_breakpoints(actual)) <= LLMClient._MAX_CACHE_BREAKPOINTS
    assert _marked_texts(actual) == _marked_texts(before), "rolling survives"
    if not expected and not split:
        assert actual == before


_GOVERNANCE = "governance " * 900
_OPENING_FIRST = [_GOVERNANCE, "identity and ", "runtime ", "story", "facts"]


@pytest.mark.parametrize("lane", ["anthropic", "openrouter-anthropic"])
@pytest.mark.parametrize("shape,marked", [
    ("first", (0, 1, 4)), ("later", (0, 2, 4)), ("first-unsealed", (0, 1)), ("later-unsealed", (0, 2)),
    ("whole-story", None), ("handbook", None), ("all-of-it", None), ("blank", None),
])
def test_the_opening_every_work_repeats_goes_before_a_narrowed_story(monkeypatch, lane, shape, marked):
    """A story narrowed for one work is seldom another's, so the changing block's declared opening is sent before it:
    a new work's start then reads another's through that opening. The shared breakpoint stands at the shared head on a
    work's first request, which another start still reads after the opening was rewritten, and at the opening's end on
    every later one. Only a send's order and marks move: each block's text is whole again where the send recorded its
    parts. A whole story, a separate handbook and a declaration that leaves nothing to move keep the canonical order."""
    common = {"all-of-it": "runtime facts", "blank": " "}.get(shape, "runtime ")
    system = _system(shape == "handbook", shape == "whole-story", common)
    if shape == "blank":
        system["content"][-1]["text"] = " runtime facts"
    messages = [system, {"role": "user", "content": "task"}]
    if shape.startswith("later"):
        messages += [{"role": "assistant", "content": "answer"}, {"role": "user", "content": "next"}]
    if not shape.endswith("unsealed"):
        seal_task_transcript(messages)
    original, layout = copy.deepcopy(messages), {}
    payload = _payload(lane, messages, monkeypatch, layout)
    assert messages == original, "canonical messages and their declarations stay intact"
    leaked = COMMON_HEAD_KEY in json.dumps(payload)
    assert not leaked, "the declaration is the host's own"
    sent = payload.get("system", payload["messages"][0].get("content"))
    assert len(LLMClient._payload_cache_breakpoints(payload)) <= LLMClient._MAX_CACHE_BREAKPOINTS
    assert [block["text"] for block in whole_system_blocks(sent, layout.get("system_parts"))] == [
        block["text"] for block in original[0]["content"]], "every block is whole where the send recorded its parts"
    if marked is None:
        messages[0]["content"][-1].pop(COMMON_HEAD_KEY)
        assert _payload(lane, messages, monkeypatch) == payload, "nothing moves"
        return
    assert [block["text"] for block in sent] == _OPENING_FIRST
    assert tuple(at for at, block in enumerate(sent) if "cache_control" in block) == marked
    assert layout["system_parts"] == [[0], [1, 3], [2, 4]]


@pytest.mark.parametrize("lane", ["anthropic", "openrouter-anthropic"])
@pytest.mark.parametrize("departs,answered,marked", [
    ("append", False, (0, 2, 4)), ("route", True, (0, 1, 4)), ("first", False, (0, 1, 4)),
    ("unrecorded", True, (0, 2, 4)), (None, True, (0, 2, 4)), (None, False, (0, 1, 4)),
], ids=["a_first_reply_spent_without_text", "another_routes_answers_in_view", "a_works_first_request",
        "a_record_a_checkpoint_let_go", "a_send_without_mains_record", "a_send_without_mains_record_or_an_answer"])
def test_the_routes_own_record_tells_a_first_request_from_a_later_one(monkeypatch, lane, departs, answered, marked):
    """Whether this work's route already read a request is the host's own record of its answered sends on that route
    (``transcript_prefix.attempt_prefix_fact``'s ``departs``, bound with Main's attempt), never whether an answer
    stands in view: a first reply spent without text leaves a notice there, and a route entered later inherits the
    other's answers (review r1, A0). A send without that record, or one it no longer holds, reads the transcript."""
    from ouroboros.usage_accounting import bind_physical_attempt_context
    from tests.test_prefix_attempt_fact import _physical

    messages = [_system(False, False, "runtime "), {"role": "user", "content": "task"},
                {"role": "assistant", "content": "answer"} if answered else {"role": "user", "content": "[reply spent]"},
                {"role": "user", "content": "next"}]
    seal_task_transcript(messages)
    with bind_physical_attempt_context(_physical(prefix={"departs": departs}) if departs else None):
        payload = _payload(lane, messages, monkeypatch)
    sent = payload.get("system", payload["messages"][0].get("content"))
    assert [block["text"] for block in sent] == _OPENING_FIRST
    assert tuple(at for at, block in enumerate(sent) if "cache_control" in block) == marked


@pytest.mark.parametrize("lane", ["anthropic", "openrouter-anthropic"])
@pytest.mark.parametrize("shape,ttl,ordinary,retried", [
    ("later", "1h", (0, 2, 4), (0, 2, 3)), ("first", "5m", (0, 1, 4), (0, 1, 3)),
    ("no-opening", "default", (0, 1, 3), (0, 1, 2)), ("whole-story", "1h", (0, 2, 3), (0, 2)),
    ("no-shared-head", "1h", (0, 1, 2), (0, 1)), ("handbook", "1h", (0, 1, 2), (0, 1, 2)),
    ("a-rows-own-mark", "1h", (0, 2, 4), (0, 2)),
])
def test_a_retry_without_room_ends_its_story_with_a_spare_mark(monkeypatch, lane, shape, ttl, ordinary, retried):
    """C goes beside the rolling row. A size-refused retry with no room for another round marks no row
    (``loop_messages.seal_refused_retry``, ``bare_retry``), so it carries neither. The marks other works read stay, and
    one the tool list leaves free ends its narrowed story, which the next request usually repeats. No other mark gives
    way to it: a whole story ends at the shared one already, and a separate handbook or a row's own mark takes the free
    one. All else in the retry is the ordinary request, byte for byte, and each mark has the lifetime the setting names."""
    from ouroboros.llm_attempt import _sent_start
    from ouroboros.usage_accounting import bind_physical_attempt_context
    from tests.test_prefix_attempt_fact import _physical

    monkeypatch.setenv("OUROBOROS_PROMPT_CACHE_TTL", ttl)
    messages = [_system(shape == "handbook", None if shape == "no-shared-head" else shape == "whole-story",
                        "" if shape == "no-opening" else "runtime "),
                {"role": "user", "content": "task"}, {"role": "assistant", "content": "answer"},
                {"role": "user", "content": "next"}]
    if shape == "a-rows-own-mark":
        messages[1]["content"] = [{"type": "text", "text": "task", "cache_control": {"type": "ephemeral"}}]
    sealed = copy.deepcopy(messages)
    seal_task_transcript(sealed)

    def send(rows, **fact):
        original, departs = copy.deepcopy(rows), "route" if shape == "first" else "append"
        with bind_physical_attempt_context(_physical(prefix={"departs": departs, **fact})):
            payload = _payload(lane, rows, monkeypatch)
        assert rows == original, "canonical messages and their declarations stay intact"
        places = _sent_start(payload, None)["marks"]
        return payload, (tuple(int(place.partition(".")[2]) for place in places if place.startswith("system.")),
                         "tools.0" in places, _marked_texts(payload))

    usual, marks = send(sealed)
    assert marks == (ordinary, False, ["next"])
    retry, marks = send(messages, bare_retry=True)
    assert marks == (retried, True, ["task"] if shape == "a-rows-own-mark" else [])
    assert _without_marks(retry) == _without_marks(usual), "nothing but the marks differs"
    lifetime = {} if ttl == "default" else {"ttl": ttl}
    assert all(holder["cache_control"] == {"type": "ephemeral", **lifetime}
               for holder in LLMClient._payload_cache_breakpoints(retry))


@pytest.mark.parametrize("lane", ["anthropic", "openrouter-anthropic"])
@pytest.mark.parametrize("fact,story,read", [
    ({"bare_retry": True}, "story", [0, 5, 5]), ({"bare_retry": True}, "shorter story", [0, 4, 5]),
    ({}, "story", [0, 4, 4]),
], ids=["the_story_stands", "the_story_is_cut_again", "without_that_mark"])
def test_the_requests_after_a_retry_without_room_read_its_story(monkeypatch, lane, fact, story, read):
    """What that mark is for, by the cache rule of ``tests/_work_life.py``: a request reads the longest prefix a mark of
    an earlier one ended, looked for a bounded number of blocks before each of its own marks. The next retry and the
    ordinary request after it, whose facts and rows are new, read five parts: the tool list, governance, the shared head,
    the opening and the story. Without the mark they read four. A story cut again makes the first retry's entry a loss
    and is read from the second's."""
    from ouroboros.usage_accounting import bind_physical_attempt_context
    from tests._work_life import MARKED_LOOKBACK, Place, Provider
    from tests.test_prefix_attempt_fact import _physical

    place = Place("claude", lane, rule=MARKED_LOOKBACK)
    provider = Provider({place.name: place}, [])

    def parts_read(story, fact, sealed=False):
        number = len(provider.log)
        messages = [_system(False, whole_story=False, common="runtime "), {"role": "user", "content": f"rows {number}"}]
        messages[0]["content"][-2]["text"] = "identity and " + story
        messages[0]["content"][-1]["text"] += f" of request {number}"
        if sealed:
            seal_task_transcript(messages)
        with bind_physical_attempt_context(_physical(prefix={"departs": "system", **fact})):
            payload = _payload(lane, messages, monkeypatch)
        system = [{"role": "system", "content": payload["system"]}] if "system" in payload else []
        return provider.answer(place, payload["tools"], [*system, *payload["messages"]], 512)["common"]

    assert [parts_read("story", fact), parts_read(story, fact), parts_read(story, {}, sealed=True)] == read


@pytest.mark.parametrize("lane", ["anthropic", "openrouter-anthropic", "openai-compatible"])
def test_a_send_laid_out_for_its_cache_is_the_same_request(monkeypatch, lane):
    """The request a route sends with the layout against the one it sends without: every row after the system text,
    its role, its call and result links, its signed or provider-native blocks and the tool list are the same bytes, and
    the system text is the same blocks once the moved ones are put back. A route with no such layout sends what it
    sent before the declarations existed."""
    from ouroboros.anthropic_native_custody import anthropic_replay_scope, retain_native_assistant_content
    from tests.test_anthropic_native_custody import _canonical_message, _raw_content, _tool_results
    from tests.test_reasoning_binding import signed

    answer = {**_canonical_message(), "reasoning_details": [signed("thought")]}
    if lane == "anthropic":
        answer = retain_native_assistant_content(
            {key: value for key, value in _canonical_message().items() if not key.startswith("_")}, _raw_content(),
            LLMClient(api_key="unused")._resolve_remote_target("anthropic::claude-sonnet-4.6"))
    messages = [_system(False, whole_story=False, common="runtime "), {"role": "user", "content": "task"}, answer,
                *_tool_results(), {"role": "user", "content": "and the rest"}]
    seal_task_transcript(messages)
    layout = {}
    with anthropic_replay_scope():
        sent = _payload(lane, messages, monkeypatch, layout)
        with monkeypatch.context() as plain:
            plain.setattr(LLMClient, "_cache_declared_system_context", lambda *_a: {})
            before = _payload(lane, messages, plain)
    if lane == "openai-compatible":
        undeclared = [_system(False), *messages[1:]]
        assert sent == before == _payload(lane, undeclared, monkeypatch) and not layout
        return
    rows = [payload["messages"][payload["messages"][0]["role"] == "system":] for payload in (sent, before)]
    signature = "sig-A" if lane == "anthropic" else "sig-thought"
    assert rows[0] == rows[1] and signature in json.dumps(rows[0]), "the signed block is replayed as it was received"
    assert {key: value for key, value in sent.items() if key not in {"messages", "system", "tools"}} == {
        key: value for key, value in before.items() if key not in {"messages", "system", "tools"}}
    assert [{k: v for k, v in tool.items() if k != "cache_control"} for tool in sent["tools"]] == [
        {k: v for k, v in tool.items() if k != "cache_control"} for tool in before["tools"]]
    blocks = [payload.get("system", payload["messages"][0].get("content")) for payload in (sent, before)]
    assert [b["text"] for b in whole_system_blocks(blocks[0], layout["system_parts"])] == [b["text"] for b in blocks[1]]
    assert [b["text"] for b in blocks[0]] == _OPENING_FIRST


@pytest.mark.parametrize("lane", ["anthropic", "openrouter-anthropic"])
def test_compaction_preserves_a_written_endpoint_for_the_whole_system(monkeypatch, lane):
    messages = [_system(False), {"role": "user", "content": "task"}]
    for n in range(30):
        messages.extend([{"role": "assistant", "content": f"answer {n}"},
                         {"role": "user", "content": f"observation {n}"}])
    seal_task_transcript(messages)
    original = copy.deepcopy(messages)
    previous = _payload(lane, messages, monkeypatch)
    compacted = [messages[0], messages[1], {"role": "user", "content": "retold observations"}]
    seal_task_transcript(compacted)
    current = _payload(lane, compacted, monkeypatch)
    old_system = previous.get("system", previous["messages"][0].get("content"))
    new_system = current.get("system", current["messages"][0].get("content"))
    assert old_system == new_system
    assert "cache_control" in old_system[-1], "the unchanged prefix has its own written endpoint"
    assert _marked_texts(previous) != _marked_texts(current), "the old rolling endpoint cannot match"
    assert messages == original


@pytest.mark.parametrize("lane", ["openrouter-openai", "openrouter-grok", "openrouter-gemini", "openai",
                                  "openai-compatible", "claudexor", "local", "gigachat"])
def test_other_lanes_never_reallocate_system_context_cache_markers(monkeypatch, lane):
    messages = [_system(False), {"role": "user", "content": "task"}]
    seal_task_transcript(messages)
    before = _payload(lane, messages, monkeypatch)
    def forbidden(*_args):
        raise AssertionError("Anthropic-only cache projection reached another route")
    monkeypatch.setattr(LLMClient, "_cache_declared_system_context", forbidden)
    assert _payload(lane, messages, monkeypatch) == before
    declared = [_system(False, whole_story=False, common="runtime "), {"role": "user", "content": "task"}]
    seal_task_transcript(declared)
    sent = _payload(lane, declared, monkeypatch)
    if lane in {"openai", "claudexor"}:
        # An item-end cache without marks is sent resident memory's declared head as an item of its own
        # (``llm_messages._item_blocks``): one more item boundary, no text, order or mark of the request changed.
        rows = before["messages"]
        at = next(i for i, row in enumerate(rows) if row["role"] == "system" and row["content"][0]["text"] == "identity and story")
        cut = [{**rows[at], "content": [{**rows[at]["content"][0], "text": text}]} for text in ("identity and ", "story")]
        assert sent == {**before, "messages": [*rows[:at], *cut, *rows[at + 1:]]}
    else:
        assert sent == before, "no declaration reaches another wire"

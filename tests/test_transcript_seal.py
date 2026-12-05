"""Tests for seal_task_transcript — the one message-side cache boundary."""

import copy

import pytest

from ouroboros.loop import seal_task_transcript
from ouroboros.loop_messages import _extract_plain_text_from_content


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _tool_msg(text, call_id: str = "tc1") -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": text}


def _user_msg(text="hi") -> dict:
    return {"role": "user", "content": text}


def _assistant_msg(text: str = "thinking") -> dict:
    return {"role": "assistant", "content": text}


def _make_messages(n_tool_rounds: int, prefix_per_tool: int = 3000) -> list:
    """Build a message list with n_tool_rounds tool results of ~prefix_per_tool chars each."""
    msgs = [_user_msg("start" * 100)]
    for i in range(n_tool_rounds):
        msgs.append(_assistant_msg(f"round {i}"))
        msgs.append(_tool_msg("x" * prefix_per_tool, call_id=f"tc{i}"))
    return msgs


def _marked(messages: list) -> list:
    """Rows carrying the seal's host-only mark, a message-level ``cache_control``."""
    return [i for i, m in enumerate(messages) if "cache_control" in m]


def _unmarked(messages: list) -> list:
    return [{key: value for key, value in m.items() if key != "cache_control"} for m in messages]


_IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}


# ─────────────────────────────────────────────────────────────
# _extract_plain_text_from_content
# ─────────────────────────────────────────────────────────────

def test_extract_plain_text_string():
    assert _extract_plain_text_from_content("hello") == "hello"


def test_extract_plain_text_list():
    blocks = [{"type": "text", "text": "foo"}, {"type": "text", "text": "bar"}]
    assert _extract_plain_text_from_content(blocks) == "foobar"


def test_extract_plain_text_none():
    assert _extract_plain_text_from_content(None) == ""


# ─────────────────────────────────────────────────────────────
# seal_task_transcript — the newest row with text (#596, #1186)
# ─────────────────────────────────────────────────────────────

def test_the_newest_tool_result_is_the_boundary_without_a_lag():
    """No tool result waits outside the cached prefix, whatever the round count."""
    for rounds in (1, 3, 5, 6, 7):
        msgs = _make_messages(n_tool_rounds=rounds)
        seal_task_transcript(msgs, min_prefix_tokens=100)
        assert _marked(msgs) == [len(msgs) - 1]


def test_the_mark_is_host_only_and_every_row_keeps_its_exact_content():
    msgs = _make_messages(n_tool_rounds=7)
    before = copy.deepcopy(msgs)
    seal_task_transcript(msgs, min_prefix_tokens=100)
    assert msgs[-1]["cache_control"] == {"type": "ephemeral"}
    assert _unmarked(msgs) == before


def test_tool_free_rows_advance_the_boundary():
    """A clock line and owner words are the newest rows with text; an answer never is."""
    msgs = _make_messages(n_tool_rounds=2)
    msgs += [_user_msg("[Host clock at this request: 2026-10-21T00:00:00Z UTC]"), _assistant_msg("done")]
    seal_task_transcript(msgs, min_prefix_tokens=100)
    assert _marked(msgs) == [len(msgs) - 2]
    msgs.append(_user_msg("owner: one more thing"))
    seal_task_transcript(msgs, min_prefix_tokens=100)
    assert _marked(msgs) == [len(msgs) - 1]


def test_empty_opaque_and_textless_rows_fall_back_to_an_earlier_text_row():
    msgs = _make_messages(n_tool_rounds=2)
    anchor = len(msgs) - 1
    msgs += [_assistant_msg(), _tool_msg("", "empty"), _tool_msg("   ", "blank"),
             _tool_msg([{"type": "text", "text": "shot"}, _IMAGE], "opaque"),
             _user_msg([_IMAGE]), _user_msg("   "), _assistant_msg("answer")]
    before = copy.deepcopy(msgs)
    seal_task_transcript(msgs, min_prefix_tokens=100)
    assert _marked(msgs) == [anchor]
    assert _unmarked(msgs) == before  # an empty output stays exact: padding belongs to the send copy


def test_a_multipart_user_row_with_text_is_the_boundary_and_keeps_its_blocks():
    msgs = _make_messages(n_tool_rounds=2) + [_user_msg([{"type": "text", "text": "look"}, _IMAGE])]
    before = copy.deepcopy(msgs)
    seal_task_transcript(msgs, min_prefix_tokens=100)
    assert _marked(msgs) == [len(msgs) - 1] and _unmarked(msgs) == before


# ─────────────────────────────────────────────────────────────
# seal_task_transcript — rotation and revert
# ─────────────────────────────────────────────────────────────

def test_seal_rotates_forward_on_second_call():
    """When new tool rounds are added, the seal boundary advances."""
    msgs = _make_messages(n_tool_rounds=7)
    seal_task_transcript(msgs, min_prefix_tokens=100)
    first_sealed_idx = _marked(msgs)[0]

    msgs.append(_assistant_msg("new round"))
    msgs.append(_tool_msg("new_result" * 500, call_id="tc_new"))

    seal_task_transcript(msgs, min_prefix_tokens=100)
    assert _marked(msgs) == [len(msgs) - 1] and len(msgs) - 1 > first_sealed_idx


def test_previous_seal_reverted_on_recompute():
    """After a second call, the previous boundary row is exactly as it was produced."""
    msgs = _make_messages(n_tool_rounds=7)
    seal_task_transcript(msgs, min_prefix_tokens=100)
    first_sealed_idx = _marked(msgs)[0]
    produced = _unmarked([msgs[first_sealed_idx]])[0]

    msgs.append(_assistant_msg("new"))
    msgs.append(_tool_msg("new_data" * 500, call_id="tc_new"))
    seal_task_transcript(msgs, min_prefix_tokens=100)

    assert msgs[first_sealed_idx] == produced


def test_only_one_sealed_boundary_at_a_time():
    """There is exactly one marked row at any point."""
    msgs = _make_messages(n_tool_rounds=10)
    seal_task_transcript(msgs, min_prefix_tokens=100)
    seal_task_transcript(msgs, min_prefix_tokens=100)
    assert len(_marked(msgs)) == 1


# ─────────────────────────────────────────────────────────────
# seal_task_transcript — send copies and compaction safety
# ─────────────────────────────────────────────────────────────

def test_strip_cache_control_flattens_tool_role_list_to_string():
    """Provider cache cleanup flattens tool-role list content to a plain string."""
    from ouroboros.llm import LLMClient
    msgs = [
        {"role": "tool", "tool_call_id": "tc1", "content": [
            {"type": "text", "text": "hello ", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "world"},
        ]},
        {"role": "user", "content": [
            {"type": "text", "text": "user", "cache_control": {"type": "ephemeral"}},
        ]},
    ]
    cleaned = LLMClient._copy_messages_with_cache_policy(
        msgs,
        allow_message_cache_control=False,
        flatten_tool_content_blocks=True,
    )
    # Tool role should be flattened to plain string
    assert cleaned[0]["content"] == "hello world"
    # Non-tool list content should just lose cache_control
    assert isinstance(cleaned[1]["content"], list)
    assert "cache_control" not in cleaned[1]["content"][0]


def test_anthropic_messages_pass_through_list_content_for_tool_result():
    """_build_anthropic_messages preserves list content for tool_result (Anthropic supports blocks)."""
    from ouroboros.llm import LLMClient
    client = LLMClient()
    sealed_content = [{"type": "text", "text": "sealed data", "cache_control": {"type": "ephemeral"}}]
    messages = [
        {"role": "user", "content": "start"},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "tc1",
            "type": "function",
            "function": {"name": "my_tool", "arguments": "{}"},
        }]},
        {"role": "tool", "tool_call_id": "tc1", "content": sealed_content},
    ]
    _, anthropic_msgs = client._build_anthropic_messages(messages)
    # The last user block should contain a tool_result with list content
    last_user = next(m for m in reversed(anthropic_msgs) if m["role"] == "user")
    tool_result_block = next(
        b for b in last_user["content"] if b.get("type") == "tool_result"
    )
    assert tool_result_block["content"] == sealed_content


def test_marker_routes_render_the_mark_only_in_their_send_copy():
    """A marker route's copy draws the block marker where the old in-place seal put it
    (a tool result's one text block, nested in ``tool_result.content`` on the direct
    lane); a marker-free copy drops the mark; the transcript itself never changes."""
    from ouroboros.llm import LLMClient
    msgs = [_user_msg("start"), {"role": "assistant", "content": None, "tool_calls": [{
        "id": "tc1", "type": "function", "function": {"name": "my_tool", "arguments": "{}"}}]},
        _tool_msg("sealed data")]
    seal_task_transcript(msgs, min_prefix_tokens=0)
    before = copy.deepcopy(msgs)
    marked = [{"type": "text", "text": "sealed data", "cache_control": {"type": "ephemeral"}}]
    copied = LLMClient._copy_messages_with_cache_policy(
        msgs, allow_message_cache_control=True, flatten_tool_content_blocks=False)
    plain = LLMClient._copy_messages_with_cache_policy(
        msgs, allow_message_cache_control=False, flatten_tool_content_blocks=True)
    _, direct = LLMClient()._build_anthropic_messages(msgs)
    assert copied[2] == {"role": "tool", "tool_call_id": "tc1", "content": marked}
    assert plain[2] == {"role": "tool", "tool_call_id": "tc1", "content": "sealed data"}
    assert direct[-1]["content"] == [{"type": "tool_result", "tool_use_id": "tc1", "content": marked}]
    assert msgs == before


def test_claudexor_send_copy_is_stable_when_rolling_seal_moves():
    """The subscription projection drops the mark: each request extends the last one."""
    import json

    from ouroboros.llm_claudexor import _request

    target = {"source": "codex", "resolved_model": "model"}
    parameters = {"model_account_override": ""}
    messages = _make_messages(n_tool_rounds=7, prefix_per_tool=3000)
    seal_task_transcript(messages, min_prefix_tokens=100)
    first = _request(target, messages, None, parameters)["messages"]

    messages.append(_assistant_msg("new round"))
    messages.append(_tool_msg("new_result" * 500, call_id="tc_new"))
    seal_task_transcript(messages, min_prefix_tokens=100)
    second = _request(target, messages, None, parameters)["messages"]

    assert second[:len(first)] == first
    assert "cache_control" not in json.dumps(second)


def test_claudexor_send_copy_preserves_nontext_tool_blocks():
    from ouroboros.llm_claudexor import _request

    content = [
        {"type": "text", "text": "caption"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
    ]
    payload = _request(
        {"source": "codex", "resolved_model": "model"},
        [{"role": "tool", "tool_call_id": "tc-image", "content": content}],
        None,
        {"model_account_override": ""},
    )
    assert payload["messages"][0]["content"] == content


def test_compaction_receives_plain_strings():
    """Across seals every tool message stays a plain string, the boundary row included."""
    msgs = _make_messages(n_tool_rounds=8, prefix_per_tool=3000)
    seal_task_transcript(msgs, min_prefix_tokens=100)

    msgs.append(_assistant_msg("another"))
    msgs.append(_tool_msg("more_data" * 300, call_id="tc_extra"))
    seal_task_transcript(msgs, min_prefix_tokens=100)

    assert all(isinstance(m["content"], str) for m in msgs if m.get("role") == "tool")


# ─────────────────────────────────────────────────────────────
# seal_task_transcript — the task-message anchor and older transcripts
# ─────────────────────────────────────────────────────────────

def test_a_lone_task_message_is_the_anchor_and_keeps_its_shape():
    msgs = _make_messages(n_tool_rounds=0)
    seal_task_transcript(msgs, min_prefix_tokens=100)
    assert _marked(msgs) == [0] and msgs[0]["content"] == "start" * 100


def test_qualifying_rolling_seal_migrates_the_marker_in_the_same_call():
    """Exactly one message-side marker exists across the migration."""
    msgs = _make_messages(n_tool_rounds=3, prefix_per_tool=4)
    seal_task_transcript(msgs, min_prefix_tokens=1000)
    assert _marked(msgs) == [0]

    msgs.append(_assistant_msg("round 3"))
    msgs.append(_tool_msg("x" * 4000, call_id="tc3"))
    seal_task_transcript(msgs, min_prefix_tokens=1000)

    assert _marked(msgs) == [len(msgs) - 1]


def test_an_unqualified_prefix_keeps_the_task_message_anchor():
    """A newer row with text but a prefix too small keeps one marker on the task."""
    msgs = _make_messages(n_tool_rounds=7, prefix_per_tool=4)
    seal_task_transcript(msgs, min_prefix_tokens=100_000)

    assert _marked(msgs) == [0]


def test_blank_task_message_is_never_the_cache_anchor():
    """Anthropic rejects a marker on empty text; leave it unmarked instead."""
    msgs = [_user_msg("   "), _assistant_msg("a"), _tool_msg("out", call_id="tc0")]
    seal_task_transcript(msgs, min_prefix_tokens=100)

    assert _marked(msgs) == []
    assert msgs[0]["content"] == "   "


def test_the_anchor_lands_on_the_last_non_empty_text_block():
    """A multipart task message keeps its later blocks cacheable too, on every marker route."""
    from ouroboros.llm import LLMClient
    blocks = [{"type": "text", "text": "task"}, {"type": "text", "text": "contract"}, {"type": "text", "text": "   "}]
    msgs = [_user_msg(copy.deepcopy(blocks)), _assistant_msg("a"), _tool_msg("out", call_id="tc0")]
    seal_task_transcript(msgs, min_prefix_tokens=100)

    assert _marked(msgs) == [0] and msgs[0]["content"] == blocks
    copied = LLMClient._copy_messages_with_cache_policy(
        msgs, allow_message_cache_control=True, flatten_tool_content_blocks=False)
    _, direct = LLMClient()._build_anthropic_messages(msgs)
    for content in (copied[0]["content"], direct[0]["content"]):
        assert [block["text"] for block in content if "cache_control" in block] == ["contract"]


def test_an_old_in_place_seal_is_undone_without_another_shape_change():
    """A transcript the old seal wrapped (restored from a checkpoint): the tool row flattens
    to its exact text, the block-list task message keeps its list and its affinity, an opaque
    row stays exact, and the one mark moves to the newest text row."""
    from ouroboros.llm import LLMClient
    marker = {"type": "ephemeral"}
    cited = [{"type": "text", "text": "cited", "citations": [{"url": "https://example.invalid"}]}]
    msgs = [{"role": "system", "content": [{"type": "text", "text": "stable policy", "cache_control": marker}]},
            {"role": "user", "content": [{"type": "text", "text": "task", "cache_control": marker}]},
            _assistant_msg(), _tool_msg([{"type": "text", "text": "old seal", "cache_control": marker}], "t0"),
            _assistant_msg(), _tool_msg(copy.deepcopy(cited), "t1")]
    session = LLMClient._openrouter_session_identity("anthropic/claude-fable-5", msgs)
    seal_task_transcript(msgs, min_prefix_tokens=0)

    assert msgs[1]["content"] == [{"type": "text", "text": "task"}]
    assert msgs[3]["content"] == "old seal" and msgs[5]["content"] == cited
    assert _marked(msgs) == [3]
    assert session and LLMClient._openrouter_session_identity("anthropic/claude-fable-5", msgs) == session


def test_a_caller_declared_marker_on_a_later_row_is_left_in_place():
    from ouroboros.tools.review_helpers import cached_prompt_blocks
    declared = cached_prompt_blocks("stable review contract", "this round's evidence", ttl="1h")
    msgs = [_user_msg("task"), _assistant_msg(), _user_msg(copy.deepcopy(declared)),
            _assistant_msg(), _tool_msg("result")]
    seal_task_transcript(msgs, min_prefix_tokens=0)

    assert msgs[2]["content"] == declared
    assert _marked(msgs) == [4]


# ─────────────────────────────────────────────────────────────
# seal_refused_retry — what the retry of a size-refused round pays to keep
# ─────────────────────────────────────────────────────────────

_USABLE = 900_000  # the input a window of one million admits beside its reply


def _answered_by(usage, model=None):
    """What ``loop_llm_call`` notes where the route's response arrives (``note_prefix_answer``)."""
    from ouroboros.transcript_prefix import note_prefix_answer
    from tests.test_prefix_attempt_fact import OPUS

    note_prefix_answer(usage, {"prompt_tokens": 1_000}, model or OPUS, False)


def _refused_round(*, input_tokens, usable=_USABLE, change="tail", sent_ago=600.0, refused=True, fallback=False,
                   refused_by="primary", facts_sent=False):
    """A round whose route answered one request and then refused this one by size: its passes folded one result
    (``change``: ``none``, the newest ``tail``, the ``first`` one, the ``task``'s own message, or they narrowed the
    ``system`` view or the ``tools``), the round's seal and its facts row are in place, and the retry is about to go
    out. The refusal stated the input its route takes. ``fallback``: the retry goes out on a fallback's route, and the
    round's latest size refusal was ``refused_by`` the ``primary`` or that ``fallback``. ``facts_sent``: a refused
    candidate already carried the facts row, which the retry repeats unchanged."""
    import time
    from types import SimpleNamespace

    from ouroboros.context_anchor import CONTEXT_REFUSAL_ROUND_KEY
    from ouroboros.context_budget import HOST_TEXT_SHA_KEY, bound_host_row
    from ouroboros.context_view_facts import FRESH_FACTS_KEY, SIZE_REFUSAL_KEY
    from ouroboros.loop_messages import CONTEXT_FACTS_NAME, seal_refused_retry
    from ouroboros.transcript_prefix import attempt_prefix_fact, observe_send, remember_attempt_prefix
    from tests.test_prefix_attempt_fact import OPUS, TOOLS, system

    slot, read, usage = SimpleNamespace(), "a result read in full, line after line " * 400, {}
    sent = [system(), _user_msg("the task"), _assistant_msg("one"), _tool_msg(read + "1", "t1"),
            _assistant_msg("two"), _tool_msg(read + "2", "t2")]
    seal_task_transcript(sent)  # the answered request's own mark: its newest result
    attempt_prefix_fact(slot, sent, TOOLS, OPUS, now=time.time() - sent_ago, usage=usage)
    _answered_by(usage)
    observe_send(slot, sent, round_idx=1, tools=TOOLS, usage=usage)
    rows, tools = copy.deepcopy(sent), list(TOOLS)
    if change == "system":
        rows[0] = system(memory="a narrower memory")
    elif change == "tools":
        tools = []
    elif change != "none":
        rows[{"tail": 5, "first": 3, "task": 1}[change]]["content"] = "[folded; its source is kept]"
    seal_task_transcript(rows)
    facts = bound_host_row(CONTEXT_FACTS_NAME, "[CONTEXT_FACTS] this round")
    rows.append(facts)
    usage.update({"_context_facts_round": 2, "_context_facts_line": facts["content"],
                  **({} if facts_sent else {FRESH_FACTS_KEY: facts[HOST_TEXT_SHA_KEY]}),
                  **({CONTEXT_REFUSAL_ROUND_KEY: 2, SIZE_REFUSAL_KEY: {"round": 2, "route_fp": f"fp-{refused_by}",
                                                                 "basis": "provider_stated", "input_limit": _USABLE}}
                     if refused else {})})
    ctx = SimpleNamespace(tools=SimpleNamespace(_ctx=slot), accumulated_usage=usage, tool_schemas=tools, messages=rows,
                          active_model=OPUS, active_use_local=False, round_idx=2, task_type="task",
                          fallback_source=object() if fallback else None)
    remember_attempt_prefix(ctx)
    before = copy.deepcopy(rows)
    record = None if usable is None else SimpleNamespace(usable=usable)
    seal_refused_retry(ctx, SimpleNamespace(measurement=SimpleNamespace(
        estimated_input_tokens=input_tokens, window_record=record, route_fp="fp-fallback" if fallback else "fp-primary")))
    assert _unmarked(rows) == _unmarked(before), "only the mark moves"
    return _marked(rows)


def test_a_refused_rounds_retry_buys_a_long_tail_only_with_the_next_rounds_room():
    """With room the mark is an ordinary one: the newest row that is history from now on, never this round's own facts.
    At the ceiling the next request is most likely cut again, so the retry marks no row, not even the one its route's
    last request marked with every row up to it the same: reading that entry would take proof of the account, bytes
    and tier it was written under (review r4)."""
    from ouroboros.context_budget import REFUSED_RETRY_ROOM_TOKENS
    from ouroboros.send_clock import pending_clock_row_tokens

    clock = pending_clock_row_tokens(None, task_type="task")  # the row the send itself adds takes its part of the room
    fits = _USABLE - REFUSED_RETRY_ROOM_TOKENS - clock
    assert clock > 0
    assert _refused_round(input_tokens=fits) == [5]
    assert _refused_round(input_tokens=fits + 1) == []
    assert _refused_round(input_tokens=fits + 1, change="none") == [], "not the row its route's last request marked"
    assert _refused_round(input_tokens=fits + 1, change="first") == []
    assert _refused_round(input_tokens=fits + 1, change="task") == [], "a rewritten task message is not what was paid for"
    assert _refused_round(input_tokens=fits, change="task") == [5], "with room the rewritten view is worth its entries"
    assert _refused_round(input_tokens=10, usable=None) == [], "an unknown window proves no room"


def test_a_refused_rounds_retry_at_the_ceiling_marks_no_row_behind_a_changed_start():
    """Tools and the system row come before every message: with either changed, or long after the last request, the
    retry at the ceiling marks no row either, and with room the view is worth its entries. The system's own stable parts
    keep their marks (``_cache_declared_system_context``)."""
    from ouroboros.transcript_prefix import ENTRIES_KEPT_SEC

    for gone in ({"change": "system"}, {"change": "tools"}, {"sent_ago": ENTRIES_KEPT_SEC + 1}):
        assert _refused_round(input_tokens=_USABLE, **gone) == [], gone
        assert _refused_round(input_tokens=1, **gone) == [5], f"{gone}: a view with room is worth its entries"


def test_only_the_route_that_refused_moves_its_mark():
    """A fallback's first request refused nothing, and any other round keeps the mark its own seal placed. A fallback
    whose own request the provider refused by size (the round's latest refusal, ``SIZE_REFUSAL_KEY``) retries as the
    primary would: without the room of another round it buys no long tail (review r1, C7)."""
    assert _refused_round(input_tokens=_USABLE, fallback=True) == [5]
    assert _refused_round(input_tokens=_USABLE, refused=False) == [5]
    assert _refused_round(input_tokens=_USABLE, fallback=True, refused_by="fallback") == []
    assert _refused_round(input_tokens=1, fallback=True, refused_by="fallback") == [5], "with room its mark is ordinary"


def test_a_retry_whose_facts_row_went_out_keeps_its_rounds_mark():
    """A retry with room whose facts row a refused candidate already carried (the row is reused unchanged, so
    ``FRESH_FACTS_KEY`` is not set again) keeps the mark its round's seal placed: the facts row, with its clock, counters
    and money, never becomes the boundary (review r1, X4). Without room the retry marks none."""
    assert _refused_round(input_tokens=1, facts_sent=True) == [5]
    assert _refused_round(input_tokens=_USABLE, facts_sent=True) == []


def _retry_on_base(tmp_path, *, marked, processed=False):
    """A route (Opus through OpenRouter) read a request whose rows ``marked`` carried the mark a minute since and
    answered it; ``processed``: the reply was empty, so the loop never accepted it, and that request narrowed the system
    view of the one answered before it. The next round is refused by size and its retry has no room for another round.
    Returns the rows the retry marks, the round's usage and the retry's prefix fact as it left the seal."""
    import time
    from types import SimpleNamespace

    from ouroboros import transcript_prefix as prefix
    from ouroboros.context_anchor import CONTEXT_REFUSAL_ROUND_KEY
    from ouroboros.context_budget import HOST_TEXT_SHA_KEY, bound_host_row
    from ouroboros.context_view_facts import FRESH_FACTS_KEY
    from ouroboros.loop_messages import CONTEXT_FACTS_NAME, seal_refused_retry
    from tests.test_prefix_attempt_fact import OPUS, TOOLS, system

    slot, usage, read = SimpleNamespace(drive_root=tmp_path, task_id="t-retry"), {}, "a result read in full, line after line " * 400
    sent = [system(), _user_msg("the task"), _assistant_msg("one"), _tool_msg(read + "1", "t1"),
            _assistant_msg("two"), _tool_msg(read + "2", "t2")]
    ctx = SimpleNamespace(tools=SimpleNamespace(_ctx=slot), accumulated_usage=usage, tool_schemas=list(TOOLS),
                          messages=sent, active_model=OPUS, active_use_local=False, round_idx=1, task_type="task",
                          fallback_source=None)
    if processed:  # the request answered before it, with the wider view
        wider = [system(memory="the wider memory"), sent[1]]
        prefix.attempt_prefix_fact(slot, wider, TOOLS, OPUS, now=time.time() - 120, usage=usage)
        _answered_by(usage)
        prefix.observe_send(slot, wider, round_idx=1, tools=TOOLS, usage=usage)
    for index in marked:
        sent[index]["cache_control"] = {"type": "ephemeral"}
    prefix.attempt_prefix_fact(slot, sent, TOOLS, OPUS, now=time.time() - 60, usage=usage)
    _answered_by(usage)
    if processed:
        prefix.count_processed_send(ctx)  # read and charged, never accepted
    else:
        prefix.observe_send(slot, sent, round_idx=1, tools=TOOLS, usage=usage)
    rows = [*copy.deepcopy(sent), _assistant_msg("three"), _tool_msg(read + "3", "t3")]
    seal_task_transcript(rows)
    facts = bound_host_row(CONTEXT_FACTS_NAME, "[CONTEXT_FACTS] this round")
    rows.append(facts)
    usage.update({"_context_facts_round": 2, "_context_facts_line": facts["content"],
                  FRESH_FACTS_KEY: facts[HOST_TEXT_SHA_KEY], CONTEXT_REFUSAL_ROUND_KEY: 2})
    ctx.messages, ctx.round_idx = rows, 2
    prefix.remember_attempt_prefix(ctx)
    seal_refused_retry(ctx, SimpleNamespace(measurement=SimpleNamespace(
        estimated_input_tokens=_USABLE, window_record=SimpleNamespace(usable=_USABLE))))
    fact = dict(usage.get(prefix.ATTEMPT_PREFIX_KEY) or {})
    if processed:  # the retry is answered and accepted: it only extends the request read before it
        _answered_by(usage)
        prefix.count_accepted_send(slot, rows, TOOLS, round_idx=2, usage=usage)
    return _marked(rows), usage, fact


@pytest.mark.parametrize(("marked", "processed"), [([5], False), ([3], False), ([], False), ([], True)],
                         ids=["its_newest_row", "an_earlier_row", "no_row", "an_unaccepted_reply_to_a_retry"])
def test_a_tight_retry_marks_no_row_whatever_its_base_marked(tmp_path, marked, processed):
    """A tight retry buys no entry and reads none by a mark of its own: it marks no row whatever its route's last
    request marked, and its attempt says so (``bare_retry``), so its sender keeps the rows in the form marked requests
    gave them. A request read without a usable reply moves the base as an accepted one does, and its change is counted
    once."""
    marks, usage, fact = _retry_on_base(tmp_path, marked=marked, processed=processed)
    assert (marks, fact.get("bare_retry")) == ([], True)
    if processed:
        assert usage.get("prompt_prefix_breaks") == 1, "the narrowed view is counted once, with the request that carried it"

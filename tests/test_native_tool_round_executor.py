"""Native review continues until its answer or a real resource/provider failure.

One episode uses one instance-local inspection registry. Serialized size is a
diagnostic; source-preserving tool pages, deadline and ledger keep their own
contracts. A verdict told in words is asked for once more in the same conversation,
and read coverage remains host-observed evidence rather than a model claim.
"""

import copy
import dataclasses
import json
import re

import pytest

from ouroboros.llm_attempt import PhysicalDispatchInterrupted
from ouroboros.model_wait import ModelWaitInterrupted
from ouroboros.review_execution import (
    ReviewAssignment,
    ReviewRouteKind,
    ReviewRouteUnavailable,
    _review_route_executor,
)
from ouroboros.review_native_episode import _SAME_IN_FORM, NativeToolRoundReviewExecutor
from ouroboros.review_substrate import ReviewRequest, ReviewSlot
from ouroboros.tools.review_response import parse_model_response
from ouroboros.triad_review import parse_seat_answer
from ouroboros.usage_accounting import BudgetExceeded
from tests._source_scan import parse

_VERDICT = '[{"severity": "advisory", "item": "x", "evidence": "e", "recommendation": "r"}]'


class _ScriptedLLM:
    """chat() replays a script; captures every messages payload it was sent."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def chat(self, **kwargs):
        # Snapshot: the executor mutates ONE messages list across rounds, so a
        # live reference would show every later message on every earlier call.
        self.calls.append({**kwargs, "messages": copy.deepcopy(kwargs.get("messages"))})
        if not self.script:
            raise AssertionError("script exhausted — executor made an extra call")
        entry = self.script.pop(0)
        return entry, {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.0}


def _tool_call(name, args, call_id="call_1"):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


@pytest.fixture()
def subject_repo(tmp_path):
    repo = tmp_path / "subject"
    repo.mkdir()
    (repo / "greeting.txt").write_text("hello native reviewer\n", encoding="utf-8")
    return repo


def _assignment(repo, llm, session_task="Review the staged change; cite files."):
    request = ReviewRequest(
        surface="multi_model_review",
        goal="review",
        task_id="t-native",
        session_root=str(repo),
        session_task=session_task,
        policy={"output_contract": "JSON array of findings"},
        no_proxy=True,
    )
    slot = ReviewSlot(
        slot_id="t1",
        model="openai/fake-reviewer",
        effort="low",
        route=ReviewRouteKind.API_CHAT,
        subagent_id="api-critic",
        native_retrieval_override=True,  # the row's delivery is its own fact (F8), not the id's
    )
    return ReviewAssignment(request=request, slot=slot, call_id="op-1")


def test_route_seam_selects_native_executor(subject_repo):
    executor = _review_route_executor(_assignment(subject_repo, None))
    assert isinstance(executor, NativeToolRoundReviewExecutor)


def test_episode_reads_then_answers(subject_repo):
    llm = _ScriptedLLM([
        {"tool_calls": [_tool_call("read_file", {"path": "greeting.txt"})]},
        {"content": _VERDICT},
    ])
    executor = NativeToolRoundReviewExecutor(_assignment(subject_repo, llm), llm=llm)
    observed_usage = []
    executor.usage_observer = observed_usage.append
    result = executor.execute()
    assert result.raw_text == _VERDICT
    assert result.message["native_transcript"] == _VERDICT
    usage = result.usage
    assert usage["native_rounds"] == 2
    assert usage["host_file_read_attestation"] == "host_observed"
    # The wave's seat row prefers `read_provenance`: a second stamp on this usage would relabel
    # the host's own receipts as a delegated session's inference in the recorded manifest.
    row = parse_model_response("openai/fake-reviewer", {"usage": usage, "choices": [{"message": {"content": _VERDICT}}]}, {})
    assert parse_seat_answer(row, ["coupling"]).context_manifest["read_provenance"] == "host_observed"
    assert usage["native_tool_receipts"][0]["tool"] == "read_file"
    assert usage["native_tool_receipts"][0]["path"] == "greeting.txt"
    assert len(observed_usage) == 2
    # The REAL inspection tool ran against the pinned root: its output (with
    # the file body) went back to the model as a role=tool message.
    round2_messages = llm.calls[1]["messages"]
    tool_msgs = [m for m in round2_messages if m.get("role") == "tool"]
    assert tool_msgs and "hello native reviewer" in tool_msgs[0]["content"]
    assert tool_msgs[0]["tool_call_id"] == "call_1"
    # tools were offered on every round, from the curated inspection set only
    offered = {t["function"]["name"] for t in llm.calls[0]["tools"]}
    assert "read_file" in offered and "search_code" in offered
    assert "schedule_subagent" not in offered and "write_file" not in offered


def test_only_a_round_claude_code_answered_has_its_calls_held_to_the_declared_types(subject_repo):
    """Its adapter leaves the JSON types to us (``claudexor_model_source``); another model's same call runs as before."""
    wrong = {"path": "greeting.txt", "start_line": "1"}

    class _Routed(_ScriptedLLM):
        def chat(self, **kwargs):
            (message, provider, source), usage = super().chat(**kwargs)
            return message, {**usage, "provider": provider, "claudexor": {"route": {"source": source, "model": "m"}}}

    llm = _Routed([
        ({"tool_calls": [_tool_call("read_file", wrong, "bad"), _tool_call("compact_context", {"inspect": "false"}, "view"),
                         _tool_call("read_file", {"path": "greeting.txt"}, "good")]}, "claudexor", "claude"),
        ({"tool_calls": [_tool_call("read_file", wrong, "codex")]}, "claudexor", "codex"),
        ({"tool_calls": [_tool_call("read_file", wrong, "foreign")]}, "openrouter", "claude"),
        ({"content": _VERDICT}, "claudexor", "codex"),
    ])
    result = NativeToolRoundReviewExecutor(_assignment(subject_repo, llm), llm=llm).execute()
    assert result.raw_text == _VERDICT
    assert [row["outcome"] for row in result.usage["native_tool_receipts"]] == ["refused"] * 2 + ["executed"] * 3
    answers = {row["tool_call_id"]: row["content"] for row in llm.calls[-1]["messages"] if row.get("role") == "tool"}
    assert "(read_file): start_line must be integer, got string. Nothing ran;" in answers["bad"]
    assert "(compact_context): inspect must be boolean, got string. Nothing ran;" in answers["view"]
    assert all("hello native reviewer" in answers[ran] for ran in ("good", "codex", "foreign"))


def test_second_execute_repairs_locally_without_new_episode(subject_repo):
    llm = _ScriptedLLM([
        {"content": _VERDICT},
    ])
    executor = NativeToolRoundReviewExecutor(_assignment(subject_repo, llm), llm=llm)
    first = executor.execute()
    calls_after_first = len(llm.calls)
    second = executor.execute()
    # No new provider round: format repair reuses the collected answer.
    assert len(llm.calls) == calls_after_first
    assert second.raw_text == first.raw_text


def test_no_round_cap_many_rounds_then_answer(subject_repo, monkeypatch):
    """P13: the floor is hardcoded, never the ceiling — 40 inspection rounds
    (well past the retired 16-round cap) end in the reviewer's own answer."""
    monkeypatch.delenv("OUROBOROS_REVIEW_NATIVE_MAX_ROUNDS", raising=False)
    script = [
        {"tool_calls": [_tool_call("read_file", {"path": "greeting.txt"}, f"c{i}")]}
        for i in range(40)
    ] + [{"content": _VERDICT}]
    llm = _ScriptedLLM(script)
    executor = NativeToolRoundReviewExecutor(_assignment(subject_repo, llm), llm=llm)
    result = executor.execute()
    assert result.raw_text == _VERDICT
    assert result.usage["native_rounds"] == 41
    assert result.usage["native_end_reason"] == "final_answer"
    assert not any(key.startswith("native_landing_") for key in result.usage)
    assert not llm.script


def test_pre_send_refusal_never_projects_a_native_execution(subject_repo, tmp_path, monkeypatch):
    """A real deadline before dispatch records no native run; a later failure does."""
    import ouroboros.review_native_episode as native_episode
    from ouroboros.review_execution_projection import review_executions_from_actor_usage

    monkeypatch.setattr(native_episode, "owner_deadline_exhausted", lambda **_: True)
    llm = _ScriptedLLM([{"content": _VERDICT}])
    assignment = dataclasses.replace(_assignment(subject_repo, llm), custody_root=tmp_path / "custody")
    executor = NativeToolRoundReviewExecutor(assignment, llm=llm)
    with pytest.raises(ReviewRouteUnavailable) as exc:
        executor.execute()
    assert exc.value.code == "deadline_exhausted"
    custody = executor.failure_custody()
    assert custody["delivery"] == "native_tool_rounds"
    assert custody["native_end_reason"] == "deadline_exhausted" and custody["native_rounds"] == 0
    assert custody["resolved_model"] == "" and custody["provider"] == ""
    assert custody["native_custody_row"] == "written"
    assert review_executions_from_actor_usage([{"usage": custody}]) == []
    monkeypatch.setattr(native_episode, "owner_deadline_exhausted", lambda **_: False)
    llm = _ScriptedLLM([{"tool_calls": ["junk"]}])
    executor = NativeToolRoundReviewExecutor(_assignment(subject_repo, llm), llm=llm)
    with pytest.raises(ReviewRouteUnavailable):
        executor.execute()
    custody = executor.failure_custody()
    assert custody["native_rounds"] == 1 and custody["resolved_model"] == "openai/fake-reviewer"
    assert review_executions_from_actor_usage([{"usage": custody}]) == [
        {"kind": "native", "model": "openai/fake-reviewer"},
    ]


def test_a_malformed_tool_call_is_a_sent_look_without_an_answer(subject_repo):
    """The counted round proves the send the ledger keeps; nothing readable came back, so no look was completed."""
    from ouroboros.review_execution_projection import api_review_dispatch_evidence
    from ouroboros.review_ledger import build_rows
    from ouroboros.review_state import completed_preflight_look, review_participation

    llm = _ScriptedLLM([{"tool_calls": ["junk"]}])
    executor = NativeToolRoundReviewExecutor(_assignment(subject_repo, llm), llm=llm)
    with pytest.raises(ReviewRouteUnavailable):
        executor.execute()
    sent = executor.failure_custody()
    for usage, expected in ((sent, "sent"), ({"delivery": "native_tool_rounds", "native_rounds": 0}, "unknown")):
        rows = build_rows({"triad_raw": [{"slot_id": "reader", "model_id": "m", "status": "error",
                                          "operation_state": "settled", "usage": usage}]})
        record = {"state": "settled", "rows": rows, "verdict": {"aggregate": "QUORUM_FAILED"}}
        assert review_participation(record) == expected and not completed_preflight_look(record)
    assert api_review_dispatch_evidence(sent, operation_state="not_dispatched") is False


def test_registry_failure_records_its_own_end_reason(subject_repo, tmp_path, monkeypatch):
    """A pre-loop end preserves the actual inspection-registry failure."""
    def broken_registry(self, root, drive_root, scratch=""):
        raise ReviewRouteUnavailable("no schemas", code="native_inspection_unavailable")

    monkeypatch.setattr(NativeToolRoundReviewExecutor, "_inspection_registry", broken_registry)
    llm = _ScriptedLLM([])
    assignment = dataclasses.replace(_assignment(subject_repo, llm), custody_root=tmp_path / "custody")
    with pytest.raises(ReviewRouteUnavailable) as exc:
        NativeToolRoundReviewExecutor(assignment, llm=llm).execute()
    assert exc.value.code == "native_inspection_unavailable"
    fact = _episode_rows(tmp_path / "custody")
    assert len(fact) == 1 and fact[0]["native_end_reason"] == "registry_unavailable"
    assert fact[0]["native_rounds"] == 0 and not llm.calls


def test_terminal_round_is_kept_on_a_deadline_end(subject_repo, tmp_path, monkeypatch):
    """The exact assistant envelope + tool results that led to a deadline end are
    not reconstructible from the receipts: a bounded redacted copy rides the
    episode facts and the custody row (P1)."""
    import ouroboros.review_native_episode as native_episode

    llm = _ScriptedLLM([{"tool_calls": [_tool_call("read_file", {"path": "greeting.txt"})]}])
    assignment = dataclasses.replace(_assignment(subject_repo, llm), custody_root=tmp_path / "custody")
    executor = NativeToolRoundReviewExecutor(assignment, llm=llm)
    monkeypatch.setattr(native_episode, "owner_deadline_exhausted", lambda **_: executor._rounds_used >= 1)
    with pytest.raises(ReviewRouteUnavailable):
        executor.execute()
    fact = _episode_rows(tmp_path / "custody")[0]
    terminal = json.loads(fact["native_terminal_round"])  # structurally valid JSON, always
    messages = terminal["messages"]
    # The decision-ending envelope leads, followed by its tool results.
    assert messages[0]["role"] == "assistant" and all(m["role"] in {"assistant", "tool"} for m in messages)
    assert "greeting.txt" in json.dumps(terminal)
    assert len(fact["native_terminal_round"]) <= 8_000 and terminal["omitted_tool_results"] == 0
    # A delivered episode keeps no terminal-round copy: the answer IS the record.
    monkeypatch.setattr(native_episode, "owner_deadline_exhausted", lambda **_: False)
    llm = _ScriptedLLM([{"content": _VERDICT}])
    usage = NativeToolRoundReviewExecutor(_assignment(subject_repo, llm), llm=llm).execute().usage
    assert "native_terminal_round" not in usage
    # A huge terminal round (many big results) stays valid JSON under the cap:
    # fields are bounded BEFORE serialization and old results are dropped with
    # their count disclosed.
    big = [{"role": "assistant", "content": "x" * 50_000, "tool_calls": [_tool_call("read_file", {"path": "big.txt"}, f"c{i}") for i in range(9)]}]
    big += [{"role": "tool", "tool_call_id": f"c{i}", "content": "y" * 60_000} for i in range(9)]
    doc = NativeToolRoundReviewExecutor._terminal_round_fact(big)
    parsed = json.loads(doc)
    assert len(doc) <= 8_000 and parsed["omitted_tool_results"] == 5 and len(parsed["messages"]) == 5
    assert "OMISSION NOTE" in parsed["messages"][0]["content"]
    # A hostile provider id is bounded like every other field.
    hostile = [{"role": "assistant", "content": "", "tool_calls": []},
               {"role": "tool", "tool_call_id": "z" * 5_000, "content": "ok"}]
    assert len(json.loads(NativeToolRoundReviewExecutor._terminal_round_fact(hostile))["messages"][1]["tool_call_id"]) <= 200


def test_terminal_round_is_kept_on_transport_failure_after_a_read(subject_repo, tmp_path):
    """The last observed assistant/tool round remains exact in failure custody."""
    class FailsAfterRead(_ScriptedLLM):
        def chat(self, **kwargs):
            if self.calls:
                self.calls.append(kwargs)
                raise RuntimeError("socket reset after the read")
            return super().chat(**kwargs)

    llm = FailsAfterRead([{"tool_calls": [_tool_call("read_file", {"path": "greeting.txt"}, "c1")]}])
    assignment = dataclasses.replace(_assignment(subject_repo, llm), custody_root=tmp_path / "custody")
    with pytest.raises(RuntimeError):
        NativeToolRoundReviewExecutor(assignment, llm=llm).execute()
    fact = _episode_rows(tmp_path / "custody")[0]
    assert fact["native_end_reason"] == "transport_error"
    terminal = json.loads(fact["native_terminal_round"])
    assert "greeting.txt" in fact["native_terminal_round"]
    assert all(m["role"] in {"assistant", "tool"} for m in terminal["messages"])
    assert not any(key.startswith("native_landing_") for key in fact)


def test_report_keeps_its_draft_on_a_deadline_or_ledger_end(subject_repo, monkeypatch):
    """A report is a product: an owner deadline or the paid ledger landing
    after a paid round delivers the collected draft marked incomplete instead
    of discarding it; verdict shapes still refuse."""
    import ouroboros.review_native_episode as native_episode
    from ouroboros.usage_accounting import BudgetExceeded

    draft = "# Draft\n\n- read greeting\n"
    ticks = iter([False, True])
    monkeypatch.setattr(native_episode, "owner_deadline_exhausted", lambda **_: next(ticks))
    llm = _ScriptedLLM([{"content": draft, "tool_calls": [_tool_call("read_file", {"path": "greeting.txt"}, "c1")]}])
    assignment = _assignment(subject_repo, llm)
    assignment.request.surface = "deep_self_review"
    result = NativeToolRoundReviewExecutor(assignment, llm=llm).execute()
    assert result.raw_text == draft and result.usage["native_incomplete"] == "deadline_exhausted"
    assert result.usage["native_terminal_round"]  # the evidence of the interrupted round is kept
    # Verdict shape: the same deadline is a typed refusal.
    ticks = iter([False, True])
    monkeypatch.setattr(native_episode, "owner_deadline_exhausted", lambda **_: next(ticks))
    llm = _ScriptedLLM([{"content": "reading", "tool_calls": [_tool_call("read_file", {"path": "greeting.txt"}, "c1")]}])
    with pytest.raises(ReviewRouteUnavailable) as exc:
        NativeToolRoundReviewExecutor(_assignment(subject_repo, llm), llm=llm).execute()
    assert exc.value.code == "deadline_exhausted"
    # The paid ledger refusing the next send: the report keeps its draft too.
    monkeypatch.setattr(native_episode, "owner_deadline_exhausted", lambda **_: False)

    class _BrokeLLM(_ScriptedLLM):
        def chat(self, **kwargs):
            if len(self.calls) == 1:
                self.calls.append(kwargs)
                raise BudgetExceeded("root budget exhausted")
            return super().chat(**kwargs)

    llm = _BrokeLLM([{"content": draft, "tool_calls": [_tool_call("read_file", {"path": "greeting.txt"}, "c1")]}])
    assignment = _assignment(subject_repo, llm)
    assignment.request.surface = "deep_self_review"
    result = NativeToolRoundReviewExecutor(assignment, llm=llm).execute()
    assert result.raw_text == draft and result.usage["native_incomplete"] == "budget_exhausted"


def test_empty_and_malformed_terminal_rounds_are_recorded(subject_repo, tmp_path):
    """The terminal-round fact describes the decision-ending envelope itself:
    a first-round malformed answer, and a report draft followed by an EMPTY
    terminal round, both leave the actual last envelope on the record."""
    llm = _ScriptedLLM([{"tool_calls": ["junk"]}])
    assignment = dataclasses.replace(_assignment(subject_repo, llm), custody_root=tmp_path / "malformed")
    with pytest.raises(ReviewRouteUnavailable):
        NativeToolRoundReviewExecutor(assignment, llm=llm).execute()
    fact = _episode_rows(tmp_path / "malformed")[0]
    terminal = json.loads(fact["native_terminal_round"])
    assert terminal["messages"][0]["role"] == "assistant" and "junk" in terminal["messages"][0]["tool_calls"]

    draft = "# Draft\n\n- item\n"
    llm = _ScriptedLLM([
        {"content": draft, "tool_calls": [_tool_call("read_file", {"path": "greeting.txt"}, "c1")]},
        {"content": ""},
    ])
    assignment = dataclasses.replace(_assignment(subject_repo, llm), custody_root=tmp_path / "empty")
    assignment.request.surface = "deep_self_review"
    result = NativeToolRoundReviewExecutor(assignment, llm=llm).execute()
    assert result.usage["native_incomplete"] == "empty_answer"
    terminal = json.loads(_episode_rows(tmp_path / "empty")[0]["native_terminal_round"])
    assert terminal["messages"][0] == {"role": "assistant", "content": "", "tool_calls": "[]"}


def test_terminal_round_masks_secrets_structurally(subject_repo):
    """Secrets are masked BEFORE the structured values are flattened: a
    tool-call argument, JSON tool-call arguments and a JSON tool result that
    carry a secret-named field never reach the custody row in clear."""
    messages = [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "search_code",
             "arguments": json.dumps({"query": "x", "password": "hunter2"})}},
            {"id": "c2", "password": "hunter2", "function": {"name": "read_file", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"api_key": "hunter2", "hits": 1})},
        {"role": "tool", "tool_call_id": "c2", "content": "plain text, no secret"},
    ]
    doc = NativeToolRoundReviewExecutor._terminal_round_fact(messages)
    assert "hunter2" not in doc
    parsed = json.loads(doc)
    assert parsed["messages"][2]["content"] == "plain text, no secret"
    # A JSON SCALAR string (a quoted secret) and an assistant prose secret are
    # redacted as text — every shape the text redactor masks.
    from ouroboros.observability import redact_projection

    # Secrets nested INSIDE JSON strings inside JSON (any depth) are masked too.
    nested = [{"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "function": {"name": "search_code",
         "arguments": json.dumps({"payload": json.dumps({"password": "hunter2"})})}}]},
        {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"wrapped": json.dumps({"api_key": "hunter2"})})}]
    assert "hunter2" not in NativeToolRoundReviewExecutor._terminal_round_fact(nested)
    # A non-list tool_calls container (malformed provider output) never breaks the record.
    for container in (7, {"id": "x", "password": "hunter2"}, "junk", 0, ""):
        doc = json.loads(NativeToolRoundReviewExecutor._terminal_round_fact(
            [{"role": "assistant", "content": "", "tool_calls": container}]))
        assert "hunter2" not in json.dumps(doc) and doc["messages"][0]["role"] == "assistant"
    token = "sk-ant-api03-" + "A" * 40
    if token not in str(redact_projection(token).value):  # the text redactor knows this shape
        scalar = [{"role": "assistant", "content": f"found {token} in config", "tool_calls": []},
                  {"role": "tool", "tool_call_id": "c1", "content": json.dumps(token)}]
        assert token not in NativeToolRoundReviewExecutor._terminal_round_fact(scalar)


@pytest.mark.parametrize("wrappers", [0, 3, 12])
def test_nested_json_secrets_fail_closed_at_any_nesting(wrappers):
    """FAIL CLOSED (P1): a low-entropy secret under a secret-named key wrapped
    in N JSON strings is masked structurally while the expansion budget lasts
    and masked WHOLESALE beyond it — never kept in clear for the text pass,
    which cannot see structure it never parsed. Pinned on both custody paths
    (a tool-call argument sits two container levels deeper than a result), so
    a shared depth counter spending the budget on traversal cannot return."""
    value = json.dumps({"password": "hunter2"})
    for _ in range(wrappers):
        value = json.dumps({"payload": value})
    via_args = [{"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "function": {"name": "read_file", "arguments": json.dumps({"path": "x", "note": value})}}]}]
    via_result = [{"role": "assistant", "content": "", "tool_calls": []},
                  {"role": "tool", "tool_call_id": "c1", "content": value}]
    for messages in (via_args, via_result):
        doc = NativeToolRoundReviewExecutor._terminal_round_fact(messages)
        assert "hunter2" not in doc and json.loads(doc)["messages"]
    if wrappers >= 8:  # beyond the expansion budget: masked as a whole, disclosed as such
        assert "unexpanded JSON masked" in NativeToolRoundReviewExecutor._terminal_round_fact(via_result)


def test_terminal_round_guards_never_raise_and_never_keep_structure_in_clear():
    """The container-depth guard and the parser's own recursion limit are
    fail-closed too: a hostile 80-level container and 200K unclosed brackets
    yield a valid bounded record with the deep part masked, not a crash."""
    deep = {"k": None}
    node = deep
    for _ in range(80):
        node["k"] = {"k": None}
        node = node["k"]
    node["k"] = {"password": "hunter2"}
    doc = NativeToolRoundReviewExecutor._terminal_round_fact([{"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "function": {"name": "x", "arguments": "{}"}, "extra": deep}]}])
    assert "hunter2" not in doc and "container too deep" in doc and json.loads(doc)
    brackets = NativeToolRoundReviewExecutor._terminal_round_fact([{"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "function": {"name": "x", "arguments": "[" * 200_000}}]}])
    assert json.loads(brackets)["messages"] and "unexpanded JSON masked" in brackets


def test_every_send_records_canonical_serialized_characters(subject_repo, monkeypatch):
    """The diagnostic measures messages plus schemas, not provider-adapted bytes."""
    monkeypatch.setenv("OUROBOROS_REVIEW_NATIVE_MAX_TRANSCRIPT_CHARS", "50000")
    script = [{"tool_calls": [_tool_call("read_file", {"path": "greeting.txt"}, f"c{i}")]} for i in range(120)]
    script.append({"content": _VERDICT})
    llm = _ScriptedLLM(script)
    usage = NativeToolRoundReviewExecutor(_assignment(subject_repo, llm), llm=llm).execute().usage
    last = llm.calls[-1]
    exact = (len(json.dumps(last["messages"], ensure_ascii=False, default=str))
             + len(json.dumps(last["tools"], ensure_ascii=False, default=str)))
    assert usage["native_rounds"] == 121 and usage["native_transcript_chars"] == exact
    assert exact > 50_000
    assert usage["native_context"]["serialized_chars"] == exact
    assert not any(key in usage for key in ("native_transcript_bound", "native_transcript_refused_chars"))


@pytest.mark.parametrize("large", [False, True])
def test_owner_deadline_stops_the_next_send_independently_of_size(subject_repo, monkeypatch, large):
    """Real deadline authority survives even after an over-900K round materializes."""
    from ouroboros import review_native_episode as native_episode

    llm = _ScriptedLLM([
        {"reasoning_content": "r" * (950_000 if large else 10),
         "tool_calls": [_tool_call("read_file", {"path": "greeting.txt"})]},
        {"content": _VERDICT},
    ])
    executor = NativeToolRoundReviewExecutor(_assignment(subject_repo, llm), llm=llm)
    monkeypatch.setattr(native_episode, "owner_deadline_exhausted", lambda **_: executor._rounds_used >= 1)
    with pytest.raises(ReviewRouteUnavailable) as exc:
        executor.execute()
    assert exc.value.code == "deadline_exhausted"
    custody = executor.failure_custody()
    assert custody["native_end_reason"] == "deadline_exhausted"
    assert "native_transcript_refused_chars" not in custody
    assert len(llm.calls) == 1 and llm.script


def test_last_send_fact_commits_only_on_a_physical_send(subject_repo):
    """`native_transcript_chars` is the wire size of the LAST PHYSICAL send: a
    ledger refusal of the next send (nothing sent) or a transport failure with
    no positive physical capture never commits the un-dispatched candidate —
    the fact keeps the previous send, or 0 before any."""
    from ouroboros.usage_accounting import BudgetExceeded

    def _wire(call):
        return (len(json.dumps(call["messages"], ensure_ascii=False, default=str))
                + len(json.dumps(call["tools"], ensure_ascii=False, default=str)))

    class _RefusesOn(_ScriptedLLM):
        def __init__(self, script, *, failing_call, error):
            super().__init__(script)
            self.failing_call, self.error = failing_call, error

        def chat(self, **kwargs):
            if len(self.calls) + 1 == self.failing_call:
                raise self.error  # refused BEFORE dispatch: no physical attempt, no capture
            return super().chat(**kwargs)

    read = {"tool_calls": [_tool_call("read_file", {"path": "greeting.txt"})]}
    # The first send refused by the ledger: zero rounds, fact 0.
    llm = _RefusesOn([read, {"content": _VERDICT}], failing_call=1, error=BudgetExceeded("root budget exhausted"))
    executor = NativeToolRoundReviewExecutor(_assignment(subject_repo, llm), llm=llm)
    with pytest.raises(BudgetExceeded):
        executor.execute()
    custody = executor.failure_custody()
    assert custody["native_end_reason"] == "budget_exhausted" and custody["native_rounds"] == 0
    assert custody["native_transcript_chars"] == 0 and not llm.calls
    # A later ledger refusal and a no-capture transport failure after ONE
    # successful send: the fact is that send, never the refused candidate.
    for error in (BudgetExceeded("root budget exhausted"), RuntimeError("socket reset before dispatch")):
        llm = _RefusesOn([read, {"content": _VERDICT}], failing_call=2, error=error)
        executor = NativeToolRoundReviewExecutor(_assignment(subject_repo, llm), llm=llm)
        with pytest.raises(type(error)):
            executor.execute()
        custody = executor.failure_custody()
        assert custody["native_rounds"] == 1 and len(llm.calls) == 1
        assert custody["native_transcript_chars"] == _wire(llm.calls[0])


def test_slot_logical_window_bounds_the_episode(subject_repo, tmp_path, monkeypatch):
    """The coordinator's logical window for the slot is a bound like the owner
    deadline: past it, a verdict episode refuses typed and a report keeps its
    draft; one send's transport timeout never outlives the window."""
    from types import SimpleNamespace
    import ouroboros.review_native_episode as native_episode

    # Advance only the episode clock at the transitions this test exercises.
    # Real registry preparation may outlive a sub-second window on a busy host;
    # that is a valid pre-dispatch refusal, not the retained-draft case below.
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(native_episode, "monotonic_now", lambda: clock.now)

    llm = _ScriptedLLM([
        {"tool_calls": [_tool_call("read_file", {"path": "greeting.txt"}, "c1")]},
        {"content": _VERDICT},
    ])
    assignment = dataclasses.replace(_assignment(subject_repo, llm), custody_root=tmp_path / "window")
    executor = NativeToolRoundReviewExecutor(assignment, llm=llm)
    executor._logical_deadline_monotonic = clock.now + 0.05
    clock.now += 0.08
    with pytest.raises(ReviewRouteUnavailable) as exc:
        executor.execute()
    assert exc.value.code == "deadline_exhausted" and not llm.calls
    assert _episode_rows(tmp_path / "window")[0]["native_end_reason"] == "deadline_exhausted"

    llm = _ScriptedLLM([{"content": "# Draft\n", "tool_calls": [_tool_call("read_file", {"path": "greeting.txt"}, "c1")]}])
    assignment = _assignment(subject_repo, llm)
    assignment.request.surface = "deep_self_review"
    executor = NativeToolRoundReviewExecutor(assignment, llm=llm)
    executor._logical_deadline_monotonic = clock.now + 0.2  # the window is read once, at the start
    original_chat = llm.chat

    def slow_chat(**kwargs):
        clock.now += 0.3  # the round outlives the window
        return original_chat(**kwargs)

    llm.chat = slow_chat
    result = executor.execute()
    assert result.raw_text == "# Draft\n" and result.usage["native_incomplete"] == "deadline_exhausted"
    # one send never outlives the window: no floor above it (1e-6: the window is deadline - now and
    # two monotonic() reads on Windows can coincide, leaving a float tail above 0.2)
    assert llm.calls[0]["timeout"] <= 0.2 + 1e-6

    # The window expiring between the round's admission check and dispatch
    # takes the deadline path — no send with a floored timeout.
    ticks = iter([1000.0])  # the admission check sees 1000; every later reading (the clamp) sees 1002
    monkeypatch.setattr(native_episode, "monotonic_now", lambda: next(ticks, 1002.0))
    llm = _ScriptedLLM([{"content": _VERDICT}])
    executor = NativeToolRoundReviewExecutor(_assignment(subject_repo, llm), llm=llm)
    executor._logical_deadline_monotonic = 1001.0
    with pytest.raises(ReviewRouteUnavailable) as exc:
        executor.execute()
    assert exc.value.code == "deadline_exhausted" and not llm.calls


@pytest.mark.parametrize("container", [["junk", {"id": "x"}], 0, {}])
def test_round_without_progress_is_a_typed_malformed_end(subject_repo, container):
    """PROGRESS FLOOR: a round with neither prose nor one well-formed tool call
    adds nothing and would re-enter the paid send forever — whatever container
    the provider returned: a non-list `tool_calls` is the same malformed round
    (typed end, truthful reason), never an untyped TypeError."""
    llm = _ScriptedLLM([
        {"tool_calls": container},  # no dict with a function name
        {"content": _VERDICT},  # never reached
    ])
    executor = NativeToolRoundReviewExecutor(_assignment(subject_repo, llm), llm=llm)
    with pytest.raises(ReviewRouteUnavailable) as exc:
        executor.execute()
    assert exc.value.code == "native_round_without_progress"
    assert len(llm.calls) == 1 and llm.script


def test_report_shape_delivers_the_collected_draft_marked_incomplete(subject_repo, monkeypatch, tmp_path):
    """A report is a product, not a verdict: when a deadline lands before the
    final answer, the reviewer's last draft is delivered with a typed
    `native_incomplete` fact on the usage, the MESSAGE and the custody row,
    plus a capability delta — never discarded, never compacted."""
    import ouroboros.review_native_episode as native_episode

    draft = "# Deep self-review (draft)\n\nCRITICAL: loop.py finalization race.\n"
    llm = _ScriptedLLM([{"content": draft, "tool_calls": [_tool_call("read_file", {"path": "greeting.txt"})]}])
    assignment = dataclasses.replace(_assignment(subject_repo, llm), custody_root=tmp_path / "custody")
    assignment.request.surface = "deep_self_review"
    executor = NativeToolRoundReviewExecutor(assignment, llm=llm)
    monkeypatch.setattr(native_episode, "owner_deadline_exhausted", lambda **_: executor._rounds_used >= 1)
    result = executor.execute()
    assert result.raw_text == draft and result.message["content"] == draft
    assert result.message["native_incomplete"] == "deadline_exhausted"
    assert result.usage["verdict_method"] == "report"
    assert result.usage["native_incomplete"] == "deadline_exhausted"
    assert result.usage["native_end_reason"] == "deadline_exhausted"
    assert result.usage["capability_delta"][0]["reason"] == "native_deadline_exhausted_before_final_answer"
    row = _episode_rows(tmp_path / "custody")[0]
    assert row["native_incomplete"] == "deadline_exhausted"
    # An exhausted report episode with NOTHING collected still fails closed.
    llm2 = _ScriptedLLM([{"tool_calls": [_tool_call("read_file", {"path": "greeting.txt"})]}])
    assignment2 = _assignment(subject_repo, llm2)
    assignment2.request.surface = "deep_self_review"
    executor2 = NativeToolRoundReviewExecutor(assignment2, llm=llm2)
    monkeypatch.setattr(native_episode, "owner_deadline_exhausted", lambda **_: executor2._rounds_used >= 1)
    with pytest.raises(ReviewRouteUnavailable) as exc:
        executor2.execute()
    assert exc.value.code == "deadline_exhausted"


def test_report_draft_survives_an_empty_final_round(subject_repo):
    """`never discarded`: an empty final round on the report shape delivers the
    draft marked incomplete instead of an empty product."""
    draft = "# Draft\n\n- item\n"
    llm = _ScriptedLLM([
        {"content": draft, "tool_calls": [_tool_call("read_file", {"path": "greeting.txt"}, "c1")]},
        {"content": ""},
    ])
    assignment = _assignment(subject_repo, llm)
    assignment.request.surface = "deep_self_review"
    result = NativeToolRoundReviewExecutor(assignment, llm=llm).execute()
    assert result.raw_text == draft
    assert result.usage["native_incomplete"] == "empty_answer"
    assert result.usage["capability_delta"][0]["reason"] == "native_empty_answer_before_final_answer"


def _episode_rows(custody_root):
    from ouroboros.delegate_custody import event_log_path

    rows = [json.loads(line) for line in event_log_path(custody_root).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if r.get("type") == "review_native_episode"]


def test_data_root_is_opt_in_and_never_removed(subject_repo, tmp_path, monkeypatch):
    """Default: the inspection tools see an EMPTY scratch as their data plane
    (removed after the episode). Opt-in: `policy["native_data_root"]` names
    the caller's real root, readable through the same read-only tools and
    left untouched even when the episode fails."""
    import shutil

    import ouroboros.review_native_episode as native_episode

    removed = []
    real_rmtree = shutil.rmtree
    monkeypatch.setattr(shutil, "rmtree", lambda path, **kw: (removed.append(str(path)), real_rmtree(path, **kw)))
    seen_roots = []
    original = native_episode.NativeToolRoundReviewExecutor._inspection_registry

    def spy(self, root, drive_root, scratch=""):
        seen_roots.append(str(drive_root))
        return original(self, root, drive_root, scratch)

    monkeypatch.setattr(native_episode.NativeToolRoundReviewExecutor, "_inspection_registry", spy)

    # Default: scratch.
    llm = _ScriptedLLM([{"content": _VERDICT}])
    NativeToolRoundReviewExecutor(_assignment(subject_repo, llm), llm=llm).execute()
    assert seen_roots[-1] in removed and "ouro-native-review-" in seen_roots[-1]

    # Opt-in: the real root is READABLE through the same tools and survives a
    # FAILED episode.
    data_root = tmp_path / "data"
    (data_root / "probe").mkdir(parents=True)  # not a task result: those live in the store, not in files
    (data_root / "probe" / "t.json").write_text('{"ok": true}', encoding="utf-8")
    llm = _ScriptedLLM([
        {"tool_calls": [_tool_call("read_file", {"path": "probe/t.json", "root": "runtime_data"}, "c1")]},
        {"content": _VERDICT},
    ])
    assignment = _assignment(subject_repo, llm)
    assignment.request.policy["native_data_root"] = str(data_root)
    NativeToolRoundReviewExecutor(assignment, llm=llm).execute()
    tool_msgs = [m for m in llm.calls[1]["messages"] if m.get("role") == "tool"]
    assert tool_msgs and '"ok": true' in tool_msgs[0]["content"]
    llm = _ScriptedLLM([{"tool_calls": ["junk"]}])
    assignment = _assignment(subject_repo, llm)
    assignment.request.policy["native_data_root"] = str(data_root)
    with pytest.raises(ReviewRouteUnavailable):
        NativeToolRoundReviewExecutor(assignment, llm=llm).execute()
    assert seen_roots[-1] == str(data_root)
    assert str(data_root) not in removed
    assert (data_root / "probe" / "t.json").read_text(encoding="utf-8") == '{"ok": true}'
    assert any("ouro-native-review-" in path for path in removed[1:])  # the scratch still went


def test_episode_fact_is_custodied_on_every_end_including_exceptions(subject_repo, tmp_path, monkeypatch):
    """Progress, deadline, budget and transport failures retain their actual cause."""
    llm = _ScriptedLLM([{"tool_calls": ["junk"]}])
    assignment = dataclasses.replace(_assignment(subject_repo, llm), custody_root=tmp_path / "malformed")
    with pytest.raises(ReviewRouteUnavailable):
        NativeToolRoundReviewExecutor(assignment, llm=llm).execute()
    fact = _episode_rows(tmp_path / "malformed")
    assert len(fact) == 1
    assert fact[0]["native_end_reason"] == "round_without_progress"
    assert fact[0]["native_rounds"] == 1 and fact[0]["slot_id"] == "t1"

    # Owner deadline exhausted mid-episode (after one paid round).
    import ouroboros.review_native_episode as native_episode

    ticks = iter([False, True])
    monkeypatch.setattr(native_episode, "owner_deadline_exhausted", lambda **_: next(ticks))
    llm = _ScriptedLLM([{"tool_calls": [_tool_call("read_file", {"path": "greeting.txt"}, "c1")]}])
    assignment = dataclasses.replace(_assignment(subject_repo, llm), custody_root=tmp_path / "deadline")
    with pytest.raises(ReviewRouteUnavailable) as exc:
        NativeToolRoundReviewExecutor(assignment, llm=llm).execute()
    assert exc.value.code == "deadline_exhausted"
    fact = _episode_rows(tmp_path / "deadline")
    assert len(fact) == 1 and fact[0]["native_end_reason"] == "deadline_exhausted"
    assert fact[0]["native_rounds"] == 1 and fact[0]["native_tool_calls"] == 1
    # The terminal round is kept on an exception end too (P1).
    assert "greeting.txt" in fact[0]["native_terminal_round"]

    # The paid ledger refusing the next send is the MONEY floor, not a transport fault.
    from ouroboros.usage_accounting import BudgetExceeded

    monkeypatch.setattr(native_episode, "owner_deadline_exhausted", lambda **_: False)

    class _BrokeLLM(_ScriptedLLM):
        def chat(self, **kwargs):
            if len(self.calls) == 1:
                self.calls.append(kwargs)
                raise BudgetExceeded("global budget exhausted")
            return super().chat(**kwargs)

    llm = _BrokeLLM([{"tool_calls": [_tool_call("read_file", {"path": "greeting.txt"}, "c1")]}])
    assignment = dataclasses.replace(_assignment(subject_repo, llm), custody_root=tmp_path / "budget")
    executor = NativeToolRoundReviewExecutor(assignment, llm=llm)
    with pytest.raises(BudgetExceeded):
        executor.execute()
    fact = _episode_rows(tmp_path / "budget")
    assert len(fact) == 1 and fact[0]["native_end_reason"] == "budget_exhausted"
    assert executor.failure_custody()["native_end_reason"] == "budget_exhausted"

    # Transport failure on the second send.
    monkeypatch.setattr(native_episode, "owner_deadline_exhausted", lambda **_: False)

    class _FailingLLM(_ScriptedLLM):
        def chat(self, **kwargs):
            if len(self.calls) == 1:
                self.calls.append(kwargs)
                raise RuntimeError("socket reset")
            return super().chat(**kwargs)

    llm = _FailingLLM([{"tool_calls": [_tool_call("read_file", {"path": "greeting.txt"}, "c1")]}])
    assignment = dataclasses.replace(_assignment(subject_repo, llm), custody_root=tmp_path / "transport")
    with pytest.raises(RuntimeError):
        NativeToolRoundReviewExecutor(assignment, llm=llm).execute()
    fact = _episode_rows(tmp_path / "transport")
    assert len(fact) == 1 and fact[0]["native_end_reason"] == "transport_error"
    assert fact[0]["native_rounds"] == 1


def test_a_dispatched_first_send_that_fails_is_still_a_round(subject_repo):
    """A send the ledger saw dispatched (its capture is positive) is a round of
    this episode even when the response never came back: the receipt keys
    stay filled so the public wire keeps the execution, unlike a proven
    zero-send refusal."""
    from ouroboros.review_execution_projection import review_executions_from_actor_usage

    class _Capture:
        state = "dispatched"
        attempt_id = "attempt-1"
        provider_status_code = None

    class _DispatchedFailureLLM(_ScriptedLLM):
        def chat(self, **kwargs):
            self.calls.append(kwargs)
            exc = RuntimeError("socket reset after dispatch")
            exc.physical_attempt_capture = _Capture()
            raise exc

    llm = _DispatchedFailureLLM([])
    executor = NativeToolRoundReviewExecutor(_assignment(subject_repo, llm), llm=llm)
    with pytest.raises(RuntimeError):
        executor.execute()
    custody = executor.failure_custody()
    assert custody["native_rounds"] == 1 and custody["native_end_reason"] == "transport_error"
    assert custody["resolved_model"] == "openai/fake-reviewer"
    assert review_executions_from_actor_usage([{"usage": custody}]) == [
        {"kind": "native", "model": "openai/fake-reviewer"},
    ]
    # A LATER dispatched failure commits the captured attempt's own wire size
    # — it differs from the send before it — as the last physical send.

    class _SecondDispatchFails(_ScriptedLLM):
        def chat(self, **kwargs):
            if self.calls:
                self.calls.append({**kwargs, "messages": copy.deepcopy(kwargs.get("messages"))})
                exc = RuntimeError("socket reset after dispatch")
                exc.physical_attempt_capture = _Capture()
                raise exc
            return super().chat(**kwargs)

    llm = _SecondDispatchFails([{"tool_calls": [_tool_call("read_file", {"path": "greeting.txt"})]}])
    executor = NativeToolRoundReviewExecutor(_assignment(subject_repo, llm), llm=llm)
    with pytest.raises(RuntimeError):
        executor.execute()
    custody = executor.failure_custody()
    wire = [len(json.dumps(c["messages"], ensure_ascii=False, default=str))
            + len(json.dumps(c["tools"], ensure_ascii=False, default=str)) for c in llm.calls]
    assert custody["native_rounds"] == 2 and custody["native_transcript_chars"] == wire[1] != wire[0]


def test_a_late_strict_paid_stamp_failure_keeps_the_dispatched_round_failure(subject_repo, caplog):
    """#1652 native copy: the send that left keeps ITS exception and capture as the cached failure
    when the strict paid stamp fails after it, so custody reads an unknown outcome rather than the
    rounds' settled one; the attempt is observed and no second episode or send follows."""
    from ouroboros.review_custody import _review_exception_projection, _ReviewAttemptHistory
    from ouroboros.review_dispatch import ReviewPaidStamp

    class _Capture:
        state = "dispatched"
        attempt_id = "attempt-1"
        provider_status_code = None

    errors, observed = [], []

    class _DispatchedFailureLLM(_ScriptedLLM):
        def chat(self, **kwargs):
            self.calls.append(kwargs)
            exc = RuntimeError("socket reset after dispatch")
            exc.physical_attempt_capture = _Capture()
            errors.append(exc)
            raise exc

    def refuse():
        raise RuntimeError("commit review paid write-ahead could not be verified")

    llm = _DispatchedFailureLLM([])
    assignment = dataclasses.replace(_assignment(subject_repo, llm), dispatch_stamp=ReviewPaidStamp(refuse, fail_closed=True))
    executor = NativeToolRoundReviewExecutor(assignment, llm=llm)
    executor.usage_observer = observed.append
    for _ in range(2):  # a repeat of the rail re-raises the cached failure, never a second episode
        with pytest.raises(RuntimeError) as raised:
            executor.execute()
        assert raised.value is errors[0]
    assert len(llm.calls) == 1 and [row["ledger_attempt_ids"] for row in observed] == [["attempt-1"]]
    assert "commit review paid write-ahead could not be verified" in caplog.text
    history = _ReviewAttemptHistory()
    history.observe(errors[0])
    custody, state, _status, operation_state, failure_code = _review_exception_projection(
        errors[0], executor.failure_custody(), history, None)
    assert (state, operation_state, failure_code) == ("dispatched", "custody_lost", "provider_outcome_unknown")
    assert custody["native_rounds"] == 1


def test_transcript_counter_includes_system_schemas_and_args(subject_repo):
    """Diagnostics include the system, schemas and exact serialized call arguments."""
    llm = _ScriptedLLM([
        {"tool_calls": [_tool_call("read_file", {"path": "greeting.txt"})]},
        {"content": _VERDICT},
    ])
    executor = NativeToolRoundReviewExecutor(_assignment(subject_repo, llm), llm=llm)
    usage = executor.execute().usage
    last = llm.calls[-1]
    messages = json.dumps(last["messages"], ensure_ascii=False, default=str)
    schemas = json.dumps(last["tools"], ensure_ascii=False, default=str)
    assert last["messages"][0]["role"] == "system" and last["tools"]
    assert any(m.get("tool_calls") for m in last["messages"])
    assert usage["native_transcript_chars"] == len(messages) + len(schemas)
    assert usage["native_transcript_chars"] > len(executor.episode_prompt)


def test_large_replayed_reasoning_is_preserved_and_does_not_veto_send(subject_repo, tmp_path, monkeypatch):
    """Canonical reasoning is replayed in full and measured without a size veto."""
    import hashlib
    from ouroboros.artifacts import read_actor_source_bytes

    monkeypatch.setenv("OUROBOROS_REVIEW_NATIVE_MAX_TRANSCRIPT_CHARS", "50000")
    reasoning = "r" * 1_000_000
    signature = "signed-thinking-" + "s" * 64_000
    details = [{"type": "reasoning.text", "text": "unchanged reasoning", "signature": signature}]
    original = {"tool_calls": [_tool_call("read_file", {"path": "greeting.txt"})],
                "reasoning_content": reasoning, "reasoning_details": details}
    digest = hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest()
    llm = _ScriptedLLM([original, {"content": _VERDICT}])
    assignment = dataclasses.replace(_assignment(subject_repo, llm), custody_root=tmp_path / "custody")
    executor = NativeToolRoundReviewExecutor(assignment, llm=llm)
    result = executor.execute()
    replayed = next(m for m in llm.calls[1]["messages"] if m.get("role") == "assistant")
    assert replayed["reasoning_content"] == reasoning and replayed["reasoning_details"] == details
    assert hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest() == digest
    assert result.raw_text == _VERDICT and result.usage["native_transcript_chars"] > 1_000_000
    assert len(llm.calls) == 2 and not llm.script
    history = json.loads(read_actor_source_bytes(assignment.custody_root, "t-native", result.usage["native_history_source"]))
    ref = history["round_sources"][0]
    raw = read_actor_source_bytes(assignment.custody_root, "t-native", ref)
    assert hashlib.sha256(raw).hexdigest() == ref["sha256"]
    retained = json.loads(raw)["messages"][0]
    assert retained["reasoning_content"] == reasoning and retained["reasoning_details"] == details


def test_uninspectable_tool_is_refused_in_episode(subject_repo):
    llm = _ScriptedLLM([
        {"tool_calls": [_tool_call("write_file", {"path": "greeting.txt", "content": "hacked"})]},
        {"content": _VERDICT},
    ])
    executor = NativeToolRoundReviewExecutor(_assignment(subject_repo, llm), llm=llm)
    executor.execute()
    round2_messages = llm.calls[1]["messages"]
    tool_msgs = [m for m in round2_messages if m.get("role") == "tool"]
    assert tool_msgs and "not available" in tool_msgs[0]["content"]
    # The subject was NOT mutated.
    assert (subject_repo / "greeting.txt").read_text(encoding="utf-8") == "hello native reviewer\n"


def test_missing_session_task_refuses_typed(subject_repo):
    llm = _ScriptedLLM([])
    with pytest.raises(ReviewRouteUnavailable) as exc:
        NativeToolRoundReviewExecutor(
            _assignment(subject_repo, llm, session_task=""), llm=llm,
        ).execute()
    assert exc.value.code == "session_task_missing"


def test_read_file_receipts_carry_the_delivered_extent(subject_repo):
    """Receipt contract EXTENSION (Ф3/R8): an executed `read_file` receipt also
    carries the extent the reviewer actually received — start_line/end_line/
    total_lines/eof from the reader's own `ctx.last_read_view` stamp, never
    parsed back from the header — while every existing field and the outcome
    vocabulary (executed | refused | error) stay as they were. A
    sub-line cursor makes the first line partial, so it is not counted; a
    non-read tool and a refused read carry no extent; a read the registry
    refuses BEFORE dispatch inherits nothing from the read before it."""
    (subject_repo / "many.txt").write_text("".join(f"row {i}\n" for i in range(1, 31)), encoding="utf-8")
    llm = _ScriptedLLM([
        {"tool_calls": [
            _tool_call("read_file", {"path": "many.txt", "start_line": 5, "max_lines": 10}, "c1"),
            _tool_call("read_file", {"path": "many.txt", "start_line": 28, "max_lines": 10}, "c2"),
            _tool_call("read_file", {"path": "many.txt", "start_line": 5, "max_lines": 10, "start_char": 3}, "c3"),
            _tool_call("read_file", {"path": "nope.txt"}, "c4"),
            _tool_call("search_code", {"query": "row"}, "c5"),
            _tool_call("write_file", {"path": "many.txt", "content": "x"}, "c6"),
            # The cursor cases the extent must get right: past the first line
            # (mid-line landing), exactly at a line start, at/past the window's
            # end (empty delivery), and a start past EOF (empty delivery).
            _tool_call("read_file", {"path": "many.txt", "start_line": 5, "max_lines": 10, "start_char": 8}, "c7"),
            _tool_call("read_file", {"path": "many.txt", "start_line": 5, "max_lines": 10, "start_char": 6}, "c8"),
            _tool_call("read_file", {"path": "many.txt", "start_line": 5, "max_lines": 2, "start_char": 12}, "c9"),
            _tool_call("read_file", {"path": "many.txt", "start_line": 100}, "c10"),
            # After a SUCCESSFUL full read, three reads the registry refuses BEFORE
            # dispatch (its binding layer: path traversal) — they never reach the
            # reader, so they must inherit nothing from the read before them.
            _tool_call("read_file", {"path": "many.txt"}, "c11"),
            _tool_call("read_file", {"path": "a/../many.txt"}, "c12"),
            _tool_call("read_file", {"path": "many.txt/../many.txt"}, "c13"),
            _tool_call("read_file", {"path": "../../../etc/passwd"}, "c14"),
        ]},
        {"content": _VERDICT},
    ])
    usage = NativeToolRoundReviewExecutor(_assignment(subject_repo, llm), llm=llm).execute().usage
    r = usage["native_tool_receipts"]
    assert [x["outcome"] for x in r] == ["executed"] * 5 + ["refused"] + ["executed"] * 8
    assert {k: r[0][k] for k in ("start_line", "end_line", "total_lines", "eof")} == {"start_line": 5, "end_line": 14, "total_lines": 30, "eof": False}
    assert {k: r[1][k] for k in ("start_line", "end_line", "eof")} == {"start_line": 28, "end_line": 30, "eof": True}
    assert r[2]["start_line"] == 6 and r[2]["end_line"] == 14  # sub-line cursor lands mid "row 5": that line is partial
    for i in (3, 4, 5):  # a NOT_FOUND read renders nothing; other tools and refusals carry no extent
        assert not any(k in r[i] for k in ("start_line", "end_line", "total_lines", "eof", "opened_path", "opened_root")), r[i]
    assert r[0]["tool"] == "read_file" and r[0]["path"] == "many.txt" and r[0]["result_chars"] > 0
    assert r[0]["opened_path"] == "many.txt"  # the path the reader actually opened rides beside the model's spelling
    assert r[0]["opened_root"] == "active_workspace" and "root" not in r[0]  # the root it used, even when the model named none
    # start_char=8 skips "row 5\n" whole and lands mid "row 6": first complete line is 7.
    assert (r[6]["start_line"], r[6]["end_line"], r[6]["eof"]) == (7, 14, False)
    # start_char=6 lands exactly at the start of "row 6": it counts.
    assert (r[7]["start_line"], r[7]["end_line"]) == (6, 14)
    # A cursor at the window's end delivers nothing: an EMPTY range, never an inverted eof=True.
    assert r[8]["end_line"] < r[8]["start_line"] and r[8]["eof"] is False and r[8]["total_lines"] == 30
    # A start past EOF: empty range, eof False, total still truthful.
    assert r[9]["end_line"] < r[9]["start_line"] and r[9]["eof"] is False and r[9]["total_lines"] == 30
    # c11 delivered the whole file; c12–c14 were refused by the registry's
    # pre-dispatch binding (the tool never ran): the refusal text goes back,
    # the outcome follows control flow, and there is NO extent — not the
    # full-file extent c11 left behind.
    assert (r[10]["start_line"], r[10]["end_line"], r[10]["eof"]) == (1, 30, True)
    tool_msgs = {m["tool_call_id"]: m["content"] for m in llm.calls[1]["messages"] if m.get("role") == "tool"}
    for i, cid in ((11, "c12"), (12, "c13"), (13, "c14")):
        assert tool_msgs[cid].startswith("⚠️ READ_FILE_ERROR") and "traversal" in tool_msgs[cid]
        assert r[i]["result_chars"] == len(tool_msgs[cid]) and r[i]["outcome"] == "executed"
        assert not any(k in r[i] for k in ("start_line", "end_line", "total_lines", "eof", "opened_path", "opened_root")), r[i]


def test_read_extent_counts_only_complete_delivered_lines_from_the_stamp(subject_repo):
    """When this episode's result bound cuts the body, the extent credits ONLY
    the complete lines whose end lies inside the delivered prefix — from the
    renderer's stamped `line_ends` (ONE line definition, `str.splitlines`,
    shared by the stamp and this cut; never by parsing the header back or
    recounting newlines); the stamp carries `opened_path` (what the reader
    opened) onto the receipt; a stamp missing any fact records NO extent
    (coverage then reads `unobserved`). The binding to one call is structural
    (reset on entry, cleared before every dispatch) — no spelling comparison."""
    from types import SimpleNamespace

    from ouroboros.tools.core import _render_line_slice

    def stamped(extent, opened="f", root="active_workspace"):
        return SimpleNamespace(last_read_view={"target": "/x/" + opened, "opened_path": opened, "opened_root": root, **extent})

    content = "".join(f"line {i}\n" for i in range(1, 21))
    executor = NativeToolRoundReviewExecutor(_assignment(subject_repo, None), llm=None)
    # Cursor at 3 lands mid "line 3" (window 3..12): first complete line is 4.
    extent: dict = {}
    full = _render_line_slice("f", content, max_lines=10, start_line=3, start_char=3, extent=extent)
    assert full.count("\n", 0, extent["body_start"]) == 1 and full[extent["body_start"] - 1] == "\n"  # one header line
    assert extent["first_line"] == 4 and extent["partial_head"] is True and extent["end_line"] == 12
    assert len(extent["line_ends"]) == 9 and extent["line_ends"] == tuple(sorted(extent["line_ends"]))
    executor._inspection_ctx = stamped(extent)
    whole = {"start_line": 4, "end_line": 12, "total_lines": 20, "eof": False, "opened_path": "f", "opened_root": "active_workspace"}
    assert executor._read_extent(full, len(full)) == whole
    # The opened path and root are the reader's, whatever the model spelled — they ride the extent.
    executor._inspection_ctx = stamped(extent, opened="dir/f", root="system_repo")
    assert {k: executor._read_extent(full, len(full))[k] for k in ("opened_path", "opened_root")} == {"opened_path": "dir/f", "opened_root": "system_repo"}
    executor._inspection_ctx = stamped(extent)
    # Cut after the partial head + two complete lines + half of the next: exactly 2 lines credited.
    body = full[extent["body_start"]:]
    cut = extent["body_start"] + extent["line_ends"][1] + 3
    assert body.startswith("     3\te 3\n")
    assert executor._read_extent(full, cut) == {**whole, "end_line": 5}
    # A cut exactly at a line end credits that line; a cut inside the partial head credits nothing.
    assert executor._read_extent(full, cut - 3)["end_line"] == 5
    assert executor._read_extent(full, extent["body_start"] + 2)["end_line"] < 4
    # ONE line definition: `splitlines` separators end lines too — U+2028 (which
    # read_file does deliver; CR/CRLF never reach the renderer from read_file,
    # whose universal-newline read turns them into LF — the bare CR below is a
    # renderer-level fact only). A cursor right after "a\u2028" is a line START
    # (no partial head), and a cut after "c\r" credits two complete lines where
    # a newline recount would credit none.
    mixed = "a\u2028b\u2028c\rd\r\ne\n"
    extent = {}
    full = _render_line_slice("f", mixed, max_lines=10, start_line=1, start_char=2, extent=extent)
    assert (extent["first_line"], extent["partial_head"], extent["total_lines"]) == (2, False, 5)
    assert len(extent["line_ends"]) == 4
    executor._inspection_ctx = stamped(extent)
    assert executor._read_extent(full, extent["body_start"] + extent["line_ends"][1]) == {
        "start_line": 2, "end_line": 3, "total_lines": 5, "eof": False, "opened_path": "f", "opened_root": "active_workspace"}
    extent = {}
    _render_line_slice("f", mixed, max_lines=10, start_line=1, start_char=3, extent=extent)  # inside "b\u2028"
    assert (extent["first_line"], extent["partial_head"], len(extent["line_ends"])) == (3, True, 3)
    # Fail-safe: a stamp without the delivery facts, without `line_ends`, or
    # without the opened path or root records no extent.
    executor._inspection_ctx = stamped({"start_line": 3, "end_line": 12, "total_lines": 20})
    assert executor._read_extent(full, len(full)) == {}
    executor._inspection_ctx = stamped({k: v for k, v in extent.items() if k != "line_ends"})
    assert executor._read_extent(full, len(full)) == {}
    executor._inspection_ctx = SimpleNamespace(last_read_view={"target": "/x/f", "opened_root": "active_workspace", **extent})
    assert executor._read_extent(full, len(full)) == {}
    executor._inspection_ctx = SimpleNamespace(last_read_view={"target": "/x/f", "opened_path": "f", **extent})
    assert executor._read_extent(full, len(full)) == {}
    executor._inspection_ctx = SimpleNamespace(last_read_view=None)
    assert executor._read_extent(full, len(full)) == {}


def _last_read_view_sites(sources):
    """Every WRITE site of `last_read_view` in `{relative file: source}` as
    `(file, enclosing def, lineno, kind)`: `assign` for an Attribute target of
    an Assign/AnnAssign/AugAssign statement (every target of a chained
    assignment), `setattr` for a `setattr(<expr>, "last_read_view", …)` /
    `__setattr__` call, `subscript` for a `<expr>["last_read_view"] = …` store
    (`__dict__` / `vars()`). Residual porosity, disclosed (owner R45) — writes
    this scanner does NOT see: an unpacking target (`ctx.last_read_view, x =
    …`), `for` / `with` / comprehension targets, a plain-Name target (a
    class-body default `last_read_view = None` would be a declaration, not a
    write, and is skipped by design), an attribute name assembled at run time
    (`setattr(ctx, "last_" + …)`, an aliased `__setattr__`) and dict mutators
    (`ctx.__dict__.update(…)`, a `vars(ctx)` store under a non-constant key)."""
    import ast

    def enclosing(tree, lineno):
        defs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                and n.lineno <= lineno <= n.end_lineno]
        return min(defs, key=lambda n: n.end_lineno - n.lineno).name if defs else "<module>"

    sites = set()
    for rel, text in sources.items():
        try:
            tree = parse(text)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            targets = (node.targets if isinstance(node, ast.Assign)
                       else [node.target] if isinstance(node, (ast.AnnAssign, ast.AugAssign)) else [])
            for target in targets:
                if isinstance(target, ast.Attribute) and target.attr == "last_read_view":
                    sites.add((rel, enclosing(tree, node.lineno), node.lineno, "assign"))
                elif (isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Constant)
                      and target.slice.value == "last_read_view"):
                    sites.add((rel, enclosing(tree, node.lineno), node.lineno, "subscript"))
            if isinstance(node, ast.Call):
                fn = node.func
                name = fn.id if isinstance(fn, ast.Name) else getattr(fn, "attr", "")
                if name in ("setattr", "__setattr__") and any(
                        isinstance(a, ast.Constant) and a.value == "last_read_view" for a in node.args[:2]):
                    sites.add((rel, enclosing(tree, node.lineno), node.lineno, "setattr"))
    return sites


_CORE, _EPISODE = "ouroboros/tools/core_file_tools.py", "ouroboros/review_native_episode.py"
_LAST_READ_VIEW_WRITERS = {  # exact (file, enclosing def, kind); the site COUNT is pinned at three
    (_CORE, "_stamp_read_view", "assign"),
    (_CORE, "_read_file", "assign"),
    (_EPISODE, "_execute_inspection_call", "assign"),
}
# the reader's entry reset inside _read_file, one line, with or without a trailing comment
_RESET = re.compile(r"^    ctx\.last_read_view = None(?:  #[^\n]*)?\n", re.MULTILINE)


def _assert_three_writers(sites):
    assert {(f, d, k) for f, d, _l, k in sites} == _LAST_READ_VIEW_WRITERS and len(sites) == 3, sorted(sites)


def test_last_read_view_has_exactly_three_writers():
    """Writer-set invariant behind the structural stamp binding: `last_read_view`
    is written at exactly three SITES — the reader's entry reset and its stamp
    (`tools/core_file_tools.py::_read_file` / `_stamp_read_view`) and the episode's
    clear-before-dispatch (`review_native_episode.py::_execute_inspection_call`)
    — and no `setattr` / `__setattr__` call or `__dict__` store names it
    anywhere in the runtime. Sites, not (file, def) members: a fourth
    assignment inside one of the three functions is a distinct site. The one
    negative case runs the SAME scanner on a mutated in-memory copy of the live
    source with one more reset injected into `_read_file` and proves the pin
    fails on it — the pin's own claim is tested, not assumed. What the scanner
    cannot see is listed on `_last_read_view_sites`."""
    import pathlib

    import ouroboros

    repo_root = pathlib.Path(ouroboros.__file__).resolve().parent.parent
    sources = {}
    for py in repo_root.rglob("*.py"):
        rel = py.relative_to(repo_root)
        if rel.parts[0] in ("tests", "web") or any(p.startswith((".", "venv")) or p == "node_modules" for p in rel.parts):
            continue
        try:
            sources[rel.as_posix()] = py.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
    _assert_three_writers(_last_read_view_sites(sources))
    live = {rel: sources[rel] for rel in (_CORE, _EPISODE)}  # the three sites all live in these two files
    base = _last_read_view_sites(live)
    _assert_three_writers(base)
    core = live[_CORE]
    resets = list(_RESET.finditer(core))
    assert len(resets) == 1, resets
    reset = resets[0]
    injected_at = core[:reset.start()].count("\n") + 2  # 1-based line of the injected reset
    live[_CORE] = core[:reset.end()] + "    ctx.last_read_view = None  # injected\n" + core[reset.end():]
    fourth = _last_read_view_sites(live)
    assert fourth == base | {(_CORE, "_read_file", injected_at, "assign")}
    with pytest.raises(AssertionError):
        _assert_three_writers(fourth)


class _TerminalLLM(_ScriptedLLM):
    """Replays ``(message, usage facts)`` pairs: the provider-stated terminal of each round."""

    def chat(self, **kwargs):
        self.calls.append({**kwargs, "messages": copy.deepcopy(kwargs.get("messages"))})
        message, facts = self.script.pop(0)
        return message, {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.0, **facts}


_COMMENTARY = {"response_finish_reason": "commentary", "response_status": "completed"}


def test_commentary_continues_the_same_episode_to_its_verdict(subject_repo):
    llm = _TerminalLLM([({"content": "Reading the subject first."}, _COMMENTARY),
                        ({"content": "Still checking."}, _COMMENTARY),
                        ({"content": _VERDICT}, {"response_finish_reason": "stop", "response_status": "completed"})])
    result = NativeToolRoundReviewExecutor(_assignment(subject_repo, llm), llm=llm).execute()
    assert result.raw_text == _VERDICT and len(llm.calls) == 3
    sent = [row.get("content") for row in llm.calls[2]["messages"] if row.get("role") == "assistant"]
    assert sent[-2:] == ["Reading the subject first.", "Still checking."]


@pytest.mark.parametrize("reason", ["content_filter", "max_messages", "steered", None])
def test_an_unsuitable_incomplete_terminal_is_never_a_verdict(subject_repo, reason):
    llm = _TerminalLLM([({"content": _VERDICT, "tool_calls": [_tool_call("read_file", {"path": "greeting.txt"})]},
                         {"response_finish_reason": reason, "response_status": "incomplete"})])
    with pytest.raises(ReviewRouteUnavailable) as exc:
        NativeToolRoundReviewExecutor(_assignment(subject_repo, llm), llm=llm).execute()
    assert exc.value.code == "native_round_unusable" and len(llm.calls) == 1


def test_a_completed_refusal_after_commentary_is_never_a_verdict(subject_repo):
    llm = _TerminalLLM([({"content": "Reading the subject first."}, _COMMENTARY),
                        ({"content": _VERDICT, "refusal": "I can't help with that request."},
                         {"response_finish_reason": "refusal", "response_status": "completed"})])
    with pytest.raises(ReviewRouteUnavailable) as exc:
        NativeToolRoundReviewExecutor(_assignment(subject_repo, llm), llm=llm).execute()
    assert exc.value.code == "native_round_unusable" and len(llm.calls) == 2


_CUT = {"response_finish_reason": "max_output_tokens", "response_status": "incomplete"}


def test_an_output_cut_the_provider_left_unfinished_is_never_a_verdict(subject_repo):
    """Main recovers a Responses reply cut at its output limit; a review has no such recovery, so the cut fails
    closed with no verdict even when its text already parses as one, and the episode sends nothing more."""
    llm = _TerminalLLM([({"content": _VERDICT}, _CUT)])
    with pytest.raises(ReviewRouteUnavailable) as exc:
        NativeToolRoundReviewExecutor(_assignment(subject_repo, llm), llm=llm).execute()
    assert exc.value.code == "native_round_unfinished" and len(llm.calls) == 1


def test_a_chat_shaped_output_limit_reply_keeps_its_existing_reading(subject_repo):
    """Negative control: a lane without a terminal status (every Chat-shaped one) is read by its finish alone, as
    before; only the provider-stated ``incomplete`` terminal is held back from becoming a verdict."""
    llm = _TerminalLLM([({"content": _VERDICT}, {"response_finish_reason": "length"})])
    result = NativeToolRoundReviewExecutor(_assignment(subject_repo, llm), llm=llm).execute()
    assert result.raw_text == _VERDICT and len(llm.calls) == 1


_TOOLS_DONE = {"response_finish_reason": "tool_calls", "response_status": "completed"}
_DRAFT = "# Draft\n\n- read greeting\n"


class _BrokeAfterScript(_TerminalLLM):
    """The paid ledger refuses the send after the scripted rounds (the episode's money bound)."""

    def chat(self, **kwargs):
        if not self.script:
            from ouroboros.usage_accounting import BudgetExceeded

            self.calls.append(kwargs)
            raise BudgetExceeded("root budget exhausted")
        return super().chat(**kwargs)


def _report(subject_repo, tmp_path, llm, name):
    assignment = dataclasses.replace(_assignment(subject_repo, llm), custody_root=tmp_path / name)
    assignment.request.surface = "deep_self_review"  # a report: an exhausted episode may deliver its draft
    return NativeToolRoundReviewExecutor(assignment, llm=llm)


def test_a_report_without_a_usable_draft_ends_an_unusable_terminal_with_no_result(subject_repo, tmp_path):
    """Commentary is progress, not a draft: a report whose only earlier prose was commentary has nothing to
    deliver when the provider ends the next reply as a non-result, so it fails closed — the unusable reply's text
    and call are neither its product nor executed."""
    llm = _TerminalLLM([({"content": "Reading the subject first."}, _COMMENTARY),
                        ({"content": "# Report\n- all good", "tool_calls": [_tool_call("read_file", {"path": "greeting.txt"})]},
                         {"response_finish_reason": "content_filter", "response_status": "incomplete"})])
    executor = _report(subject_repo, tmp_path, llm, "no-draft")
    with pytest.raises(ReviewRouteUnavailable) as exc:
        executor.execute()
    assert exc.value.code == "native_round_unusable" and len(llm.calls) == 2
    [row] = _episode_rows(tmp_path / "no-draft")
    assert (row["native_end_reason"], row["native_tool_calls"]) == ("unusable_answer", 0) and "native_incomplete" not in row
    assert json.loads(row["native_terminal_round"])["messages"][0]["content"] == "# Report\n- all good"  # kept as evidence


def test_a_report_keeps_its_usable_draft_marked_incomplete_after_an_unusable_terminal(subject_repo, tmp_path):
    """A usable earlier round's prose stays the report's draft through later commentary; the unusable terminal
    ends the episode (its call never runs) and the draft is delivered marked incomplete for that reason — never
    as a finished report, never as a verdict."""
    llm = _TerminalLLM([({"content": _DRAFT, "tool_calls": [_tool_call("read_file", {"path": "greeting.txt"}, "c1")]},
                         _TOOLS_DONE),
                        ({"content": "Checking one more file."}, _COMMENTARY),
                        ({"content": _VERDICT, "tool_calls": [_tool_call("read_file", {"path": "greeting.txt"}, "c2")]},
                         {"response_finish_reason": "max_messages", "response_status": "incomplete"})])
    result = _report(subject_repo, tmp_path, llm, "draft").execute()
    assert result.raw_text == _DRAFT and len(llm.calls) == 3
    assert (result.usage["native_incomplete"], result.usage["native_end_reason"]) == ("unusable_answer", "unusable_answer")
    assert result.message["native_incomplete"] == "unusable_answer" and result.usage["verdict_method"] == "report"
    assert result.usage["native_tool_calls"] == 1  # round one's read; the unusable round's call never ran
    [row] = _episode_rows(tmp_path / "draft")
    assert row["native_incomplete"] == "unusable_answer"


def test_a_report_keeps_its_usable_draft_marked_incomplete_after_an_unfinished_cut(subject_repo, tmp_path):
    """An output cut never replaces the draft: the earlier usable draft is delivered marked incomplete for it."""
    llm = _TerminalLLM([({"content": _DRAFT, "tool_calls": [_tool_call("read_file", {"path": "greeting.txt"}, "c1")]},
                         _TOOLS_DONE),
                        ({"content": "# Report\n- all good, but the reply was cut"}, _CUT)])
    result = _report(subject_repo, tmp_path, llm, "cut").execute()
    assert result.raw_text == _DRAFT and len(llm.calls) == 2
    assert result.usage["native_incomplete"] == result.usage["native_end_reason"] == "unfinished_answer"


def test_a_commentary_only_report_reaching_its_bound_has_no_draft_but_a_usable_one_survives(subject_repo, tmp_path):
    """Commentary rounds continue the same episode until its own bound (here the ledger refusing the next send).
    Without a usable round there is no draft and the bound's own error stands; with one, that draft is delivered
    marked incomplete for the bound — the commentary never becomes the product either way."""
    from ouroboros.usage_accounting import BudgetExceeded

    llm = _BrokeAfterScript([({"content": "Reading."}, _COMMENTARY), ({"content": "Still reading."}, _COMMENTARY)])
    executor = _report(subject_repo, tmp_path, llm, "commentary-only")
    with pytest.raises(BudgetExceeded):
        executor.execute()
    assert len(llm.calls) == 3
    [row] = _episode_rows(tmp_path / "commentary-only")
    assert (row["native_end_reason"], row["native_tool_calls"]) == ("budget_exhausted", 0) and "native_incomplete" not in row

    llm = _BrokeAfterScript([({"content": _DRAFT, "tool_calls": [_tool_call("read_file", {"path": "greeting.txt"}, "c1")]},
                              _TOOLS_DONE),
                             ({"content": "Reading."}, _COMMENTARY), ({"content": "Still reading."}, _COMMENTARY)])
    result = _report(subject_repo, tmp_path, llm, "draft-then-commentary").execute()
    assert result.raw_text == _DRAFT and len(llm.calls) == 4
    assert (result.usage["native_incomplete"], result.usage["native_end_reason"]) == ("budget_exhausted", "budget_exhausted")
    assert result.usage["native_tool_calls"] == 1


def test_an_answer_names_only_the_model_its_own_reply_named(subject_repo, tmp_path):
    """The episode's answer is identified by the reply that wrote it: an earlier round's name never reaches a final
    reply that names none, the accounting target (``resolved_model``) and the row's label never stand in for it, and
    a report's draft keeps the name of the round that wrote the draft."""
    early = {**_TOOLS_DONE, "reported_model": "served/early"}
    done = {"response_finish_reason": "stop", "response_status": "completed", "resolved_model": "openai::fake-reviewer"}
    unnamed = _TerminalLLM([({"tool_calls": [_tool_call("read_file", {"path": "greeting.txt"})]}, early),
                            ({"content": _VERDICT}, done)])
    usage = NativeToolRoundReviewExecutor(_assignment(subject_repo, unnamed), llm=unnamed).execute().usage
    assert (usage["reported_model"], usage["resolved_model"]) == ("", "openai::fake-reviewer")
    named = _TerminalLLM([({"tool_calls": [_tool_call("read_file", {"path": "greeting.txt"})]}, early),
                          ({"content": _VERDICT}, {**done, "reported_model": "served/final"})])
    assert NativeToolRoundReviewExecutor(_assignment(subject_repo, named), llm=named).execute().usage[
        "reported_model"] == "served/final"
    drafted = _TerminalLLM([({"content": _DRAFT, "tool_calls": [_tool_call("read_file", {"path": "greeting.txt"}, "c1")]},
                             {**_TOOLS_DONE, "reported_model": "served/draft"}),
                            ({"content": ""}, {**done, "reported_model": "served/empty"})])
    result = _report(subject_repo, tmp_path, drafted, "named-draft").execute()
    assert result.raw_text == _DRAFT and result.usage["reported_model"] == "served/draft"


# ---------------------------------------------------------------- a verdict told in words is asked for once more

_STORY = "I read the whole change. One real problem: the greeting is said twice, and that is critical."
_FORM = '[{"item": "x", "verdict": "FAIL", "severity": "critical", "reason": "the greeting is said twice"}]'
_WEIGHTLESS = '[{"item": "x", "verdict": "FAIL", "reason": "the greeting is said twice"}]'
_AGAIN = "\n\nAsked once more for the form alone, it answered:\n\n"
_UNFINISHED = "I did not finish: one file would not open."
_READS_ON = [_tool_call("read_file", {"path": "greeting.txt"})]
_NOT_FINAL = "\n\n(This was not a final reply.)"


class _RepeatLLM(_ScriptedLLM):
    """An entry is a reply, a reply with its provider's facts, or the exception raised in its place."""

    def chat(self, **kwargs):
        entry, facts = self.script[0] if isinstance(self.script[0], tuple) else (self.script[0], {})
        self.script[0] = {} if isinstance(entry, Exception) else entry
        message, usage = super().chat(**kwargs)
        if isinstance(entry, Exception):
            raise entry
        return message, {**usage, **facts}

    def of(self, light):
        return [call for call in self.calls if (call["model_role"] == "light") is light]


def _ask_one_question(repo, llm):
    assignment = _assignment(repo, llm)
    assignment.request.policy.update(output_shape="array", parts=["change"])
    return NativeToolRoundReviewExecutor(assignment, llm=llm)


@pytest.mark.parametrize("shape", ["array", "two_part"])
def test_a_verdict_told_in_words_is_asked_for_once_in_the_same_conversation(subject_repo, shape):
    """The reviewer gives the form itself: its own vote for one more call of its own over the same beginning, and no
    Light model. What it told first stays in the record, before the form."""
    from ouroboros.tools.scope_review_contract import SCOPE_REQUIRED_ITEMS

    form = _FORM if shape == "array" else json.dumps({"change": json.loads(_FORM), "change_clean": False, "coupling": [
        {"item": item, "verdict": "PASS", "severity": "advisory", "reason": "read"} for item in SCOPE_REQUIRED_ITEMS]})
    llm = _RepeatLLM([{"content": _STORY}, {"content": form}])
    executor = _ask_one_question(subject_repo, llm)
    executor.assignment.request.policy.update(output_shape=shape, **({"parts": ["change", "coupling"]} if shape == "two_part" else {}))
    result = executor.execute()
    first, again = llm.calls
    assert again["messages"] == [*first["messages"], {"role": "assistant", "content": _STORY},
                                 {"role": "user", "content": _SAME_IN_FORM}]
    # The same model, tools and settings; only a told verdict never waits for an account's limit to come back.
    assert {**again, "messages": 0} == {**first, "messages": 0, "wait_for_resources": False}
    assert (result.raw_text, result.usage["verdict_method"], result.usage["native_rounds"]) == (form, "strict", 2)
    assert result.message["native_transcript"] == _STORY + _AGAIN + form


@pytest.mark.parametrize("second, latest", [
    ({"content": _UNFINISHED}, _UNFINISHED),
    (({"content": "[]"}, _COMMENTARY), f"[]{_NOT_FINAL}"),
    ({"content": _WEIGHTLESS}, _WEIGHTLESS),
    ({"content": ""}, ""),
    ({"tool_calls": _READS_ON}, ""),
    ({"content": "[]", "tool_calls": _READS_ON}, f"[]{_NOT_FINAL}"),
    ({"content": _UNFINISHED, "tool_calls": _READS_ON}, f"{_UNFINISHED}{_NOT_FINAL}"),
    (RuntimeError("connection reset"), ""),
    (BudgetExceeded("root budget exhausted"), ""),
    (PhysicalDispatchInterrupted("deadline"), ""),
    (ModelWaitInterrupted("execution_deadline"), ""),
    ("the seat's own window", ""),
], ids=["words", "commentary", "no weight", "nothing", "a tool", "a form and a tool", "words and a tool", "transport", "budget",
        "the task's clock in the call", "the seat's clock in the call", "the seat's clock before it"])
def test_a_repeat_without_a_vote_leaves_the_words_to_the_light_model(subject_repo, monkeypatch, second, latest):
    """A failed repeat costs no voice: the Light model reads what the reviewer told, as it did before, with its latest
    words after it, so "I did not finish" is never read over. Nobody is asked a third time and no tool runs."""
    import ouroboros.review_native_episode as native_episode

    spent = isinstance(second, str)
    llm = _RepeatLLM([{"content": _STORY}, *([] if spent else [second]), {"content": _FORM}])
    executor = _ask_one_question(subject_repo, llm)
    if spent:
        executor._logical_deadline_monotonic = 5.0
        monkeypatch.setattr(native_episode, "monotonic_now", lambda: 10.0 if llm.calls else 0.0)
    result = executor.execute()
    [light], told = llm.of(True), _STORY + (_AGAIN + latest if latest else "")
    assert (len(llm.of(False)), result.usage["native_tool_calls"]) == (1 if spent else 2, 0)
    assert light["messages"][0]["content"].endswith(f"\n{told}\n") and result.message["native_transcript"] == told
    assert (result.raw_text, result.usage["verdict_method"]) == (_FORM, "light_model_extraction")


@pytest.mark.parametrize("part", ["change", "coupling"])
def test_a_two_part_form_whose_finding_has_no_weight_is_no_vote_though_its_other_part_counts(subject_repo, part):
    from ouroboros.tools.scope_review_contract import SCOPE_REQUIRED_ITEMS

    answered = [{"item": item, "verdict": "PASS", "severity": "advisory", "reason": "read"} for item in SCOPE_REQUIRED_ITEMS]
    form = json.dumps({"change": json.loads(_WEIGHTLESS), "change_clean": False, "coupling": answered} if part == "change" else {
        "change": [], "change_clean": True, "coupling": [{**answered[0], "verdict": "FAIL", "severity": ""}, *answered[1:]]})
    llm = _RepeatLLM([{"content": _STORY}, {"content": form}, {"content": _FORM}])
    result = NativeToolRoundReviewExecutor(_assignment(subject_repo, llm), llm=llm).execute()
    assert len(llm.of(True)) == 1 and result.usage["verdict_method"] == "light_model_extraction"
    assert json.loads(result.raw_text)["change"] == json.loads(_FORM)


def test_a_form_without_the_critical_finding_it_told_is_no_pass(subject_repo):
    """The list stood among words, then the form came back empty: the Light model reads the told words, as before, and
    both answers stay in the record. A form that names something critical itself stands."""
    told = f"My review:\n\n{_FORM}\n\nPlease fix it first."
    llm = _RepeatLLM([{"content": told}, {"content": "[]"}, {"content": _FORM}])
    result = _ask_one_question(subject_repo, llm).execute()
    [light] = llm.of(True)
    assert light["messages"][0]["content"].endswith(f"\n{told}\n") and result.raw_text == _FORM
    assert result.message["native_transcript"] == f"{told}{_AGAIN}[]"
    other = _FORM.replace("the greeting is said twice", "the greeting greets nobody")
    llm = _RepeatLLM([{"content": told}, {"content": other}])
    assert _ask_one_question(subject_repo, llm).execute().raw_text == other


def test_a_stop_in_the_repeat_ends_the_episode_and_the_owners_deadline_leaves_the_words_unread(subject_repo, monkeypatch):
    import ouroboros.review_native_episode as native_episode
    from ouroboros import review_verdict_extraction

    for control in (ModelWaitInterrupted("cancelled"), PhysicalDispatchInterrupted("owner_pause")):
        llm = _RepeatLLM([{"content": _STORY}, control])
        executor = _ask_one_question(subject_repo, llm)
        with pytest.raises(type(control)):
            executor.execute()
        assert len(llm.calls) == 2 and _STORY in executor.failure_custody()["native_terminal_round"]  # no Light model after it
    llm = _RepeatLLM([{"content": _STORY}])
    for module in (native_episode, review_verdict_extraction):
        monkeypatch.setattr(module, "owner_deadline_exhausted", lambda **_: bool(llm.calls))
    result = _ask_one_question(subject_repo, llm).execute()
    assert (result.raw_text, result.usage["verdict_method"], len(llm.calls)) == (_STORY, "unparsed", 1)


@pytest.mark.parametrize("shape, answer", [
    ("report", _STORY), ("plan_reply", _STORY), ("array", "[]"), ("array", f"```json\n{_FORM}\n```"), ("array", _WEIGHTLESS),
    ("two_part", '{"change": [], "change_clean": true, "coupling": []}')])
def test_an_answer_already_in_its_form_or_no_verdict_is_asked_for_once_only(subject_repo, shape, answer):
    llm = _ScriptedLLM([{"content": answer}])
    assignment = _assignment(subject_repo, llm)
    assignment.request.policy["output_shape"] = shape
    result = NativeToolRoundReviewExecutor(assignment, llm=llm).execute()
    assert len(llm.calls) == 1 and result.raw_text == result.message["native_transcript"] == answer


def test_whoever_opens_the_answer_reads_the_told_verdict_and_then_the_form_that_votes(subject_repo, tmp_path):
    """Through the coordinator, live and when the saved receipt is read again: the vote is the reviewer's own, so
    nothing says the Light model read it, and its first words stand before it."""
    from ouroboros.review_execution_projection import seat_marks
    from ouroboros.review_operation import recover_review_producer
    from ouroboros.review_substrate import run_review_request

    llm = _RepeatLLM([{"content": _STORY}, {"content": _FORM}])
    assignment = _ask_one_question(subject_repo, llm).assignment
    [actor] = run_review_request(assignment.request, slots=[assignment.slot], drive_root=tmp_path, llm=llm).actors
    assert (actor["raw_text"], actor["outcome"]["verdict"]) == (_STORY + _AGAIN + _FORM, "FAIL")
    assert seat_marks({"status": "responded", "effective": actor["usage"]}) == {}
    again = recover_review_producer(tmp_path, assignment.request, assignment.slot, actor)
    assert (again.raw_text, again.outcome) == (actor["raw_text"], actor["outcome"])

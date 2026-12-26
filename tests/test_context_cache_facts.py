"""Previous usable provider usage survives a restart and stays separate from current fit."""
from copy import deepcopy
import json

import pytest

from ouroboros.loop_llm_call import call_llm_with_retry
from ouroboros.loop_messages import append_context_facts
from tests._main_loop import call as tool_call, main_loop  # noqa: F401
from tests.test_loop_compaction import _ctx


@pytest.mark.parametrize("metrics, expected", [
    ({"prompt_tokens": 1000, "cached_tokens": 750, "cache_write_tokens": 250}, "750/1,000 tokens (75.0%)"),
    ({"prompt_tokens": 1000, "cached_tokens": 0, "cache_write_tokens": 1000}, "0/1,000 tokens (0.0%)"),
    ({"prompt_tokens": 1000}, "unknown"),
])
def test_usable_call_then_cold_next_route_facts(tmp_path, metrics, expected):
    class Provider:
        def chat(self, **_kwargs):
            return {"content": "usable"}, {**metrics, "completion_tokens": 2, "cost": 0,
                "provider": "openrouter", "resolved_model": "served-old-model"}

    usage = {}
    reply, _ = call_llm_with_retry(Provider(), [{"role": "user", "content": "task"}],
        "requested-model", None, "medium", 1, tmp_path / "logs", "cache-facts", 1, None,
        usage, "task", False)
    assert reply == {"content": "usable"}
    recorded = usage["_last_round_cache_usage"]
    assert recorded["model"] == "served-old-model"
    assert recorded["provider"] == "openrouter"
    assert recorded["cached_tokens"] == metrics.get("cached_tokens")
    # The normal continuation carrier serializes accumulated_usage. Unknown stays
    # null, and a different next route must not relabel the old response's facts.
    context = _ctx(tmp_path)
    context.context_fit_plan = None
    context.active_model = "different-next-model"
    context.round_idx = 2
    context.accumulated_usage.update(json.loads(json.dumps(usage)))
    before = deepcopy(context.messages)
    assert append_context_facts(context)
    assert context.messages[:-1] == before
    line = context.messages[-1]["content"]
    assert f"previous usable input cache {expected}" in line
    assert "[round 1, openrouter, served-old-model]" in line
    assert "model different-next-model" in line
    write = metrics.get("cache_write_tokens")
    assert (f"write {write:,} tokens" if write is not None else "write unknown") in line
    assert not append_context_facts(context)


def test_provider_refusal_keeps_previous_usable_cache_facts(tmp_path):
    class Refusal:
        def chat(self, **_kwargs):
            return {"content": ""}, {"provider_error": True, "provider_error_kind": "context_overflow",
                "provider_error_permanent": True, "prompt_tokens": 9, "cached_tokens": 1,
                "cost": 0, "provider": "openrouter"}

    previous = {"round": 1, "model": "earlier", "provider": "openai", "prompt_tokens": 100,
                "cached_tokens": 80, "cache_write_tokens": None}
    usage = {"_last_round_cache_usage": deepcopy(previous)}
    reply, _ = call_llm_with_retry(Refusal(), [{"role": "user", "content": "task"}],
        "model", None, "medium", 1, tmp_path / "logs", "cache-refusal", 2, None,
        usage, "task", False)
    assert reply is None
    assert usage["_last_round_cache_usage"] == previous


def _facts_line(tmp_path, usage):
    context = _ctx(tmp_path)
    context.context_fit_plan = None
    context.active_model = "next-model"
    context.round_idx = 3
    context.accumulated_usage.update(usage)
    assert append_context_facts(context)
    return context.messages[-1]["content"]


@pytest.mark.parametrize("reported_cache, expected", [(None, "unknown"), (0, "0/1,000 tokens (0.0%)")])
def test_the_providers_own_report_outranks_a_billing_zero(tmp_path, reported_cache, expected):
    """An adapter that synthesizes a billing 0 beside an unreported cache (GigaChat) is unknown, not 0%."""
    previous = {"round": 2, "provider": "gigachat", "model": "m", "prompt_tokens": 1000, "cached_tokens": 0,
                "reported_tokens": {"prompt_tokens": 1000, "cached_tokens": reported_cache,
                                    "completion_tokens": 5, "cache_write_tokens": None}}
    assert f"previous usable input cache {expected} [round 2, gigachat, m]" in _facts_line(
        tmp_path, {"_last_round_cache_usage": previous})


@pytest.mark.parametrize("change, clause", [
    ({"kind": "rewritten", "index": 174, "sanctioned_by": "superseded_skill_snapshot"},
     "; before that request sent message 174 changed (superseded_skill_snapshot)"),
    ({"kind": "rewritten", "index": 9, "sanctioned_by": None},
     "; before that request sent message 9 changed (origin not recorded)"),
    ({"kind": "shrunk", "index": 10, "sanctioned_by": "compaction", "previous_messages": 10, "current_messages": 4},
     "; before that request sent history shrank from 10 to 4 messages (compaction)"),
])
def test_a_change_of_sent_history_is_named_beside_the_cache_it_preceded(tmp_path, change, clause):
    previous = {"round": 2, "provider": "claudexor", "model": "codex", "prompt_tokens": 682_741,
                "cached_tokens": 438_912, "cache_write_tokens": 0}
    line = _facts_line(tmp_path, {"_last_round_cache_usage": previous, "_recent_prefix_breaks": [{**change, "round": 2}]})
    assert "previous usable input cache 438,912/682,741 tokens (64.3%) [round 2, claudexor, codex]; write 0 tokens" + clause in line


def test_the_cause_survives_the_next_rounds_own_change(tmp_path):
    """Signed-reasoning routes count this round's change before the facts line names the previous one.

    #2076 changed sent history before every request; one remembered change would always
    be the current round's, and the clause about the previous request would never print."""
    from ouroboros.transcript_prefix import count_history_change

    usage = {"_last_round_cache_usage": {"round": 2, "provider": "anthropic", "model": "m", "prompt_tokens": 1000,
                                         "cached_tokens": 40, "cache_write_tokens": 960}}
    for round_idx, index in ((1, 5), (2, 7), (2, 3), (3, 8)):
        count_history_change(usage, {"round": round_idx, "index": index, "kind": "rewritten",
                                     "sanctioned_by": "superseded_skill_snapshot"})
    assert usage["prompt_prefix_breaks"] == 4
    assert [(item["round"], item["index"]) for item in usage["_recent_prefix_breaks"]] == [(2, 7), (3, 8)]
    assert "; before that request sent message 7 changed (superseded_skill_snapshot)" in _facts_line(tmp_path, usage)


def test_no_clause_without_a_change_before_that_request(tmp_path):
    previous = {"round": 2, "provider": "claudexor", "model": "codex", "prompt_tokens": 1000,
                "cached_tokens": 997, "cache_write_tokens": 0}
    earlier = {"round": 1, "kind": "rewritten", "index": 3, "sanctioned_by": "compaction"}
    later = {"round": 3, "kind": "rewritten", "index": 4, "sanctioned_by": "compaction"}
    for usage in ({"_last_round_cache_usage": previous},
                  {"_last_round_cache_usage": previous, "_recent_prefix_breaks": [earlier, later]}):
        line = _facts_line(tmp_path, usage)
        assert "write 0 tokens |" in line and "before that request" not in line


@pytest.mark.parametrize("call, money", [
    ({"provider": "openrouter", "cost": 0.2154924, "cost_final": True}, "; write 4,625 tokens; cost $0.2155 reported |"),
    ({"provider": "openrouter", "cost": 0.2154924, "cost_final": False}, "; write 4,625 tokens; cost $0.2155 estimated |"),
    # An estimated zero (nothing to price it by) is no proven zero: unknown.
    ({"provider": "openrouter", "cost": 0.0, "cost_final": False}, "; write 4,625 tokens; cost unknown (not in known spend) |"),
    # A proven zero is a number; a charge below the printed precision is never that zero.
    ({"provider": "openrouter", "cost": 0.0, "cost_final": True}, "; write 4,625 tokens; cost $0.0000 reported |"),
    ({"provider": "openrouter", "cost": 0.00003, "cost_final": True}, "; write 4,625 tokens; cost <$0.0001 reported |"),
    # The subscription engine's own cash, when it states one, is a number like any other.
    ({"provider": "claudexor", "cost": 0.5, "cost_final": True}, "; write 4,625 tokens; cost $0.5000 reported |"),
    # An API call without a price: unknown is said, and why the money facts beside it do not move.
    ({"provider": "openai"}, "; write 4,625 tokens; cost unknown (not in known spend) |"),
    # The subscription engine and the local lane state no cash: nothing is said, never "unknown" or a zero.
    ({"provider": "claudexor", "billing": "unknown"}, "; write 4,625 tokens |"),
    ({"provider": "local", "cost": 0.0, "cost_final": True}, "; write 4,625 tokens |"),
])
def test_the_previous_calls_own_money_stands_beside_its_cache(tmp_path, call, money):
    previous = {"round": 2, "model": "m", "prompt_tokens": 567_946, "cached_tokens": 562_502,
                "cache_write_tokens": 4_625, **call}
    line = _facts_line(tmp_path, {"_last_round_cache_usage": previous})
    assert f"[round 2, {call['provider']}, m]{money}" in line
    assert "tariff" not in line and "$0.00 " not in line


@pytest.mark.parametrize("applied, bracket", [
    ("1h", "[round 2, anthropic, m, cache TTL 1h]"), ("5m", "[round 2, anthropic, m, cache TTL 5m]"),
    # A bare marker names no tier and an unmarked send none at all: the bracket stays as it was.
    ("default", "[round 2, anthropic, m]"), ("", "[round 2, anthropic, m]"),
])
def test_only_a_stamped_cache_ttl_is_named(tmp_path, applied, bracket):
    previous = {"round": 2, "provider": "anthropic", "model": "m", "prompt_tokens": 1000, "cached_tokens": 900,
                "cache_write_tokens": 100, "cost": 0.01, "cost_final": True}
    line = _facts_line(tmp_path, {"_last_round_cache_usage": previous, "_last_prompt_cache_ttl": applied})
    assert bracket in line and ("cache TTL" in line) == (applied in ("1h", "5m"))
    assert "expire" not in line and "cold" not in line  # the fact, no forecast


def test_the_round_facts_keep_a_recorded_ttl_without_inventing_response_age(tmp_path):
    line = _facts_line(tmp_path, {"_last_prompt_cache_ttl": "5m"})
    assert "previous usable input cache unknown; last recorded request cache TTL 5m" in line
    assert "last response" not in line and "expire" not in line


def _sent(reply, sends=1):
    """A scripted ``reply`` whose call makes ``sends`` physical sends, each published before it goes, as the ledger does."""
    from ouroboros.physical_attempt_context import dispatched
    from ouroboros.usage_accounting import PhysicalAttemptCapture

    def answer(_request=None):
        for _ in range(sends):
            dispatched(PhysicalAttemptCapture("send", "m", "openai", "dispatched", "canonical_json_v1"))
        if isinstance(reply, Exception):
            raise reply
        return deepcopy(reply)

    return answer


def _answered_round(tmp_path, usage, round_idx, wire=None, sends=1, **counts):
    """One answered round through the real loop call; its own usage carries ``wire`` as ``request_wire``."""
    class Provider:
        def chat(self, **_kwargs):
            return _sent({"content": "usable"}, sends)(), {
                "prompt_tokens": 1000, "cached_tokens": 900, "cache_write_tokens": 100, "completion_tokens": 2, "cost": 0,
                "provider": "openrouter", "resolved_model": "m", **({"request_wire": wire} if wire else {}), **counts}

    reply, _ = call_llm_with_retry(Provider(), [{"role": "user", "content": "task"}], "m", None, "high", 1,
                                   tmp_path / "logs", "effort-facts", round_idx, None, usage, "task", False)
    assert reply == {"content": "usable"}


@pytest.mark.parametrize("wire, clause", [
    ({"requested_effort": "high", "applied_effort": "medium"}, "; effort asked high, sent medium |"),
    # What the attempt was first asked at: the pair can differ on the first attempt too, where the route's provider
    # scale maps xhigh to high, and a later candidate of it may request lower still.
    ({"original_requested_effort": "xhigh", "requested_effort": "high", "applied_effort": "medium"},
     "; effort asked xhigh, sent medium |"),
    ({"original_requested_effort": "xhigh", "requested_effort": "high", "applied_effort": "high"},
     "; effort asked xhigh, sent high |"),
    ({"requested_effort": "high", "applied_effort": "provider_default"}, "; effort asked high, sent without the field |"),
    ({"requested_effort": "high", "applied_effort": "high"}, None),
    (None, None),
])
def test_the_previous_call_names_the_effort_it_was_asked_and_sent_at(tmp_path, wire, clause):
    """Only the two values and only when they differ: a learned rule, a raised floor and a dialect repair
    all reach here, so no cause is named; equal efforts or no record say nothing."""
    usage = {}
    _answered_round(tmp_path, usage, 1, wire)
    line = _facts_line(tmp_path, json.loads(json.dumps(usage)))
    assert "[round 1, openrouter, m]" in line
    assert (clause in line) if clause else ("effort asked" not in line)


def test_an_earlier_calls_wire_record_never_speaks_for_the_next_call(tmp_path):
    usage = {}
    _answered_round(tmp_path, usage, 1, {"requested_effort": "high", "applied_effort": "medium"})
    assert "; effort asked high, sent medium |" in _facts_line(tmp_path, json.loads(json.dumps(usage)))
    _answered_round(tmp_path, usage, 2)  # its own usage has no wire record
    assert usage["request_wire"]["applied_effort"] == "medium"  # while the aggregate still holds round 1's
    line = _facts_line(tmp_path, json.loads(json.dumps(usage)))
    assert "[round 2, openrouter, m]" in line and "effort asked" not in line


@pytest.mark.parametrize(("input_sources", "kind", "target"), [
    ("shared", "api_model", "openai/gpt-fixture"),
    ("declared", "agent_session", "codex=gpt-fixture"),
])
def test_context_cache_facts(tmp_path, monkeypatch, kind, target, input_sources):
    from ouroboros import config, maintenance
    from ouroboros.context import _capture_context_core
    from ouroboros.context_fit import _governance_blocks, _system_blocks
    from ouroboros.memory import Memory
    from ouroboros.subagent_history import execution_identity
    from ouroboros.subagent_metrics import publish
    from ouroboros.tools.registry import ToolRegistry
    from tests.test_available_subagents_catalog import _context_env, _row, _settings

    env = _context_env(tmp_path)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    settings = _settings(_row("worker", kind=kind, target=target, recommendation="Use for implementation."))
    # ToolRegistry may import control for the first time here. Let consumers keep
    # the real reader, which reads this fixture's document only while its path is bound.
    config.SETTINGS_PATH.write_bytes(config.serialize_settings(settings).encode("utf-8"))
    task = {"id": "task-one", "type": "task", "text": "work", "delegation_role": "subagent",
        "input_sources": input_sources, "configured_subagent": {
        "selected_subagent_id": "worker", "route": {"kind": kind, "target_id": target},
        **({"access": "workspace_write"} if kind == "agent_session" else {})}}
    registry = ToolRegistry(repo_dir=tmp_path / "repo", drive_root=tmp_path)
    from ouroboros.tools import control

    catalog = json.loads(control.load_settings(strict=True)["OUROBOROS_SUBAGENTS"])
    assert [row["subagent_id"] for row in catalog["items"]] == ["worker"]

    def capture():
        core = _capture_context_core(env, Memory(drive_root=tmp_path), task, None, None)
        return core, _system_blocks(core, _governance_blocks(env, core, mode="max"), "", "", mode="max"), json.dumps(registry.schemas(), sort_keys=True)

    before, before_blocks, before_tools = capture()
    publish(tmp_path, {"row_id": "worker", "row_identity": execution_identity(task["configured_subagent"]),
        "purpose": "execution", "producer_id": "fixture", "task_id": "task-one", "dispatched": True,
        "terminal": False, "answer_received": None, "usable_verdict": None})
    pending, _, _ = capture()
    assert '"stream":"pending"' in pending.dynamic_text
    assert maintenance.run_job(tmp_path, "subagent_metrics")["state"] == "done"
    after, after_blocks, after_tools = capture()
    assert after.semi_stable_text.encode() == before.semi_stable_text.encode()
    assert json.dumps(after_blocks[:-1], sort_keys=True).encode() == json.dumps(before_blocks[:-1], sort_keys=True).encode()
    assert after_tools.encode() == before_tools.encode()
    assert "Subagent measurements" not in before.dynamic_text
    assert '"pending":1' in after.dynamic_text
    assert "Subagent measurements" not in after.semi_stable_text
    assert "Subagent measurements" in after_blocks[-1]["text"]

    other_task = {**task, "input_sources": "shared" if input_sources == "declared" else "declared"}
    other = _capture_context_core(env, Memory(drive_root=tmp_path), other_task, None, None)
    markers = ("schedule_subagent on an Agent-session row", "Subagent measurements")
    facts = lambda core: [line for line in core.dynamic_text.splitlines() if line.startswith(markers)]
    assert facts(after) == facts(other)
    assert len(facts(after)) == (2 if kind == "agent_session" else 1)


def test_history_changes_carry_what_the_request_after_them_read_uncached(tmp_path):
    """C2 S3 (06.11.2026): the facts name this task's changes by origin with the provider's uncached input of the
    request that first carried each: the only send since the last request read, answered with both counts. Any other
    change stays counted and unmeasured, never estimated."""
    from types import SimpleNamespace

    from ouroboros import loop
    from ouroboros.transcript_prefix import rewrite_tally_fact, sanction_rewrite
    from tests.test_reasoning_binding import TOOLS, history

    messages, usage, slot = history(), {}, SimpleNamespace(task_id="effort-facts", drive_root=tmp_path)

    def told(round_idx, folded, **answer):
        if folded:
            sanction_rewrite(slot, "compaction")
            messages[1]["content"] = f"The task, folded before round {round_idx}."
        _answered_round(tmp_path, usage, round_idx, **answer)
        loop._record_transcript_prefix(slot, messages, round_idx, usage, None, slot.task_id, tmp_path / "logs", TOOLS)
        return rewrite_tally_fact(usage)

    fold, one = {"prompt_tokens": 700_000, "cached_tokens": 422_000}, "(requests carrying 1 of them read 278,000 uncached)"
    two = "(requests carrying 2 of them read 278,000 uncached)"
    assert told(1, False) == ""
    assert told(2, True, **fold) == "history changes this task: compaction 1 " + one
    assert told(3, False) == "history changes this task: compaction 1 " + one  # an ordinary answer joins nothing
    assert told(4, True, prompt_tokens=700_000, cached_tokens=700_000).endswith("compaction 2 " + two)  # zero is a count
    assert told(5, True, prompt_tokens=700_000, cached_tokens=None).endswith("compaction 3 " + two)  # unknown is not zero
    assert told(6, True, sends=2, **fold).endswith("compaction 4 " + two)  # sent again inside its own call
    del usage["_rewrite_sends"]  # recovered from the rolling checkpoint: the dead process may have sent more
    assert told(7, True, **fold).endswith("compaction 5 " + two)
    assert told(8, True, **fold).endswith("compaction 6 (requests carrying 3 of them read 556,000 uncached)")
    launch = {"provider": "claudexor", "prompt_tokens": 40_000, "cached_tokens": 30_000}  # the sum of its requests
    assert told(9, True, _density_input_tokens=9_000, **launch).endswith(
        "compaction 7 (requests carrying 3 of them read 556,000 uncached)")  # its first request had 9,000
    assert told(10, True, _density_input_tokens=40_000, **launch).endswith(
        "compaction 8 (requests carrying 4 of them read 566,000 uncached)")  # it held one request
    assert rewrite_tally_fact(usage) + " |" in _facts_line(tmp_path, usage)


def _read(identifier):
    return tool_call("read_file", {"path": "evidence.txt"}, identifier)


def _told_changes(request):
    """What the newest facts row of one sent request tells the model of this task's history changes."""
    from tests.test_self_focus_context import _facts

    head = "history changes this task: "
    return next((part[len(head):] for part in _facts(request["messages"]).split(" | ") if part.startswith(head)), "")


def _after_a_fold(f, *carrying, usages, sign=False):
    """The real loop over a scripted provider: a read, its fold, the sends of the round that first carries the fold
    (``carrying``; the replies among them report ``usages``), an ordinary round that reads 1,000 uncached, the answer.
    Returns what each sent request told the model of its history changes, and the task's usage."""
    from tests.test_reasoning_binding import signed

    fold = tool_call("compact_context", {"working_note": "The read is noted.", "keep_unit_ids": []}, "fold")
    rounds = [_read("read-1"), fold, *carrying, _read("read-3")]
    if sign:  # reasoning bound to the history before it: the fold's own row loses it before the next send
        rounds = [{**reply, "reasoning_details": [signed(f"thought-{n}")]} for n, reply in enumerate(rounds)]
    answer, usage, _ = f.run([reply if callable(reply) else _sent(reply) for reply in (*rounds, {"content": "done"})],
                             usages=[{}, {}, *usages, {"prompt_tokens": 701_000, "cached_tokens": 700_000}])
    assert answer == "done"
    return [_told_changes(request) for request in f.inputs], usage


@pytest.mark.parametrize("counts, sign, figure", [
    ({"prompt_tokens": 700_000, "cached_tokens": 422_000}, False, "278,000"),
    ({"prompt_tokens": 700_000, "cached_tokens": 422_000}, True, "278,000"),  # retired and counted before its send
    ({"prompt_tokens": 700_000, "cached_tokens": 0}, False, "700,000"),  # a stated zero is a count
    ({"prompt_tokens": 700_000}, False, None),  # an unreported cache stays unknown, whatever a later answer reports
], ids=["unsigned", "signed", "stated-zero", "unstated"])
def test_a_fold_is_told_with_what_its_own_request_read_uncached(main_loop, counts, sign, figure):  # noqa: F811
    """In the loop's own order a change without signed reasoning is seen once the request that carried it is answered.
    The very next facts state what that request read uncached, and no later answer replaces the figure or joins it."""
    from ouroboros.preflight_receipts import canonical_data_root
    from ouroboros.transcript_prefix import history_changes_path
    from tests.test_transcript_prefix import _prefix_breaks

    f = main_loop
    told, _ = _after_a_fold(f, _read("read-2"), usages=[counts], sign=sign)
    assert told[:2] == ["", ""] and "uncached" not in told[2]  # the request that carries the fold is not answered yet
    measured = f" (requests carrying 1 of them read {figure} uncached)" if figure else ""
    assert told[3:] == ["compaction 1" + measured] * 2
    assert [(row["round"], row["sanctioned_by"]) for row in _prefix_breaks(f.events)] == [(3, "compaction")]
    record = json.loads(history_changes_path(canonical_data_root(f.ctx)).read_text(encoding="utf-8"))
    assert {origin: row["count"] for origin, row in record["origins"].items()} == {"compaction": 1}


_NO_COUNTS = {"prompt_tokens": None, "completion_tokens": None}  # None: the answer has no such field
_OTHER_NAMES = {**_NO_COUNTS, "input_tokens": 700_000, "output_tokens": 10}


@pytest.mark.parametrize("first, repeat, share", [
    ("outage", None, None),
    ("fallback", None, None),
    ("empty", {"prompt_tokens": 700_000, "cached_tokens": 699_500}, "699,500/700,000 tokens (99.9%)"),
    ("withheld", None, None),
    ("empty", {**_OTHER_NAMES, "cached_tokens": 699_500}, "699,500/700,000 tokens (99.9%)"),
    ("empty", _NO_COUNTS, "unknown"),
    ("outage", {**_OTHER_NAMES, "cached_tokens": 422_000}, "422,000/700,000 tokens (60.3%)"),  # a real change stays told
], ids=["outage", "fallback", "empty", "withheld", "empty-other-names", "empty-no-counts", "outage-other-names"])
def test_a_fold_whose_first_send_brought_no_answer_keeps_to_its_own_round(main_loop, monkeypatch, first, repeat, share):  # noqa: F811
    """The round goes on after its first send: the same route is asked again, or a fallback answers. That send may have
    been read and cached whatever it ended in, so the answer after it is no measure of the fold. A request withheld
    before any send leaves the next one the only send. No later round's answer joins either. The accepted repeat's own
    receipt says whether the fold is told beside its share, whatever counts its answer states."""
    from types import SimpleNamespace

    import httpx

    from ouroboros import context, loop_llm_call
    from ouroboros.physical_attempt_context import LinkedRowsWithheld

    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *_a, **_kw: True)
    if first == "fallback":
        monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "openai::alternate")
        monkeypatch.setattr(context, "_context_fit_route", lambda task, **_kw: (
            {"model": task["model"], "provider": "openai"},
            SimpleNamespace(route_fp="fallback-route", status="confirmed", stale=False, window_tokens=900_000)))
    refused = httpx.HTTPStatusError("fixture refusal", request=httpx.Request("POST", "https://fixture.invalid"),
                                    response=httpx.Response(503 if first == "outage" else 400,
                                                            json={"error": {"message": "fixture refusal"}}))
    # A server names its counts alike on both replies, and the empty one read its input under those names too.
    named = _OTHER_NAMES if repeat and "input_tokens" in repeat else {"prompt_tokens": 700_000}
    f, reports = main_loop, [{**named, "cached_tokens": 422_000}]
    if repeat is not None:  # the same request again: after an empty reply, read from the cache its request wrote
        from ouroboros import llm_attempt

        prefixes, make_attempt, send = {}, llm_attempt._attempt_request, loop_llm_call._send_main_candidate

        def capture_attempt(target, payload, **kwargs):
            request = make_attempt(target, payload, **kwargs)
            if request.physical_context is not None:
                prefixes[len(f.inputs)] = request.physical_context.prefix
            return request

        def only_stated(*args, **kwargs):
            message, stated = send(*args, **kwargs)
            return message, {name: value for name, value in stated.items() if value is not None}

        monkeypatch.setattr(llm_attempt, "_attempt_request", capture_attempt)
        monkeypatch.setattr(loop_llm_call, "_send_main_candidate", only_stated)
        reports = [*reports, repeat] if first == "empty" else [repeat]  # an error reports nothing
    opening = {"empty": {"content": ""}, "withheld": _sent(LinkedRowsWithheld("withdrawn"), sends=0)}.get(first, refused)
    told, usage = _after_a_fold(f, opening, _read("read-2"), usages=reports)
    model = "openai::alternate" if first == "fallback" else "openai::test-model"
    assert [request["model"] for request in f.inputs[3:]] == [model] * 3
    measured = " (requests carrying 1 of them read 278,000 uncached)" if first == "withheld" else ""
    assert usage["prompt_prefix_breaks"] == 1 and told[4] == told[5] and told[4].endswith(" 1" + measured)
    if repeat is not None:
        from tests.test_self_focus_context import _facts

        [previous] = [part for part in _facts(f.inputs[4]["messages"]).split(" | ")
                      if part.startswith("previous usable input cache ")]
        assert previous.startswith(f"previous usable input cache {share} [round 3, openai,")
        assert told[4] == "compaction 1"
        if first == "empty":  # its request carried the fold and was read: the accepted one only extends it
            assert prefixes[3]["departs"] == "messages" and "compaction" in prefixes[3]["origins"]
            assert prefixes[4]["departs"] == "append"
            assert "before that request" not in previous
        else:  # an error answered nothing: the accepted request itself departs at the fold
            assert prefixes[4]["departs"] == "messages" and "compaction" in prefixes[4]["origins"]
            assert "; before that request sent " in previous and previous.endswith("(compaction)")


def test_a_refused_fallbacks_private_shrink_does_not_rename_the_accepted_fold(main_loop, monkeypatch):  # noqa: F811
    from types import SimpleNamespace

    import httpx

    from ouroboros import context, loop, loop_model_call
    from ouroboros.context_renewal import publish_reclaimed_transcript
    from tests.test_self_focus_context import _facts
    from tests.test_transcript_prefix import _prefix_breaks

    primary, refused, answering = "openai::test-model", "openai::too-small", "openai::roomy"
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", f"{refused},{answering}")
    monkeypatch.setattr(context, "_context_fit_route", lambda task, **_kw: (
        {"model": task["model"], "provider": "openai"}, SimpleNamespace(
            route_fp=f"fixture-{task['model']}", status="confirmed", stale=False, window_tokens=900_000)))

    def error(code, text):
        return httpx.HTTPStatusError(text, request=httpx.Request("POST", "https://fixture.invalid"),
            response=httpx.Response(400, json={"error": {"code": code, "message": text}}))

    bad = error("invalid_value", "Fixture rejected this request.")
    too_large = error("context_length_exceeded", "Your input exceeds the context window of this model.")
    standin = "Short address for the exposed body on the refused route."

    def recover(call, _capture, _cost, **_kw):
        # Fix the reclaim result at the size-recovery boundary; test the real publisher, retry, walk and observer
        # without depending on whether this synthetic body is big enough for today's reclaim selection policy.
        assert call.active_model == refused and call.accumulated_usage["_last_llm_error_kind"] == "context_overflow"
        [body] = [row for row in call.messages if row.get("tool_call_id") == "kept-read"]
        publish_reclaimed_transcript(call, [{**row, "content": standin} if row is body else row for row in call.messages],
                                     by="refusal_pass:bodies")
        fit = loop._measure_round_main_fit(call, automatic_pass_used=True)
        reply, cost = loop._dispatch_round_model(call, fit, attempt_cap=1, tell_changes=False)
        assert reply is None and call.accumulated_usage["_last_llm_error_kind"] == "bad_request"
        return reply, cost, call.active_context_mode

    monkeypatch.setattr(loop_model_call, "_recover_context_overflow", recover)
    fold = tool_call("compact_context", {"working_note": "The older read is noted.", "keep_last_n": 1}, "fold")
    f = main_loop
    answer, _, _ = f.run([_sent(reply) for reply in (
        _read("old-read"), _read("kept-read"), fold, bad, too_large, bad, _read("follow-up"), {"content": "done"},
    )])
    assert answer == "done"
    assert [sent["model"] for sent in f.inputs] == [primary] * 4 + [refused, refused, answering, answering]
    first, retry, accepted = f.inputs[4:7]

    def kept_body(request):
        return next(row["content"] for row in request["messages"] if row.get("tool_call_id") == "kept-read")

    assert kept_body(retry) == standin
    assert kept_body(accepted) == kept_body(first) != standin
    assert all(row.get("tool_call_id") != "old-read" for row in accepted["messages"])
    assert accepted["messages"][0] == f.inputs[2]["messages"][0] and accepted["tools"] == f.inputs[2]["tools"]
    [change] = [row for row in _prefix_breaks(f.events) if row["round"] == 4]
    assert change["sanctioned_by"] == "compaction"
    [previous] = [part for part in _facts(f.inputs[-1]["messages"]).split(" | ")
                  if part.startswith("previous usable input cache ")]
    assert "[round 4, openai," in previous and "(compaction)" in previous


def test_two_changes_of_one_request_take_its_count_once(tmp_path):
    """A fold counted before the send (signed reasoning) and a system view rebuilt after it went out together: the
    request first departs at the system view, so everything was read again from there. That change takes the request's
    count, and the fold stays unmeasured when the next request is answered too."""
    from ouroboros import loop
    from ouroboros.transcript_prefix import prepare_reasoning_for_send, sanction_rewrite, settle_rewrite_reread
    from tests.test_reasoning_binding import TOOLS, answered, history, turn

    messages, usage = history(), {}
    slot = answered(messages)
    settle_rewrite_reread(usage)  # as the round of that answer leaves it
    slot.task_id, slot.drive_root = "effort-facts", tmp_path
    sanction_rewrite(slot, "compaction")
    messages[1]["content"] = "The task, noted."
    assert prepare_reasoning_for_send(slot, messages, TOOLS, round_idx=2, usage=usage)
    sanction_rewrite(slot, "route_rebind", scope="system")
    messages[0]["content"] = "The system view of another route."
    for round_idx, counts in ((2, {"prompt_tokens": 700_000, "cached_tokens": 422_000}),
                              (3, {"prompt_tokens": 701_000, "cached_tokens": 700_000})):
        _answered_round(tmp_path, usage, round_idx, **counts)
        loop._record_transcript_prefix(slot, messages, round_idx, usage, None, slot.task_id, tmp_path / "logs", TOOLS)
        assert ("history changes this task: compaction 1; system view rebuilt (route_rebind) 1 "
                "(requests carrying 1 of them read 278,000 uncached) |") in _facts_line(tmp_path, usage)
        messages += turn(f"c{round_idx + 2}")


@pytest.mark.parametrize("provider, model, prompt, cached, launch, uncached", [
    pytest.param("openrouter", "google/gemini-fixture", 599_999, 300_000, {}, None, id="gateway-double-count"),
    pytest.param("gigachat", "fixture-gigachat", 15_000, 30_000, {}, None, id="cache-not-part-of-input"),
    pytest.param("openrouter", "google/gemini-fixture", 600_000, 0, {}, "600,000", id="explicit-zero-cache"),
    pytest.param("openrouter", "google/gemini-fixture", 600_000, 550_000, {}, "50,000", id="valid-pair"),
    # A Claude Code launch can hold several requests: its engine states its first one's input, or none.
    pytest.param("claudexor", "claudexor::claude=claude-opus-5-6", 40_000, 30_000, {"_density_input_tokens": 9_000},
                 None, id="launch-of-several"),
    pytest.param("claudexor", "claudexor::claude=claude-opus-5-6", 40_000, 30_000, {"_density_input_tokens": None},
                 None, id="launch-unstated"),
])
def test_a_history_change_uses_only_comparable_provider_counts(tmp_path, provider, model, prompt, cached, launch,
                                                               uncached):
    from types import SimpleNamespace

    from ouroboros import loop, transcript_prefix
    from tests.test_reasoning_binding import TOOLS, history

    messages, usage = history(), {}
    slot = SimpleNamespace(task_id="effort-facts", drive_root=tmp_path)
    _answered_round(tmp_path, usage, 1)
    loop._record_transcript_prefix(slot, messages, 1, usage, None, slot.task_id, tmp_path / "logs", TOOLS)
    transcript_prefix.sanction_rewrite(slot, "compaction")
    messages[1]["content"] = "The task, after the fold."
    _answered_round(tmp_path, usage, 2, provider=provider, resolved_model=model,
                    prompt_tokens=prompt, cached_tokens=cached, **launch)
    loop._record_transcript_prefix(slot, messages, 2, usage, None, slot.task_id, tmp_path / "logs", TOOLS)

    facts = _facts_line(tmp_path, usage)
    assert f"[round 2, {provider}, {model}]" in facts
    assert "history changes this task: compaction 1" + (
        f" (requests carrying 1 of them read {uncached} uncached)" if uncached is not None else "") + " |" in facts
    told = " summed over the launch" if launch else ""  # the share stays beside it, and says when it is a sum
    assert f"{cached:,}/{prompt:,} tokens ({100 * cached / prompt:.1f}%){told} [round 2, " in facts


@pytest.mark.parametrize("place", [3, 5, None], ids=["same_place", "later_place", "no_break"])
def test_a_change_counted_for_a_view_that_never_went_takes_no_other_requests_count(tmp_path, place):
    """A fold's retirement is counted while its request is prepared. When another view goes in its place, that view's
    own change takes the count, wherever it stands: neither the order of counting nor the place says who carried it."""
    from ouroboros import loop, transcript_prefix
    from tests.test_reasoning_binding import TOOLS, answered, history

    messages, usage = history(), {}
    slot = answered(messages)
    transcript_prefix.settle_rewrite_reread(usage)  # as the round of that answer leaves it
    slot.task_id, slot.drive_root = "effort-facts", tmp_path
    abandoned = deepcopy(messages)
    transcript_prefix.sanction_rewrite(slot, "compaction")
    abandoned[3]["content"] = "The folded result that never went."
    assert transcript_prefix.prepare_reasoning_for_send(slot, abandoned, TOOLS, round_idx=2, usage=usage)
    if place is not None:
        transcript_prefix.sanction_rewrite(slot, "image_eviction")
        messages[place]["content"] = "The result after image eviction."
        assert transcript_prefix.prepare_reasoning_for_send(slot, messages, TOOLS, round_idx=2, usage=usage)
    _answered_round(tmp_path, usage, 2, prompt_tokens=700_000, cached_tokens=422_000)
    loop._record_transcript_prefix(slot, messages, 2, usage, None, slot.task_id, tmp_path / "logs", TOOLS)
    tally = "history changes this task: compaction 1"
    previous = ("previous usable input cache 422,000/700,000 tokens (60.3%) [round 2, openrouter, m]; "
                "write 100 tokens; cost unknown (not in known spend)")
    if place is not None:
        tally += "; image_eviction 1 (requests carrying 1 of them read 278,000 uncached)"
        previous += f"; before that request sent message {place} changed (image_eviction)"
    assert transcript_prefix.rewrite_tally_fact(usage) == tally
    assert previous + " |" in _facts_line(tmp_path, usage)


def test_a_refused_routes_own_retirement_leaves_the_acting_change_counted_once(tmp_path):
    """A refused route's rebuilt system row is its own change; the acting rows' earlier one is not counted again."""
    from ouroboros import transcript_prefix as prefix
    from tests.test_reasoning_binding import TOOLS, answered, history

    messages, usage = history(), {}
    slot = answered(messages)
    slot.task_id, slot.drive_root = "effort-facts", tmp_path
    prefix.sanction_rewrite(slot, "image_eviction")
    messages[5]["content"] = "The result after image eviction."
    assert prefix.prepare_reasoning_for_send(slot, messages, TOOLS, round_idx=2, usage=usage)
    stamps, trial = prefix.view_stamps(slot), deepcopy(messages)
    prefix.sanction_rewrite(slot, "route_rebind", scope="system")
    trial[0]["content"] = "The system view of a smaller route."
    assert prefix.prepare_reasoning_for_send(slot, trial, TOOLS, round_idx=2, usage=usage)
    prefix.restore_view_stamps(slot, stamps)
    prefix.count_accepted_send(slot, messages, TOOLS, round_idx=2, usage=usage)
    assert prefix.rewrite_tally_fact(usage) == (
        "history changes this task: image_eviction 1; system view rebuilt (route_rebind) 1")
    assert usage["prompt_prefix_breaks"] == 2


def test_the_serving_account_its_move_and_the_last_response_age_are_named(tmp_path, monkeypatch):
    from ouroboros.transcript_prefix import served_account_fields

    first = {"round": 2, "provider": "claudexor", "model": "codex", "prompt_tokens": 1000, "cached_tokens": 990,
             **served_account_fields({"claudexor": {"route": {"credentialProfileId": "acct-a"}}}, {}, "claudexor", "codex")}
    moved = {"round": 3, "provider": "claudexor", "model": "codex", "prompt_tokens": 1000, "cached_tokens": 300,
             "finished_at": 1_000.0,
             **served_account_fields({"claudexor": {"route": {"credentialProfileId": "acct-b"}}}, first, "claudexor", "codex")}
    assert "[round 2, claudexor, codex, served by account acct-a]" in _facts_line(tmp_path, {"_last_round_cache_usage": first})
    monkeypatch.setattr("time.time", lambda: 1_000.0 + 7 * 60)
    line = _facts_line(tmp_path, {"_last_round_cache_usage": moved})
    assert "[round 3, claudexor, codex, served by account acct-b (moved from acct-a)]" in line
    assert "| last response 7 min ago |" in line
    other_route = served_account_fields({"claudexor": {"route": {"credentialProfileId": "acct-b"}}}, first, "claudexor", "sol")
    assert other_route == {"served_account": "acct-b", "previous_served_account": None}  # no move across models
    assert served_account_fields({}, first, "claudexor", "codex") == {}  # no engine report, no account named


def test_live_images_and_a_size_pass_rows_are_facts_of_their_round(tmp_path):
    from types import SimpleNamespace
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY
    from ouroboros.transcript_prefix import SIZE_PASS_ROWS_ATTR, observe_send, size_pass_host_rows

    context = _ctx(tmp_path)
    context.context_fit_plan = None
    context.round_idx = 3
    observe_send(context.tools._ctx, list(context.messages), round_idx=2)  # the last request
    image = {"type": "image_url", "image_url": {"url": "https://example.test/a.png"}}
    context.messages += [{"role": "tool", "tool_call_id": "t", "content": "result"},
                         {"role": "user", "content": [image, image]},
                         {"role": "user", HOST_CONTEXT_KIND_KEY: "children_reminder", "content": "x" * 400}]
    # the size pass keeps this record once it applies: the host row after the results the last request did not carry
    setattr(context.tools._ctx, SIZE_PASS_ROWS_ATTR, size_pass_host_rows(context))
    assert append_context_facts(context)
    line = context.messages[-1]["content"]
    assert "| images in view 2 (past 25 the oldest are replaced down to 10) |" in line
    assert "before this round's size pass, host rows added after the results' first show: children_reminder ~" in line
    context.context_fit_plan = SimpleNamespace(preferred_mode="low")
    context.round_idx = 4
    assert append_context_facts(context)
    assert "| images in view 2 (past 10 the oldest are replaced down to 5) |" in context.messages[-1]["content"]
    assert "size pass" not in context.messages[-1]["content"]  # a fact of its own round only

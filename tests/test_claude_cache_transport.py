"""What Claude Code is told of a repeated history, and what its engine states of its limits.

The engine is a scripted one behind the REAL gateway (``_Engine`` over ``real_engine``), so a check reads what left this
side: the bytes of an upload's PUT, the query of an operation or a catalog read. The contract is Claudexor's own:
``options.cachePrefixMessages`` (how many leading messages the next request repeats), ``options.promptCacheTtl``, and
``includeModelLimits`` with a result's ``modelLimits`` and a catalog row's ``limitsObservation``."""
from __future__ import annotations

import copy
import functools
import hashlib
import itertools
import json
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import claudexor_model_recovery as recovery
from ouroboros import claudexor_model_source as source
from ouroboros import context, remote_engines, task_pacing
from ouroboros import llm_claudexor as transport
from ouroboros.context_budget import bound_host_row
from ouroboros.context_fit import seal_task_transcript
from ouroboros.gateways import claudexor_metadata
from ouroboros.llm_capability_policy import model_catalog
from ouroboros.llm_messages import STABLE_PREFIX_BLOCKS_KEY
from ouroboros.loop_messages import CONTEXT_FACTS_HEADER, CONTEXT_FACTS_NAME
from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
from ouroboros.observability import persist_call
from ouroboros.send_clock import CLOCK_NOTE_PREFIX, CLOCK_ROW_NAME
from tests._native_model_testing import (
    CLAUDE, MODEL, _answered, _loop_tools, _turn_engine, real_engine, result, run_simulated_model_loop,
)
from tests._native_model_testing import live_wait as live_wait  # noqa: F401 - fixture
from tests._native_model_testing import main_call as main_call  # noqa: F401 - fixture
from tests._native_model_testing import setup as setup  # noqa: F401 - fixture

BOTH = PREFIX, LIFETIME = ("cachePrefixMessages", "promptCacheTtl")
LISTED = CLAUDE.partition("=")[2]
ROW = {"id": LISTED, "supportedOptions": ["reasoningEffort", *BOTH]}
CREATE, LOOKUP, CATALOG = "/v2/model-operations", "/v2/model-operations/lookup", "/v2/model-sources/:id/models"
LIMITS = {"model": "claude-opus-5-6", "contextWindow": 1_000_000, "maxOutputTokens": 64_000}
MARK = {"cache_control": {"type": "ephemeral"}}
TOOLS = [{"type": "function", "function": {"name": name, "description": name, "parameters": {
    "type": "object", "properties": {}}}} for name in ("write_file", "read_file")]
IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlE"
                                            "QVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="}}


def _declares(method, path, **query):
    return {"id": f"{method} {path}".lower(), "method": method, "path": path, "parameters": [
        {"name": name, "location": "query", "enum": list(values)} for name, values in query.items()]}


def _operations(*limits, accounts=True):
    """An engine's operation catalog; ``limits``: the operations that take ``includeModelLimits``."""
    def flag(path):
        return {"includeModelLimits": ("true", "false")} if path in limits else {}

    return [_declares("POST", CREATE, **flag(CREATE)), _declares("POST", LOOKUP, **flag(LOOKUP)),
            _declares("GET", CATALOG, **({"view": ("accounts",)} if accounts else {}), **flag(CATALOG))]


class _Again(list):
    """Answers that never run out: ``real_engine`` takes the first one of ``operations`` each time."""

    def pop(self, _at=0):
        return copy.deepcopy(self[0])


class _Engine(dict):
    """One scripted engine: ``sent`` keeps each request exactly as its PUT carried it, ``steps`` what the operations
    answer in turn, ``view`` its accounts' Claude Code catalogs (``None``: an account it has not read)."""

    def __init__(self, *accounts, operations=None, build=("7.2.0", "build-one")):
        listed = _operations(CREATE, LOOKUP, CATALOG) if operations is None else operations
        super().__init__(operations=_Again([{"operations": listed}]))
        self.sent, self.steps, self.build = [], [], build
        self.view = {"source": "claude", "partial": False, "accounts": [
            {"credentialProfileId": f"login-{at}", "availability": "available", "problem": None,
             "catalog": None if rows is None else {"source": "claude", "models": rows}}
            for at, rows in enumerate(copy.deepcopy(accounts or ([ROW],)))]}
        self.selected = self.view["accounts"][0]["catalog"] or {"source": "claude", "models": []}

    def __missing__(self, path):
        return functools.partial(self._answer, *(*path.split("/")[2:], "", "")[:3])

    def _answer(self, kind, name, step, request):
        def ref(resource, data):
            return {"resourceId": resource, "sha256": "sha256:" + hashlib.sha256(data).hexdigest(), "sizeBytes": len(data)}

        if kind == "model-sources":
            view = self.view if "view=accounts" in str(request.url) else self.selected
            return httpx.Response(view) if isinstance(view, int) else httpx.Response(200, json=view)
        if kind == "uploads" and not name:
            self.sent.append(b"")
            return httpx.Response(200, json={"uploadId": f"up-{len(self.sent) - 1}", "state": "open"})
        named = name if "-" in name else json.loads(request.content)["request"]["resourceId"]
        at = int(named.rpartition("-")[2])
        if kind == "uploads":
            if request.method == "PUT":
                self.sent[at] = request.content
            return httpx.Response(200, json={"purpose": "model", **ref(f"res-{at}", self.sent[at])}
                                  if step == "finalize" else {"uploadId": name, "state": "open"})
        answer = self.steps[at] if at < len(self.steps) else _answered()
        body = json.dumps(answer, ensure_ascii=False).encode("utf-8")
        if step == "result":
            return httpx.Response(200, content=body)
        return httpx.Response(200, json={
            "id": f"op-{at}", "state": "succeeded" if answer["outcome"] == "completed" else "failed",
            "dispatch": {"state": "response_received", "route": answer["route"]},
            "response": {"state": "acknowledged" if step == "ack" else "ready", "ref": ref(f"out-{at}", body)},
            "problem": answer["problem"]})

    @property
    def requests(self):
        return [json.loads(raw) for raw in self.sent]


@pytest.fixture
def connected(tmp_path, monkeypatch):
    """``connected(engine)``: the owned engine this process speaks to from now on; answers the paths it is asked."""
    client, homes = httpx.Client, itertools.count()

    def connect(engine):
        monkeypatch.setattr(httpx, "Client", client)  # ``real_engine`` wraps the one it finds
        connect.open, asked, _closed = real_engine(tmp_path / f"engine-{next(homes)}", monkeypatch, engine)
        for name in ("ensure_owned_gateway", "read_owned_gateway"):
            monkeypatch.setattr(transport, name, connect.open)
        monkeypatch.setattr("ouroboros.llm_capability_policy.read_owned_gateway", connect.open)
        monkeypatch.setattr(claudexor_metadata, "current_engine", lambda: engine.build)
        monkeypatch.setattr(transport, "owned_engine_version", _turn_engine)
        return asked

    monkeypatch.setattr(source, "_OFFERED", {})
    monkeypatch.delenv("OUROBOROS_PROMPT_CACHE_TTL", raising=False)
    return connect


def _prefix(raw, count):
    """The upload's own text of its first ``count`` messages, exactly as the PUT carried it."""
    text = raw.decode("utf-8")
    start = at = text.index('"messages":[') + len('"messages":[')
    for _ in range(count):
        _row, at = json.JSONDecoder().raw_decode(text, at)
        at += 1  # the comma after a row, or the end of the list
    return text[start:at - 1]


def _rounds(count):
    """What a task sends in its first ``count`` rounds, each copy as the loop shapes it: the history so far, sealed, then
    this round's facts and clock."""
    history, copies = [
        {"role": "system", STABLE_PREFIX_BLOCKS_KEY: 1, "content": [
            {"type": "text", "text": "Constitution. " * 200, **MARK}, {"type": "text", "text": "My memory now."}]},
        {"role": "user", "content": [{"type": "text", "text": "Read the files. " * 800}, IMAGE]}], []
    for at in range(count):
        if at:
            history += [
                {"role": "assistant", "content": f"Reading {at}.", "tool_calls": [{"id": f"call_{at}", "type": "function",
                 "function": {"name": "read_file", "arguments": json.dumps({"path": f"{at}.md"})}}]},
                {"role": "tool", "tool_call_id": f"call_{at}", "content": f"text of file {at}"}]
        seal_task_transcript(history)
        history += [bound_host_row(CONTEXT_FACTS_NAME, f"{CONTEXT_FACTS_HEADER} round {at}"),
                    bound_host_row(CLOCK_ROW_NAME, f"{CLOCK_NOTE_PREFIX}0{at}:00]")]
        copies.append(copy.deepcopy(history))
    return copies


@pytest.fixture
def main_rounds(main_call, connected, monkeypatch):
    """``main_rounds(engine, *replies)``: Main's own round loop on Claude Code, each round answered in turn."""
    ctx, _simulated, owner, events, _decide, _observed = main_call
    for key, value in {"OUROBOROS_CONTEXT_MODE": "max", "OUROBOROS_TASK_REVIEW_MODE": "off", "OUROBOROS_SAFETY_MODE": "off",
                       "OUROBOROS_MAX_ROUNDS": "6", "MCP_ENABLED": "false", "OUROBOROS_IMAGE_INPUT_MODE": "inline",
                       "OUROBOROS_MODEL": CLAUDE, "OUROBOROS_MODEL_FALLBACKS": ""}.items():
        monkeypatch.setenv(key, value)
    for key in ("USE_LOCAL_MAIN", "USE_LOCAL_FALLBACK", MODEL_ACCOUNTS_KEY):
        monkeypatch.delenv(key, raising=False)
    evidence = SimpleNamespace(route_fp="claude", status="confirmed", stale=False, window_tokens=900_000, source_id="claude",
                               source="advertised", credential_profile_id="claude-login", account_fingerprint="")
    monkeypatch.setattr(context, "_context_fit_route", lambda _task, **_kw: (
        {"model": CLAUDE, "provider": "claudexor"}, evidence))
    plan = replace(ctx.context_fit_plan, model=CLAUDE, route_fp="claude", model_route={
        "source": "claude", "credentialProfileId": "claude-login", "accountFingerprint": None, "model": LISTED})
    ctx.messages[:] = plan.messages_for("max")
    ctx.active_model = CLAUDE
    tools = _loop_tools(ctx, owner)
    tools._ctx.task_model_override, tools._ctx.task_metadata = CLAUDE, {"model_role": "main"}
    tools._ctx.model_wait_context = owner

    def run(engine, *replies):
        connected(engine)
        engine.steps += replies
        text, _usage, _trace = run_simulated_model_loop(ctx, tools, events, plan)
        assert len(engine.sent) == len(replies), text
        return text

    run.root, run.ctx, run.tools, run.owner, run.events, run.plan = ctx.drive_root, ctx, tools, owner, events, plan
    return run


def test_main_names_the_history_its_next_round_repeats_byte_for_byte(main_rounds):
    """The loop's own rounds: seal, this round's facts, the clock, the answer and its tool's result. Each upload names
    the rows up to the seal; the next one carries exactly those bytes again and names more of them."""
    engine = _Engine()
    for name in ("one", "two"):
        (main_rounds.root / f"{name}.md").write_text(f"{name}\n" * 4_000, encoding="utf-8")
    reads = [_answered(f"Reading {name}.", [("read_file", {"path": f"{name}.md"})]) for name in ("one", "two")]
    assert main_rounds(engine, *reads, _answered("Done.")) == "Done."
    counts = [request["options"][PREFIX] for request in engine.requests]
    assert counts == sorted(set(counts))  # further on in every round
    for before, after, count in zip(engine.sent, engine.sent[1:], counts):
        assert _prefix(before, count) == _prefix(after, count)
    for request, count, (role, said) in zip(engine.requests, counts, (("user", "go"), ("tool", "one\n"), ("tool", "two\n"))):
        closing, (*_notices, facts, clock) = request["messages"][count - 1], request["messages"][count:]
        assert closing["role"] == role and said in str(closing["content"])
        assert facts["content"].startswith(CONTEXT_FACTS_HEADER)  # what changes with every request is behind the boundary
        assert clock["content"].startswith(CLOCK_NOTE_PREFIX)
        assert request["options"][LIFETIME] == "1h"
    assert not any(b"cache_control" in raw for raw in engine.sent)


def test_a_retry_after_a_size_refusal_keeps_the_boundary_its_next_round_repeats(main_rounds):
    """Claude Code writes the retry into the cache whatever it is told, so the retry says up to where it is repeated,
    although the refusal named no limit and thus proves no room; the next round carries exactly those bytes again. The
    refusal costs the older read its body, and the newer one stays."""
    engine, names = _Engine(), ("one", "two", "three")
    for name in names:
        (main_rounds.root / f"{name}.md").write_text(f"{name}\n" * 4_000, encoding="utf-8")
    first, second, third = (_answered(f"Reading {name}.", [("read_file", {"path": f"{name}.md"})]) for name in names)
    refused = _answered(message=None, outcome="incomplete", problem={
        "code": "context_overflow", "message": "It did not fit.", "retryable": False, "context": {
            "failure": {"cause": "context_overflow", "scope": "request", "generation": "started"}}})
    assert main_rounds(engine, first, second, refused, third, _answered("Done.")) == "Done."
    too_long, retry, after = engine.requests[2:]
    count = retry["options"][PREFIX]
    assert len(engine.sent[3]) < len(engine.sent[2]) and too_long["options"][LIFETIME] == retry["options"][LIFETIME] == "1h"
    assert any(row["role"] == "tool" and "two\n" in row["content"] for row in retry["messages"][:count])
    facts, _clock = retry["messages"][count:]
    assert facts["content"].startswith(CONTEXT_FACTS_HEADER)
    assert _prefix(engine.sent[3], count) == _prefix(engine.sent[4], count)
    assert count < after["options"][PREFIX] <= count + 19


def _lost(counted, wrote, code="context_overflow", total=0, told=None, **limits):
    """The two sizes of a reply Claude Code threw away. ``total``: the input of a launch that showed more than that one
    reply; ``told``: what the engine writes beside the problem of such a launch or of a retried one, and of no other."""
    return _answered(message=None, outcome="incomplete",
                     usage={**_answered()["usage"], "input_tokens": total or counted, "output_tokens": wrote},
                     modelLimits={**LIMITS, "firstInputTokens": counted, **limits}, problem={
        "code": code, "message": "The conversation exceeds the model's context window.", "retryable": False, "context": {
            "terminalReason": "blocking_limit", **(told or {}),
            "failure": {"cause": code, "scope": "request", "generation": "started"}}})


def test_a_round_whose_whole_reply_was_lost_sends_the_same_request_again_once(main_rounds):
    """990,000 read and 3,000 written fit a million, so the request was no longer than the model takes. It goes again as it
    was, with its boundary and its account, and no old result leaves for it. A second loss in the round is answered with
    less; the next round has its own."""
    engine, names = _Engine(), ("one", "two", "three")
    for name in names:
        (main_rounds.root / f"{name}.md").write_text(f"{name}\n" * 4_000, encoding="utf-8")
    first, second, third = (_answered(f"Reading {name}.", [("read_file", {"path": f"{name}.md"})]) for name in names)
    lost = _lost(990_000, 3_000)
    assert main_rounds(engine, first, second, lost, lost, third, lost, _answered("Done.")) == "Done."
    sent, rows = engine.requests, [[row for row in request["messages"] if CLOCK_NOTE_PREFIX not in str(row["content"])]
                                   for request in engine.requests]
    for first_try, again in ((2, 3), (5, 6)):
        assert rows[first_try] == rows[again] and sent[again]["options"][PREFIX]
        assert {**sent[first_try], "messages": []} == {**sent[again], "messages": []}
    assert len(engine.sent[4]) < len(engine.sent[3]) - 10_000  # the ordinary way: an old result went
    events = [json.loads(line) for line in (main_rounds.root / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["cause"] for row in events if row["type"] == "model_operation_reissued"] == ["reply_lost"] * 2
    (failed,) = [row for row in events if row["type"] == "llm_api_error"]
    words = "its input of 990,000 tokens and the 3,000 it wrote fit the stated window of 1,000,000 together"
    assert words in failed["error"] and "exceeds" not in str(failed)
    told = failed["refused_send"]  # the sizes beside what became of the reply, once: the two that were asked again leave no row
    assert told["notes"] == [source.REPLY_LOST] and (told["provider_counts"]["input"], told["provider_counts"]["reply"]) == (990_000, 3_000)
    assert sum(source.REPLY_LOST in str(row.get("refused_send")) for row in events) == 1 and [row["type"] for row in events].count("remote_context_overflow") == 1


@pytest.mark.parametrize("lost, again", [
    pytest.param(_lost(990_000, 3_000), True, id="a whole reply"),
    pytest.param(_lost(990_000, 54_000), False, id="a reply that ran out of room"),
    pytest.param(_lost(900_000, 64_000), False, id="a reply as long as the model writes at most"),
    pytest.param(_lost(990_000, 3_000, firstInputTokens=None), False, id="an input nobody counted"),
    pytest.param(_lost(490_000, 3_000, total=990_000), False, id="two replies in one launch"),
    pytest.param(_lost(990_000, 3_000, told={"providerResponses": 1, "apiRetries": 6, "continuationRequests": 0,
                                             "lastInputTokens": 990_000}), False, id="one reply after repeated requests"),
    pytest.param(_lost(990_000, 3_000, contextWindow=None), False, id="no window beside the counts"),
    pytest.param(_lost(990_000, 3_000, model="claude-haiku-5-5"), False, id="counts of another model"),
    pytest.param(_lost(990_000, 3_000, responses=1), False, id="limits of a shape not known here"),
    pytest.param(_lost(990_000, 0), False, id="no reply at all"),
    pytest.param(_lost(990_000, 3_000, code="provider_failed"), False, id="another failure"),
])
def test_only_a_reply_that_fitted_is_asked_for_again(setup, connected, lost, again):
    engine = _Engine()
    engine.steps = [lost, lost, _answered()]
    connected(engine)
    with pytest.raises(transport.ClaudexorModelError):  # a caller without rounds is answered by the second one too
        setup[2].chat(_rounds(2)[-1], CLAUDE, tools=TOOLS)
    assert engine.sent == engine.sent[:1] * (1 + again)  # the same bytes: an answer admitted by its digest is still that one


def _causes(root, kind="model_operation_reissued"):
    lines = (root / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()
    return [row for row in map(json.loads, lines) if row["type"] == kind]


def test_a_cancelled_operation_keeps_that_outcome_whatever_reply_the_engine_still_holds(setup, main_rounds, connected):
    """Its body has the shape of a whole reply that was lost. Nothing says so, nothing is sent again for it, and no record
    calls it a refusal for size. Main asks once more as after any cancelled operation, with nothing taken out."""
    class _Cancelled(_Engine):
        def _answer(self, kind, name, step, request):
            said = super()._answer(kind, name, step, request)
            ended = kind == "model-operations" and step != "result" and said.json()["id"] == "op-0"
            return httpx.Response(200, json={**said.json(), "state": "cancelled"}) if ended else said

    direct, engine = _Cancelled(), _Cancelled()
    direct.steps = [_lost(990_000, 3_000), _answered()]
    connected(direct)
    with pytest.raises(transport.ClaudexorModelError) as raised:
        setup[2].chat(_rounds(2)[-1], CLAUDE, tools=TOOLS)
    assert (raised.value.code, raised.value.begun_reply, len(direct.sent)) == ("model_operation_cancelled", None, 1)
    assert main_rounds(engine, _lost(990_000, 3_000), _answered("Done.")) == "Done."
    (failed,) = _causes(main_rounds.root, "llm_api_error")
    assert failed["provider_code"] == "model_operation_cancelled" and "refused_send" not in failed
    assert not _causes(main_rounds.root) and not _causes(main_rounds.root, "remote_context_overflow")
    assert engine.requests[0]["messages"][:-1] == engine.requests[1]["messages"][:-1]  # but for the clock


def test_the_one_repeat_of_a_round_stays_used_across_a_pause_and_its_resume(main_rounds, connected, monkeypatch):
    """The reply is lost twice, then my human pauses. Resume enters the same round with a slot of its own, and its next loss is
    answered with less. The next round has its own repeat."""
    from ouroboros import budget_pause, loop_model_call
    from ouroboros.model_wait import ModelWaitInterrupted

    ctx, first, engine, held, lost = main_rounds.ctx, main_rounds.tools._ctx, _Engine(), {}, _lost(990_000, 3_000)
    (main_rounds.root / "one.md").write_text("one\n" * 4_000, encoding="utf-8")
    read = _answered("Reading one.", [("read_file", {"path": "one.md"})])
    engine.steps = [read, lost, lost, lost, read, lost, _answered("Done.")]
    connected(engine)
    enter, first.task_id, first.budget_drive_root = budget_pause.enter_owner_pause, "task-one", first.drive_root
    monkeypatch.setattr(budget_pause, "observe_task_runs", lambda *_a, **_k: {
        "runs": [], "observed_at": 0.0, "custody_read": "ok", "coverage_basis": "test"})  # no external work to stop
    monkeypatch.setattr(budget_pause, "_hold_control_reason", lambda _ctx: "")

    class Parked(BaseException):
        """The loop's own boundary of that Pause, with the state it saves."""

    def pauses(*_args, **_kwargs):
        budget_pause.begin_dispatch_fence("task-one")
        held["fenced"] = True
        raise ModelWaitInterrupted("owner_pause", role="main")

    def entering(limit, *args, **kwargs):
        if not held.get("fenced"):
            return enter(limit, *args, **kwargs)
        held["row"] = budget_pause._exact_continuation_row(
            limit, first, pause_id="pause-1", rail=budget_pause.RAIL_OWNER_PAUSE, scope="root", reason_text="Paused.",
            root_task_id="task-one", fault={}, local=budget_pause.local_producer_observation(first, timeout_sec=0.0))
        raise Parked

    with monkeypatch.context() as pausing:
        pausing.setattr(loop_model_call, "_recover_context_overflow", pauses)
        pausing.setattr(budget_pause, "enter_owner_pause", entering)
        with pytest.raises(Parked):
            run_simulated_model_loop(ctx, main_rounds.tools, main_rounds.events, main_rounds.plan)
    budget_pause.end_dispatch_fence("task-one")
    assert len(engine.sent) == 3 and len(_causes(main_rounds.root)) == 1

    fresh = _loop_tools(ctx, main_rounds.owner)
    for name in ("task_metadata", "task_model_override", "task_id", "budget_drive_root", "is_direct_chat", "current_task_type"):
        setattr(fresh._ctx, name, getattr(first, name))
    fresh._ctx.model_wait_context = main_rounds.owner
    grant = {"grant_id": "resume-1", "generation": 1, "paused_duration_sec": 1.0}
    budget_pause.set_budget_pause(main_rounds.root, "task-one", {
        **held["row"], "state": budget_pause.STATE_RESUME_GRANTED, "grant": grant})
    fresh._ctx.budget_pause_resume = {"pause_id": "pause-1", "pause_generation": held["row"]["pause_generation"],
                                      "grant_id": "resume-1", "grant_generation": 1, "authority": "explicit_resume"}
    text, usage, _trace = run_simulated_model_loop(ctx, fresh, main_rounds.events, main_rounds.plan)
    assert usage["budget_pause_resume"]["grant_id"] == "resume-1" and fresh._ctx.model_turn_state is not first.model_turn_state
    assert text == "Done." and len(engine.sent) == 7, text
    assert [row["cause"] for row in _causes(main_rounds.root)] == ["reply_lost"] * 2


def test_the_smaller_calls_of_a_round_do_not_ask_again_for_a_lost_reply(setup, connected):
    """The round is asked again once in all: its later calls, sent with less, share the slot that remembers it."""
    from ouroboros.usage_accounting import PhysicalAttemptContext, bind_physical_attempt_context

    engine, slot, sent = _Engine(), transport.ModelTurnState(), []
    engine.steps = [_lost(990_000, 3_000)] * 5
    connected(engine)
    for round_id in ("one", "one", "two"):
        fit = PhysicalAttemptContext("owner_max", "max", "cold_estimate", "claude", round_id, None, 1_000_000, False, False)
        with bind_physical_attempt_context(fit), pytest.raises(transport.ClaudexorModelError):
            setup[2].chat(_rounds(2)[-1], CLAUDE, tools=TOOLS, model_turn_state=slot)
        sent.append(len(engine.sent))
    assert sent == [2, 3, 5]


@pytest.mark.parametrize("model, marked, bare", [(CLAUDE, True, None), ("anthropic::claude-opus-5-6", False, True),
                                                 ("openrouter::anthropic/claude-opus-5.6", False, True)])
def test_only_a_retry_whose_program_writes_an_entry_anyway_is_marked_without_room(model, marked, bare):
    """An API route buys only what a mark asks for, so its retry at the ceiling still marks no row."""
    from ouroboros.context_anchor import CONTEXT_REFUSAL_ROUND_KEY
    from ouroboros.context_budget import HOST_TEXT_SHA_KEY
    from ouroboros.context_view_facts import FRESH_FACTS_KEY
    from ouroboros.loop_messages import seal_refused_retry
    from ouroboros.transcript_prefix import ATTEMPT_PREFIX_KEY

    rows = _rounds(2)[-1][:-1]  # its clock is added at the send
    facts = rows[-1]
    usage = {"_context_facts_round": 2, "_context_facts_line": facts["content"], FRESH_FACTS_KEY: facts[HOST_TEXT_SHA_KEY],
             CONTEXT_REFUSAL_ROUND_KEY: 2, ATTEMPT_PREFIX_KEY: {"departs": "append"}}
    ctx = SimpleNamespace(accumulated_usage=usage, messages=rows, round_idx=2, task_type="task", active_model=model,
                          active_use_local=False, fallback_source=None, tools=SimpleNamespace(_ctx=SimpleNamespace()))
    seal_refused_retry(ctx, SimpleNamespace(measurement=SimpleNamespace(
        estimated_input_tokens=1_000, window_record=None, route_fp="route")))
    assert [at for at, row in enumerate(rows) if "cache_control" in row] == ([len(rows) - 2] if marked else [])
    assert usage[ATTEMPT_PREFIX_KEY].get("bare_retry") is bare
    assert (PREFIX in _wire(rows)["options"]) is marked


def _call_round(name, results, *extra):
    """One round's rows: the turn that calls ``results`` functions, their results, and ``extra`` rows behind them."""
    calls = [{"id": f"{name}_{at}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
             for at in range(results)]
    return [{"role": "assistant", "content": name, "tool_calls": calls},
            *({"role": "tool", "tool_call_id": call["id"], "content": f"result {call['id']}"} for call in calls), *extra]


def test_a_long_round_moves_the_boundary_no_further_than_the_provider_looks_back(setup, connected):
    """Twenty-five results in one round, then two short ones: each request's boundary stands within reach of the last
    answered one's, whose rows it repeats byte for byte, and comes back to the newest row."""
    engine, slot, history, ends = _Engine(), transport.ModelTurnState(), _rounds(1)[0], []
    connected(engine)
    for at, results in enumerate((1, 25, 2, 2)):
        history = [*history, *_call_round(f"round{at}", results)]
        seal_task_transcript(history)
        ends.append(len(history) + 1)  # the system prefix goes out as two rows
        history.append(bound_host_row(CONTEXT_FACTS_NAME, f"{CONTEXT_FACTS_HEADER} {at}"))
        setup[2].chat(copy.deepcopy(history), CLAUDE, tools=TOOLS, model_turn_state=slot)
    counts = [request["options"][PREFIX] for request in engine.requests]
    assert counts == [ends[0], ends[0] + 19, ends[2], ends[3]]
    for before, after, count in zip(engine.sent, engine.sent[1:], counts):
        assert _prefix(before, count) == _prefix(after, count)


def test_an_older_engine_gets_the_same_bytes_without_the_options(setup, connected):
    """A growing history with functions and an image, on an engine of today and on one that declares none of this."""
    client, today, older = setup[2], _Engine(), _Engine(operations=_operations(accounts=False), build=("6.10.0", "older"))
    rounds = _rounds(3)
    kept = copy.deepcopy(rounds)
    asked = connected(today)
    for messages in rounds[1:]:
        client.chat(messages, CLAUDE, tools=TOOLS, reasoning_effort="high")
    asked_before = connected(older)
    client.chat(rounds[-1], CLAUDE, tools=TOOLS, reasoning_effort="high")
    assert rounds == kept  # the caller's history keeps its marks: only the send copies lose them

    (earlier, request), (before,) = today.requests, older.requests
    assert _prefix(today.sent[0], 7) == _prefix(today.sent[1], 7) == _prefix(older.sent[0], 7)
    assert _prefix(today.sent[1], 11) == _prefix(older.sent[0], 11)
    assert earlier["options"] == {PREFIX: 7, LIFETIME: "1h", "reasoningEffort": "high"}
    assert [request["options"].pop(name) for name in BOTH] == [11, "1h"]
    assert json.dumps(request) == json.dumps(before)
    # The system prefix goes out as two rows, its stable part and what changes as a notice; then the task and its image.
    assert [row["role"] for row in request["messages"][:3]] == ["system", "user", "user"] and IMAGE in request["messages"][2]["content"]
    assert [earlier["messages"][6]["role"], request["messages"][10]["role"]] == ["tool", "tool"]
    assert [tool["function"]["name"] for tool in request["tools"]] == ["read_file", "write_file"]
    creates = [[path for path in paths if path.partition("?")[0] == CREATE] for paths in (asked, asked_before)]
    assert creates == [[f"{CREATE}?includeModelLimits=true"] * 2, [CREATE]]
    assert not [path for path in asked_before if "model-sources" in path]


def test_codex_is_asked_and_told_nothing_of_it(setup, connected):
    engine = _Engine()
    engine.steps = [result()]
    asked = connected(engine)
    setup[2].chat(_rounds(1)[0], MODEL, tools=TOOLS)
    assert not {*BOTH} & set(engine.requests[0]["options"]) and b"cache_control" not in engine.sent[0]
    assert not [path for path in asked if "model-sources" in path]


def _wire(messages, offered=BOTH, target=None, **parameters):
    """One request as the transport builds it for an engine that offers ``offered``."""
    target = {} if target is None else target
    target.update({"source": "claude", "resolved_model": LISTED, "usage_model": CLAUDE, source.CACHE_OPTIONS_KEY: list(offered)})
    return transport._request(target, copy.deepcopy(messages), TOOLS, parameters)


SYSTEM, TASK, FACTS = ({"role": role, "content": text} for role, text in (
    ("system", "Rules."), ("user", "The task."), ("user", "Facts now.")))


@pytest.mark.parametrize("rows, count", [
    pytest.param([SYSTEM, {**TASK, **MARK}, FACTS], 2, id="the row's own mark"),
    pytest.param([SYSTEM, {**TASK, **MARK}, FACTS, {**TASK, **MARK}, FACTS], 4, id="the last of two"),
    pytest.param([SYSTEM, {"role": "user", "content": [{"type": "text", "text": "Pack."}, {"type": "text", "text": "Ask.", **MARK}]}],
                 2, id="its last block's"),
    pytest.param([SYSTEM, {"role": "user", "content": [{"type": "text", "text": "Pack.", **MARK}, {"type": "text", "text": "Ask."}]}],
                 None, id="an earlier block's: the row goes on changing"),
    pytest.param([{"role": "system", "content": [{"type": "text", "text": "Rules.", **MARK}]}, TASK], None, id="system rows only"),
    pytest.param([SYSTEM, {**TASK, "cache_control": {}}, FACTS], None, id="an empty mark"),
    pytest.param([SYSTEM, {**TASK, "cache_control": {"ttl": "1h"}}, FACTS], None, id="a mark of no known kind"),
    pytest.param([SYSTEM, TASK, FACTS], None, id="no mark"),
])
def test_the_boundary_is_the_last_row_its_caller_closed(connected, rows, count):
    payload = _wire(rows)
    assert payload["options"].get(PREFIX) == count
    assert payload["options"][LIFETIME] == "1h"  # the lifetime stands without a boundary too
    assert "cache_control" not in json.dumps(payload)


@pytest.mark.parametrize("ttl, offered, sent", [
    ("5m", BOTH, {PREFIX: 2, LIFETIME: "5m"}), ("1h", BOTH, {PREFIX: 2, LIFETIME: "1h"}), ("default", BOTH, {PREFIX: 2}),
    ("5m", [PREFIX], {PREFIX: 2}), ("5m", [LIFETIME], {LIFETIME: "5m"}), ("5m", [], {}),
])
def test_each_option_is_sent_only_where_it_is_offered(connected, monkeypatch, ttl, offered, sent):
    monkeypatch.setenv("OUROBOROS_PROMPT_CACHE_TTL", ttl)
    assert _wire([SYSTEM, {**TASK, **MARK}, FACTS], offered, reasoning_effort="low")["options"] == {**sent, "reasoningEffort": "low"}


def test_a_request_asked_again_repeats_its_boundary(setup, connected):
    """Another model's answer is discarded and the round asked again from its stripped rows: the same history."""
    engine = _Engine()
    engine.steps = [_answered(modelMismatch={"requested": "claude-opus-5-6", "observed": "claude-haiku-5-5"}), _answered()]
    connected(engine)
    setup[2].chat(_rounds(2)[-1], CLAUDE, tools=TOOLS)
    first, again = engine.requests
    assert first["messages"] == again["messages"] and first["options"] == again["options"]
    assert first["options"][PREFIX] == 7

    target = {}
    stripped = _wire([SYSTEM, {**TASK, **MARK}, FACTS], target=target)["messages"]
    assert _wire([*stripped, FACTS], target=target)["options"][PREFIX] == 2
    assert PREFIX not in _wire([SYSTEM, {**TASK, "content": "Shorter."}, FACTS], target=target)["options"]  # another history


PICTURED = {"role": "user", "content": [{"type": "text", "text": "Seen."}, IMAGE]}
FILED = {"role": "user", "content": [{"type": "file", "file": {"file_id": "one"}}, {"type": "input_file", "file_id": "two"}]}


@pytest.mark.parametrize("added, reach", [
    pytest.param(_call_round("next", 18), 19, id="nineteen rows"),
    pytest.param(_call_round("next", 19), 19, id="the twentieth stays behind"),
    pytest.param([PICTURED] * 6, 6, id="a picture counts three"),
    pytest.param([PICTURED] * 7, 6, id="the seventh picture stays behind"),
    pytest.param([*[FILED] * 3, PICTURED, TASK], 5, id="a file counts as a picture does: nineteen blocks"),
    pytest.param([*[FILED] * 3, PICTURED, TASK, TASK], 5, id="with files, the twentieth block stays behind"),
    pytest.param([{"role": "user", "content": [IMAGE] * 10}, TASK], 2, id="one row past the reach: the newest row"),
])
def test_what_the_provider_looks_back_over(added, reach):
    slot, start = transport.ModelTurnState(), [SYSTEM, {**TASK, **MARK}]
    source.remember_boundary(slot, _wire([*start, FACTS]), _answered())
    grown = [SYSTEM, TASK, *added[:-1], {**added[-1], **MARK}, FACTS]
    assert _wire(grown, model_turn_state=slot)["options"][PREFIX] == 2 + reach
    assert _wire(grown)["options"][PREFIX] == 2 + len(added)  # a caller without a slot


def test_only_an_answered_request_with_the_same_history_holds_the_boundary():
    slot, grown = transport.ModelTurnState(), [SYSTEM, TASK, *_call_round("next", 24), {**TASK, **MARK}, FACTS]
    kept = _wire([SYSTEM, {**TASK, **MARK}, FACTS])
    source.remember_boundary(slot, kept, {**_answered(), "outcome": "incomplete"})
    assert slot.boundary is None and _wire(grown, model_turn_state=slot)["options"][PREFIX] == 28
    source.remember_boundary(slot, kept, _answered())
    source.remember_boundary(slot, {"options": {}, "messages": grown}, _answered())  # a round on another model
    assert _wire(grown, model_turn_state=slot)["options"][PREFIX] == 21
    folded = [SYSTEM, {**TASK, "content": "The task, told shorter."}, *grown[2:]]
    assert _wire(folded, model_turn_state=slot)["options"][PREFIX] == 28
    assert PREFIX not in _wire(grown, offered=[LIFETIME], model_turn_state=slot)["options"]


@pytest.mark.parametrize("stated, bindings", [
    ([None] * 3, 1), ([LIMITS] * 3, 1), ([None, LIMITS, LIMITS], 2),
    ([LIMITS, {**LIMITS, "firstInputTokens": 41_250}, {**LIMITS, "contextWindow": 500_000}], 2)])
def test_a_plan_is_bound_again_only_to_an_answer_with_something_new(main_rounds, monkeypatch, stated, bindings):
    """Claude Code answers by the model's full name and no account, the plan by the name it asked for: the same route.
    Its answer may be the one that states the window."""
    from ouroboros import loop

    bound, bind = [], loop._rebind_context_fit_plan

    def binding(*args, **kwargs):
        bound.append(kwargs.get("model_route"))
        return bind(*args, **kwargs)

    monkeypatch.setattr(loop, "_rebind_context_fit_plan", binding)
    (main_rounds.root / "one.md").write_text("one\n", encoding="utf-8")
    reads = [_answered(f"Reading {at}.", [("read_file", {"path": "one.md"})], **({"modelLimits": limits} if limits else {}))
             for at, limits in enumerate(stated)]
    assert main_rounds(_Engine(), *reads, _answered("Done.")) == "Done."
    assert len([route for route in bound if route]) == bindings, bound


def test_a_binding_is_remembered_only_once_the_catalogue_was_read_for_it():
    """The answer that stated a window is asked of the catalogue again while that read fails. A refusal states the limits of its
    own attempt, or none; the same names on another engine are another route."""
    from ouroboros.window_learning import note_bound_route, take_failed_route, unbound_route

    def plan(**facts):
        return SimpleNamespace(**{"status": "confirmed", "stale": False, "window_tokens": 1_000_000, "route_fp": "one engine",
                                  "model_route": {"provider": "claudexor"}, **facts})

    def refused(**limits):
        return SimpleNamespace(route={"source": "claude", "model": None}, usage={"claudexor": {"model_limits": limits}} if limits else {})

    slot, usage = SimpleNamespace(), {"_model_route": {"source": "claude", "model": "opus"}, "_model_limits": dict(LIMITS)}
    for unread in (plan(status="failed", window_tokens=0), plan(stale=True)):
        note_bound_route(slot, usage, unread)
        assert unbound_route(slot, usage, plan()) == usage["_model_route"]
    note_bound_route(slot, usage, plan())
    assert unbound_route(slot, usage, plan()) is None
    assert unbound_route(slot, usage, plan(route_fp="another engine")) == usage["_model_route"]
    take_failed_route(refused(**{**LIMITS, "contextWindow": 500_000}), usage, CLAUDE.split("=")[0] + "=opus")
    assert usage["_model_route"]["model"] == "opus" and unbound_route(slot, usage, plan()) == usage["_model_route"]
    take_failed_route(refused(), usage, "claudexor::claude=opus")
    assert usage["_model_limits"] is None


def test_the_limits_in_the_usage_are_those_of_the_last_attempt_and_the_known_route_outlives_a_failure_without_one():
    """A return to the primary compares the last route anybody named. The limits belong to the attempt that stated them, and a
    turn begins with no binding of the one before."""
    from ouroboros import loop, loop_llm_call
    from ouroboros.window_learning import note_bound_route, take_failed_route, unbound_route

    named = {"source": "claude", "model": "claude-opus-5-6"}
    slot, usage, plan = SimpleNamespace(), {}, SimpleNamespace(
        status="confirmed", stale=False, window_tokens=1_000_000, route_fp="one engine", model_route={"provider": "claudexor"})

    def answer(**facts):
        loop_llm_call._take_response_facts({"claudexor": {"route": named, **facts}}, {}, usage)

    answer(model_limits=dict(LIMITS))
    note_bound_route(slot, usage, plan)
    answer()
    assert usage["_model_limits"] is None and unbound_route(slot, usage, plan) is None  # it says nothing new of them
    for told in (dict(LIMITS), {**LIMITS, "contextWindow": 500_000}):
        answer(model_limits=told)
        assert (unbound_route(slot, usage, plan) is None) is (told == LIMITS)
    take_failed_route(SimpleNamespace(route=None, usage={}), usage, CLAUDE)
    assert (usage["_model_route"], usage["_model_limits"]) == (named, None)
    slot._answer_binding = "of the turn before"
    loop._reset_turn_state(slot)
    assert slot._answer_binding is None


@pytest.mark.parametrize("reported, stated", [
    ({}, "1h requested, not confirmed"), ({LIFETIME: "5m"}, "5m"), ({LIFETIME: "mixed"}, "1h requested, not confirmed")])
def test_a_round_states_how_long_claude_code_keeps_its_cache(main_rounds, reported, stated):
    """No mark says it there: the request asked by option, and only the engine's report of what the usage showed confirms it.
    An operation recovered later is read by the same function."""
    told = recovery.model_operation_usage(_answered(appliedOptions=reported))[0]
    assert told.get("prompt_cache_ttl") == (stated if stated == "5m" else None)
    (main_rounds.root / "one.md").write_text("one\n", encoding="utf-8")
    engine = _Engine()
    assert main_rounds(engine, _answered("Reading.", [("read_file", {"path": "one.md"})], appliedOptions=reported),
                       _answered("Done.")) == "Done."
    facts = [row["content"] for row in engine.requests[1]["messages"] if CONTEXT_FACTS_HEADER in str(row["content"])][-1]
    assert f"served by account claude-login, cache TTL {stated}]" in facts, facts


def test_every_way_to_send_a_round_names_the_same_boundary(setup, connected, monkeypatch):
    """The ordinary send, and the wrap-up candidate a forced answer is priced from before it is sent."""
    engine, built, request = _Engine(), [], transport._request
    connected(engine)
    monkeypatch.setattr(transport, "_request", lambda *args: built.append(request(*args)) or built[-1])
    messages, client = _rounds(2)[-1], setup[2]
    client.chat(messages, CLAUDE, tools=TOOLS, reasoning_effort="high")
    task_pacing.prospective_wrapup_attempt_request(llm=client, messages=messages, model=CLAUDE, reasoning_effort="high",
                                                   tools=TOOLS, cache_affinity="")
    assert len(engine.sent) == 1
    assert built[0]["options"] == {PREFIX: 7, LIFETIME: "1h", "reasoningEffort": "high"}
    assert built[0] == built[1]


def _offered(model=LISTED):
    return tuple(transport.prepare_processing_target({"source": "claude", "resolved_model": model})[source.CACHE_OPTIONS_KEY])


@pytest.mark.parametrize("rows, listed, alias", [
    ([ROW, {**ROW, "id": "sonnet"}], BOTH, BOTH),
    ([ROW, {"id": "sonnet", "supportedOptions": [LIFETIME]}], BOTH, (LIFETIME,)),
    ([ROW, {**ROW, "supportedOptions": [LIFETIME]}], (LIFETIME,), (LIFETIME,)),
    ([], (), ()),
])
def test_a_name_without_a_row_is_given_what_every_row_offers(connected, rows, listed, alias):
    asked = connected(_Engine(rows))
    assert (_offered(), _offered("opus")) == (listed, alias)
    assert [p for p in asked if "model-sources" in p] == ["/v2/model-sources/claude/models"]


@pytest.mark.parametrize("bad", [None, {}, {"source": "codex", "models": [ROW]}, {"source": "claude"},
    *({"source": "claude", "models": [ROW, row]} for row in [
        {"id": "sonnet", "supportedOptions": " ".join(BOTH)}, {"id": "sonnet", "supportedOptions": dict.fromkeys(BOTH)},
        {"id": "sonnet", "supportedOptions": [*BOTH, None]}, {"id": "sonnet"}, {**ROW, "id": " "}, {**ROW, "id": 5}, "sonnet"])])
def test_an_answer_not_whole_offers_nothing_to_any_name(connected, bad):
    engine = _Engine()
    connected(engine)
    source.remember_cache_options("", engine.build, bad)
    assert (_offered(), _offered("opus")) == ((), ())


def test_fit_catalog_supplies_both_options_without_another_read(setup, connected):
    engine = _Engine(*([[ROW]] * 23))
    asked = connected(engine)
    model_catalog("claude", requested_model="opus")
    before = [p for p in asked if "model-sources" in p]
    setup[2].chat(_rounds(1)[0], "claudexor::claude=opus")
    assert len(before) == 1 and "view=accounts" not in before[0]
    assert [p for p in asked if "model-sources" in p] == before
    assert engine.requests[0]["options"][PREFIX] == 3
    assert engine.requests[0]["options"][LIFETIME] == "1h"


@pytest.mark.parametrize("replaced", [False, True, "then_back"])
@pytest.mark.parametrize("connection", ["", "vps"])
def test_a_catalog_is_kept_only_for_the_build_that_answered_it(connected, monkeypatch, connection, replaced):
    """The fit's read, on This Mac's engine and a remote one. Another build of the same version that took over during the
    read is asked for its own options and is lent none of the earlier one's. Nor is that read kept for the earlier build:
    back before the next call, it is asked again."""
    engine, path = _Engine(), "/v2/model-sources/claude/models"
    first, offers = engine.build, engine.selected
    asked, answer = connected(engine), engine[path]
    monkeypatch.setattr(remote_engines, "gateway", lambda _name, **_kw: connected.open())
    monkeypatch.setattr(remote_engines, "published", lambda name: {
        "ssh_host": f"{name}.invalid", "engine_home": "~/.claudexor/v3", "store": "srv-store",
        "engine_version": engine.build[0], "engine_build_sha": engine.build[1]})

    def read(request):
        response = answer(request)
        if replaced:
            engine.build = (first[0], "build-two")
            engine.selected = {"source": "claude", "models": [{**ROW, "supportedOptions": [LIFETIME]}]}
        return response

    engine[path] = read
    assert model_catalog("claude", requested_model=LISTED, engine=connection)["models"] == [ROW]
    engine[path] = answer
    if replaced == "then_back":
        engine.build, engine.selected = first, offers
    target = {"source": "claude", "resolved_model": LISTED, "connection": connection}
    offered = transport.prepare_processing_target(target)[source.CACHE_OPTIONS_KEY]
    assert offered == ([LIFETIME] if replaced is True else list(BOTH))
    assert sum("model-sources" in p for p in asked) == 1 + bool(replaced)  # whichever build serves now is asked for its own


def test_a_catalog_read_before_the_build_is_known_is_returned_but_not_kept(connected):
    """No handshake had proven the build when the fit's read began. The fit still gets its catalog, and the build that is
    known afterwards is asked for its own options."""
    engine, path = _Engine(), "/v2/model-sources/claude/models"
    known, engine.build = engine.build, None
    asked, answer = connected(engine), engine[path]

    def read(request):
        engine.build = known
        return answer(request)

    engine[path] = read
    assert model_catalog("claude", requested_model=LISTED)["models"] == [ROW]
    assert _offered() == BOTH and sum("model-sources" in p for p in asked) == 2


def test_a_build_is_asked_once_and_one_without_the_options_again_later(connected, monkeypatch):
    now = 1_000.0
    monkeypatch.setattr(source, "time", SimpleNamespace(monotonic=lambda: now))
    engine = _Engine()
    asked = connected(engine)
    assert [_offered(), _offered("opus"), _offered()] == [BOTH] * 3
    now += 60
    assert _offered() == BOTH and sum("model-sources" in path for path in asked) == 1
    engine.build = ("7.2.1", "build-two")
    engine.selected["models"][0]["supportedOptions"] = [LIFETIME]
    assert _offered() == (LIFETIME,) and sum("model-sources" in path for path in asked) == 2  # a new build at once
    engine.selected["models"] = [ROW]  # Claude Code was updated beside the running engine
    now += 299
    assert _offered() == (LIFETIME,)
    now += 1
    assert _offered() == BOTH and sum("model-sources" in path for path in asked) == 3
    engine.build = None  # an engine no handshake has proven
    assert _offered() == () and sum("model-sources" in path for path in asked) == 3


def test_a_result_states_its_limits_only_where_a_lost_create_could_still_be_found(setup, connected):
    limits = {declared: recovery.capture_flags(_operations(*declared)).get("include_model_limits")
              for declared in ((CREATE, LOOKUP), (CREATE,), (LOOKUP,), ())}
    assert limits == {(CREATE, LOOKUP): True, (CREATE,): None, (LOOKUP,): None, (): None}

    engine, counted = _Engine(), {**LIMITS, "firstInputTokens": 41_250}
    engine.steps = [_answered(modelLimits=counted), _answered(modelLimits=LIMITS, message=None, outcome="incomplete", problem={
        "code": "context_overflow", "message": "Claude Code compacted it.", "retryable": False, "context": {}})]
    asked = connected(engine)
    _message, usage = setup[2].chat([TASK], CLAUDE)
    assert usage["claudexor"]["model_limits"] == counted
    assert [path for path in asked if "op-" in path] == [f"{CREATE}/op-0/result", f"{CREATE}/op-0/ack"]  # their reads take no choice
    with pytest.raises(transport.ClaudexorModelError) as withheld:
        setup[2].chat([TASK], CLAUDE)
    assert withheld.value.usage["claudexor"]["model_limits"] == LIMITS  # a step without a usable reply states them too


@pytest.mark.parametrize("stated, whole", [
    ({**LIMITS, "firstInputTokens": 41_250}, True), (LIMITS, True),  # one the engine could not count is left out
    ({**LIMITS, "contextWindow": None, "maxOutputTokens": None}, True),
    ({**LIMITS, "firstInputTokens": None}, False), ({**LIMITS, "firstInputTokens": 0}, False),
    ({**LIMITS, "contextWindow": True}, False), ({**LIMITS, "maxOutputTokens": "64000"}, False), ({**LIMITS, "model": " "}, False),
    ({**LIMITS, "anotherField": 1}, False), ({"model": "claude-opus-5-6", "contextWindow": 1_000_000}, False), (None, False),
])
def test_limits_are_read_whole_or_not_at_all(stated, whole):
    answer = _answered(modelLimits=stated)
    read = recovery.stated_limits(answer)
    assert read == (stated if whole else None)
    assert recovery.operation_dispatch_facts({}, {}, answer).get("model_limits") == read
    assert answer["usage"]["input_tokens"] not in (read or {}).values()  # the launch's total never stands in


@pytest.mark.parametrize("declared", [True, False])
def test_a_catalog_row_says_when_its_limits_were_observed(connected, declared):
    row = {**ROW, "contextWindow": 1_000_000, "maxOutputTokens": 64_000,
           "limitsObservation": {"model": "claude-opus-5-6", "observedAt": "2026-12-25T00:00:00.000Z"}}
    engine = _Engine(operations=_operations(*([CATALOG] if declared else [])))
    engine.selected = {"source": "claude", "credentialProfileId": "claude-login", "accountFingerprint": None, "models": [row]}
    asked = connected(engine)
    assert model_catalog("claude", "claude-login", requested_model=LISTED)["models"] == [row]
    assert ("includeModelLimits=true" in asked[-1]) is declared


def test_after_a_restart_a_lost_create_is_looked_up_as_it_was_asked_or_not_at_all(setup, connected, monkeypatch):
    """A credit request whose create reply was lost, read back later: the engine finds it by its key and choices."""
    root = setup[0]
    kept = {"capture_failure_evidence": True, "capture_effort_evidence": True}
    for name, extra in (("asked", {"include_model_limits": True}), ("older", {}), ("garbled", {"include_model_limits": "true"})):
        persist_call(root, task_id="task-one", call_id=f"{name}_model_request", call_type="llm_claudexor_request", payload={},
                     keep_raw=True, manifest={"invocation_id": name, "creditApproval": {"client": "host"}, **kept, **extra,
                                              "request_ref": {"resourceId": "res-0", "sha256": "sha256:" + "a" * 64, "sizeBytes": 9}})
    monkeypatch.setattr(recovery, "_lookup_generation", lambda _endpoint: "this-engine")

    def recover(name, engine):
        asked = connected(engine)
        found = recovery.recover_model_attempt(root, {"task_id": "task-one", "attempt_id": name}, owned=connected.open)
        assert not [path for path in asked if path.partition("?")[0] == CREATE]  # never created a second time
        return found, [path for path in asked if path.partition("?")[0] == LOOKUP]

    legacy = _Engine(operations=_operations())
    deferred = "lookup_deferred", {"code": "model_lookup_unsupported", "engine_generation": "this-engine"}, None, False
    assert recover("asked", legacy) == (deferred, [])
    assert recover("garbled", _Engine()) == (None, [])
    evidence = f"{LOOKUP}?captureFailureEvidence=true&captureEffortEvidence=true"
    for name, engine, query in (("older", legacy, evidence), ("asked", _Engine(), f"{evidence}&includeModelLimits=true")):
        found, looked_up = recover(name, engine)
        assert looked_up == [query] and found[0] == "settled"

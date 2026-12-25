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

    run.root = ctx.drive_root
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

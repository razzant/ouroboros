"""The loop side of the per-call leave to send without the tool catalogue (S5 V2, owner 04.12: keep what works).

A native Ollama model that Ollama itself says takes no tools gets its request exactly as before while another
configured route can take the round: the catalogue goes, Ollama refuses it with a real 400, the Fallback list takes the
round with the full catalogue, and the chat is told once that the model's turns go there. Only where no other route
remains (no list, a duplicate of Main, a fixed route, the last candidate of a walk; a forced rail reads the same) does the
send go without the catalogue, so the model converses. The round's send, its fit, the forced rail and its priced copy
read one value; a display fact never changes a send. Real round loop and Ollama wire; sockets are transport fakes.
"""
from __future__ import annotations

import ast
import copy
import json
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import capability_evidence as ce, local_role_order, task_pacing, usage_accounting as ua
from ouroboros.llm_ollama_policy import native_target_key
from tests._ollama import TARGET, TOOLS, chat, completed
from tests._ollama import install_http as install_http  # noqa: F401 - fixture
from tests._native_model_testing import live_wait, main_call, setup  # noqa: F401 - fixtures
from tests.test_llm_local_role_order import _offline_and_unlearned  # noqa: F401 - autouse: no pricing, no verdicts
from tests.test_local_template_tools import _Ollama
from tests.test_unknown_fallback_first import PRIMARY, _run, data_root as _data_root

data_root = _data_root
OLLAMA_MODEL = "local/mock-model"
ROUTED = "so its turns go to the Fallback models while they are set"
WITHHELD = "so Ouroboros sent this turn without tools"


def _refusing(body):
    """Ollama 0.40.16 refuses a request with tools to a model whose capabilities list none (routes.go)."""
    if body.get("tools"):
        return httpx.Response(400, json={"error": "registry.ollama.ai/library/mock-model:latest does not support tools"})
    return completed()


class _Routes:
    """Every ``chat`` is a physical attempt: Ollama's model through the real native wire (its leave as the loop passed
    it), any other model by its script (an exception to raise, else an answer)."""

    def __init__(self, root, ollama, **scripts):
        self.root, self.ollama, self.sent = root, ollama, []
        self.scripts = {model: list(steps) for model, steps in scripts.items()}

    def default_model(self):
        return PRIMARY

    def chat(self, **kwargs):
        model = kwargs["model"]
        leave = kwargs["tools_optional"]  # the loop always hands the wire its reader (F3): record what it reads now
        assert callable(leave), leave
        self.sent.append((model, copy.deepcopy(kwargs.get("tools")), leave()))
        if model == self.ollama:
            return chat(messages=copy.deepcopy(kwargs["messages"]), tools=kwargs.get("tools"),
                        tools_optional=kwargs.get("tools_optional", False))
        steps = self.scripts.get(model) or []
        step = steps.pop(0) if steps else None

        def send():
            if step is not None:
                raise step()
            return {"content": "ok"}

        request = ua.AttemptRequest(model=model, provider="openrouter", reservation_usd=1.0, drive_root=self.root,
                                    task_id="t-1a", root_task_id="t-1a", source="test.tools_optional_loop")
        ua.execute_physical_attempt(request, send, extractor=lambda _r: ({"prompt_tokens": 1, "completion_tokens": 1}, 0.01, True))
        return {"role": "assistant", "content": f"answer from {model}"}, {"prompt_tokens": 1, "completion_tokens": 1}


def _refused():
    return RuntimeError("HTTP 400 bad request")


def _seed_display_fact():
    """A Models line fact that says the route takes no tools: display only, never a send's decision."""
    local_role_order._keep_fact({**TARGET, "ollama_record": {"protocol": "ollama"}}, "tools", {"source": "refusal"})


def test_an_available_fallback_gets_the_full_catalogue_after_ollamas_own_refusal(data_root, tmp_path, monkeypatch,
                                                                                install_http):  # noqa: F811
    """Today's request, today's outcome: the catalogue goes to the tool-less model, Ollama refuses it (400), the
    Fallback list takes the round with the same full catalogue and answers. The chat is told once that this model's
    turns go to the Fallback models, never that a turn went without tools; a display fact changes nothing."""
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "fb/one")
    server = install_http(_Ollama(["completion"], reply=_refusing))
    _seed_display_fact()
    llm, notes = _Routes(data_root, PRIMARY), []
    text, _usage, _trace, _registry = _run(tmp_path, llm, notes=notes)

    assert text == "answer from fb/one"
    (first, offered, leave), (second, carried, _leave) = llm.sent
    assert (first, second, leave) == (PRIMARY, "fb/one", False)
    assert offered and carried == offered, "the Fallback receives the full catalogue the refused send carried"
    assert all(post.get("tools") for post in server.posts), "the request to Ollama went as before"
    assert sum(ROUTED in note for note in notes) == 1 and not any(WITHHELD in note for note in notes)


@pytest.mark.parametrize("routes", ["none", "duplicate of Main", "fixed route"])
def test_with_no_other_route_the_model_converses_without_the_catalogue(data_root, tmp_path, monkeypatch,
                                                                       install_http, routes):  # noqa: F811
    """No list, a list that only repeats Main's binding, or a fixed route: nothing else can take the round, so the
    send goes without the catalogue and the model answers instead of failing every message."""
    if routes != "none":
        monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", PRIMARY if routes == "duplicate of Main" else "fb/one")
    server = install_http(_Ollama(["completion"], reply=_refusing))
    llm, notes = _Routes(data_root, PRIMARY), []
    if routes == "fixed route":
        from ouroboros.tools.registry import ToolRegistry

        original = ToolRegistry.__init__

        def fixed(self, *args, **kwargs):
            original(self, *args, **kwargs)
            self._ctx.exact_model_route = True

        monkeypatch.setattr(ToolRegistry, "__init__", fixed)
    text, _usage, _trace, _registry = _run(tmp_path, llm, notes=notes)

    assert text == "391"
    assert [(model, leave) for model, _tools, leave in llm.sent] == [(PRIMARY, True)]
    assert len(server.posts) == 1 and "tools" not in server.posts[0]
    assert sum(WITHHELD in note for note in notes) == 1 and not any(ROUTED in note for note in notes)


@pytest.mark.parametrize("position", ["middle", "last"])
def test_a_tool_less_candidate_refuses_mid_walk_and_converses_only_as_the_last(data_root, tmp_path, monkeypatch,
                                                                             install_http, position):  # noqa: F811
    """On a walk the leave is read from the rows after the candidate: in the middle of the chain the Ollama model gets
    the catalogue, refuses it and the next candidate takes the round; as the last one it converses."""
    chain = [OLLAMA_MODEL, "fb/two"] if position == "middle" else ["fb/one", OLLAMA_MODEL]
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", ",".join(chain))
    server = install_http(_Ollama(["completion"], reply=_refusing))
    llm, notes = _Routes(data_root, OLLAMA_MODEL, **{PRIMARY: [_refused], "fb/one": [_refused]}), []
    text, _usage, _trace, _registry = _run(tmp_path, llm, notes=notes)

    leaves = {model: leave for model, _tools, leave in llm.sent}
    assert [model for model, _tools, _leave in llm.sent] == [PRIMARY, *chain]
    if position == "middle":
        assert (text, leaves[OLLAMA_MODEL], leaves["fb/two"]) == ("answer from fb/two", False, True)
        assert server.posts[0]["tools"] and sum(ROUTED in note for note in notes) == 1
    else:
        assert (text, leaves[OLLAMA_MODEL]) == ("391", True)
        assert "tools" not in server.posts[0] and sum(WITHHELD in note for note in notes) == 1


def test_a_binding_already_tried_in_the_round_counts_as_no_other_route(data_root, tmp_path, monkeypatch,
                                                                       install_http):  # noqa: F811
    """Astra (S5 r1, 3): an output recovery's walk skips a binding this round already tried
    (``loop_output_exhaustion.fallback_untried``), so the leave reads the rows after the candidate by the same
    admission: a tool-less Ollama model followed only by a tried binding converses instead of being refused."""
    from ouroboros import loop_output_exhaustion as recovery
    from ouroboros.loop_routes import catalogue_optional
    from ouroboros.model_slots import route_binding

    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", f"{OLLAMA_MODEL},fb/already")
    server = install_http(_Ollama(["completion"], reply=_refusing))
    llm = _Routes(data_root, OLLAMA_MODEL, **{PRIMARY: [_refused]})
    already, ready, seen = list(route_binding("fb/already", False, "fallback:1")), recovery.ready_for_fallback, []

    def restored(usage):  # the round's record as a restored recovery leaves it: that binding already tried
        usage.setdefault(recovery.KEY, {"stage": "fallback", "owner_revision": 0, "tried": [already], "first": {}})
        return ready(usage)

    trial = recovery.trial_call
    monkeypatch.setattr(recovery, "ready_for_fallback", restored)
    monkeypatch.setattr(recovery, "trial_call", lambda call, leave: seen.append((call.active_model, catalogue_optional(call)))
                        or trial(call, leave))
    text, _usage, _trace, _registry = _run(tmp_path, llm, notes=[])
    assert seen and seen[0] == (OLLAMA_MODEL, True)
    assert server.posts and "tools" not in server.posts[-1] and text == "391"


def _ctx(schemas, **fields):
    return SimpleNamespace(**{"tool_schemas": schemas, "active_use_local": False, "active_model": "openai-compatible::mock-model",
                              "llm": SimpleNamespace(_resolve_remote_target=lambda _model: dict(TARGET)), **fields})


def test_the_round_reads_one_value_and_its_fit_prices_what_the_send_sends(install_http, monkeypatch):  # noqa: F811
    """One reading (``catalogue_optional``) for the fit, the send and each retry; the fit prices no catalogue only
    where the send may go without it and the route's own native record says no tools. A display fact never does."""
    from ouroboros import loop_model_call
    from ouroboros.loop_routes import catalogue_optional, priced_schemas

    calls = []
    monkeypatch.setattr(loop_model_call, "_fallback_route_follows", lambda ctx, *, refused, role=None: calls.append(refused) or False)
    ctx, walked = _ctx(TOOLS), _ctx(TOOLS, walk_rest=[("fb/one", "fallback:1", False, False)])
    assert catalogue_optional(ctx) is True and catalogue_optional(ctx) is True and calls == [True, True]
    assert catalogue_optional(walked) is False and calls == [True, True], "a walk's own rows after the candidate"
    assert priced_schemas(ctx) == TOOLS, "no native record says no tools"
    _seed_display_fact()
    assert priced_schemas(ctx) == TOOLS, "a display fact prices nothing away"
    root = ce.canonical_evidence_root()
    ce._store_evidence(root, "native_protocols", native_target_key(dict(TARGET)), {"protocol": "ollama", "tools": False})
    assert priced_schemas(ctx) is None and priced_schemas(walked) == TOOLS
    assert priced_schemas(ctx, "main") is None, "a forced rail's acting role reads it alike"
    assert priced_schemas(_ctx(TOOLS, active_use_local=True)) == TOOLS
    assert priced_schemas(_ctx([])) == []


def test_the_leave_follows_a_route_change_inside_the_round_and_has_no_second_holder(monkeypatch):
    """Neon and Opus (S5 r1), Astra (S5 r3): the leave follows the round's active route (a wait card's Switch, a
    candidate adopted before a forced final) and a rail's role, because nothing keeps it: the context, a send's
    options and the loop's attempts each ask ``catalogue_optional`` when they send. Astra (S5 r5): every send of the
    loop hands the wire the reader itself, never a value it read earlier, so the wire reads it after each wait."""
    import inspect

    from ouroboros import loop_forced_finalization, loop_llm_call, loop_model_call, loop_routes, task_pacing
    from ouroboros.loop_routes import catalogue_optional

    follows = {"openai-compatible::mock-model": False, "fb/one": True}
    calls = []
    monkeypatch.setattr(loop_model_call, "_fallback_route_follows", lambda ctx, *, refused, role=None:
                        calls.append(ctx.active_model) or follows[ctx.active_model])
    ctx = _ctx(TOOLS)
    assert catalogue_optional(ctx) is True and len(calls) == 1
    ctx.active_model = "fb/one"
    assert catalogue_optional(ctx) is False and calls == ["openai-compatible::mock-model", "fb/one"]
    assert catalogue_optional(ctx, "main") is False and len(calls) == 3 and not vars(ctx).keys() - {*vars(_ctx(TOOLS))}
    assert "tools_optional" not in loop_model_call._RoundModelCallContext.__dataclass_fields__
    for module in (loop_routes, loop_model_call, loop_llm_call, loop_forced_finalization, task_pacing):
        source = inspect.getsource(module)
        assert ".tools_optional" not in source and "tools_optional_route" not in source, module.__name__
        held = [(module.__name__, node.lineno) for node, value in _leaves_handed(source)
                if not isinstance(value, (ast.Lambda, ast.Name))]
        assert not held, f"a send hands the wire a value, not the reader: {held}"
    assert inspect.signature(loop_llm_call.call_llm_with_retry).parameters["tools_optional"].default is bool


def _leaves_handed(source):
    """Every leave a loop module hands on (a ``tools_optional=`` keyword or a ``"tools_optional"`` key) with its value,
    except the forced rail's priced copy (``prospective_request``): a lookahead that sends nothing and prices both of its
    admissible digests from one reading (Astra, S5 r5, F3)."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) != "prospective_request":
            yield from ((node, kw.value) for kw in node.keywords if kw.arg == "tools_optional")
        elif isinstance(node, ast.Dict):
            yield from ((node, v) for k, v in zip(node.keys, node.values)
                        if isinstance(k, ast.Constant) and k.value == "tools_optional")


@pytest.mark.parametrize("state,walks", [
    ({}, True), ({"exact_model_route": True}, False), ({"route_wait_on_primary": True}, True),
    ({"restored": True}, False), ({"duplicate": True}, False)],
    ids=["a route follows", "fixed route", "declared primary wait", "restored round", "duplicate of Main"])
def test_the_leave_is_the_walks_own_admission_of_a_refused_request(monkeypatch, state, walks):
    """Off exactly where a refused request (``bad_request``) would walk to another configured route."""
    from ouroboros import loop_transport
    from ouroboros.loop_llm_call import RESTORED_UNKNOWN_ROUND_KEY
    from ouroboros.loop_routes import catalogue_optional

    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", PRIMARY if state.get("duplicate") else "fb/one")
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    slot = SimpleNamespace(exact_model_route=bool(state.get("exact_model_route")),
                           route_wait_on_primary=bool(state.get("route_wait_on_primary")), primary_route=None)
    usage = {RESTORED_UNKNOWN_ROUND_KEY: {"round_id": "r"}} if state.get("restored") else {}
    ctx = SimpleNamespace(tools=SimpleNamespace(_ctx=slot), accumulated_usage=usage, active_model=PRIMARY,
                          active_use_local=False, context_fit_plan=None, model_role="main")
    admitted = loop_transport.fallback_chain_allowed(slot, "bad_request", None, usage)
    assert catalogue_optional(ctx) is (not walks)
    assert admitted or not walks


def test_the_forced_rail_its_priced_copy_and_its_send_take_one_leave(install_http, monkeypatch):  # noqa: F811
    """A forced rail with no other configured route: its options (the send's and both priced copies') carry the leave,
    and the copy priced with it is the native request without the catalogue Ollama says the model takes none of."""
    from ouroboros.llm import LLMClient
    from tests._ollama import _compatible_target

    owner = SimpleNamespace(task_metadata={}, context_fit_plan=None, model_turn_state=None)
    ctx = SimpleNamespace(tools=SimpleNamespace(_ctx=owner), model_role="", active_model="openai-compatible::mock-model",
                          active_use_local=False, accumulated_usage={})
    options = task_pacing.wrapup_model_options(ctx)
    assert options["tools_optional"]() is True
    server = install_http(_Ollama(["completion"]))
    _compatible_target(monkeypatch, "http://127.0.0.1:11434/v1")
    priced = {leave: task_pacing.prospective_wrapup_attempt_request(
        llm=LLMClient(), messages=[{"role": "user", "content": "Сколько будет 17 × 23?"}],
        model="openai-compatible::mock-model", reasoning_effort="high", tools=TOOLS, tools_optional=lambda: leave)
        for leave in (False, True)}
    assert priced[True].candidate_raw_sha256 != priced[False].candidate_raw_sha256
    assert priced[True].prompt_tokens_bounded_estimate < priced[False].prompt_tokens_bounded_estimate
    assert not server.posts, "pricing sends nothing"


@pytest.mark.parametrize("routes", ["none", "a Fallback"])
def test_a_tool_less_forced_final_reads_the_rounds_routes_and_is_admitted_as_sent(data_root, tmp_path, monkeypatch,
                                                                                install_http, routes):  # noqa: F811
    """The forced final reads the round's routes as the round does (``catalogue_optional``, one value on its context):
    with no other configured route its lookahead prices the request without the catalogue, both admissible digests are
    of that request (``llm_ollama.prospective_request``), and the send is admitted and answered without it; with a
    Fallback set it goes out as today, with the catalogue, and Ollama refuses it
    (``bad_request``; the forced call walks no list, so the rail ends as today) and the chat is told what happened,
    no Fallback promised."""
    from ouroboros import loop_forced_finalization as forced
    from ouroboros.llm import LLMClient
    from ouroboros.loop_routes import catalogue_optional
    from tests._ollama import _compatible_target
    from tests.test_physical_candidate_capture import _scope
    from tests.test_send_clock import _forced_ctx

    if routes == "a Fallback":
        monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "fb/one")
    else:
        monkeypatch.delenv("OUROBOROS_MODEL_FALLBACKS", raising=False)
    server = install_http(_Ollama(["completion"], reply=_refusing))
    _compatible_target(monkeypatch, "http://127.0.0.1:11434/v1")
    rows = [{"role": "system", "content": "Policy"}, {"role": "user", "content": "Finish the report."}]
    ctx, _loop = _forced_ctx(LLMClient(api_key="unused"), tmp_path, "openai-compatible::mock-model")
    ctx.drive_logs.mkdir()
    ctx.drive_root, ctx.messages, ctx.tool_schemas = data_root, copy.deepcopy(rows), TOOLS
    with ua.usage_scope(_scope(data_root)):
        look, _prepared = task_pacing.prepared_wrapup_candidate(ctx, copy.deepcopy(rows), allow_server_web_search=False)
        answer = forced._send_admitted_forced_candidate(ctx, copy.deepcopy(rows), look, "review")
    assert (answer, ctx.accumulated_usage.get("_last_llm_error_kind")) == (
        ("391", None) if routes == "none" else ("", "bad_request"))
    assert catalogue_optional(ctx) is (routes == "none") and not getattr(look, "alternate_clock_free_sha256", None)
    carried = [bool(post.get("tools")) for post in server.posts]
    assert carried == [False] if routes == "none" else carried and all(carried), "as today: every send offers it"
    if routes == "a Fallback":
        [told] = [entry["words"] for entry in ctx.accumulated_usage.get("_route_cautions_pending", [])]
        assert told == ("Ollama reports that this model supports chat without tools. This request included tools and "
                        "Ollama refused it.")


def test_both_admissible_digests_of_an_image_lookahead_are_of_the_request_the_wire_sends(install_http, monkeypatch):  # noqa: F811
    """With an image the forced final admits two forms of one source (``alternate_clock_free_sha256``): both are of the
    request as the leave makes it, so without the catalogue neither digest is the catalogue's copy's."""
    from ouroboros.llm import LLMClient
    from tests._ollama import _compatible_target
    from tests.test_llm_local_role_order import IMAGE

    install_http(_Ollama(["completion", "vision"]))
    _compatible_target(monkeypatch, "http://127.0.0.1:11434/v1")
    rows = [{"role": "system", "content": "Policy"}, {"role": "user", "content": "Describe it."},
            {"role": "user", "content": [{"type": "text", "text": "Original:"}, IMAGE]}]
    priced = {leave: task_pacing.prospective_wrapup_attempt_request(
        llm=LLMClient(), messages=copy.deepcopy(rows), model="openai-compatible::mock-model", reasoning_effort="high",
        tools=TOOLS, tools_optional=lambda leave=leave: leave) for leave in (False, True)}
    digests = {leave: (request.candidate_clock_free_sha256 or request.candidate_raw_sha256,  # no clock bound here
                       request.alternate_clock_free_sha256) for leave, request in priced.items()}
    assert all(all(pair) and pair[0] != pair[1] for pair in digests.values()), "two forms each"
    assert not set(digests[True]) & set(digests[False]), "neither form of the sent request is the catalogue's copy"


@pytest.mark.parametrize("fallbacks", ["the previous Main", "the new Main"])
def test_a_wait_card_switch_prepares_the_sends_own_leave_for_the_route_taken(main_call, monkeypatch, install_http,  # noqa: F811
                                                                              fallbacks):
    """Astra (S5 r2, 1): a wait card's Switch to a tool-less native Ollama model while the previous Main remains an
    available Fallback: the prepared send keeps its catalogue, Ollama refuses it and the round can walk, as today;
    where the Fallback list is only the new Main, the prepared send goes without it and the model converses."""
    from ouroboros import loop, loop_model_call
    from ouroboros.loop_model_call import _reprepare_waiting_main
    from ouroboros.loop_routes import catalogue_optional
    from tests._shared import saved_settings

    ctx, _gateway, controller, *_ = main_call
    old, new = ctx.active_model, "openai-compatible::mock-model"
    saved_settings(monkeypatch, ctx.drive_root, OUROBOROS_MODEL_FALLBACKS=old if fallbacks == "the previous Main" else new)
    ctx.tool_schemas[:] = ctx.tools.schemas()
    old_leave = catalogue_optional(ctx)
    controller.overrides["main"] = {"model": new, "use_local": False}
    with ua.bind_physical_attempt_context(loop._physical_context_for_fit(
            loop._measure_round_main_fit(ctx, automatic_pass_used=False))):
        prepared = _reprepare_waiting_main(ctx, {"model": new, "use_local": False, "model_role": "main",
            "messages": copy.deepcopy(ctx.messages), "tools": copy.deepcopy(ctx.tool_schemas),
            **({"tools_optional": True} if old_leave else {})})
    walks = loop_model_call._fallback_route_follows(ctx, refused=True)
    remote = install_http(_Ollama(["completion"], reply=_refusing))
    sent = prepared.kwargs
    try:
        chat(messages=copy.deepcopy(sent["messages"]), tools=sent["tools"], tools_optional=sent.get("tools_optional", False))
        outcome = "answer"
    except httpx.HTTPStatusError as exc:
        outcome = exc.response.status_code
    assert walks is (fallbacks == "the previous Main") and sent["tools"]
    assert bool(remote.posts[-1].get("tools")) is walks and outcome == (400 if walks else "answer")


@pytest.mark.parametrize("history", ["a repeated Switch, two 503s", "two cards, a 500 on the manifest read"])
def test_every_physical_attempt_reads_the_leave_for_the_routes_that_remain(main_call, monkeypatch, install_http,  # noqa: F811
                                                                             history):
    """Astra (S5 r3, 3.1 and 1b): after a wait card's Switch to a tool-less native Ollama model while the previous Main
    stays an available Fallback, every later send of the call (a retry after a transient 5xx; a send whose role
    override already matches, so nothing prepares it again) reads the leave for the route it takes: each Ollama send
    carries the catalogue, as on the development branch, and the Fallback answers the round."""
    from ouroboros import loop_llm_call
    from tests._native_model_testing import ROUTE, _loop_tools, _run_denial_loop, result
    from tests._shared import saved_settings

    ctx, gateway, owner, events, decide, _ = main_call
    old, new = ctx.active_model, "openai-compatible::mock-model"
    two_cards = history.startswith("two cards")
    if not two_cards:  # exactly the override an earlier Switch to this subscription's Auto account wrote
        owner.overrides["main"] = {"model": old, "use_local": False, "model_account_override": ""}
    saved_settings(monkeypatch, ctx.drive_root, OUROBOROS_MODEL=old, OUROBOROS_MODEL_FALLBACKS=old,
                   OPENAI_COMPATIBLE_BASE_URL="http://127.0.0.1:11434/v1", OPENAI_COMPATIBLE_API_KEY="test-only",
                   OUROBOROS_TASK_REVIEW_MODE="off", OUROBOROS_CONTEXT_MODE="max", MCP_ENABLED="false")
    tools = _loop_tools(ctx, owner)
    tools._ctx.task_metadata, tools._ctx.is_direct_chat, tools._ctx.model_wait_context = {"model_role": "main"}, True, owner
    owner.worker_slot_held = False
    failures = (1, 500, "read manifest: input/output error") if two_cards else (2, 503, "the server is temporarily overloaded")

    def reply(body):
        if len(server.posts) <= failures[0]:
            return httpx.Response(failures[1], json={"error": failures[2]})
        return _refusing(body)
    server = install_http(_Ollama(["completion"], reply=reply))
    spent = result(outcome="failed", route=ROUTE, problem={"code": "subscription_window_exhausted",
                                                           "message": "subscription_window_exhausted"})
    answer, primed = result(), result()
    answer["message"] = {"role": "assistant", "content": "Answer from the configured fallback."}
    primed["message"] = {"role": "assistant", "content": "Previous call completed."}
    gateway.results = [spent, primed, spent, answer, answer] if two_cards else [spent, answer, answer]
    gateway.dispatch = (["not_started", "response_received"] if two_cards else []) + [
        "not_started", "response_received", "response_received"]
    monkeypatch.setattr(ua, "estimate_cost_optional", lambda *a, **kw: 0.0)
    monkeypatch.setattr(loop_llm_call, "_retry_backoff_sec", lambda *_: 0)
    cards = []

    def choose(*_args, **_kwargs):
        rows = [row for row in events.queue if row.get("type") == "task_model_wait"]
        if rows and rows[-1]["wait_id"] not in {wait for wait, _ in cards} and len(cards) < (2 if two_cards else 1):
            chosen = old if two_cards and not cards else new
            status = decide({"request_id": f"choice-{len(cards)}", "decision_id": "model_wait:task-one:" + rows[-1]["wait_id"],
                             "revision": rows[-1]["revision"], "action": "switch", "model": chosen,
                             "credential_profile_id": "", "use_local": False, "persist_role": False}).status_code
            cards.append((rows[-1]["wait_id"], status))
        return {}
    monkeypatch.setattr(ctx.llm, "claudexor_model_catalog", choose)
    if two_cards:  # an earlier Main call of the same task took the first card
        with owner.register_reprepare("main", lambda kwargs: kwargs):
            greeting, _ = ctx.llm.chat(messages=[{"role": "user", "content": "hello"}], model=old, model_role="main",
                                       tools=None, use_local=False, max_tokens=64)
        assert greeting["content"] == "Previous call completed."
    out, _usage, _trace = _run_denial_loop(ctx, tools, events)
    assert [status for _, status in cards] == [202] * len(cards) and cards
    assert server.posts and all(post.get("tools") for post in server.posts), [len(p.get("tools") or []) for p in server.posts]
    assert "Answer from the configured fallback." in out and len(gateway.uploads[-1][0].get("tools", [])) > 0


@pytest.mark.parametrize("moment", ["the server's slot wait", "the inner alternating copy"])
def test_the_leave_is_read_where_the_wire_request_is_built(main_call, monkeypatch, install_http, moment):  # noqa: F811
    """No Fallback is configured when the round is prepared and the owner saves one while the tool-less
    native Ollama send waits for the server's one slot, or between #4770's ordinary copy (a 500) and its
    alternating copy. The request built after that moment carries the catalogue, Ollama refuses it and
    the Fallback answers the round with its tools."""
    from contextlib import contextmanager
    from ouroboros import loop_llm_call, model_concurrency as mc
    from tests._native_model_testing import _loop_tools, _run_denial_loop, result
    from tests._shared import saved_settings

    ctx, gateway, owner, events, _decide, _ = main_call
    other, native, slot = ctx.active_model, "openai-compatible::mock-model", moment.endswith("slot wait")
    saved_settings(monkeypatch, ctx.drive_root, OUROBOROS_MODEL=native, OUROBOROS_MODEL_FALLBACKS="",
                   OPENAI_COMPATIBLE_BASE_URL="http://127.0.0.1:11434/v1", OPENAI_COMPATIBLE_API_KEY="test-only",
                   OUROBOROS_TASK_REVIEW_MODE="off", OUROBOROS_CONTEXT_MODE="max", MCP_ENABLED="false",
                   OUROBOROS_MODEL_MAX_CONCURRENCY="1")
    tools = _loop_tools(ctx, owner)
    tools._ctx.task_model_override, tools._ctx.task_metadata = native, {"model_role": "main"}
    tools._ctx.model_wait_context, tools._ctx.is_direct_chat, owner.worker_slot_held = owner, True, False
    seen = []

    def reply(body):
        if not slot and not seen:
            seen.append(_owner_saves_fallback(ctx, other))
            return httpx.Response(500, json={"error": "read manifest: input/output error"})
        return _refusing(body)
    server = install_http(_Ollama(["completion"], reply=reply, template_source="gguf_chat_template"))
    good = result()
    good["message"] = {"role": "assistant", "content": "Fallback did the work."}
    gateway.results, gateway.dispatch = [good, good], ["response_received", "response_received"]
    monkeypatch.setattr(ua, "estimate_cost_optional", lambda *a, **kw: 0.0)
    monkeypatch.setattr(loop_llm_call, "_retry_backoff_sec", lambda *_: 0)
    if slot:
        real_slot, real_note, holder = mc.model_call_slot, mc._Waiter.note, []

        def note(self, admitted=False):
            if self.queued and not admitted and holder:
                seen.append(_owner_saves_fallback(ctx, other))
                holder.pop().__exit__(None, None, None)
            return real_note(self, admitted)

        @contextmanager
        def occupied(*args, **kw):
            if "11434" in str((kw.get("route") or {}).get("base_url", "")) or args[0] == native:
                if not seen and not holder:
                    holder.append(real_slot(*args, **kw))
                    holder[0].__enter__()
            try:
                with real_slot(*args, **kw) as granted:
                    yield granted
            finally:
                if holder:
                    holder.pop().__exit__(None, None, None)
        monkeypatch.setattr(mc._Waiter, "note", note)
        monkeypatch.setattr(mc, "model_call_slot", occupied)
    out, _usage, _trace = _run_denial_loop(ctx, tools, events)
    assert seen == [other], seen
    assert server.posts[-1].get("tools"), [len(p.get("tools") or []) for p in server.posts]
    assert "Fallback did the work." in out and len(gateway.uploads[-1][0].get("tools", [])) > 0


def _owner_saves_fallback(ctx, model):
    """The owner saves a working Fallback in Settings (the real settings writer), while a send waits."""
    import json

    from ouroboros import config
    from ouroboros.gateway.owner_settings import _owner_write_settings

    key = "OUROBOROS_MODEL_FALLBACKS"
    _owner_write_settings({**json.loads(config.SETTINGS_PATH.read_text()), key: model}, authored_keys=(key,),
                          drive_root=ctx.drive_root)
    return config.runtime_setting(key, "")


def _tool_answer(result):
    work, answer = result(), result()
    work["message"] = {"role": "assistant", "content": "", "tool_calls": [{"id": "working-fallback", "type": "function",
                       "function": {"name": "list_available_tools", "arguments": "{}"}}]}
    answer["message"] = {"role": "assistant", "content": "Answer from the configured fallback."}
    return work, answer


def _ran_the_tool(gateway, out):
    executed = [m.get("tool_call_id") for payload, _ in gateway.uploads for m in payload.get("messages", [])
                if m.get("role") == "tool"]
    return "working-fallback" in executed and "Answer from the configured fallback." in out


@pytest.mark.parametrize("moment", ["the server's slot wait", "the inner alternating copy"])
def test_a_switchs_send_reads_the_leave_after_its_wait(main_call, monkeypatch, install_http, moment):  # noqa: F811
    """Astra (S5 r5, 2.1): the owner switches a waiting Main to a tool-less native Ollama model with no Fallback set,
    then saves a working Fallback while the send waits for the server's one slot (or between #4770's ordinary copy and
    its alternating copy). The send prepared again after the Switch hands the wire the reader, not a value: the copy
    that leaves after that moment carries the catalogue, Ollama refuses it and the Fallback runs the tool, as on the
    development branch."""
    from contextlib import contextmanager
    from ouroboros import loop_llm_call, model_concurrency as mc
    from tests._native_model_testing import ROUTE, _loop_tools, _run_denial_loop, result
    from tests._shared import saved_settings

    ctx, gateway, owner, events, decide, _ = main_call
    old, new, slot = ctx.active_model, "openai-compatible::mock-model", moment.endswith("slot wait")
    saved_settings(monkeypatch, ctx.drive_root, OUROBOROS_MODEL=old, OUROBOROS_MODEL_FALLBACKS="",
                   OPENAI_COMPATIBLE_BASE_URL="http://127.0.0.1:11434/v1", OPENAI_COMPATIBLE_API_KEY="test-only",
                   OUROBOROS_TASK_REVIEW_MODE="off", OUROBOROS_CONTEXT_MODE="max", MCP_ENABLED="false",
                   OUROBOROS_MODEL_MAX_CONCURRENCY="1")
    tools = _loop_tools(ctx, owner)
    tools._ctx.task_metadata, tools._ctx.is_direct_chat, tools._ctx.model_wait_context = {"model_role": "main"}, True, owner
    owner.worker_slot_held = False
    saved, cards = [], []

    def reply(body):
        if not slot and not saved:
            saved.append(_owner_saves_fallback(ctx, old))
            return httpx.Response(500, json={"error": "read manifest: input/output error"})
        return _refusing(body)
    server = install_http(_Ollama(["completion"], reply=reply, template_source="gguf_chat_template"))
    spent = result(outcome="failed", route=ROUTE, problem={"code": "subscription_window_exhausted",
                                                           "message": "subscription_window_exhausted"})
    work, answer = _tool_answer(result)
    gateway.results, gateway.dispatch = [spent, work, answer, answer], ["not_started"] + ["response_received"] * 3
    monkeypatch.setattr(ua, "estimate_cost_optional", lambda *a, **kw: 0.0)
    monkeypatch.setattr(loop_llm_call, "_retry_backoff_sec", lambda *_: 0)

    def choose(*_args, **_kwargs):
        rows = [row for row in events.queue if row.get("type") == "task_model_wait"]
        if rows and not cards:
            cards.append(decide({"request_id": "once", "decision_id": "model_wait:task-one:" + rows[-1]["wait_id"],
                                 "revision": rows[-1]["revision"], "action": "switch", "model": new,
                                 "credential_profile_id": "", "use_local": False, "persist_role": False}).status_code)
        return {}
    monkeypatch.setattr(ctx.llm, "claudexor_model_catalog", choose)
    if slot:  # another holder takes the one slot; the owner saves, and it is released, while this send queues
        real_slot, real_note, holder = mc.model_call_slot, mc._Waiter.note, []

        def note(self, admitted=False):
            if self.queued and not admitted and holder:
                saved.append(_owner_saves_fallback(ctx, old))
                holder.pop().__exit__(None, None, None)
            return real_note(self, admitted)

        @contextmanager
        def occupied(*args, **kw):
            if "11434" in str((kw.get("route") or {}).get("base_url", "")) or args[0] == new:
                if not saved and not holder:
                    holder.append(real_slot(*args, **kw))
                    holder[0].__enter__()
            try:
                with real_slot(*args, **kw) as granted:
                    yield granted
            finally:
                if holder:
                    holder.pop().__exit__(None, None, None)
        monkeypatch.setattr(mc._Waiter, "note", note)
        monkeypatch.setattr(mc, "model_call_slot", occupied)
    out, _usage, _trace = _run_denial_loop(ctx, tools, events)
    assert cards == [202] and saved == [old]
    assert server.posts and server.posts[-1].get("tools"), [len(p.get("tools") or []) for p in server.posts]
    assert _ran_the_tool(gateway, out), out


@pytest.mark.parametrize("inside", ["accounting", "evidence"])
def test_an_ordinary_main_reads_the_leave_after_store_writes(main_call, monkeypatch, install_http, inside):  # noqa: F811
    """Astra (S5 r5, 2.6): Main is a tool-less native Ollama model and no Fallback is set when the request is built;
    while it waits for a usage or evidence write the owner saves a working Fallback. The wire reads the leave after
    that wait: no copy leaves without the catalogue, Ollama refuses the one with it and the Fallback runs the tool."""
    from contextlib import contextmanager
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from ouroboros import _usage_wait as admission, llm_attempt, llm_ollama, loop_llm_call
    from tests._native_model_testing import _loop_tools, _run_denial_loop, result
    from tests._shared import saved_settings
    from tests.test_usage_lock_continuity import held_lock

    ctx, gateway, owner, events, _decide, _ = main_call
    other, native = ctx.active_model, "openai-compatible::mock-model"
    saved_settings(monkeypatch, ctx.drive_root, OUROBOROS_MODEL=native, OUROBOROS_MODEL_FALLBACKS="",
                   OPENAI_COMPATIBLE_BASE_URL="http://127.0.0.1:11434/v1", OPENAI_COMPATIBLE_API_KEY="test-only",
                   OUROBOROS_TASK_REVIEW_MODE="off", OUROBOROS_CONTEXT_MODE="max", MCP_ENABLED="false",
                   OUROBOROS_MODEL_MAX_CONCURRENCY="1")
    tools = _loop_tools(ctx, owner)
    tools._ctx.task_model_override, tools._ctx.task_metadata = native, {"model_role": "main"}
    tools._ctx.model_wait_context, tools._ctx.is_direct_chat, owner.worker_slot_held = owner, True, False
    server = install_http(_Ollama(["completion"], reply=_refusing))
    work, answer = _tool_answer(result)
    gateway.results, gateway.dispatch = [work, answer, answer], ["response_received"] * 3
    monkeypatch.setattr(ua, "estimate_cost_optional", lambda *a, **kw: 0.0)
    monkeypatch.setattr(loop_llm_call, "_retry_backoff_sec", lambda *_: 0)
    execute, hold, release, saved = llm_attempt._execute_candidate, admission._hold, [], []

    def contended(request, send, before_dispatch):  # another thread holds the accounting store for the first send
        if not saved and not release and "mock-model" in request.model:
            with held_lock(ctx.drive_root, timeout=8) as signal:
                release.append(signal)
                try:
                    return execute(request, send, before_dispatch)
                finally:
                    release.pop()
        return execute(request, send, before_dispatch)

    def waiting(waiter, phase, started, episode):
        if phase == "entered" and release and not saved:
            saved.append(_owner_saves_fallback(ctx, other))
            release[0].set()
        return hold(waiter, phase, started, episode)
    if inside == "accounting":
        monkeypatch.setattr(llm_attempt, "_execute_candidate", contended)
        monkeypatch.setattr(admission, "_hold", waiting)
    else:
        transaction, sequence = ce._store_transaction, llm_ollama._send_load_sequence
        holding, contending = Event(), Event()
        entering = False

        def hold_evidence():
            with transaction(ce.canonical_evidence_root()):
                holding.set()
                assert contending.wait(5) and not server.posts
                saved.append(_owner_saves_fallback(ctx, other))

        @contextmanager
        def observed(root):
            if entering and not contending.is_set():
                acquired = ce._STORE_LOCK.acquire(blocking=False)
                if acquired:
                    ce._STORE_LOCK.release()
                assert not acquired, "the evidence writer did not meet the held lock"
                contending.set()
            with transaction(root):
                yield

        def write(*args, **kwargs):
            nonlocal entering
            if saved or not args[-1]:  # only the first withheld copy owns this contention
                return sequence(*args, **kwargs)
            with ThreadPoolExecutor(1) as pool:
                holder = pool.submit(hold_evidence)
                assert holding.wait(5)
                entering = True
                try:
                    statement = sequence(*args, **kwargs)
                finally:
                    entering = False
                holder.result(timeout=5)
                return statement

        monkeypatch.setattr(ce, "_store_transaction", observed)
        monkeypatch.setattr(llm_ollama, "_send_load_sequence", write)
    out, _usage, _trace = _run_denial_loop(ctx, tools, events)
    assert saved == [other]
    assert server.posts and all(p.get("tools") for p in server.posts), [len(p.get("tools") or []) for p in server.posts]
    assert _ran_the_tool(gateway, out), out


@pytest.mark.parametrize("flaky", [False, True], ids=["queued-cloud", "intermittent-final-show"])
def test_main_sends_one_copy_using_fresh_ollama_metadata_after_waiting(
        main_call, monkeypatch, install_http, flaky):  # noqa: F811
    """A transient failure can renew the omission once; a cloud tag needs a released copy and a full catalogue."""
    from contextlib import contextmanager

    from ouroboros import llm_ollama, loop_llm_call, model_concurrency as mc, net_transport
    from tests._native_model_testing import _loop_tools, _run_denial_loop
    from tests._shared import saved_settings

    ctx, gateway, owner, events, _decide, _ = main_call
    native = "openai-compatible::mock-model"
    saved_settings(monkeypatch, ctx.drive_root, OUROBOROS_MODEL=native, OUROBOROS_MODEL_FALLBACKS="",
                   OPENAI_COMPATIBLE_BASE_URL=TARGET["base_url"], OPENAI_COMPATIBLE_API_KEY="test-only",
                   OUROBOROS_TASK_REVIEW_MODE="off", OUROBOROS_CONTEXT_MODE="max", MCP_ENABLED="false",
                   OUROBOROS_MODEL_MAX_CONCURRENCY="1")
    tools = _loop_tools(ctx, owner)
    tools._ctx.task_model_override, tools._ctx.task_metadata = native, {"model_role": "main"}
    tools._ctx.model_wait_context, tools._ctx.is_direct_chat, owner.worker_slot_held = owner, True, False
    peer, posts, switched, holder, copies = _Ollama(["completion"]), [], [], [], []
    peer.reply = lambda body: completed() if peer.shown.get("remote_model") else _refusing(body)

    def serve(request):
        if flaky and switched and request.url.path == "/api/show" and (len(peer.shows) - switched[0][0]) % 2 == 0:
            peer.shows.append(json.loads(request.content))
            return httpx.Response(503, json={"error": "temporary metadata failure"})
        if request.url.path == "/api/chat":
            posts.append((net_transport._SEND_CUT.get(), bool(peer.shown.get("remote_model"))))
        return peer(request)

    install_http(serve)
    monkeypatch.setattr(ua, "estimate_cost_optional", lambda *_a, **_kw: 0.0)
    monkeypatch.setattr(loop_llm_call, "_retry_backoff_sec", lambda *_: 0)
    real_slot, real_note = mc.model_call_slot, mc._Waiter.note
    prepare = llm_ollama._prepare

    def prepared(*args, **kwargs):
        payload, request = prepare(*args, **kwargs)
        copies.append((payload, copy.deepcopy(payload), request.candidate_raw_sha256))
        return payload, request

    def note(waiter, admitted=False):
        if waiter.queued and not admitted and holder:
            switched.append((len(peer.shows), len(posts)))
            if not flaky:
                peer.shown.update(remote_model="mock-model", remote_host="https://ollama.com:443",
                                  manifests=[{"selected": True, "digest": "sha256:cloud"}])
            holder.pop().__exit__(None, None, None)
        return real_note(waiter, admitted)

    @contextmanager
    def occupied(*args, **kwargs):
        if copies and not switched and not holder:
            holder.append(real_slot(*args, **kwargs))
            holder[-1].__enter__()
        try:
            with real_slot(*args, **kwargs) as granted:
                yield granted
        finally:
            if holder:
                holder.pop().__exit__(None, None, None)

    monkeypatch.setattr(mc._Waiter, "note", note)
    monkeypatch.setattr(mc, "model_call_slot", occupied)
    monkeypatch.setattr(llm_ollama, "_prepare", prepared)
    text, _usage, _trace = _run_denial_loop(ctx, tools, events)
    [(before_show, before_post)] = switched
    assert before_show and before_post == 0 and len(peer.shows) > before_show
    assert text == "391" and len(posts) == 1 and not gateway.creates
    assert bool(peer.posts[0].get("tools")) is not flaky
    if flaky:
        assert len(peer.shows) - before_show == 2  # failed confirmation, then the same tag confirmed fresh
    else:
        assert posts == [(None, True)]
    assert [bool(saved.get("tools")) for _, saved, _ in copies] == ([False] if flaky else [False, True])
    assert all(payload == saved for payload, saved, _ in copies) and len({sha for _, _, sha in copies}) == len(copies)


def test_a_lookahead_that_first_finds_native_ollama_prices_an_original_as_the_note_its_send_carries(
        install_http, monkeypatch):  # noqa: F811
    """A video original no earlier read mapped reaches the forced rail's lookahead, which is where this route is first
    found to be native Ollama: the priced copy is the native request with the original as the note the send itself
    makes (``omit_unmapped_originals``), and pricing sends nothing (Carbon, 2026-12-11)."""
    from ouroboros.llm import LLMClient
    from ouroboros.tools.vision_media import media_part
    from tests._ollama import _compatible_target
    from tests._vision_media_fixtures import MP4

    server = install_http(_Ollama(["completion"]))
    _compatible_target(monkeypatch, "http://127.0.0.1:11434/v1")

    def priced(part):
        return task_pacing.prospective_wrapup_attempt_request(
            llm=LLMClient(), messages=[{"role": "user", "content": [{"type": "text", "text": "When does it start?"}, part]}],
            model="openai-compatible::mock-model", reasoning_effort="high", tools=TOOLS, tools_optional=lambda: False)

    with_original = priced(media_part(MP4, "video/mp4", "video", "clip.mp4"))
    as_note = priced({"type": "text", "text": "[original omitted from this request: Ouroboros's adapter for the native "
                                              "Ollama chat wire has no form for it.]"})
    assert with_original.candidate_raw_sha256 == as_note.candidate_raw_sha256
    assert not server.posts, "pricing sends nothing"

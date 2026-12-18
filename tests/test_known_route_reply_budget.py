"""Known 80k routes budget both the request and its reply, including unbound helpers."""
import json
import math
from types import SimpleNamespace

import pytest

from ouroboros import capability_evidence as ce, context_fit, usage_accounting as ua
from ouroboros.llm import LLMClient
from tests._first_contact import ANSWER, _episode, _run
from tests._work_life import _unmarked
from tests.system_e2e.harness import MOCK_SLUG, ScriptedStubModel, StubHttpError

WINDOW = 80_000


@pytest.mark.parametrize("catalog,refusal,expected_reply", [(20000, 0, 65536), (80000, 0, 35000),
    (0, 80000, 35000), (120000, 80000, 35000)])
def test_helper_acceptance_is_not_total_capacity(tmp_path, monkeypatch, catalog, refusal, expected_reply):
    from ouroboros import context_window
    from ouroboros.response_limits import dispatch_target
    from ouroboros.config import runtime_settings
    with ScriptedStubModel(final_answer=ANSWER) as server:
        episode = _episode(tmp_path, monkeypatch, server)
        target = dispatch_target(MOCK_SLUG, runtime_settings())
        route = dict(provider="openai-compatible", model=MOCK_SLUG, base_url=server.base_url,
                     options={}, use_local=False)
        scope = context_window.route_observation_scope(route, runtime_settings())
        evidence = ce.CapabilityEvidence(catalog, "confirmed", ce.SOURCE_PROVIDER_METADATA,
            episode.plan.route_fp, MOCK_SLUG, "openai-compatible", ts=ce.utc_now_iso())
        monkeypatch.setattr(ce, "probe", lambda *a, **kw: evidence)
        context_window.record_observation(episode.drive, scope, accepted=40000)
        if refusal:
            context_window.record_observation(episode.drive, scope, refused=refusal, kind="input")
        # Pin only the estimator for the review's exact 35k case; dispatch/SDK/HTTP stay real.
        monkeypatch.setattr(context_fit, "bounded_prompt_tokens_for_payload", lambda *a, **kw: 35000)
        sent = []
        original = server._completion
        def completion(body):
            sent.append(body)
            return original(body)
        server._completion = completion
        with ua.usage_scope(ua.UsageScope(drive_root=episode.drive, task_id="helper", root_task_id="helper")):
            result, _ = LLMClient(api_key="unused-keyless").chat(
                [{"role": "user", "content": "a" * 140000}], MOCK_SLUG, max_tokens=65536)
        assert target["provider"] == "openai-compatible" and ANSWER in str(result)
        assert len(sent) == 1 and sent[0]["max_tokens"] == expected_reply


class StrictWindowServer(ScriptedStubModel):
    """Real HTTP/SDK boundary; token usage is denser than the host's chars/4 proxy."""
    def __init__(self, *, chars_per_token=3.5):
        super().__init__(final_answer=ANSWER)
        self.window_tokens = WINDOW
        self.chars_per_token = chars_per_token
        self.posts = []

    def _completion(self, body):
        chars = len(json.dumps({"messages": body.get("messages"), "tools": body.get("tools")}, ensure_ascii=False))
        count = math.ceil(chars / self.chars_per_token)
        reply = body.get("max_tokens") or body.get("max_completion_tokens")
        self.posts.append({"input": count, "reply": reply})
        if count + reply > WINDOW:
            raise StubHttpError(400, f"input length and max_tokens exceed context limit: {count} + {reply} > {WINDOW}")
        result = super()._completion(body)
        result["usage"] = {"prompt_tokens": count, "completion_tokens": 5, "total_tokens": count + 5}
        return result


@pytest.mark.parametrize("role", ["main", "consciousness", "subagent:fixture"])
def test_each_agent_role_sends_input_and_reply_within_80k(tmp_path, monkeypatch, role):
    with StrictWindowServer() as server:
        episode = _episode(tmp_path, monkeypatch, server)
        episode.task["model_role"] = role
        if role == "consciousness":
            episode.task["usage_category"] = "consciousness"
        if role.startswith("subagent:"):
            episode.task["delegation_role"] = "subagent"
        episode.plan = context_fit.build_context_fit_plan(
            SimpleNamespace(repo_dir=episode.tools._ctx.repo_dir, drive_root=episode.drive),
            episode.plan.core, episode.task, preferred_mode="max", route_resolver=context_fit.resolve_context_fit_route,
            tool_schemas=json.loads(episode.plan.start_tool_schemas_json))
        episode.tools._ctx.context_fit_plan = episode.plan
        text, _usage, _trace = _run(episode)
    assert ANSWER in str(text)
    assert episode.plan.view_kind == {"main": "owner_turn", "consciousness": "own_wake", "subagent:fixture": "child"}[role]
    assert server.posts and all(post["input"] + post["reply"] <= WINDOW for post in server.posts)


def test_unbound_helper_uses_known_window_and_its_own_accepted_density(tmp_path, monkeypatch):
    with StrictWindowServer(chars_per_token=2.5) as server:
        episode = _episode(tmp_path, monkeypatch, server)  # reads metadata through the normal start
        before = ce._read(ce.canonical_evidence_root()).get("token_density", {})
        assert not any(pair.get("view_kind") == "helper" for value in before.values() for pair in value.get("pairs", []))
        import httpx
        fetched = []

        def recorded_get(url, *_args, **_kwargs):  # the metadata readers' own client; every read fails busy
            fetched.append(url)
            raise httpx.ConnectError("busy", request=httpx.Request("GET", url))

        monkeypatch.setattr("httpx.get", recorded_get)
        ce.probe(ce.canonical_evidence_root(), provider="openai-compatible", model=MOCK_SLUG,
                 base_url=server.base_url, force=True)
        assert fetched, "a forced start read reaches the metadata client: the recorder is live"
        fetched.clear()
        client = LLMClient(api_key="unused-keyless")
        scope = ua.UsageScope(drive_root=episode.drive, task_id="helper", root_task_id="helper", category="task")
        with ua.usage_scope(scope):
            first, _ = client.chat([{"role": "user", "content": "a" * 40_000}], MOCK_SLUG, max_tokens=65_536)
            assert ANSWER in str(first)
            density, basis = ce.resolve_main_token_density(ce.canonical_evidence_root(), episode.plan.route_fp,
                                                           MOCK_SLUG, estimate_tokens=18_100, view_kind="helper",
                                                           tokenizer=episode.plan.density_scope)
            assert basis == "fresh_route_usage" and density > 1.5
            # A helper observation cannot calibrate a consciousness or ordinary memory view.
            assert ce.resolve_main_token_density(ce.canonical_evidence_root(), episode.plan.route_fp,
                                                 MOCK_SLUG, estimate_tokens=18_100, view_kind="own_wake",
                                                 tokenizer=episode.plan.density_scope)[1] == "cold_estimate"
            second, _ = client.chat([{"role": "user", "content": "a" * 72_000}], MOCK_SLUG, max_tokens=65_536)
            assert ANSWER in str(second)
    assert not fetched, "helper finalization must not fetch metadata"
    assert len(server.posts) == 2
    assert all(post["input"] + post["reply"] <= WINDOW for post in server.posts)
    assert server.posts[1]["reply"] < WINDOW - 18_000 - 10_000  # calibrated, not the cold host estimate



def test_a_helper_attempt_builds_its_window_context_once(tmp_path, monkeypatch):
    from ouroboros import llm_attempt, llm_helper_window

    built, original = [], llm_helper_window._helper_attempt_context

    def counted(target, payload):
        built.append(payload.get("max_tokens"))
        return original(target, payload)

    with StrictWindowServer(chars_per_token=2.5) as server:
        episode = _episode(tmp_path, monkeypatch, server)
        monkeypatch.setattr(llm_attempt, "_helper_attempt_context", counted)
        monkeypatch.setattr(llm_helper_window, "_helper_attempt_context", counted)
        scope = ua.UsageScope(drive_root=episode.drive, task_id="helper", root_task_id="helper", category="task")
        with ua.usage_scope(scope):
            text, _ = LLMClient(api_key="unused-keyless").chat(
                [{"role": "user", "content": "a" * 40_000}], MOCK_SLUG, max_tokens=65_536)
    assert ANSWER in str(text)
    assert len(server.posts) == 1 and len(built) == 1, built  # priced once; its request reuses that context


def test_a_main_attempt_leaves_no_priced_candidate_behind(monkeypatch):
    """Main brings its own context: nothing is bound for its candidate, before or after its request is built."""
    from ouroboros import llm_attempt, llm_helper_window
    from ouroboros.request_wire_recovery import request_wire_call_scope

    physical = ua.PhysicalAttemptContext(profile="owner_max", rendered_mode="max", measurement_basis="cold_estimate",
        route_fp="route", round_id="round", target_total_tokens=None, capacity_total_tokens=1_000_000,
        context_target_miss=False, automatic_pass_used=False)
    target = {"provider": "openai-compatible", "resolved_model": "fixture", "base_url": "http://127.0.0.1:1/v1"}
    from ouroboros.response_limits import ResponseLimit
    monkeypatch.setattr("ouroboros.response_limits.response_limit_for_target", lambda *_a, **_kw: ResponseLimit())
    llm_helper_window._PRICED.set((None, None))
    with request_wire_call_scope(), ua.bind_physical_attempt_context(physical):
        candidate = llm_attempt._finalized_physical_candidate(
            target, {"model": "fixture", "messages": [{"role": "user", "content": "x" * 4096}], "max_tokens": 1000},
            "chat.completions")
        assert llm_helper_window._PRICED.get() == (None, None)
        assert llm_attempt._attempt_request(target, candidate).physical_context is physical
    assert llm_helper_window._PRICED.get() == (None, None)

def test_final_admission_charges_the_wire_reply_not_only_the_nano_floor():
    from ouroboros.llm_attempt import main_context_fit_refusal
    physical = ua.PhysicalAttemptContext(profile="task_local_nano", rendered_mode="nano",
        measurement_basis="fresh_route_usage", route_fp="route", round_id="round", target_total_tokens=None,
        capacity_total_tokens=WINDOW, context_target_miss=False, automatic_pass_used=False,
        measurement_density=1.5, response_reserve_tokens=8192)
    request = ua.AttemptRequest(model=MOCK_SLUG, provider="openai-compatible", physical_context=physical,
                                prompt_tokens_bounded_estimate=40_000, max_completion_tokens=25_000,
                                candidate_measurement_kind="canonical_json_v1")
    refused = main_context_fit_refusal(request)
    assert refused is not None and refused["predicted_free_tokens"] == -5_000
    from dataclasses import replace
    assert main_context_fit_refusal(replace(request, candidate_measurement_kind="opaque")) is None
    # Native subscriptions seal canonical JSON too; their logical ceiling is not sent as max_tokens.
    assert main_context_fit_refusal(replace(request, provider="claudexor")) is None


def test_unbound_helper_sends_intact_input_for_the_servers_typed_refusal(tmp_path, monkeypatch):
    from openai import BadRequestError
    from ouroboros.loop_llm_call import classify_llm_exception
    with StrictWindowServer() as server:
        episode = _episode(tmp_path, monkeypatch, server)
        client = LLMClient(api_key="unused-keyless")
        original = [{"role": "user", "content": "keep this whole source " * 16_000}]
        snapshot = json.dumps(original)
        with ua.usage_scope(ua.UsageScope(drive_root=episode.drive, task_id="large-helper", root_task_id="large-helper")):
            with pytest.raises(BadRequestError) as caught:
                client.chat(original, MOCK_SLUG, max_tokens=65_536)
        assert len(server.posts) == 1
        assert json.dumps(original) == snapshot
        assert classify_llm_exception(caught.value).kind == "context_overflow"


def test_current_local_serving_window_outranks_older_helper_acceptance(tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone
    from ouroboros import config, context_window
    from ouroboros.llm_attempt import bound_reply_allowance
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(context_window, "route_observation_scope", lambda *_, **kw: "local-helper")
    with monkeypatch.context() as older:
        older.setattr(ce, "utc_now_iso", lambda: (datetime.now(timezone.utc) - timedelta(minutes=2)).isoformat())
        context_window.record_observation(tmp_path, "local-helper", accepted=100_000)
    payload = {"messages": [{"role": "user", "content": "a" * 160_000}], "max_tokens": 65_536}
    candidate = bound_reply_allowance({"provider": "local", "resolved_model": "local-model",
        "context_window_confirmed": True, "context_window_tokens": WINDOW}, payload)
    raw = context_fit.bounded_prompt_tokens_for_payload(payload, 0)
    assert candidate["max_tokens"] == WINDOW - raw - 10_000


def test_child_light_and_safety_share_the_parents_learned_window(tmp_path, monkeypatch):
    from ouroboros import consolidator, safety
    with StrictWindowServer() as server:
        server.window_tokens = 0  # parent must learn capacity from the one real SDK refusal
        episode = _episode(tmp_path, monkeypatch, server)
        text, _, _ = _run(episode)
        assert ANSWER in str(text)
        assert sum(p["input"] + p["reply"] > WINDOW for p in server.posts) == 1
        parent_posts = len(server.posts)
        # Same connection, new child's task/plan: it inherits the route receipt, not a parent's plan.
        episode.task.update(id="child", parent_task_id="first-contact", root_task_id="first-contact",
                            delegation_role="subagent", model_role="subagent:fixture")
        episode.tools._ctx.task_id = "child"
        episode.plan = context_fit.build_context_fit_plan(
            SimpleNamespace(repo_dir=episode.tools._ctx.repo_dir, drive_root=episode.drive),
            episode.plan.core, episode.task, preferred_mode="max", route_resolver=context_fit.resolve_context_fit_route,
            tool_schemas=json.loads(episode.plan.start_tool_schemas_json))
        episode.tools._ctx.context_fit_plan = episode.plan
        assert episode.plan.initial_mode == "nano" and episode.plan.view_kind == "child"
        text, _, _ = _run(episode)
        assert ANSWER in str(text) and len(server.posts) > parent_posts
        client = LLMClient(api_key="unused-keyless")
        before_helpers = len(server.posts)
        with ua.usage_scope(ua.UsageScope(drive_root=episode.drive, task_id="child", root_task_id="first-contact")):
            text, _ = consolidator._call_consolidation_llm(client, "a" * 120000, "window inheritance")
            assert ANSWER in text
            ok, detail = safety._run_llm_check("fixture_tool", {"text": "a" * 120000}, [], episode.tools._ctx)
            assert ok, detail
        assert all(p["reply"] < 65536 for p in server.posts[before_helpers:])
        assert len(server.posts) == before_helpers + 2  # both actual helper transports sent
        later = server.posts[parent_posts:]
        assert later and all(p["input"] + p["reply"] <= WINDOW for p in later), later


@pytest.mark.parametrize("model", ["openrouter@work::fixture", "openai::fixture"])
def test_helper_reads_the_canonical_capability_and_selected_account(tmp_path, monkeypatch, model):
    from ouroboros import config, context_window
    from ouroboros.llm_attempt import bound_reply_allowance
    from ouroboros.provider_models import capability_base_url, CONNECTIONS_KEY
    from ouroboros.response_limits import dispatch_target
    settings = {"OPENROUTER_API_KEY": "default-fixture", "OPENAI_API_KEY": "openai-fixture",
                CONNECTIONS_KEY: [{"kind": "openrouter", "name": "work", "api_key": "named-fixture"}]}
    monkeypatch.setattr(config, "runtime_settings", lambda: settings)
    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    target = dispatch_target(model, settings)
    route = dict(provider=target["provider"], model=model, base_url=capability_base_url(model, settings),
                 options={}, use_local=False)
    ce.record_owner_ack(tmp_path, provider=route["provider"], model=model, base_url=route["base_url"], window_tokens=80000)
    if model.startswith("openrouter"):
        default = {**route, "model": "fixture"}
        context_window.record_observation(tmp_path, context_window.route_observation_scope(default, settings), refused=120000)
        scope = context_window.route_observation_scope(route, settings)
        context_window.record_observation(tmp_path, scope, refused=80000)
        assert scope != context_window.route_observation_scope(default, settings)
    monkeypatch.setattr(context_fit, "bounded_prompt_tokens_for_payload", lambda *a, **kw: 35000)
    payload = {"messages": [{"role": "user", "content": "fixture"}], "max_tokens": 65536}
    assert bound_reply_allowance(target, payload)["max_tokens"] == 35000


@pytest.mark.parametrize("main_view", [False, True], ids=["unbound_helper", "main_view"])
def test_a_responses_body_leaves_the_reply_room_of_its_chat_twin(tmp_path, monkeypatch, main_view):
    """A direct OpenAI connection on Responses carries its rows in ``input``, not ``messages``. The helper's known
    window and the reply allowance read every body through ``context_fit.payload_prompt_rows``: the same rows on
    the same route leave the same room, whichever API the connection chose (its capability identity is one)."""
    from contextlib import nullcontext
    from ouroboros import config
    from ouroboros.llm_attempt import bound_reply_allowance
    from ouroboros.response_limits import dispatch_target
    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    rows = [{"role": "system", "content": "fixture rules"}, {"role": "user", "content": "a" * 160_000}]
    room, routes = {}, {}
    for surface, body, field in (
            ("chat_completions", {"messages": rows, "max_completion_tokens": 65_536}, "max_completion_tokens"),
            ("responses", {"input": rows, "max_output_tokens": 65_536, "store": False}, "max_output_tokens")):
        settings = {"OPENAI_API_KEY": "openai-fixture", "OPENAI_API_SURFACE": surface}
        monkeypatch.setattr(config, "runtime_settings", lambda settings=settings: settings)
        target = dispatch_target("openai::fixture", settings)
        routes[surface] = target["capability_route"]
        if surface == "chat_completions":
            ce.record_owner_ack(tmp_path, provider="openai", model="openai::fixture",
                                base_url=target["capability_route"]["base_url"], window_tokens=WINDOW)
        context = ua.PhysicalAttemptContext(profile="task_local_nano", rendered_mode="nano",
            measurement_basis="fresh_route_usage", route_fp="route", round_id="round", target_total_tokens=None,
            capacity_total_tokens=WINDOW, context_target_miss=False, automatic_pass_used=False,
            measurement_density=1.0)
        with ua.bind_physical_attempt_context(context) if main_view else nullcontext():
            room[surface] = bound_reply_allowance(target, body)[field]
    assert routes["responses"] == routes["chat_completions"]
    assert room["responses"] == room["chat_completions"] < WINDOW - 40_000


@pytest.mark.parametrize('declared', [0, 120000])
def test_helper_uses_input_refusal_beside_total(tmp_path, monkeypatch, declared):
    from ouroboros.context_window import record_observation
    from ouroboros.llm_helper_window import _helper_attempt_context
    monkeypatch.setattr(ce, 'canonical_evidence_root', lambda: tmp_path)
    monkeypatch.setattr('ouroboros.context_window.route_observation_scope', lambda *a, **k: 'r')
    monkeypatch.setattr(ce, 'probe', lambda *a, **k: ce.CapabilityEvidence(declared,
        'confirmed' if declared else 'unprobeable', 'metadata', 'r'))
    record_observation(tmp_path, 'r', refused=80000, kind='input')
    context = _helper_attempt_context(dict(provider='openai', model='fixture'), {'messages': [{'role': 'user', 'content':'x'}]})
    assert context is not None and context.capacity_total_tokens == 80000


def _measured_density(plan):
    """This route's stored density at 1.0, witnessed at ten doublings of the start view's size, so whatever input
    a round of it measures has a comparable witness (``capability_evidence.resolve_main_token_density``)."""
    from ouroboros.capability_evidence import MAIN_DENSITY_BASIS, canonical_evidence_root, record_token_density
    from ouroboros.provider_models import normalize_model_identity

    for size in (plan.max_projection.estimated_tokens * 2 ** step for step in range(10)):
        record_token_density(canonical_evidence_root(), normalize_model_identity(plan.model), prompt_chars=size * 4,
                             prompt_tokens=size, route_fp=plan.route_fp, basis=MAIN_DENSITY_BASIS, view_kind=plan.view_kind,
                             tokenizer=plan.density_scope)


def test_vllm_reply_alone_over_window_changes_the_next_real_request(tmp_path, monkeypatch):
    """The ordinary Main entry on stored evidence (#4392 review: Opus A4, Fable A4, Astra): the owner's 90,000 maximum,
    the advertised total and a measured density raise the first request through the real send seam; the serving
    instance's smaller window refuses that reply alone, and the next real request fits it."""
    from pathlib import Path
    from ouroboros.capability_evidence import canonical_evidence_root
    from ouroboros.config import runtime_settings
    from ouroboros.response_limits import dispatch_target, record_response_ack
    sentence = json.loads((Path(__file__).parent / 'fixtures/size_refusals/bodies/'
                           'vllm-0.11.2-max_tokens-alone.body.json').read_text())['error']['message']
    with ScriptedStubModel(final_answer=ANSWER) as server:
        handler = server._server.RequestHandlerClass
        class VllmHandler(handler):
            def _send(self, payload, *, stream=False, status=200):
                if status == 400:
                    payload['error'].update(type='BadRequestError', code=400, param=None)
                return super()._send(payload, stream=stream, status=status)
        server._server.RequestHandlerClass = VllmHandler
        # The route has a known catalogue window, but the serving instance shrank.
        first = _episode(tmp_path, monkeypatch, server)  # the installation and its evidence store
        target = dispatch_target(MOCK_SLUG, runtime_settings())
        record_response_ack(canonical_evidence_root(), provider=target["provider"], model=MOCK_SLUG,
                            base_url=target["base_url"], max_output_tokens=90_000)
        _measured_density(first.plan)
        episode = _episode(tmp_path, monkeypatch, server, chat="reply-alone")  # its start reads that evidence
        assert episode.plan.window_record.total.tokens == server.window_tokens
        posts = []
        complete = server._completion
        def completion(body):
            count = math.ceil(len(json.dumps({'messages': body.get('messages'), 'tools': body.get('tools')},
                                            ensure_ascii=False)) / 1000)  # synthetic tokenizer: input fits, reply alone does not
            reply = body.get('max_tokens') or body.get('max_completion_tokens')
            posts.append({'input': count, 'reply': reply, 'body': body})
            if count + reply > WINDOW:
                message = sentence.replace('90000', str(reply)).replace('1000', str(count))
                raise StubHttpError(400, message)
            return complete(body)
        server._completion = completion
        text, usage, _ = _run(episode)
    assert posts[0]['reply'] == 90_000 > WINDOW  # the measured round's own raise, proven at the send
    assert len(posts) > 1, (text, [(p['input'], p['reply']) for p in posts])
    assert posts[1]['body'] != posts[0]['body']
    assert posts[1]['reply'] <= WINDOW - posts[1]['input'], [(p['input'], p['reply']) for p in posts]
    assert ANSWER in str(text)


@pytest.mark.parametrize("stated", [True, False])
def test_a_refused_raised_reply_is_resent_with_its_view_at_the_reserve(tmp_path, monkeypatch, stated):
    """#4522 review wave 2 (Opus C1, Fable, Astra), on the real loop and send seam: a serving window smaller than the
    believed one refuses the raised reply alone. The next real request is the same view, plus the host's report of
    that refusal, at 65,536: no memory pass, no mode change, and it is answered."""
    from ouroboros import loop_model_call
    from ouroboros.capability_evidence import canonical_evidence_root
    from ouroboros.config import runtime_settings
    from ouroboros.response_limits import dispatch_target, record_response_ack

    with ScriptedStubModel(final_answer=ANSWER) as server:
        handler = server._server.RequestHandlerClass

        class TypedHandler(handler):
            def _send(self, payload, *, stream=False, status=200):
                if status == 400 and not stated:  # OpenAI's typed refusal without numbers
                    payload["error"].update(type="invalid_request_error", code="context_length_exceeded", param=None)
                return super()._send(payload, stream=stream, status=status)
        server._server.RequestHandlerClass = TypedHandler
        first = _episode(tmp_path, monkeypatch, server)
        target = dispatch_target(MOCK_SLUG, runtime_settings())
        record_response_ack(canonical_evidence_root(), provider=target["provider"], model=MOCK_SLUG,
                            base_url=target["base_url"], max_output_tokens=131_072)
        _measured_density(first.plan)
        episode = _episode(tmp_path, monkeypatch, server, chat="raised-refused")
        posts, complete = [], server._completion

        def completion(body):
            count = math.ceil(len(json.dumps({"messages": body.get("messages"), "tools": body.get("tools")},
                                             ensure_ascii=False)) / 4)
            reply = body.get("max_tokens") or body.get("max_completion_tokens")
            posts.append({"input": count, "reply": reply, "messages": body.get("messages")})
            if reply > 65_536:  # the serving window holds this input beside 65,536, not beside the raise
                raise StubHttpError(400, f"This model's maximum context length is {count + 100_000} tokens. However, "
                                         f"you requested {count + reply} tokens." if stated else
                                         "Your input exceeds the context window of this model.")
            return complete(body)
        server._completion = completion
        passes, apply = [], loop_model_call._apply_refusal_pass
        monkeypatch.setattr(loop_model_call, "_apply_refusal_pass",
                            lambda ctx, steps, *a, **kw: passes.append(steps) or apply(ctx, steps, *a, **kw))
        text, _usage, _ = _run(episode)
    assert ANSWER in str(text) and [post["reply"] for post in posts] == [131_072, 65_536]
    refused, resent = (_unmarked(post["messages"]) for post in posts)
    assert resent[:len(refused) - 1] == refused[:-1]  # the same view, reported; its cache mark follows the rows sent
    assert not passes  # memory paid nothing for the host's own raise


@pytest.mark.parametrize("scenario", ["range", "typed", "second_refusal", "another_parameter"])
def test_an_owners_maximum_above_what_the_route_serves_steps_down_once(tmp_path, monkeypatch, scenario):
    """A fresh 400 rejects the output upper limit: one same-model retry before the configured backup, no input cut.

    A different parameter goes straight to the backup; a second refusal takes the backup without another repair.
    """
    from ouroboros import llm_openai_compatible, loop_model_call
    from ouroboros.capability_evidence import canonical_evidence_root
    from ouroboros.config import runtime_settings
    from ouroboros.response_limits import dispatch_target, record_response_ack
    from tests._usage_store_testing import ledger_rows

    upper = {"range": 393_216, "typed": 128_000, "second_refusal": 65_536}.get(scenario, 393_216)
    if scenario == "range":
        field = "max_tokens"
        error = {"message": f"Invalid max_tokens value, the valid range of max_tokens is [1, {upper}]",
                 "param": None, "code": "invalid_request_error"}
    else:
        field = "max_completion_tokens"
        monkeypatch.setattr(llm_openai_compatible, "qwencloud_completion_tokens", lambda *_a, **_kw: True)
        error = {"message": "",  # filled from the physical request below
                 "param": "max_tokens" if scenario == "another_parameter" else field, "code": "invalid_value"}
    error["type"] = "invalid_request_error"
    primary, backup = MOCK_SLUG.split("::")[1], "mock-backup"
    with ScriptedStubModel(final_answer=ANSWER) as server:
        handler = server._server.RequestHandlerClass

        class TypedHandler(handler):
            def _send(self, payload, *, stream=False, status=200):
                if status == 400:
                    payload["error"].update({**error, "message": payload["error"]["message"]})
                return super()._send(payload, stream=stream, status=status)
        server._server.RequestHandlerClass = TypedHandler
        first = _episode(tmp_path, monkeypatch, server)
        target = dispatch_target(MOCK_SLUG, runtime_settings())
        record_response_ack(canonical_evidence_root(), provider=target["provider"], model=MOCK_SLUG,
                            base_url=target["base_url"], max_output_tokens=524_288)
        _measured_density(first.plan)
        episode = _episode(tmp_path, monkeypatch, server, chat="owner-maximum")
        settings_file = episode.drive / "settings.json"
        fallback = f"openai-compatible::{backup}"
        settings_file.write_text(json.dumps({**json.loads(settings_file.read_text()), "OUROBOROS_MODEL_FALLBACKS": fallback}))
        monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", fallback)
        posts, complete = [], server._completion

        def completion(body):
            posts.append(body)
            if body["model"] == primary and (body[field] > upper or scenario == "second_refusal"):
                limit = upper if body[field] > upper else 32_768
                raise StubHttpError(400, error["message"] or (
                    f"{field} is too large: {body[field]}. This model supports at most {limit} completion tokens, "
                    f"whereas you provided {body[field]}."))
            return complete(body)
        server._completion = completion
        passes, apply = [], loop_model_call._apply_refusal_pass
        monkeypatch.setattr(loop_model_call, "_apply_refusal_pass",
                            lambda ctx, steps, *a, **kw: passes.append(steps) or apply(ctx, steps, *a, **kw))
        reserves, reserve_attempt = {}, ua.reserve_attempt
        def reserve(request):
            reservation = reserve_attempt(request)
            reserves[reservation.attempt_id] = request.max_completion_tokens
            return reservation
        monkeypatch.setattr(ua, "reserve_attempt", reserve)
        text, _usage, _ = _run(episode)
        later = _episode(tmp_path, monkeypatch, server, chat="owner-maximum-later")
    assert ANSWER in str(text) and not passes
    expected = [(primary, 524_288)]
    if scenario != "another_parameter":
        expected.append((primary, min(131_072, upper)))
        def same_request(post):
            # This exact transport samples one host clock per physical attempt. Compare every other wire field.
            *messages, clock = post["messages"]
            assert clock["role"] == "user" and clock["content"].startswith("[Host clock at this request:")
            return {**{key: val for key, val in post.items() if key != field}, "messages": messages}
        assert same_request(posts[0]) == same_request(posts[1])
        facts = [row["content"] for row in _unmarked(posts[1]["messages"])
                 if str(row.get("content")).startswith("[CONTEXT_FACTS]")]
        assert len(facts) == 1 and "planned reply cap 524,288 (fit reserve 65,536)" in facts[0]
    if scenario in {"second_refusal", "another_parameter"}:
        expected.append((backup, 65_536))
        facts = [row["content"] for row in _unmarked(posts[-1]["messages"]) if "[ATTEMPT FACTS]" in str(row)]
        assert len(facts) == 1 and f"reply allowance {expected[-2][1]:,}" in facts[0]
        if scenario == "second_refusal":
            assert "reply allowance 524,288" not in facts[0]
    assert [(post["model"], post[field]) for post in posts] == expected
    rows = [row for row in ledger_rows(episode.drive) if row["task_id"] == episode.task["id"]]
    assert [reserves[row["attempt_id"]] for row in rows] == [cap for _, cap in expected]
    assert len({row["attempt_id"] for row in rows}) == len(expected)
    assert later.plan.window_record.total.tokens == server.window_tokens
    assert later.plan.window_record.output.tokens == 524_288


@pytest.mark.parametrize("control", ["received", "below_reserve", "unreceived", "wallet_metadata", "forwarded_sse", "forwarded_work", "forwarded_charge", "forwarded_prior",
                                     "forwarded_ambiguous", "forwarded_cited", "forwarded_timeout", "stale", "changed_body", "changed_recipient",
                                     "old_round", "helper", "one_send", "timeout", "unknown", "small", "body_413", "quota"])
def test_only_the_bound_ended_attempt_can_offer_the_reduced_reply(monkeypatch, control):
    from contextlib import nullcontext
    import httpx
    from openai import APIStatusError
    from ouroboros import llm_attempt
    from ouroboros.request_wire_contract import physical_candidate_sha256
    from ouroboros.transport_custody import single_physical_send

    sent = {"max_tokens": 131_072 if control == "small" else 524_288, "messages": [{"role": "user", "content": "whole"}]}
    status = {"body_413": 413, "quota": 429}.get(control, 400)
    upper = 32_768 if control == "below_reserve" else 393_216
    body = {"error": {"message": f"Invalid max_tokens value, the valid range of max_tokens is [1, {upper}]",
                      "code": "invalid_request_error", "type": "invalid_request_error"}}
    if control.startswith("forwarded_"):
        upstream = body
        if control == "forwarded_work":
            upstream["choices"] = [{"delta": {"content": "partial"}}]
        if control == "forwarded_charge":
            upstream["usage"] = {"cost": 0.25}
        if control == "forwarded_timeout":
            upstream["error"]["code"] = 504
        raw = f"data: {json.dumps(upstream)}\n\n"
        if control == "forwarded_ambiguous":
            raw += f"data: {json.dumps({'error': {**upstream['error'], 'message': 'another refusal'}})}\n\n"
        if control == "forwarded_cited":
            raw = f"previous response:\n{raw}"
        metadata = {"provider_name": "upstream", "raw": raw}
        if control == "forwarded_prior":
            metadata["previous_errors"] = [{"code": 504, "message": "No answer"}]
        body = {"error": {"code": 400, "message": "Provider returned error", "metadata": metadata}}
    if control == "wallet_metadata":  # D14: a partial upstream bill can live outside the SDK's error payload.
        body["openrouter_metadata"] = {"is_byok": True, "upstream_inference_cost": 0.25}
    error = APIStatusError("provider refusal", response=httpx.Response(status, json=body,
        request=httpx.Request("POST", "https://provider.invalid/v1/chat/completions")), body=body["error"])
    if control == "unreceived":
        error.response = None  # A typed status and a plausible diagnostic cannot replace a received HTTP reply.
    error.explicit_timeout = control == "timeout"
    if control == "unknown":
        error.code = "model_outcome_unknown"
    physical = SimpleNamespace(recipient="endpoint-a", round_id="old" if control == "old_round" else "now")
    capture = error.physical_attempt_capture = SimpleNamespace(
        state="unresolved", provider_status_code=status, provider_error_type=body["error"].get("type", "BadRequestError"),
        attempt_id="first", max_completion_tokens=sent["max_tokens"], physical_context=physical,
        candidate_raw_sha256=physical_candidate_sha256({**sent, "messages": []} if control == "changed_body" else sent))
    monkeypatch.setattr(llm_attempt, "last_physical_attempt_capture",
                        lambda: SimpleNamespace(attempt_id="other") if control == "stale" else capture)
    monkeypatch.setattr(llm_attempt, "recipient_scope", lambda _: "endpoint-b" if control == "changed_recipient" else "endpoint-a")
    context = None if control == "helper" else ua.PhysicalAttemptContext(
        "owner_max", "max", "fresh_route_usage", "route-a", "now", None, 1_048_576, False, False)
    guard = single_physical_send(lambda _reservation: None) if control == "one_send" else nullcontext()
    with ua.bind_physical_attempt_context(context), guard:
        retry = llm_attempt.plan_reply_reserve_retry({}, sent, error)
    assert retry == ({**sent, "max_tokens": 131_072} if control in {"received", "forwarded_sse"} else None)


@pytest.mark.parametrize("raised", [0, 131_072])
def test_a_fitted_round_asks_its_measurements_raised_reply_and_otherwise_what_it_asked_before(tmp_path, monkeypatch,
                                                                                               raised):
    """The round's request carries the reply its own measurement planned past the reserve (#4392); without such a
    raise it asks the reserve, the send's own default, as before."""
    from dataclasses import replace

    from ouroboros import context_fit, context_measurement, loop, loop_messages
    from tests._context_fit_fixtures import _plan, _round

    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path / "evidence")
    monkeypatch.setattr(ce, "_DENSITY_MEMO", {})
    for name, value in (("_emit_checkpoint_event", lambda *_a, **_kw: None), ("_task_deadline_epoch", lambda *_a: None),
                        ("_retire_main_reasoning", lambda *_a, **_kw: None), ("_server_web_allowed_by_task", lambda *_a: False)):
        monkeypatch.setattr(loop, name, value)
    monkeypatch.setattr(loop_messages, "append_context_facts", lambda *_a, **_kw: False)
    monkeypatch.setattr(context_measurement.MainFitMeasurement, "raised_reply_tokens", property(lambda _self: raised))
    asked = []
    monkeypatch.setattr(loop, "call_llm_with_retry", lambda *_a, **kw: (
        asked.append(kw.get("max_tokens")) or ({"role": "assistant", "content": ANSWER}, 0.0)))
    plan = _plan(preferred="max", window=1_048_576)
    plan = replace(plan, core=context_fit.ContextCore("", "", "", "", "", "", plan.user_content_json, False))
    ctx = _round(tmp_path, plan, mode="max", words=1_000)
    assert loop._call_round_model(ctx)[0]["content"] == ANSWER
    assert asked == [raised or 65_536]


@pytest.mark.parametrize(("output_source", "basis", "kind", "maximum", "expected"), [
    ("owner_ack", "fresh_route_usage", "total", 131_072, 131_072),  # the stated maximum on its typed total: the raise
    ("legacy_owner_ceiling", "fresh_route_usage", "total", 131_072, 65_536),  # a legacy ceiling only lowers
    ("owner_ack", "cold_estimate", "total", 131_072, 131_072),  # 1M leaves >850k room after COLD_START_TOKEN_DENSITY
    ("owner_ack", "fresh_route_usage", "input", 131_072, 65_536),  # input-only: the larger reply's room unknown
    ("owner_ack", "fresh_route_usage", "total", 393_216, 393_216),  # the owner's own maximum, past the ceiling
    ("provider_metadata", "fresh_route_usage", "total", 393_216, 131_072),  # a catalogue's stops at the ceiling
    ("owner_ack", "fresh_route_usage", "input", 393_216, 65_536),
])
def test_the_measurement_plans_a_raised_reply_only_on_the_plans_own_proof(monkeypatch, output_source, basis, kind,
                                                                          maximum, expected):
    """The fit keeps the same reserve either way, so the input it admits does not change with the reply it plans."""
    from dataclasses import replace

    from ouroboros.context_fit import measure_main_fit
    from ouroboros.context_window import WindowLimit, WindowRecord
    from tests._context_fit_fixtures import _plan

    monkeypatch.setattr(ce, "resolve_main_token_density", lambda *_a, **_kw: (1.0, basis))
    at = ce.utc_now_iso()
    limit = WindowLimit(1_048_576, kind, "provider_metadata", at)
    plan = replace(_plan(preferred="max", window=1_048_576), window_record=WindowRecord(
        "route-a", **{kind: limit}, output=WindowLimit(maximum, "output", output_source, at), reserve=65_536,
        declared=(limit,)))
    fit = measure_main_fit(plan, plan.messages_for("max"), None, profile="owner_max", rendered_mode="max",
                           round_id="route-a:round:1")
    assert fit.measurement.response_reserve_tokens == 65_536 and not fit.measurement.capacity_deficit_tokens
    assert fit.measurement.reply_allowance_tokens == expected
    assert fit.measurement.raised_reply_tokens == (expected if expected > 65_536 else 0)

"""What enters the container: settings, the model's one name in every role, prices, keys and the addresses they open."""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import os
from hashlib import sha256

import pytest

from devtools.benchmarks.common.model_slots import container_subagents_setting, single_model_subagents_setting
from devtools.benchmarks.harbor_agent import container_profile
from devtools.benchmarks.harbor_agent.agent import OuroborosHarborAgent
from devtools.benchmarks.harbor_agent.network import main_credential, model_endpoints
from devtools.benchmarks.harbor_agent.pricing import model_price, price_settings
from devtools.benchmarks.terminal_bench.harbor_installed_agent import OuroborosTerminalBenchAgent
from tests._harbor_agent import MODEL, build_agent as _build, own_environment  # noqa: F401 - a fixture works by its name

TYPED = "openai/measured"  # as OpenRouter spells the same model
ROLES = ("OUROBOROS_MODEL_VISION", "OUROBOROS_MODEL_CONSCIOUSNESS", "OUROBOROS_WEBSEARCH_MODEL")
OPENROUTER_OFF = [{"kind": "openrouter", "name": "default", "enabled": False}]
SEARCHES = {"disable_agent_web": False}


@pytest.mark.parametrize("rates", [
    None, {}, {"input": 1, "cache_read": 1, "output": 1},
    *({"input": x, "cache_read": 0, "cache_write": 0, "output": 0}
      for x in (True, -1, 0, "nan", float("inf"), "not-a-number")),
])
def test_incomplete_or_unusable_prices_do_not_reach_a_job(rates):
    with pytest.raises(ValueError, match="cache_write"):
        price_settings(MODEL, rates)


def test_a_tariff_must_apply_to_the_served_route():
    text = "input=2,cache_read=0.5,cache_write=3,output=10"
    with pytest.raises(ValueError, match="once"):
        model_price(text + ",input=1")
    for model in ("openai/measured", "deepseek::m", "openai@lab::m", "openai::"):
        with pytest.raises(ValueError, match="route"):
            price_settings(model, model_price(text))
    with pytest.raises(ValueError, match="route"):
        price_settings("openai-compatible::m", model_price(text),
                       settings={"OPENAI_COMPATIBLE_BASE_URL": "https://opencode.ai/inference/go/openai/v1"})


def test_job_price_reaches_the_products_reservation_and_settlement(tmp_path, monkeypatch):
    from ouroboros import usage_accounting as usage, usage_store
    from ouroboros.llm_routing import resolve_target
    from ouroboros.manual_pricing import SETTING_KEY
    from ouroboros.transport_custody import attempt_pricing_fields

    rates = model_price("input=2, cache_read=0.5,cache_write=3,output=10")
    settings = price_settings(MODEL, rates, settings={"OPENAI_API_KEY": "synthetic-value"})
    assert settings == {SETTING_KEY: {MODEL: rates}}
    env = _build(tmp_path, server_settings=settings)._container_env()
    monkeypatch.setenv(SETTING_KEY, env[SETTING_KEY])
    target = resolve_target(MODEL, env)
    fields = attempt_pricing_fields(target, {"model": target["resolved_model"]})
    assert fields["cost_evidence"]["manual_tariff"] == {"key": MODEL, **rates}
    root = tmp_path / "usage"
    attempt = usage.reserve_attempt(usage.AttemptRequest(
        provider=target["provider"], model=target["usage_model"], drive_root=root, task_id="test", root_task_id="test",
        global_limit_usd=1, root_limit_usd=1, prompt_tokens_estimate=1000, max_completion_tokens=500,
        allow_live_fetch=False, **fields))
    assert attempt.reservation_upper_bound_usd == pytest.approx((1100 * 3 + 500 * 10) / 1e6)
    usage.mark_dispatched(attempt)
    usage.settle_attempt(attempt, {"prompt_tokens": 1000, "cached_tokens": 200, "cache_write_tokens": 100,
                                   "completion_tokens": 500}, cost_final=False)
    with usage_store.read(root) as transaction:
        row = transaction.attempt(attempt.attempt_id)
    assert row["cost_usd"] == pytest.approx((700 * 2 + 200 * 0.5 + 100 * 3 + 500 * 10) / 1e6)
    assert row["state"] == "settled" and not row["cost_final"]


def test_settings_the_run_names_reach_the_server_with_their_reason(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_TOOL_TIMEOUT_SEC", "30")
    off = [{"kind": "openrouter", "name": "default", "enabled": False}]
    agent = _build(tmp_path, server_settings={"OUROBOROS_TOOL_TIMEOUT_SEC": 900, "OUROBOROS_POST_TASK_EVOLUTION": "false",
                                              "OUROBOROS_CONNECTIONS": off})
    env = agent._container_env()
    assert (env["OUROBOROS_TOOL_TIMEOUT_SEC"], env["OUROBOROS_POST_TASK_EVOLUTION"]) == ("900", "false")
    assert json.loads(env["OUROBOROS_CONNECTIONS"]) == off
    assert agent._origins["OUROBOROS_TOOL_TIMEOUT_SEC"] == "chosen by this run (server_settings)"
    record = container_profile.settings_source(env, agent._origins)
    assert record["deviations"]["OUROBOROS_TOOL_TIMEOUT_SEC"]["reason"] == "chosen by this run (server_settings)"


@pytest.mark.parametrize("named", [True, False])
def test_an_option_of_a_connection_is_the_runs_choice_and_on_record(tmp_path, monkeypatch, named):
    """Which OpenAI API carries the model changes what is measured. A shell's choice of it used to be dropped unsaid."""
    from ouroboros.provider_models import OPENAI_API_SURFACES, PROVIDER_KINDS

    known = {*container_profile.FORWARDED_KEYS, *container_profile.SECRET_KEYS}
    assert {flat for spec in PROVIDER_KINDS.values() for _field, flat, _secret in spec.fields} <= known
    assert all(container_profile.run_profile.public_value("OPENAI_API_SURFACE", name) == name for name in OPENAI_API_SURFACES)
    options = {"OPENAI_API_SURFACE": "responses", "OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED": "https://gw.example/v1",
               "OPENAI_COMPATIBLE_OLLAMA_KEEP_ALIVE": "30m"}
    (tmp_path / "host.json").write_text(json.dumps(options), encoding="utf-8")
    agent = _build(tmp_path, host_settings_path=str(tmp_path / "host.json"), host_settings_named=named)
    env = agent._container_env()
    assert {key: env[key] for key in options if key in env} == (options if named else {}), "a file merely found is no choice"
    published = container_profile.settings_source(env, agent._origins)["deviations"]
    shown = {**dict.fromkeys(options, "withheld"), "OPENAI_API_SURFACE": "responses"}  # the consent is an operator's address
    assert {key: published[key]["value"] for key in options if key in env} == (shown if named else {})
    monkeypatch.setenv("OPENAI_API_SURFACE", "chat_completions")
    env = agent._container_env()
    record = container_profile.settings_source(env, agent._origins)
    row = record["deviations"]["OPENAI_API_SURFACE"]
    assert (env["OPENAI_API_SURFACE"], row["value"], row["reason"]) == ("chat_completions", "chat_completions", "the launch environment")
    assert "OPENAI_API_SURFACE" not in record["connection_settings"]


def test_a_refused_agent_env_value_never_reaches_the_container(tmp_path, monkeypatch):
    """Harbor lays ``extra_env`` over every command of setup and run, so it may hold only what was accepted."""
    agent = _build(tmp_path)
    agent._extra_env = {"OPENAI_API_KEY": "synthetic-key", "OUROBOROS_RUNTIME_MODE": "light", "TASK_VARIABLE": "kept"}
    assert agent.extra_env == {"TASK_VARIABLE": "kept"}
    monkeypatch.setenv(container_profile.SECRET_OPT_IN, "1")
    assert agent.extra_env == {"TASK_VARIABLE": "kept", "OPENAI_API_KEY": "synthetic-key"}


@pytest.mark.parametrize("cls", [OuroborosHarborAgent, OuroborosTerminalBenchAgent])
@pytest.mark.parametrize("kwargs, environ, light", [
    ({"ouroboros_model": MODEL}, {"OUROBOROS_MODEL_LIGHT": "maker/ambient"}, MODEL),
    ({}, {"OUROBOROS_MODEL": MODEL}, MODEL),
    ({}, {"OUROBOROS_MODEL": MODEL, "OUROBOROS_MODEL_LIGHT": "openai::small"}, "openai::small"),
    ({"ouroboros_light_model": "openai::small"}, {"OUROBOROS_MODEL": MODEL}, "openai::small"),
    ({}, {}, None)])
def test_every_role_follows_the_measured_model_wherever_the_run_named_it(tmp_path, monkeypatch, cls, kwargs, environ, light):
    """A Light and reviewers that nobody asked for ran on another provider and brought its key into the container."""
    for key, value in {**environ, "OPENAI_API_KEY": "synthetic-1", "OPENROUTER_API_KEY": "synthetic-2",
                       container_profile.SECRET_OPT_IN: "1"}.items():
        monkeypatch.setenv(key, value)
    env = _build(tmp_path, cls, **{"ouroboros_model": "", **kwargs})._container_env()
    assert env.get("OUROBOROS_MODEL_LIGHT") == light
    if light:
        assert env["OUROBOROS_MODEL"] == env["OUROBOROS_MODEL_FALLBACKS"] == MODEL and "OPENROUTER_API_KEY" not in env
        assert {row["route"]["target_id"] for row in json.loads(env["OUROBOROS_SUBAGENTS"])["items"]} == {MODEL}


@pytest.mark.parametrize("consent, model", [(False, MODEL), (True, MODEL), (True, "gigachat::GigaChat-2")])
def test_agent_env_brings_no_secret_that_pays_for_no_model_call(tmp_path, monkeypatch, capsys, consent, model):
    """A repository token and the tokens in MCP rows came in without consent. GigaChat's temporary token came in unbound to
    an endpoint, and would run out in the middle of a job even with its own model."""
    from ouroboros.secret_masking import MASKED_SECRET_SETTING_KEYS

    assert MASKED_SECRET_SETTING_KEYS <= container_profile.SECRET_KEYS | container_profile.WITHHELD_SETTINGS
    if consent:
        monkeypatch.setenv(container_profile.SECRET_OPT_IN, "1")
    agent = _build(tmp_path, ouroboros_model=model)
    agent._extra_env = {"GIGACHAT_ACCESS_TOKEN": "synthetic-1", "GITHUB_TOKEN": "synthetic-2", "OUROBOROS_NETWORK_PASSWORD": "synthetic-3",
                        "MCP_SERVERS": '[{"name": "s", "auth_token": "synthetic-4"}]', "TASK_VARIABLE": "kept",
                        # GigaChat's client reads every one of its names in any case.
                        "gigachat_access_token": "synthetic-5", "Gigachat_Credentials": "synthetic-6", "GigaChat_Auth_Url": "synthetic-7"}
    env = agent._container_env()
    assert {name for name in agent._extra_env if name in env} == {"TASK_VARIABLE"} == set(agent.extra_env)
    said = capsys.readouterr().err
    assert "synthetic-" not in said and all(f"not used: {name}: ".upper() in said.upper() for name in agent._extra_env.keys() - env.keys())


def test_no_second_model_enters_beside_the_one_that_every_role_is_pinned_to(tmp_path, capsys):
    pinned = {"fixed_review_delivery": "native", "ouroboros_light_model": MODEL}
    agent = _build(tmp_path, **pinned)
    agent._extra_env = {"OUROBOROS_MODEL_VISION": "anthropic::seeing", "OUROBOROS_MODEL": "anthropic::other"}
    env = agent._container_env()
    assert "anthropic" not in json.dumps(env) and capsys.readouterr().err.count("not used: OUROBOROS_MODEL") == 2
    with pytest.raises(ValueError, match="server_settings may not change OUROBOROS_MODEL_VISION: every role has the measured model"):
        _build(tmp_path, server_settings={"OUROBOROS_MODEL_VISION": "anthropic::seeing"}, **pinned)
    _build(tmp_path, server_settings={"OUROBOROS_MODEL_VISION": MODEL}, **pinned)  # PostTrainBench repeats the pinned value


@pytest.mark.parametrize("kwargs, environ, names", [
    ({}, {}, {MODEL}), ({"ouroboros_model": ""}, {"OUROBOROS_MODEL": TYPED}, {MODEL}),
    ({"server_settings": dict.fromkeys(ROLES, "openai/another")}, {}, {MODEL, "openai::another"}),
    ({"fixed_review_delivery": "native", "fixed_review_slots": 2}, {}, {MODEL}),
    ({"fixed_review_delivery": "native", "server_settings": dict.fromkeys(ROLES, TYPED)}, {}, {MODEL}),  # PostTrainBench
    ({}, {"OUROBOROS_SUBAGENTS": single_model_subagents_setting(TYPED, review_models=[TYPED, "openai/judge"])}, {MODEL, "openai::judge"}),
    ({"server_settings": {"OUROBOROS_CONNECTIONS": OPENROUTER_OFF, **dict.fromkeys(ROLES, TYPED)}}, {"OPENROUTER_API_KEY": "synthetic-2"}, {MODEL}),
    ({}, {"ANTHROPIC_API_KEY": "synthetic-2", "OUROBOROS_SUBAGENTS": single_model_subagents_setting(TYPED)}, {MODEL}),  # the key of a benchmark's judges
    ({}, {"ANTHROPIC_API_KEY": "synthetic-2", "OUROBOROS_SUBAGENTS": single_model_subagents_setting(TYPED, review_models=["anthropic/judge"])},
     {MODEL, "anthropic::judge"}),
])
def test_every_role_and_reviewer_has_the_name_that_this_runs_key_serves(tmp_path, monkeypatch, kwargs, environ, names):
    """The server respells Main, Light and Fallbacks for an environment with one provider's key. Every other role and each
    reviewer kept OpenRouter's spelling, for which the container has no key, so a required review could not run."""
    from ouroboros.llm_routing import resolve_target
    from ouroboros.provider_models import MODEL_SETTING_KEYS
    from ouroboros.reviewer_slot_config import review_pool_rows

    for key, value in {**environ, container_profile.SECRET_OPT_IN: "1", "OPENAI_API_KEY": "synthetic"}.items():
        monkeypatch.setenv(key, value)
    env = _build(tmp_path, **{"ouroboros_model": TYPED, **kwargs})._container_env()
    view = container_profile.server_view(env)
    named = {name for key in MODEL_SETTING_KEYS if key in env for name in str(view.get(key) or "").split(",") if name}
    named |= {row.target_id for row in review_pool_rows(view)}
    assert named == names and ("server_settings" not in kwargs or set(ROLES) <= env.keys())
    for name in named:
        assert resolve_target(name, view, require_configured=True)["provider"] == name.partition("::")[0], "the product's own answer"
    assert container_profile.launch_models(env["OUROBOROS_MODEL"], "", {}, os.environ, {})[0] == MODEL


@pytest.mark.parametrize("settings, environ", [
    ({"OUROBOROS_CONNECTIONS": [{**OPENROUTER_OFF[0], "kind": "openai"}]}, {}),  # the run switched that provider off
    ({}, {"OPENAI_BASE_URL": "https://gw.example/v1"}),  # the key is that endpoint's
    ({}, {"OPENAI_BASE_URL": "https://api.openai.com/v1"}),  # and so it is here, by the rule that every launcher and the server's reading share
])
def test_a_key_that_does_not_serve_the_model_stays_out_and_the_trial_ends_before_its_task(tmp_path, monkeypatch, settings, environ):
    for key, value in {**environ, container_profile.SECRET_OPT_IN: "1", "OPENAI_API_KEY": "synthetic"}.items():
        monkeypatch.setenv(key, value)
    agent = _build(tmp_path, ouroboros_model=TYPED, server_settings=settings)
    env = agent._container_env()
    assert env["OUROBOROS_MODEL"] == TYPED and "openai::" not in env["OUROBOROS_SUBAGENTS"] and "OPENAI_API_KEY" not in env
    agent.logs_dir.mkdir()
    with pytest.raises(RuntimeError, match="no key for its model openai/measured" + " beside OPENAI_BASE_URL" * ("OPENAI_BASE_URL" in environ)):
        asyncio.run(agent._network_preflight(None, env))


@pytest.mark.parametrize("kind", ["openai", "anthropic", "aimlapi"])
def test_a_reviewer_whose_provider_the_run_switched_off_brings_no_key(tmp_path, monkeypatch, kind):
    key = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "aimlapi": "AIMLAPI_API_KEY"}[kind]
    for name, value in {container_profile.SECRET_OPT_IN: "1", "DEEPSEEK_API_KEY": "synthetic", key: "synthetic-2",
                        "OUROBOROS_SUBAGENTS": single_model_subagents_setting("deepseek::m", review_models=[f"{kind}::judge"])}.items():
        monkeypatch.setenv(name, value)
    off = {"OUROBOROS_CONNECTIONS": [{**OPENROUTER_OFF[0], "kind": kind}]}
    for settings, inside in (({}, {"DEEPSEEK_API_KEY", key}), (off, {"DEEPSEEK_API_KEY"})):
        env = _build(tmp_path, ouroboros_model="deepseek::m", server_settings=settings)._container_env()
        assert env.keys() & container_profile.SECRET_KEYS == inside


@pytest.mark.parametrize("role", ["OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_VISION", "a reviewer"])
@pytest.mark.parametrize("address", ["https://api.openai.com/v1", "https://gw.example/v1", "", "  "])
def test_no_role_goes_on_without_the_openai_key_that_an_address_beside_it_takes(tmp_path, monkeypatch, role, address):
    for key, value in {container_profile.SECRET_OPT_IN: "1", "OPENROUTER_API_KEY": "synthetic", "OPENAI_API_KEY": "synthetic-2", "OPENAI_BASE_URL": address,
                       **({"OUROBOROS_SUBAGENTS": single_model_subagents_setting("maker/m", review_models=["openai::judge"])} if role == "a reviewer" else {})}.items():
        monkeypatch.setenv(key, value)
    named = {"ouroboros_light_model": "openai::judge"} if role.endswith("LIGHT") else {"server_settings": {role: "openai::judge"}} if role.endswith("VISION") else {}
    agent = _build(tmp_path, ouroboros_model="maker/m", openrouter_min_credit_usd=0, **named)
    answers = []
    async def probe(_environment, endpoint):
        answers.append(endpoint.provider)
        return "return_code=0\n"
    monkeypatch.setattr(OuroborosHarborAgent, "_probe", staticmethod(probe))
    agent.logs_dir.mkdir()
    with pytest.raises(RuntimeError, match="names openai::judge beside OPENAI_BASE_URL") if address.strip() else contextlib.nullcontext():
        asyncio.run(agent._network_preflight(None, agent._container_env()))
    assert answers == ([] if address.strip() else ["openrouter", "openai"])
    # The address takes no key of another source, which stays out, and without a key it has nothing to take. Such a role has no key anywhere,
    # and goes on like any other.
    monkeypatch.delenv("OPENAI_BASE_URL")
    agent._extra_env = {"OPENAI_BASE_URL": address}
    env = agent._container_env()
    assert ("OPENAI_API_KEY" in env, agent._withheld_credentials) == ((False, ["OPENAI_API_KEY"]) if address.strip() else (True, []))
    asyncio.run(agent._network_preflight(None, env))
    monkeypatch.delenv("OPENAI_API_KEY")
    asyncio.run(agent._network_preflight(None, agent._container_env()))


def test_a_missing_key_is_not_blamed_on_another_providers_address(tmp_path, monkeypatch):
    for key, value in {container_profile.SECRET_OPT_IN: "1", "OPENAI_BASE_URL": "https://gw.example/v1", "OPENAI_API_KEY": "synthetic"}.items():
        monkeypatch.setenv(key, value)
    agent = _build(tmp_path, ouroboros_model="anthropic::m")
    agent.logs_dir.mkdir()
    with pytest.raises(RuntimeError, match="no key for its model anthropic::m$"):
        asyncio.run(agent._network_preflight(None, agent._container_env()))


def _signs_in_at(monkeypatch, env):
    """Where GigaChat's client takes its key first, on a server with this environment. Nothing leaves the process."""
    from ouroboros.llm_gigachat import gigachat_client_options
    from ouroboros.llm_routing import resolve_target

    gigachat, httpx, sent = pytest.importorskip("gigachat"), pytest.importorskip("httpx"), []
    with monkeypatch.context() as server:
        for name in list(os.environ):
            server.delenv(name)
        for name, value in env.items():
            server.setenv(name, value)
        server.setattr(httpx.Client, "send", lambda _self, request, **_: sent.append(str(request.url)) or httpx.Response(401, request=request))
        with contextlib.suppress(Exception), gigachat.GigaChat(**gigachat_client_options(resolve_target("gigachat::m", container_profile.server_view(env)))) as client:
            client.get_token()
    return sent[0]


def test_a_key_signs_in_only_where_its_own_source_says(tmp_path, monkeypatch, capsys):
    """The place is no setting of the product. Another source's word for it sent the key to the client's public default, or to a place
    that the key's source never named, and so did a name in other letters, which the client reads as well."""
    key, place, low, mixed = container_profile.SIGN_IN_KEY, container_profile.SIGN_IN, "gigachat_auth_url", "GigaChat_Auth_Url"
    own, other, public = "https://corp.example/v1", "https://elsewhere.example/v1", container_profile.PUBLIC_SIGN_IN
    monkeypatch.setenv(container_profile.SECRET_OPT_IN, "1")
    installation = tmp_path / "settings.json"  # one that the launcher found, which lends the least
    agent = _build(tmp_path, host_settings_path=str(installation), host_settings_named=False, ouroboros_model="gigachat::m")
    secret = {key: "synthetic"}
    whole, here, there, default = {**secret, place: own}, {place: own}, {place: other}, {place: public}
    for shell, given, saved, goes_to in (
            (whole, {}, {}, own), ({}, whole, {}, own), ({}, {}, whole, own), (secret, {}, {}, public), ({}, secret, {}, public), ({}, {}, secret, public),
            (secret, default, {}, public), (default, secret, {}, public), (default, {}, secret, public), (whole, {place: own + "/"}, {}, own),
            (whole, {}, there, own), (whole, there, {}, None), (secret, there, {}, None), (there, secret, {}, None), (whole, default, {}, None),
            (there, {}, secret, None), (secret, {}, there, None),
            ({**secret, place: " "}, {}, {}, public), (secret, {place: ""}, {}, public), (whole, {place: ""}, {}, None),
            # In other letters, alone or beside the usual name.
            ({**secret, low: own}, {}, {}, own), ({}, {**secret, mixed: own}, {}, own), ({}, {}, {**secret, low: own}, own),
            ({**secret, low: own}, here, {}, own), ({**whole, low: own + "/"}, {}, {}, own), ({}, {**whole, mixed: own}, {}, own),
            (secret, {low: other}, {}, None), ({mixed: other}, secret, {}, None), (secret, {}, {low: other}, None), (whole, {low: other}, {}, None),
            ({**whole, low: other}, {}, {}, None), ({}, {low: other, **whole}, {}, None), ({}, {}, {**whole, mixed: other}, None)):
        case = (shell, given, saved)
        for name in (key, place, low, mixed):
            monkeypatch.delenv(name, raising=False)
        for name, value in shell.items():
            monkeypatch.setenv(name, value)
        agent._extra_env = given
        installation.write_text(json.dumps(saved))
        env, overlay, said = agent._container_env(), agent.extra_env, capsys.readouterr().err
        assert agent._withheld_credentials == ([] if goes_to else [key]) and (f"not used: {key}: " in said) == (not goes_to), case
        if goes_to:
            assert _signs_in_at(monkeypatch, env).rstrip("/") == goes_to, case
            assert (f"NOT USED: {place}" in said.upper()) == ("" in given.values()), case
        else:
            assert not [name for name in {**env, **overlay} if name.upper() in (key, place)], case
        assert "synthetic" not in said and "example" not in said
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic")  # what no call needs stays out, and is no reason to stop a run
    agent = _build(tmp_path)
    for given in (whole, {**whole, low: other}):
        agent._extra_env = given
        assert agent._container_env().keys() & {"OPENAI_API_KEY", key, place, low} == {"OPENAI_API_KEY"} and agent.extra_env == {}


@pytest.mark.parametrize("kwargs, environ", [
    ({}, {}), ({**SEARCHES, "disabled_tools": ["web_search"]}, {}), ({**SEARCHES, "task_fields": {"allowed_resources": {"network": "off"}}}, {}),
    ({**SEARCHES, "websearch_backend": "ddgs"}, {}), (SEARCHES, {}), (SEARCHES, {"OUROBOROS_WEBSEARCH_MODEL": "anthropic::m"}),
    ({**SEARCHES, "websearch_backend": "anthropic"}, {}),
    ({**SEARCHES, "ouroboros_model": MODEL}, {"OUROBOROS_SUBAGENTS": single_model_subagents_setting(MODEL, review_models=["anthropic::judge"])}),
])
@pytest.mark.parametrize("beside_the_key", [True, False])
@pytest.mark.parametrize("sdk_here", [True, False])
def test_the_address_of_anthropics_search_stays_out_and_takes_no_key(tmp_path, monkeypatch, capsys, kwargs, environ, beside_the_key, sdk_here):
    """Many shells export it for other programs. No model's call goes there, and the search that would has no package in a container."""
    monkeypatch.setattr("ouroboros.search_routes._package_discoverable", lambda name: sdk_here)
    for key, value in {**environ, container_profile.SECRET_OPT_IN: "1", "OPENAI_API_KEY": "synthetic", "ANTHROPIC_BASE_URL": "http://localhost:4000"}.items():
        monkeypatch.setenv(key, value)
    agent = _build(tmp_path, **{"ouroboros_model": "anthropic::m", **kwargs})
    agent._extra_env = {"ANTHROPIC_BASE_URL": "http://localhost:4000"}
    if beside_the_key:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-2")
    else:
        agent._extra_env["ANTHROPIC_API_KEY"] = "synthetic-2"
    env = agent._container_env()
    assert (env["ANTHROPIC_API_KEY"], "ANTHROPIC_BASE_URL" in {**env, **agent.extra_env}) == ("synthetic-2", False)
    assert "not used: ANTHROPIC_BASE_URL: " in capsys.readouterr().err
    assert {point.base_url for point in model_endpoints(env, web=True) if point.provider == "anthropic"} == {"https://api.anthropic.com/v1"}
    if "ouroboros_model" not in kwargs:
        assert main_credential(env) == (("anthropic", "https://api.anthropic.com/v1"), "synthetic-2")


def test_what_the_search_can_reach_follows_the_containers_packages(monkeypatch):
    """The answer of the product's own list, on a server that has what the lock names."""
    from ouroboros.search_routes import SEARCH_BACKENDS
    from ouroboros.tools.search import _available_web_search_backends

    there = container_profile.container_packages()
    assert {"ddgs", "gigachat", "openai"} <= there
    assert "anthropic" not in there, "with it the lock gives Anthropic's search: decide which source may name its ANTHROPIC_BASE_URL"
    openai, openrouter, anthropic, deepseek = every = ["OPENAI_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "DEEPSEEK_API_KEY"]
    seen = set()
    for source, model, keys in itertools.product(
            ("", "auto", *SEARCH_BACKENDS),
            ("", "small", "perplexity/sonar", "openai::m", "openrouter::a/b", "anthropic::m", "deepseek::", "deepseek::m", "gigachat::m"),
            ([], [openai], [openrouter], [anthropic], [openai, openrouter], [openai, anthropic], [deepseek], every)):
        env = {**dict.fromkeys(keys, "k"), "OUROBOROS_WEBSEARCH_BACKEND": source, "OUROBOROS_WEBSEARCH_MODEL": model}
        with monkeypatch.context() as server:
            server.setattr("ouroboros.search_routes._package_discoverable", lambda name: name in there)
            for name in (*every, "OUROBOROS_WEBSEARCH_BACKEND", "OUROBOROS_WEBSEARCH_MODEL"):
                server.setenv(name, env.get(name, ""))
            expected = sorted(set(_available_web_search_backends()) - {"ddgs"})
        for here in (True, False):
            monkeypatch.setattr("ouroboros.search_routes._package_discoverable", lambda name: here)
            assert sorted(SEARCH_BACKENDS[route.kind] for route in container_profile.search_routes(env)) == expected, (env, here)
        seen.add(tuple(expected))
    assert len(seen) == 5, "nothing, each of the three providers, and two of them at once"


@pytest.mark.parametrize("model, environ, inside", [
    ("openai-compatible::m", {"OPENAI_BASE_URL": "https://gw.example/v1", "OPENAI_API_KEY": "a", "OPENAI_COMPATIBLE_API_KEY": "b"}, {"OPENAI_API_KEY"}),
    ("openai-compatible::m", {"OPENAI_COMPATIBLE_BASE_URL": "https://gw.example/v1", "OPENAI_API_KEY": "a", "OPENAI_COMPATIBLE_API_KEY": "b"},
     {"OPENAI_COMPATIBLE_API_KEY"}),
    ("gigachat::m", {"GIGACHAT_CREDENTIALS": "a", "GIGACHAT_USER": "b", "GIGACHAT_PASSWORD": "c"}, {"GIGACHAT_CREDENTIALS"}),
    ("gigachat::m", {"GIGACHAT_USER": "b", "GIGACHAT_PASSWORD": "c"}, {"GIGACHAT_USER", "GIGACHAT_PASSWORD"}),
    ("gigachat::m", {"GIGACHAT_CREDENTIALS": " ", "GIGACHAT_USER": "b", "GIGACHAT_PASSWORD": "c"}, {"GIGACHAT_USER", "GIGACHAT_PASSWORD"}),
    ("openai::m", {"OPENAI_API_KEY": "a", "OPENROUTER_API_KEY": "b"}, {"OPENAI_API_KEY"}),
])
@pytest.mark.parametrize("one_value", [False, True])
@pytest.mark.parametrize("by_agent_env", [False, True])
def test_a_spare_key_stays_out_whatever_its_value(tmp_path, monkeypatch, model, environ, inside, one_value, by_agent_env):
    """A gateway gives one token for every name. The spare name brought it along, and OpenRouter was asked for its balance."""
    monkeypatch.setattr("devtools.benchmarks.harbor_agent.container_env.openrouter_key_remaining", lambda _key: pytest.fail("OpenRouter got a key"))
    monkeypatch.setenv(container_profile.SECRET_OPT_IN, "1")
    if one_value:
        environ = {key: "a" if key in container_profile.SECRET_KEYS and value.strip() else value for key, value in environ.items()}
    agent = _build(tmp_path, ouroboros_model=model, openrouter_min_credit_usd=1)
    if by_agent_env:
        agent._extra_env = environ
    else:
        for key, value in environ.items():
            monkeypatch.setenv(key, value)
    env = agent._container_env()
    assert env.keys() & container_profile.SECRET_KEYS == inside
    assert agent.extra_env.keys() & container_profile.SECRET_KEYS == (inside if by_agent_env else set())
    assert container_profile.unused_secrets({**env, **environ}, web=False) == environ.keys() & container_profile.SECRET_KEYS - inside
    agent._openrouter_credit_preflight(env)


@pytest.mark.parametrize("model", ["openai@::m", "openai@work::m"])
def test_a_connection_that_no_container_can_have_is_refused(tmp_path, model):
    with pytest.raises(ValueError, match="Choose a built-in connection"):
        _build(tmp_path, ouroboros_model=model)._container_env()


def test_a_saved_job_goes_on_with_the_pool_of_its_digest_whichever_name_it_was_made_under(tmp_path, monkeypatch):
    """Launchers stored the model as typed until 27 December 2026, and still do when they plan without a key."""
    monkeypatch.setenv(container_profile.SECRET_OPT_IN, "1")
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic")
    pool = single_model_subagents_setting("openai/measured", review_models=["openai::judge"])
    for stored in ("openai/measured", MODEL):
        for rows in ("", pool):
            monkeypatch.setenv("OUROBOROS_SUBAGENTS", rows)
            digest = sha256(container_subagents_setting(stored, rows).encode()).hexdigest()
            job = {"ouroboros_model": stored, "container_roster_sha256": digest}
            served = json.loads(_build(tmp_path, **job)._container_env()["OUROBOROS_SUBAGENTS"])["items"]
            assert [row["route"]["target_id"] for row in served] == [MODEL, "openai::judge" if rows else MODEL]
            monkeypatch.setenv("OUROBOROS_SUBAGENTS", single_model_subagents_setting(stored, review_models=["openai::other"]))
            with pytest.raises(ValueError, match="restore the original API review pool"):
                _build(tmp_path, **job)._container_env()


@pytest.mark.parametrize("kwargs, environ, withheld", [
    ({}, {}, ["ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"]),
    ({"disable_agent_web": False, "websearch_backend": "ddgs"}, {}, ["ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"]),
    (SEARCHES, {"OUROBOROS_WEBSEARCH_MODEL": "perplexity/sonar"}, ["ANTHROPIC_API_KEY"]),
    ({**SEARCHES, "disabled_tools": ["web_search"]}, {"OUROBOROS_WEBSEARCH_MODEL": "perplexity/sonar"}, ["ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"]),
    ({**SEARCHES, "task_fields": {"allowed_resources": {"web": False}}}, {"OUROBOROS_WEBSEARCH_MODEL": "perplexity/sonar"}, ["ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"]),
    ({"server_settings": {"OUROBOROS_MODEL_VISION": "anthropic::seeing"}}, {}, ["OPENROUTER_API_KEY"]),
    ({}, {"OUROBOROS_SUBAGENTS": single_model_subagents_setting(MODEL, review_models=["maker/reviewer"])}, ["ANTHROPIC_API_KEY"]),
    (SEARCHES, {}, ["ANTHROPIC_API_KEY"]),
    (SEARCHES, {"OUROBOROS_WEBSEARCH_MODEL": "anthropic::m"}, ["ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"]),  # which leaves the search to DDGS
    ({**SEARCHES, "websearch_backend": "anthropic"}, {}, ["ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"]),
])
@pytest.mark.parametrize("sdk_here", [True, False])
def test_only_the_keys_of_providers_this_run_calls_enter_the_container(tmp_path, monkeypatch, capsys, kwargs, environ, withheld, sdk_here):
    """A container also runs the agent's commands: the key that pays the benchmark's judges has no business there. Anthropic's
    came in for a search that no container can run, if the launcher's own machine happened to have the package."""
    monkeypatch.setattr("ouroboros.search_routes._package_discoverable", lambda name: sdk_here)
    keys = {key: f"synthetic-{key}" for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY")}
    for key, value in {**keys, **environ, container_profile.SECRET_OPT_IN: "1"}.items():
        monkeypatch.setenv(key, value)
    agent = _build(tmp_path, **kwargs)
    agent._extra_env = {"OPENROUTER_API_KEY": keys["OPENROUTER_API_KEY"]}
    env = agent._container_env()
    assert sorted(keys.keys() - env.keys()) == withheld == agent._withheld_credentials
    for_web = {"OPENROUTER_API_KEY"} if "disable_agent_web" in kwargs else set()
    assert agent.extra_env.keys() == {"OPENROUTER_API_KEY"} - set(withheld) - for_web, "every command of the agent sees these"
    said = capsys.readouterr().err
    assert ("OPENROUTER_API_KEY: no model of this run calls its provider" in said) == ("OPENROUTER_API_KEY" in withheld)
    assert "synthetic-" not in said


@pytest.mark.parametrize("env, expected", [
    ({"OPENAI_API_KEY": "k", "OUROBOROS_MODEL": "openai::m", "OUROBOROS_MODEL_LIGHT": "openai::m"},
     [("openai", "https://api.openai.com/v1", "api.openai.com")]),
    ({"OPENAI_API_KEY": "k", "OUROBOROS_MODEL": "openai/m", "OUROBOROS_MODEL_LIGHT": "openai/m"},
     [("openai", "https://api.openai.com/v1", "api.openai.com")]),
    ({"OPENROUTER_API_KEY": "k", "OUROBOROS_MODEL": "openai/m", "OUROBOROS_MODEL_LIGHT": "openai/m"},
     [("openrouter", "https://openrouter.ai/api/v1", "openrouter.ai")]),
    ({"OPENAI_API_KEY": "k", "ANTHROPIC_API_KEY": "k", "OUROBOROS_MODEL": "openai::m", "OUROBOROS_MODEL_LIGHT": "anthropic::m"},
     [("openai", "https://api.openai.com/v1", "api.openai.com"), ("anthropic", "https://api.anthropic.com/v1", "api.anthropic.com")]),
    ({"OPENAI_COMPATIBLE_API_KEY": "k", "OPENAI_COMPATIBLE_BASE_URL": "https://gw.example:8443/v1", "OUROBOROS_MODEL": "openai-compatible::m"},
     [("openai-compatible", "https://gw.example:8443/v1", "gw.example")]),
    ({}, []),
])
def test_addresses_are_the_ones_the_runtime_dispatches_to(env, expected):
    assert [(point.provider, point.base_url, point.host) for point in model_endpoints(env)] == expected


@pytest.mark.parametrize("env, host", [
    ({"OPENAI_API_KEY": "k"}, "api.openai.com"),
    ({"OPENAI_COMPATIBLE_BASE_URL": "https://elsewhere.example/v1", "OPENAI_COMPATIBLE_API_KEY": "k"}, None),
    ({"ANTHROPIC_API_KEY": "k", "OUROBOROS_MODEL_LIGHT": "anthropic::m"}, None),
    ({"ANTHROPIC_API_KEY": "k", "OUROBOROS_MODEL_LIGHT": "anthropic::m", "OUROBOROS_MODEL": "openai@::measured"}, None)])
def test_a_restricted_phase_opens_no_address_but_the_measured_models(env, host):
    """Harbor opens the host that ``model_connection`` names. For a Main without its key that was any other connection."""
    env = {"OUROBOROS_MODEL": MODEL, **env}
    if host:
        assert main_credential(env)[0].host == host
    else:
        with pytest.raises(LookupError):
            main_credential(env)
        assert MODEL.partition("::")[0] not in {point.provider for point in model_endpoints(env)}
    assert not model_endpoints({"OUROBOROS_MODEL": MODEL, "OPENAI_COMPATIBLE_BASE_URL": "https://elsewhere.example/v1"})


def test_the_web_search_model_counts_only_when_the_run_has_the_web():
    env = {"OPENAI_API_KEY": "k", "OPENROUTER_API_KEY": "k", "OUROBOROS_MODEL": "openai::m", "OUROBOROS_MODEL_LIGHT": "openai::m",
           "OUROBOROS_WEBSEARCH_MODEL": "perplexity/sonar",
           "OUROBOROS_SUBAGENTS": json.dumps({"items": [], "enabled": False})}
    assert [point.provider for point in model_endpoints(env)] == ["openai"]
    assert [point.provider for point in model_endpoints(env, web=True)] == ["openai", "openrouter"]
    env.update({"OUROBOROS_WEBSEARCH_MODEL": "anthropic::m", "ANTHROPIC_API_KEY": "k"})
    assert [point.provider for point in model_endpoints(env, web=True)] == ["openai"], "a container has no package for it, and DDGS answers"

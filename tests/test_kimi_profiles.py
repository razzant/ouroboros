"""Both Kimi billing profiles read one table (``kimi_code.EFFORT_MODELS``, ``EFFORT_TIERS``): setup publishes it, the
wire maps each decided level through it and records what it sent, the host's temperature hint yields only where a model
fixes its own, Test reads the saved Models and then the saved API Agents on its key and names each plan's console, and
a reasoning echo outlives an unrelated save but never a replaced key, another model or a removed profile."""
from __future__ import annotations

import json

import pytest

from ouroboros import config, kimi_code, kimi_payg, llm_attempt
from ouroboros.gateway import models as provider_api
from ouroboros.settings_scales import EFFORT_SCALE, choose_effort
from tests._kimi_code_fixtures import BODY, NAME, ROUTE, ROW, TOOLS, chat, save_document, settings, stub as stub_fixture

stub = stub_fixture

PAYG = {"kind": "openai-compatible", "name": "metered", "profile": kimi_payg.PROFILE,
        "api_key": "fixture-open-platform-key", "base_url": kimi_payg.BASE_URL}
PAYG_ROUTE = "openai-compatible@metered::kimi-k3.1-pro"
K3 = f"openai-compatible@{NAME}::k3"


@pytest.fixture
def kimi(stub, monkeypatch):
    monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps([ROW, PAYG]))
    return stub


def posts(server):
    return [body for request, body in server.requests if request.method == "POST"]


def send(server, route, **kwargs):
    server.body = {**BODY, "model": route.split("::")[1]}
    return chat(route=route, **kwargs)


def test_setup_publishes_the_table_the_wire_reads():
    from ouroboros.gateway import client_contracts
    from ouroboros.gateway.schema import validate_ingress
    from ouroboros.settings_setup_contract import build_setup_contract

    contract = json.loads(json.dumps(build_setup_contract()))
    assert not validate_ingress(contract, client_contracts.SetupContract)
    profiles = contract["providerProfiles"]
    assert [key for key, profile in profiles.items() if "kimiEffort" in profile] == ["openai-compatible"]
    published = profiles["openai-compatible"]["kimiEffort"]
    assert published == kimi_code.effort_contract()
    assert list(published["tiers"]) == list(EFFORT_SCALE) and set(published["tiers"].values()) == {"low", "high", "max"}
    assert published["profiles"][kimi_payg.PROFILE]["adjustable"] == list(kimi_payg.K3_MODELS)
    for rules in published["profiles"].values():
        assert not set(rules["adjustable"]) & set(rules["fixed"])
    kimi_code.effort_contract()["tiers"]["none"] = "none"  # a reader's copy never moves the source
    assert kimi_code.kimi_reasoning_effort("none") == "low"


@pytest.mark.parametrize("profile,model,kind,listed", [
    (kimi_code.PROFILE, "k3.1-pro-highspeed", "adjustable", True),
    (kimi_code.PROFILE, "k3-256k", "adjustable", True),
    (kimi_code.PROFILE, "kimi-for-coding-highspeed", "fixed", False),
    (kimi_code.PROFILE, "k3.2-preview", "adjustable", False),  # unlisted on the membership: its default
    (kimi_payg.PROFILE, "kimi-k3.1-pro-highspeed", "adjustable", True),
    (kimi_payg.PROFILE, "kimi-k2.6", "fixed", False),
    (kimi_payg.PROFILE, "kimi-k2.7-code-highspeed", "fixed", False),
    (kimi_payg.PROFILE, "kimi-k4", "generic", False),  # unlisted on the Open Platform: an ordinary compatible model
    (kimi_payg.PROFILE, "k3.1-pro", "generic", False),  # a membership ID names nothing there
    ("", "k3.1-pro", "generic", False),  # no profile: an ordinary compatible key
])
def test_each_profile_reads_only_its_own_ids(profile, model, kind, listed):
    target = {"provider": "openai-compatible", "profile": profile, "resolved_model": model}
    assert (kimi_code.adjustable_effort(target), kimi_code.fixed_effort(target)) == (kind == "adjustable", kind == "fixed")
    assert kimi_code.known_adjustable_effort(target) is listed


@pytest.mark.parametrize("route,withheld", [
    (ROUTE, True),  # k3.1-pro refused another value live (#2588)
    (f"openai-compatible@{NAME}::k3.1-pro-highspeed", False),  # no such evidence for its sibling
    (PAYG_ROUTE, True), ("openai-compatible@metered::kimi-k2.6", True),
    ("openai-compatible@metered::kimi-k4", False),
])
def test_only_the_host_hint_yields_to_a_fixed_temperature(kimi, route, withheld):
    server, _ = kimi
    for options in ({"default_temperature": .2}, {"temperature": 0}, {"temperature": .25}):
        send(server, route, **options)
    assert [body.get("temperature") for body in posts(server)] == [None if withheld else .2, 0, .25]


@pytest.mark.parametrize("decision,word", [  # choose_effort's arguments, and Kimi's word for its level
    pytest.param({"requested": "high", "rng": {"min": "none", "recommended": "minimal", "max": "minimal"}}, "low",
                 id="max-bound"),
    pytest.param({"requested": "low", "rng": {"min": "xhigh", "recommended": "xhigh", "max": "ultra"}}, "max",
                 id="min-bound"),
    pytest.param({"rng": {"min": "low", "recommended": "medium", "max": "high"}}, "high", id="unasked-primary"),
    pytest.param({"rng": {"min": "low", "recommended": "high", "max": "max"}, "primary": "minimal"}, "low",
                 id="helper-at-its-min"),
    pytest.param({"requested": "max", "pin": "none", "rng": {"min": "none", "recommended": "high", "max": "ultra"}},
                 "low", id="row-pinned-none"),
])
@pytest.mark.parametrize("route,fixed", [(ROUTE, False), (PAYG_ROUTE, False),
                                         (f"openai-compatible@{NAME}::kimi-for-coding-highspeed", True),
                                         ("openai-compatible@metered::kimi-k2.6", True)])
def test_a_decided_level_reaches_kimi_as_its_word_and_receipt(kimi, monkeypatch, decision, word, route, fixed):
    captured, original = [], llm_attempt.effort_request_facts
    monkeypatch.setattr(llm_attempt, "effort_request_facts",
                        lambda target, payload: captured.append(original(target, payload)) or captured[-1])
    level, _source = choose_effort(binds=True, **decision)
    server, _ = kimi
    _, usage = send(server, route, reasoning_effort=level)
    [body] = posts(server)
    sent = {} if fixed else {"reasoning_effort": word}
    assert {key: body[key] for key in ("reasoning_effort", "thinking") if key in body} == sent
    assert (captured[-1]["requested"], captured[-1]["sent"], captured[-1]["sent_state"]) == (
        level, sent, "omitted" if fixed else "explicit")
    assert usage.get("reasoning_effort_clamped", {}).get("applied", level) == ("fixed" if fixed else word)


def _roster(*rows, enabled=True):
    return {"enabled": enabled, "items": [{"subagent_id": f"agent-{index}", "recommended_use": "Fixture work.",
                                           "enabled": on, "route": {"kind": "api_model", "target_id": target}}
                                          for index, (target, on) in enumerate(rows)]}


AGENTS = _roster((K3, False), (f"{K3} (local)", True), ("openai-compatible@metered::kimi-k3", True),
                 (f"{K3},beta", True), (ROUTE, True))


@pytest.mark.parametrize("other,connection,expected", [
    pytest.param({"OUROBOROS_SUBAGENTS": AGENTS}, NAME, "k3,beta", id="first-switched-on-network-agent-whole"),
    pytest.param({"OUROBOROS_SUBAGENTS": AGENTS}, "metered", "kimi-k3", id="only-its-own-key"),
    pytest.param({"OUROBOROS_SUBAGENTS": AGENTS, "OUROBOROS_MODEL_LIGHT": f"openai-compatible@{NAME}::k3-256k"}, NAME,
                 "k3-256k", id="a-role-first"),
    pytest.param({"OUROBOROS_SUBAGENTS": {**AGENTS, "enabled": False}}, NAME, "", id="agents-switched-off"),
    pytest.param({"OUROBOROS_MODEL_HEAVY": K3}, NAME, "", id="no-saved-list-only-a-stand-in"),
])
def test_a_kimi_test_falls_back_to_a_saved_api_agent_on_its_key(other, connection, expected):
    picked = provider_api._provider_test_model("openai-compatible", settings([ROW, PAYG], model="", **other), connection)
    assert picked == (f"openai-compatible@{connection}::{expected}" if expected else "")


def test_a_kimi_test_sends_an_agent_id_whole_and_its_refusal_names_both_doors(kimi):
    server, _ = kimi
    server.body = {**BODY, "model": "k3,beta"}
    doc = settings([ROW, PAYG], model="", OUROBOROS_SUBAGENTS=AGENTS)
    assert provider_api._run_provider_test_with_settings("openai-compatible", doc, NAME)["ok"]
    assert [body["model"] for body in posts(server)] == ["k3,beta"]
    for connection, key in ((NAME, "Kimi Code membership key"), ("metered", "Kimi Open Platform key")):
        refused = provider_api._run_provider_test_with_settings("openai-compatible", settings([ROW, PAYG], model=""),
                                                                connection)
        assert refused["error"].startswith(f"No model chosen: in Models or Agents, choose this {key} with a model ID")
    assert len(posts(server)) == 1


@pytest.mark.parametrize("connection,route,console,other", [
    (NAME, ROUTE, "Kimi Code Console", "Kimi Open Platform keys"),
    ("metered", PAYG_ROUTE, "Kimi Open Platform", "Kimi Code membership keys"),
])
def test_a_refused_kimi_key_names_its_own_console(kimi, connection, route, console, other):
    server, _ = kimi
    server.error = (401, "Invalid Authentication")
    result = provider_api._run_provider_test_with_settings("openai-compatible", settings([ROW, PAYG], model=route),
                                                           connection)
    assert result["ok"] is False and console in result["error"] and f"{other} cannot be used here" in result["error"]
    server.error = (403, "Forbidden")
    denied = provider_api._run_provider_test_with_settings("openai-compatible", settings([ROW, PAYG], model=route),
                                                           connection)["error"]
    assert denied == ("Access denied. Check whether your Kimi Code plan includes the chosen model or feature."
                      if connection == NAME else "Access denied")  # an Open Platform 403 reads as any key's


@pytest.mark.parametrize("keys", ["environment", "document", "writer"])
@pytest.mark.parametrize("route,other_model", [(ROUTE, "k3"), (PAYG_ROUTE, "kimi-k3")])
def test_reasoning_outlives_an_unrelated_save_not_a_moved_key_model_or_profile(kimi, monkeypatch, tmp_path, keys,
                                                                               route, other_model):
    """A saved document's generation moves on every save, so it names no account: an echo owned by it lost its
    reasoning to a budget edit whenever the key came from the environment or from a document the writer never
    recorded. The account is the private key digest, and the writer's revision where there is one."""
    from ouroboros.provider_connections import plan_connection_revisions, record_connection_revisions, settings_snapshot

    server, _ = kimi
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    row, model = (ROW if route == ROUTE else PAYG), route.split("::")[1]

    def save(changed=None, **other):
        rows = [changed or row]
        if keys == "environment":
            monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps(rows))
            return save_document(OUROBOROS_MODEL=route, **other)
        monkeypatch.delenv("OUROBOROS_CONNECTIONS", raising=False)
        document = {"OUROBOROS_CONNECTIONS": rows, "OUROBOROS_MODEL": route, **other}
        if keys == "document":
            return save_document(**document)
        before = json.loads(config.SETTINGS_PATH.read_text("utf-8")) if config.SETTINGS_PATH.exists() else {}
        plan = plan_connection_revisions(settings_snapshot(), before, document)
        config.SETTINGS_PATH.write_bytes(config.serialize_settings(document).encode("utf-8"))
        record_connection_revisions(document, plan["after"])

    save()
    server.exchange = True
    first, _ = send(server, route, tools=TOOLS, bypass_response_cache=True)
    assert first[kimi_code.ECHO_OWNER_KEY][3].startswith("api:") is (keys == "writer")
    history = json.loads(json.dumps([{"role": "user", "content": "Read file."}, first,
                                     {"role": "tool", "content": "four", "tool_call_id": "call_fixture"}]))
    save(TOTAL_BUDGET=50.0)
    send(server, route, messages=history, tools=TOOLS, bypass_response_cache=True)
    send(server, route.replace(model, other_model), messages=history, tools=TOOLS, bypass_response_cache=True)
    save({**row, "api_key": "fixture-replaced-key"}, TOTAL_BUDGET=50.0)
    send(server, route, messages=history, tools=TOOLS, bypass_response_cache=True)
    save({key: value for key, value in row.items() if key != "profile"}, TOTAL_BUDGET=50.0)
    send(server, route, messages=history, tools=TOOLS, bypass_response_cache=True)
    echoed = [next(m for m in body["messages"] if m["role"] == "assistant").get("reasoning_content")
              for body in posts(server)[1:]]
    assert echoed == ["Read it first.", "", "", None]

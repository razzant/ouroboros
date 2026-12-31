"""A benchmark run's settings come from a fresh install, its report from the server it used.

Offline: synthetic settings, toy repositories and loopback stubs. No model, hub, dataset or real server.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import subprocess

import pytest

from devtools.benchmarks.common import run_profile as rp
from ouroboros.gateway.owner_authorship import in_force
from ouroboros.safety_config import OWN_LIFE_COVERAGE_KEY, supervisor_levels
from ouroboros.settings_defaults import SETTINGS_DEFAULTS
from ouroboros.settings_integrity import SETTINGS_INTEGRITY_ENV
from tests._benchmark_servers import MODEL, _serving, committed_template, stub_server

CONTEXT, SAFETY, ROUNDS, CEILING = ("OUROBOROS_CONTEXT_MODE", "OUROBOROS_SAFETY_MODE", "OUROBOROS_MAX_ROUNDS",
                                    "OUROBOROS_TASK_ABS_CEILING_SEC")
DEPTH, ACTIVE, STARTERS = ("OUROBOROS_MAX_SUBAGENT_DEPTH", "OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT",
                           "OUROBOROS_STARTER_SKILLS")


# --------------------------------------------------------------------------- #
# Settings: a fresh install plus named deviations
# --------------------------------------------------------------------------- #

def _fresh_view() -> dict:
    return {k: v for k, v in in_force({}, present=False, environ={}).items() if not k.startswith("_")}


def test_render_switches_only_the_api_review_delivery(tmp_path, capsys):
    from devtools.benchmarks.common.model_slots import review_pool_projection

    source = pathlib.Path(rp.__file__).resolve().parents[1] / "osworld/settings_base.json"
    key = "OUROBOROS_SUBAGENTS"
    before = json.loads(source.read_text(encoding="utf-8"))[key]
    previous = review_pool_projection(before)
    assert len(previous) == 3 and all(row["delivery"] == "packet" for row in previous)
    for delivery in ("native", "packet"):
        output = tmp_path / f"{delivery}.json"
        assert rp.main(["render", str(source), "--review-delivery", delivery, "--output", str(output)]) == 0
        record = json.loads(capsys.readouterr().out)["deviations"][key]
        assert delivery in record["reason"]
        document = json.loads(output.read_text(encoding="utf-8"))
        assert review_pool_projection(document[key]) == [dict(row, delivery=delivery) for row in previous]
        source = output


def test_render_keeps_only_the_reviewed_reasons_of_a_shipped_template(tmp_path, capsys, monkeypatch):
    source = committed_template(tmp_path, monkeypatch, "osworld")
    data = json.loads(source.read_text(encoding="utf-8"))
    key = "OUROBOROS_MAX_ROUNDS"
    assert rp.main(["render", str(source), "--output", str(tmp_path / "first.json")]) == 0
    assert json.loads(capsys.readouterr().out)["deviations"][key]["reason"] == data["_why"][key]
    data["_why"][key] = "an operator's private comment"
    source.write_text(json.dumps(data), encoding="utf-8")
    assert rp.main(["render", str(source), "--output", str(tmp_path / "second.json")]) == 0
    assert "private comment" not in capsys.readouterr().out


def test_a_saved_profile_reads_back_as_the_fresh_install_it_came_from():
    document, record = rp.fresh_settings({})
    read = rp.expected_view(document)
    assert {k: read[k] for k in _fresh_view() if k != "OUROBOROS_CONTEXT_MODE_AUTO_LOW"} == {
        k: v for k, v in _fresh_view().items() if k != "OUROBOROS_CONTEXT_MODE_AUTO_LOW"}
    assert record["deviations"] == record["implied_by_deviations"] == {}
    # What the carried values are for: any other saved file reads as an older install.
    older = rp.expected_view({"OUROBOROS_SERVER_PORT": 8766})
    assert all(older[key] != read[key] for key in (CONTEXT, SAFETY, ROUNDS, CEILING))
    # A saved Low needs its marker: the server normalizes the raw file before it loads it.
    unmarked = {k: v for k, v in document.items() if k != "OUROBOROS_CONTEXT_MODE_AUTO_LOW"}
    assert (read[CONTEXT], rp.expected_view(unmarked)[CONTEXT]) == ("low", "max")


def test_a_changed_product_default_reaches_the_next_run_by_itself(monkeypatch):
    monkeypatch.setitem(SETTINGS_DEFAULTS, "OUROBOROS_REVIEW_MAX_CYCLES", "7")
    document, _record = rp.fresh_settings({ROUNDS: (100, "the official limit")})
    assert "OUROBOROS_REVIEW_MAX_CYCLES" not in document
    assert rp.expected_view(document)["OUROBOROS_REVIEW_MAX_CYCLES"] == "7"


def test_named_choices_survive_when_empty_equal_to_the_default_or_in_an_old_format():
    fresh = _fresh_view()
    document, record = rp.fresh_settings({
        "OUROBOROS_MODEL_FALLBACKS": ("", "one measured model"),
        "OUROBOROS_EFFORT_MAX": (fresh["OUROBOROS_EFFORT_MAX"], "fixed by the method"),
        "OUROBOROS_MAX_WORKERS": (10, "ten tasks at a time"),
    })
    read = rp.expected_view(document)
    assert document["OUROBOROS_MODEL_FALLBACKS"] == read["OUROBOROS_MODEL_FALLBACKS"] == ""
    assert record["deviations"]["OUROBOROS_EFFORT_MAX"]["same_as_fresh"] is True
    # An unmarked 10 is the old form's value for everyone, so the saved one carries its format mark.
    assert read["OUROBOROS_MAX_WORKERS"] == 10
    unmarked = {k: v for k, v in document.items() if not k.startswith("_")}
    assert rp.expected_view(unmarked)["OUROBOROS_MAX_WORKERS"] != 10


@pytest.mark.parametrize("owner_level, own_life_level", [
    pytest.param("light", None, id="owner-light"),
    pytest.param("off", None, id="owner-off"),
    pytest.param("full", None, id="owner-full"),
    pytest.param("off", "light", id="independent-level"),
])
def test_first_save_keeps_safety_levels_independent(owner_level, own_life_level):
    choices = {SAFETY: (owner_level, "the benchmark method")}
    if own_life_level is not None:
        choices[OWN_LIFE_COVERAGE_KEY] = (own_life_level, "the method's separate background setting")
    document, record = rp.fresh_settings(choices)
    expected = {SAFETY: owner_level, OWN_LIFE_COVERAGE_KEY: (
        _fresh_view()[OWN_LIFE_COVERAGE_KEY] if own_life_level is None else own_life_level)}
    assert document.get(OWN_LIFE_COVERAGE_KEY) == expected[OWN_LIFE_COVERAGE_KEY]
    ambient = {OWN_LIFE_COVERAGE_KEY: "light" if expected[OWN_LIFE_COVERAGE_KEY] == "full" else "full"}
    raw_bytes = json.dumps(document, ensure_ascii=False, indent=2).encode()
    pinned = {SETTINGS_INTEGRITY_ENV: hashlib.sha256(raw_bytes).hexdigest()}
    for environ in ({}, pinned, ambient, {**ambient, **pinned}):
        levels = supervisor_levels(json.loads(raw_bytes), environ=environ)
        assert {key: levels[key].get("next_task") for key in expected} == expected
    view = rp.expected_view(document)
    assert {key: view[key] for key in expected} == expected
    assert OWN_LIFE_COVERAGE_KEY not in record["implied_by_deviations"]
    assert (OWN_LIFE_COVERAGE_KEY in record["deviations"]) is (own_life_level is not None)
    assert (OWN_LIFE_COVERAGE_KEY in record["carried_first_save_values"]) is (own_life_level is None)


def test_choices_made_in_the_environment_are_checked_to_survive_the_file():
    by_environment = {DEPTH: (2, "the published depth"), ACTIVE: (3, "the published width")}
    document, record = rp.fresh_settings({"OUROBOROS_MODEL": (MODEL, "measured")}, by_environment)
    assert DEPTH not in document and ACTIVE not in document
    launched = rp.expected_view(document, {DEPTH: "2", ACTIVE: "3"})
    assert (int(launched[DEPTH]), int(launched[ACTIVE])) == (2, 3)
    assert record["deviations"][DEPTH] == {
        "reason": "the published depth", "value": 2, "same_as_fresh": False, "set_by": "environment"}
    # A file that names the key hides the environment's: the whole-defaults file this replaces did.
    whole = {**_fresh_view(), **document}
    assert int(rp.expected_view(whole, {DEPTH: "2"})[DEPTH]) != 2
    with pytest.raises(RuntimeError, match=DEPTH):
        rp.fresh_settings({DEPTH: (3, "in the file")}, {DEPTH: (2, "in the environment")})


@pytest.mark.parametrize("deviations", [{"OUROBOROS_NO_SUCH_SETTING": (1, "typo")}, {ROUNDS: (1, " ")}])
def test_an_unknown_setting_or_a_missing_reason_is_refused(deviations):
    with pytest.raises(ValueError):
        rp.fresh_settings(deviations)


def test_a_supplied_file_gives_only_the_choices_it_makes():
    supplied = {
        ROUNDS: 100, "OUROBOROS_MODEL_FALLBACKS": "", "OUROBOROS_MAX_WORKERS": 10, CONTEXT: "low",
        "GITHUB_TOKEN": "synthetic-token", "MCP_SERVERS": [{"name": "private"}], "OUROBOROS_SERVER_PORT": 8765,
        "OPENROUTER_API_KEY": "synthetic-key",
    }
    choices, withheld = rp.profile_choices(supplied, "named")
    read = {key: value for key, (value, _why) in choices.items()}
    assert read[ROUNDS] == 100 and read["OUROBOROS_MODEL_FALLBACKS"] == ""
    assert "OUROBOROS_MAX_WORKERS" not in read, "an unmarked 10 was saved for everyone, not chosen"
    assert read[CONTEXT] == "max", "an unproved Low is what the product reads as Max"
    assert withheld == ["GITHUB_TOKEN", "MCP_SERVERS", "OUROBOROS_SERVER_PORT"]
    assert not {"GITHUB_TOKEN", "MCP_SERVERS", "OUROBOROS_SERVER_PORT", "OPENROUTER_API_KEY"} & read.keys()
    # What it leaves out stays a fresh install's, not an older one's.
    assert rp.expected_view(rp.fresh_settings(choices)[0])[SAFETY] == _fresh_view()[SAFETY]


def test_only_a_shipped_template_can_supply_public_reasons():
    raw = {ROUNDS: 12, "_why": {ROUNDS: "SYNTHETIC_PRIVATE_NOTE"}}
    choices, _withheld = rp.profile_choices(raw, "chosen by operator")
    assert rp.fresh_settings(choices)[1]["deviations"][ROUNDS]["reason"] == "chosen by operator"
    assert rp.profile_choices(raw, "fallback", trusted_reasons=True)[0][ROUNDS][1] == "SYNTHETIC_PRIVATE_NOTE"


def test_standalone_render_does_not_trust_an_edited_template_at_the_shipped_path(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(rp, "__file__", str(tmp_path / "common/run_profile.py"))
    template = tmp_path / "osworld/settings_base.json"
    template.parent.mkdir()
    template.write_text(json.dumps({ROUNDS: 12, "_why": {ROUNDS: "SYNTHETIC_PRIVATE_NOTE"}}), encoding="utf-8")
    assert rp.main(["render", str(template), "--output", str(tmp_path / "run.json")]) == 0
    report = capsys.readouterr().out
    assert "SYNTHETIC_PRIVATE_NOTE" not in report
    assert json.loads(report)["deviations"][ROUNDS]["reason"] == "chosen in the settings template"


def test_only_the_credentials_the_pinned_models_read_are_granted():
    from devtools.benchmarks.common.model_slots import pin_single_model

    pinned: dict = {}
    pin_single_model(MODEL, target=pinned)
    choices = {key: (value, "measured") for key, value in pinned.items()}
    source = {"OPENROUTER_API_KEY": "synthetic-router", "ANTHROPIC_API_KEY": "synthetic-direct"}
    granted = rp.connection_choices(source, choices, environ={"OPENAI_API_KEY": "synthetic-environment"})
    assert {key: value for key, (value, _why) in granted.items()} == {"OPENROUTER_API_KEY": "synthetic-router"}
    record = rp.fresh_settings({**choices, **granted})[1]
    assert record["deviations"]["OPENROUTER_API_KEY"]["value"] == "withheld"
    assert "synthetic-" not in json.dumps(record)


@pytest.mark.parametrize("prefix", ["OPENAI_COMPATIBLE_", "OPENAI_"])
@pytest.mark.parametrize("saved_key, launch_suffix, expected_key", [
    (None, "/other", None), ("***", "/other", None), (None, "/v1/", "fake-launch"),
    ("fake-saved", "/other", "fake-saved"),
])
def test_compiled_credentials_keep_the_launch_address_binding(prefix, saved_key, launch_suffix, expected_key):
    address, key = prefix + "BASE_URL", prefix + "API_KEY"
    source = {address: "https://fixture.invalid/v1"}
    if saved_key is not None:
        source[key] = saved_key
    choices = {"OUROBOROS_MODEL": ("openai-compatible::test/model", "measured")}
    granted = rp.connection_choices(source, choices, {key: "fake-launch", address: "https://fixture.invalid" + launch_suffix})
    assert granted[address][0] == source[address]
    assert granted.get(key, (None,))[0] == expected_key


def test_direct_only_provider_proposals_and_legacy_spelling_are_resolved_before_grant():
    deepseek, openai = {"DEEPSEEK_API_KEY": "synthetic-deepseek"}, {"OPENAI_API_KEY": "synthetic-openai"}
    for source, asked, expected_kind in ((deepseek, "", "deepseek"), (openai, "openai/gpt-synthetic", "openai")):
        choices = {"OUROBOROS_MODEL": (asked, "measured")} if asked else {}
        granted = rp.connection_choices(source, choices, {})
        assert set(granted) == set(source)
        document = rp.fresh_settings({**choices, **granted})[0]
        expected = rp.expected_values(document)
        assert rp.resolved_main_model(asked, source, choices, {}).startswith(expected_kind + "::")
        if asked:
            assert expected["OUROBOROS_MODEL"] == "openai::gpt-synthetic"
        else:
            assert "OUROBOROS_MODEL" not in document  # a proposal stays a proposal
            assert rp.expected_view(document)["OUROBOROS_MODEL"].startswith("deepseek::")
    assert rp.resolved_main_model("openai/gpt-synthetic", {**openai, **deepseek}, {}, {}) == "openai/gpt-synthetic"
    assert rp.resolved_main_model("openai@named::gpt-synthetic", openai, {}, {}) == "openai@named::gpt-synthetic"


@pytest.mark.parametrize("kind, key, setting, value", [
    ("cloudru", "CLOUDRU_FOUNDATION_MODELS_API_KEY", "CLOUDRU_FOUNDATION_MODELS_BASE_URL", "https://fixture.invalid/v1"),
    ("gigachat", "GIGACHAT_PASSWORD", "GIGACHAT_USER", "fixture-user"),
    ("gigachat", "GIGACHAT_CREDENTIALS", "GIGACHAT_SCOPE", "GIGACHAT_API_CORP"),
    ("minimax", "MINIMAX_API_KEY", "MINIMAX_REGION", "cn"),
    ("zai", "ZAI_API_KEY", "ZAI_PLAN", "coding"),
])
def test_profile_never_grants_a_credential_with_another_sources_binding(kind, key, setting, value):
    choices = {"OUROBOROS_MODEL": (f"{kind}::fixture", "measured")}
    credential, binding = {key: "synthetic-key"}, {setting: value}
    for saved, launch in ((credential, binding), (binding, credential)):
        granted = rp.connection_choices(saved, choices, launch)
        assert not ({key, setting} <= granted.keys())
    assert {key, setting} <= rp.connection_choices({**credential, **binding}, choices, {}).keys()


@pytest.mark.parametrize('role,refused', [('openai::gpt-synthetic', True), ('openai@default::gpt-synthetic', True),
                                          ('openai@other::gpt-synthetic', False), ('openai-compatible::demo', False)])
def test_server_never_lends_a_gateway_key_to_an_official_role(monkeypatch, role, refused):
    view = _serving(rp.fresh_settings({})[0], OPENAI_API_KEY='synthetic-masked',
                    OPENAI_BASE_URL='https://fixture.invalid/v1', OUROBOROS_MODEL='openai-compatible::demo',
                    OUROBOROS_MODEL_SAFETY=role, OUROBOROS_SUBAGENTS='')
    monkeypatch.setattr(rp, '_get', lambda url, path, timeout: view[path])
    seen = rp.observe_server('http://127.0.0.1:1')
    assert seen['available'] and seen['refuse'] == (['gateway_key_with_direct_openai_role'] if refused else [])
    assert 'fixture.invalid' not in json.dumps(seen) and 'synthetic-masked' not in json.dumps(seen)


def test_api_surface_on_its_own_does_not_hide_an_openai_key():
    asked = {"OUROBOROS_MODEL": ("openai::gpt-synthetic", "measured")}
    assert rp.connection_choices({"OPENAI_API_SURFACE": "responses"}, asked,
                                 {"OPENAI_API_KEY": "synthetic-key"})["OPENAI_API_KEY"][0] == "synthetic-key"


@pytest.mark.parametrize("saved, key, route", [
    ({"OPENROUTER_API_KEY": ""}, "OPENROUTER_API_KEY", MODEL),
    ({"OPENAI_API_KEY": "", "OPENAI_BASE_URL": ""}, "OPENAI_API_KEY", "openai::gpt-synthetic"),
    ({"OPENAI_BASE_URL": " "}, "OPENAI_API_KEY", "openai-compatible::test/model"),
    ({"MINIMAX_REGION": "global_en"}, "MINIMAX_API_KEY", "minimax::MiniMax-test"),
    ({"ZAI_PLAN": "PAYG"}, "ZAI_API_KEY", "zai::glm-test"),
    ({"GIGACHAT_SCOPE": ""}, "GIGACHAT_CREDENTIALS", "gigachat::GigaChat-test"),
])
def test_file_placeholders_and_equivalent_defaults_do_not_withhold_the_environment_key(saved, key, route, capsys):
    env = {key: "fixture"}
    if route.startswith("openai-compatible::"):
        env["OPENAI_BASE_URL"] = "https://fixture.invalid/v1"
    assert key in rp.connection_choices(saved, {"OUROBOROS_MODEL": (route, "selected")}, env)
    assert key not in capsys.readouterr().err


@pytest.mark.parametrize("saved_address", [None, ""])
def test_a_blank_file_address_is_a_default_only_for_its_own_key(saved_address, capsys):
    key, address = "OPENAI_API_KEY", "OPENAI_BASE_URL"
    saved = {key: "fixture"}
    if saved_address is not None:
        saved[address] = saved_address
    granted = rp.connection_choices(saved, {"OUROBOROS_MODEL": ("openai::gpt-synthetic", "selected")},
                                    {address: "https://fixture.invalid/v1"})
    assert (key in granted) == (saved_address is not None)
    assert address not in granted or not granted[address][0]
    err = capsys.readouterr().err
    assert (key in err) == (saved_address is None)
    assert "fixture" not in err


@pytest.mark.parametrize("enabled, applies", [("yes", True), ("off", False), (False, False)])
def test_observation_compares_post_task_evolution_cadence_only_when_served_enabled(monkeypatch, enabled, applies):
    cadence = "OUROBOROS_POST_TASK_EVOLUTION_CADENCE"
    evolution = "OUROBOROS_POST_TASK_EVOLUTION"
    expected = rp.expected_values({cadence: "every_n:3", evolution: "on"})
    assert expected[cadence] == "every_n:3"
    assert cadence not in rp.expected_values({cadence: "every_n:3", evolution: "off"})
    responses = {"/api/settings": {cadence: "llm", evolution: enabled}, "/api/health": {}, "/api/state": {}}
    monkeypatch.setattr(rp, "_get", lambda _, path, _timeout: responses[path])
    monkeypatch.setattr("devtools.benchmarks.common.server_runner.supervisor_state_is_ready", lambda _: True)
    raw = {}
    result = rp.observe_server("http://unused.invalid", attached=True, raw=raw,
                               expected={cadence: expected[cadence]}, chosen={cadence})
    assert result["refuse"] == ([cadence] if applies else [])
    assert (cadence in result["settings"]) == (cadence in raw) == applies


@pytest.mark.parametrize("prefix", ["OPENAI_", "OPENAI_COMPATIBLE_"])
def test_unrelated_file_and_environment_halves_do_not_form_a_pair(prefix):
    key, addr = prefix + "API_KEY", prefix + "BASE_URL"
    route = {"OUROBOROS_MODEL": ("openai-compatible::test/model", "measured")}
    granted = rp.connection_choices({addr: "https://fixture.invalid/v1"}, route, {key: "synthetic-key"})
    assert addr in granted and key not in granted
    granted = rp.connection_choices({key: "synthetic-key"}, route, {addr: "https://fixture.invalid/v1"})
    assert addr not in granted


@pytest.mark.parametrize("asked, read", [("", "native"), ("packet", "packet")])
def test_an_ordinary_and_an_explicit_packet_review_panel_both_reach_the_profile_readers(asked, read):
    """The published series' reviewer mode stays a named choice; without it the product's own applies."""
    from devtools.benchmarks.common import model_slots

    roster = model_slots.single_model_subagents_setting("vendor/model-1", review_delivery=asked)
    document, record = rp.fresh_settings({"OUROBOROS_SUBAGENTS": (roster, "one measured model")})
    served = rp.expected_view(document)["OUROBOROS_SUBAGENTS"]
    assert [row["delivery"] for row in model_slots.review_pool_projection(served)] == [read]
    assert model_slots.declared_review_delivery(served) == asked
    assert record["deviations"]["OUROBOROS_SUBAGENTS"]["value"]["rows"] == [
        {"kind": "api_model", "model": "vendor/model-1", "reviews": False},
        {"kind": "api_model", "model": "vendor/model-1", "reviews": True, "delivery": read}]


# --------------------------------------------------------------------------- #
# A profile that declares no web access
# --------------------------------------------------------------------------- #

def _registry(tmp_path: pathlib.Path, contract: dict):
    from ouroboros.tools.registry import ToolContext, ToolRegistry

    repo, drive = tmp_path / "repo", tmp_path / "data"
    for folder in (repo, drive):
        folder.mkdir(exist_ok=True)
    registry = ToolRegistry(repo_dir=repo, drive_root=drive)
    registry.set_context(ToolContext(repo_dir=repo, drive_root=drive, task_id="no-web", task_contract=contract))
    return registry


def test_a_no_web_task_is_offered_no_web_tool_and_cannot_call_one(tmp_path, monkeypatch):
    from ouroboros.tools import registry_guards

    monkeypatch.setattr("ouroboros.tools.search._available_web_search_backends", lambda: ["fixture"])
    listed = rp.with_no_web_tools("web_search, view_image").split(",")
    assert listed[:2] == ["web_search", "view_image"] and len(listed) == len(set(listed))
    assert set(rp.NO_WEB_TOOLS) >= registry_guards._NETWORK_BUILTIN_TOOLS | {"toggle_skill", "start_task", "schedule_followup"}

    ordinary, withheld = _registry(tmp_path, {}), _registry(tmp_path, {"disabled_tools": listed})
    assert set(rp.NO_WEB_TOOLS) <= set(ordinary._entries), "a renamed tool would be withheld by a dead name"
    offered = {row["function"]["name"] for row in ordinary.schemas()}
    assert {"web_search", "browse_page", "skill_search"} <= offered, "the control: an ordinary task has them"
    assert not {row["function"]["name"] for row in withheld.schemas()} & set(listed)
    for name in rp.NO_WEB_TOOLS:
        assert withheld.get_schema_by_name(name) is None
        assert "RESOURCE_CONSTRAINT_BLOCKED" in str(withheld.execute(name, {}))
    # Local work is untouched: the method forbids the web, not the shell or the files.
    assert {"run_command", "read_file", "write_file"} <= {row["function"]["name"] for row in withheld.schemas()}
    constrained = _registry(tmp_path, {"allowed_resources": {"web": False}, "disabled_tools": listed})
    assert constrained.get_schema_by_name("vlm_query") is not None
    refusal = registry_guards._capability_resource_guard_result(
        constrained._ctx, "vlm_query", {"image_url": "https://fixture.invalid/image.png"})
    assert refusal is not None and "RESOURCE_CONSTRAINT_BLOCKED" in str(refusal)


def test_a_native_reviewer_of_a_no_web_run_has_no_web_tool_of_its_own(tmp_path):
    """It does not inherit the task's list, so the product's own inspection set is what keeps it offline."""
    from ouroboros.review_native_episode import inspection_registry

    _registry_, _ctx, schemas = inspection_registry(str(tmp_path), tmp_path)
    assert schemas and not {row["function"]["name"] for row in schemas} & set(rp.NO_WEB_TOOLS)


@pytest.mark.starter_skills
def test_a_no_web_profile_selects_no_starter_skill_where_a_fresh_install_would(tmp_path, monkeypatch):
    from ouroboros import skill_starter
    from tests._skill_source_fixtures import HubFixture, builtin_repo, join_source_refreshes

    hub, drive = HubFixture(tmp_path / "remote"), tmp_path / "data"
    hub.add_hosted("duckduckgo", official=True, recommended=True, category=["city"])
    hub.commit()
    monkeypatch.setenv("OUROBOROS_SKILL_SOURCES", json.dumps(hub.rows()))
    monkeypatch.delenv(STARTERS, raising=False)
    from ouroboros.skill_source_catalog import refresh_source

    (drive / "skills").mkdir(parents=True)
    repo = builtin_repo(tmp_path)
    refresh_source(drive, hub.rows()[1])
    ordinary, no_web = (rp.expected_view(rp.fresh_settings(d)[0]) for d in ({}, rp.no_web_deviations()))
    ordinary["OUROBOROS_SKILL_SOURCES"] = no_web["OUROBOROS_SKILL_SOURCES"] = json.dumps(hub.rows())
    assert "ouroboros/duckduckgo" in skill_starter.starter_ids(drive, ordinary, repo_dir=repo)
    monkeypatch.setattr("ouroboros.config.load_settings", lambda: no_web)
    assert skill_starter.run_starter(drive, None, origin="first_start", repo_dir=repo)["requested"] == []
    assert rp.installed_skills(drive) == []
    join_source_refreshes()


def test_every_open_web_door_of_a_profile_is_named(tmp_path):
    closed = rp.fresh_settings({"OUROBOROS_MODEL": (MODEL, "measured"), **rp.no_web_deviations()})[0]
    assert rp.open_web_routes(closed, rp.NO_WEB_TOOLS, tmp_path) == []
    # Withholding the tools alone leaves a fresh install's recommended starters; a profile can open the rest.
    assert rp.open_web_routes(rp.fresh_settings({})[0], rp.NO_WEB_TOOLS) == ["starter_skills"]
    opened = {**closed, "MCP_ENABLED": True, "OUROBOROS_MAIN_WEB_SEARCH": "on"}
    assert rp.open_web_routes(opened, rp.NO_WEB_TOOLS) == ["provider_search", "mcp_servers"]
    assert "tool:github_read" in rp.open_web_routes(closed, "web_search,browse_page,browser_action,youtube_transcript")
    assert rp.open_web_routes({**closed, STARTERS: ""}, rp.NO_WEB_TOOLS) == ["starter_skills"], "blank means recommended"
    assert rp.open_web_routes({**closed, "OUROBOROS_MODEL": MODEL + ":online"}, rp.NO_WEB_TOOLS) == ["online_model"]


@pytest.mark.parametrize("malformed", ["oops", "[2]", "null", "\"\""])
def test_no_web_refuses_malformed_starter_selection(malformed):
    document = rp.fresh_settings(rp.no_web_deviations())[0]
    routes = _serving(document, **{STARTERS: malformed})
    routes["/api/extensions"] = {"skills": []}
    with stub_server(routes) as (address, _seen):
        result = rp.observe_server(address, no_web=rp.NO_WEB_TOOLS)
    assert "web:starter_skills_unreadable" in result["refuse"]


def test_no_web_receipt_compares_the_actual_task_policy():
    result = {"task_contract": {"allowed_resources": {"web": False}}}
    assert rp.task_receipt(result, no_web=True)["web_denied"] is True
    assert rp.task_receipt({"task_contract": {"allowed_resources": {}}}, no_web=True)["web_denied"] is False


def test_a_subscription_session_is_an_open_web_door_unless_it_cannot_start():
    def profile(*, reviews: bool, delegation: bool = True) -> dict:
        row = {"subagent_id": "session", "recommended_use": "work",
               "route": {"kind": "agent_session", "target_id": "codex=gpt-synthetic"}, "review_eligible": reviews}
        return {**rp.fresh_settings(rp.no_web_deviations())[0],
                "OUROBOROS_SUBAGENTS": json.dumps({"enabled": delegation, "items": [row]})}

    assert rp.open_web_routes(profile(reviews=False), rp.NO_WEB_TOOLS) == ["agent_session"]
    one_held = [*rp.NO_WEB_TOOLS, "delegate_start"]
    all_held = [*one_held, "schedule_subagent", "review_change", "plan_task", "advisory_review",
                "vcs_commit_reviewed", "skill_review", "request_deep_self_review"]
    assert rp.open_web_routes(profile(reviews=False), one_held) == ["agent_session"]
    assert rp.open_web_routes(profile(reviews=False), all_held) == []
    # The review panel does not go through the task's tools at all.
    assert rp.open_web_routes(profile(reviews=True), all_held) == ["agent_session"]
    # Even an unmarked seat on a switched-off catalog is selectable by an explicit code review.
    assert rp.open_web_routes(profile(reviews=False, delegation=False), set(all_held) - {"review_change"}) == ["agent_session"]


@pytest.mark.parametrize("model, enabled, remaining_review, expected", [
    (MODEL + ":online", True, "review_change", ["online_model"]),
    (MODEL + ":online", True, "plan_task", ["online_model"]),
    (MODEL + ":online", True, "advisory_review", ["online_model"]),
    (MODEL + ":online", True, "vcs_commit_reviewed", ["online_model"]),
    (MODEL + ":online", True, "skill_review", ["online_model"]),
    (MODEL + ":online", True, "request_deep_self_review", ["online_model"]),
    (MODEL + ":online", True, "", []),
    (MODEL + ":online", False, "review_change", []),
    (MODEL, True, "review_change", []),
])
def test_no_web_checks_manual_reviewers_in_a_terminal_bench_profile(monkeypatch, model, enabled,
                                                                  remaining_review, expected):
    from devtools.benchmarks.common.model_slots import container_subagents_setting

    roster = json.dumps({"enabled": True, "items": [{
        "subagent_id": "critic", "recommended_use": "review synthetic code", "review_eligible": True,
        "route": {"kind": "api_model", "target_id": model}, "enabled": enabled,
    }]})
    document, _ = rp.fresh_settings({**rp.no_web_deviations(), "OUROBOROS_MODEL": (MODEL, "measured")})
    served = _serving(document, OUROBOROS_SUBAGENTS=container_subagents_setting(MODEL, roster),
                      OUROBOROS_TASK_REVIEW_MODE="off", OUROBOROS_SUBAGENTS_MODE="off")
    served["/api/extensions"] = {"skills": []}
    monkeypatch.setattr(rp, "_get", lambda _url, path, _timeout: served[path])
    review_tools = {"review_change", "plan_task", "advisory_review", "vcs_commit_reviewed", "skill_review",
                    "request_deep_self_review"}
    withheld = [*rp.NO_WEB_TOOLS, "claude_code_edit", "schedule_subagent", *(review_tools - {remaining_review})]
    seen = rp.observe_server("http://127.0.0.1:1", no_web=withheld)
    assert seen["open_web_routes"] == expected
    assert seen["refuse"] == [f"web:{door}" for door in expected]


def test_server_catalog_distinguishes_open_web_routes_from_local_and_disabled_skills():
    document = rp.fresh_settings(rp.no_web_deviations())[0]
    routes = _serving(document)
    disabled = {"enabled": False, "permissions": ["net"]}
    local = {"enabled": True, "permissions": ["fs.read"]}
    routes["/api/extensions"] = {"skills": [disabled, local]}
    with stub_server(routes) as (address, seen):
        assert rp.observe_server(address, no_web=rp.NO_WEB_TOOLS)["open_web_routes"] == []
    assert "/api/extensions" in seen
    routes["/api/settings"]["_meta"] = {"available_subagents": {"candidate": {"enabled": True, "items": [{
        "subagent_id": "fixture", "recommended_use": "work", "route": {"kind": "api_model", "target_id": MODEL + ":online"},
    }]}}}
    routes["/api/extensions"]["skills"][0] = {**disabled, "enabled": True}
    with stub_server(routes) as (address, _seen):
        result = rp.observe_server(address, no_web=rp.NO_WEB_TOOLS)
    assert set(result["open_web_routes"]) == {"online_model", "networked_skill_installed"}
    del routes["/api/extensions"]
    with stub_server(routes) as (address, _seen):
        assert "web:skills_unobserved" in rp.observe_server(address, no_web=rp.NO_WEB_TOOLS)["refuse"]


# --------------------------------------------------------------------------- #
# What the selected server serves, and what of it may be published
# --------------------------------------------------------------------------- #

@pytest.fixture
def measured():
    document, _record = rp.fresh_settings({
        "OUROBOROS_MODEL": (MODEL, "measured"), "OUROBOROS_MAX_WORKERS": (2, "two tasks at a time")})
    return document, {"expected": rp.expected_values(document), "chosen": {"OUROBOROS_MODEL", "OUROBOROS_MAX_WORKERS"}}


def test_a_server_that_runs_the_profile_is_accepted_and_described(measured):
    document, asked = measured
    with stub_server(_serving(document)) as (address, _seen):
        seen = rp.observe_server(address, **asked)
    assert (seen["available"], seen["refuse"], seen["mismatches"]) == (True, [], [])
    assert (seen["server"], seen["runtime_version"]) == ("own", "7.14.8-alpha.0")
    assert seen["settings"]["OUROBOROS_MODEL"] == "vendor/model-1"
    assert seen["different_from_fresh"]["OUROBOROS_MODEL"]["observed"] == "vendor/model-1"
    assert ROUNDS not in seen["different_from_fresh"]
    assert (seen["settings"][CONTEXT], seen["settings"][ROUNDS]) == ("low", "unlimited")
    assert seen["serves_expected_data_root"] == "unknown", "nobody named a root to compare"


@pytest.mark.parametrize("changes, refuse, mismatched", [
    # A value the run chose, and one it did not choose but depends on.
    ({"OUROBOROS_MAX_WORKERS": 10}, ["OUROBOROS_MAX_WORKERS"], ["OUROBOROS_MAX_WORKERS"]),
    ({CONTEXT: "max"}, [CONTEXT], [CONTEXT]),
    ({SAFETY: ...}, [f"{SAFETY}:unobserved"], []),
    ({"OUROBOROS_MODEL": ""}, ["OUROBOROS_MODEL", "no_main_model"], ["OUROBOROS_MODEL"]),
    # A difference nothing here depends on is reported, and does not stop the run.
    ({"OUROBOROS_TOOL_TIMEOUT_SEC": 5}, [], ["OUROBOROS_TOOL_TIMEOUT_SEC"]),
])
def test_a_different_or_silent_setting_never_passes_for_the_intended_one(measured, changes, refuse, mismatched):
    document, asked = measured
    with stub_server(_serving(document, **changes)) as (address, _seen):
        seen = rp.observe_server(address, **asked)
    assert seen["refuse"] == refuse
    assert [row["key"] for row in seen["mismatches"]] == mismatched


def test_two_private_connections_that_publish_alike_are_still_different(measured):
    mine, other = "openai-compatible@mine::synthetic-model", "openai-compatible@other::synthetic-model"
    assert rp.public_model(mine) == rp.public_model(other) == "openai-compatible@named::withheld"
    document, _record = rp.fresh_settings({"OUROBOROS_MODEL": (mine, "measured")})
    with stub_server(_serving(document, OUROBOROS_MODEL=other)) as (address, _seen):
        seen = rp.observe_server(address, expected=rp.expected_values(document), chosen={"OUROBOROS_MODEL"})
    assert seen["refuse"] == ["OUROBOROS_MODEL"]


def test_an_unanswered_redirected_or_foreign_server_is_not_observed(measured, monkeypatch, tmp_path):
    document, asked = measured
    with stub_server(_serving(document)) as (elsewhere, elsewhere_seen):
        with stub_server({}, redirect_to=elsewhere) as (address, _seen):
            seen = rp.observe_server(address, **asked)
        assert (seen["available"], seen["refuse"], seen["settings"]) == (False, ["server_not_observed"], {})
        assert elsewhere_seen == [], "a redirect must not make another installation answer for this one"
        # Nobody ever bound this port on behalf of the named root.
        foreign = rp.observe_server(elsewhere, data_root=tmp_path, **asked)
        assert (foreign["serves_expected_data_root"], foreign["refuse"]) == (False, ["another_data_root"])
    with stub_server({"/api/health": {}}) as (address, _seen):
        silent = rp.observe_server(address, **asked)
    assert silent["refuse"] == ["server_not_observed"] and "synthetic-secret" not in json.dumps(silent)


def test_a_runtime_mode_that_waits_for_a_restart_is_refused(measured):
    document, asked = measured
    routes = _serving(document)
    routes["/api/state"]["runtime_mode"] = "light"
    with stub_server(routes) as (address, _seen):
        seen = rp.observe_server(address, **asked)
    assert (seen["running_runtime_mode"], seen["refuse"]) == ("light", ["runtime_mode_waits_for_restart"])


@pytest.mark.parametrize("running", ["max", "nano"])
def test_terminal_profile_admits_the_running_context_and_leaves_settings_untouched(measured, running):
    from devtools.benchmarks.terminal_bench import container_profile

    doc, _asked = measured
    routes = _serving(doc)
    routes["/api/state"]["context_mode"] = running
    with stub_server(routes) as (address, _seen):
        plan = container_profile.observation_plan({CONTEXT: running}, url=address, data_root=".", wait_sec=0, no_web=None)
        # Only Context is asserted here: Terminal-Bench launches without an authored settings file.
        seen = rp.observe_server(address, expected={CONTEXT: plan["expected"][CONTEXT]}, chosen=plan["chosen"])
        assert seen["running_context_mode"] == running and seen["settings"][CONTEXT] == "low"
        assert not seen["refuse"] and seen["different_from_fresh"][CONTEXT]["observed"] == running
        evidence = container_profile.trial_evidence([{"server_observation": seen}])
        assert evidence["servers"][0]["running_context_mode"] == running
        routes["/api/state"]["workers_total"] = 0
        assert container_profile.wait_and_observe(plan) == {"ready": False, "error": "supervisor_not_ready"}
        assert rp.observe_server(address)["refuse"] == ["supervisor_not_ready"]
        del routes["/api/state"]["context_mode"]
        assert f"{CONTEXT}:unobserved" in rp.observe_server(address, expected={CONTEXT: "low"})["refuse"]


def test_actual_second_check_is_compared_and_checked_for_online_routes():
    recheck = "OUROBOROS_MODEL_SAFETY_RECHECK"
    document = rp.fresh_settings({"OUROBOROS_MODEL": (MODEL, "measured"), **rp.no_web_deviations()})[0]
    routes = _serving(document, **{recheck: MODEL})
    routes["/api/extensions"] = {"skills": []}
    with stub_server(routes) as (address, _seen):
        assert rp.observe_server(address, fixed_model=MODEL, no_web=rp.NO_WEB_TOOLS)["refuse"] == []
        routes["/api/settings"][recheck] += ":online"
        seen = rp.observe_server(address, fixed_model=MODEL, no_web=rp.NO_WEB_TOOLS)
        assert seen["refuse"] == [recheck, "web:online_model"]
        assert seen["settings"][recheck] == "vendor/model-1:online"


def test_root_bound_observation_requires_the_explicit_port(monkeypatch, tmp_path):
    monkeypatch.setattr(rp, "_get", lambda *_args: pytest.fail("must refuse before HTTP"))
    for address in ("http://127.0.0.1", "https://127.0.0.1"):
        assert rp.observe_server(address, data_root=tmp_path)["refuse"] == ["explicit_port_required"]
    assert rp.observe_server("http://localhost:8770", data_root=tmp_path)["refuse"] == ["ip_literal_required"]


def test_router_builtin_address_is_not_a_foreign_binding():
    from ouroboros.openrouter_attribution import openrouter_base_url

    url, key = "OPENROUTER_BASE_URL", "OPENROUTER_API_KEY"
    assert rp.bind_connection_inputs({url: openrouter_base_url() + "/"}, {key: "fixture"}, keys={url, key})[key][1] == 1
    assert key not in rp.bind_connection_inputs({url: "https://another.invalid"}, {key: "fixture"}, keys={url, key})


def test_attach_rejects_conflicting_named_cli_and_profile_models_without_an_http_request(tmp_path, monkeypatch):
    from devtools.benchmarks.common.run_server import RunServer, ServerNotUsable

    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"OUROBOROS_MODEL": "vendor/model-2"}), encoding="utf-8")
    monkeypatch.setattr(rp, "_get", lambda *_args: pytest.fail("must reject the disagreement before HTTP"))
    server = RunServer(model=MODEL, settings_path=settings, named=True, record={}, url="http://127.0.0.1:80")
    with pytest.raises(ServerNotUsable, match="--model conflicts"):
        server.attach()


@pytest.mark.parametrize("provider, key, typed, actual", [
    ("openai", "OPENAI_API_KEY", "openai/gpt-synthetic", "openai::gpt-synthetic"),
    ("anthropic", "ANTHROPIC_API_KEY", "anthropic::claude-opus-5.5", "anthropic::claude-opus-5-5"),
])
def test_attachment_compares_the_served_main_light_and_fallback_spelling(tmp_path, provider, key, typed, actual):
    from devtools.benchmarks.common.run_server import RunServer, ServerNotUsable

    names = ("OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_FALLBACKS")
    profile = {**dict.fromkeys(names, typed), "OUROBOROS_MODEL_VISION": typed}
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile), encoding="utf-8")
    document = rp.fresh_settings({k: (v, "chosen") for k, v in profile.items()})[0]
    routes = _serving(document, **dict.fromkeys(names, actual), **{key: "masked-fixture"})
    recheck = "OUROBOROS_MODEL_SAFETY_RECHECK"
    routes["/api/settings"][recheck] = actual
    with stub_server(routes) as (address, _):
        record = {}
        server = RunServer(model=typed, settings_path=path, named=True, record=record, url=address)
        server.attach()
        assert server.model == actual
        assert record["server_observation"]["settings"][names[0]] == actual
        assert "masked-fixture" not in json.dumps(record)
        # A fixed actor's implicit second check follows Main; an explicit route still has to match.
        assert recheck in rp.observe_server(address, expected={recheck: typed}, chosen={recheck},
                                            fixed_model=typed)["refuse"]
        # A second credential or missing credential evidence cannot prove the route change.
        routes["/api/settings"]["OPENROUTER_API_KEY"] = "masked-router"
        with pytest.raises(ServerNotUsable, match=names[1]):
            RunServer(model=typed, settings_path=path, named=True, record={}, url=address).attach()
        del routes["/api/settings"]["OPENROUTER_API_KEY"]
        with pytest.raises(ServerNotUsable, match=names[0]):
            RunServer(model=typed, settings_path=path, named=True, record={}, url=address).attach()


@pytest.mark.parametrize("source", ["deepseek", "plugin:synthetic-private-adapter"])
def test_search_selection_and_starter_list_are_compared_before_publication(measured, source):
    document, asked = measured
    backend = "OUROBOROS_WEBSEARCH_BACKEND"
    routes = _serving(document, **{STARTERS: '["builtin/a","builtin/b"]', backend: source})
    expected = {**asked["expected"], STARTERS: ["builtin/a", "builtin/b"], backend: source}
    with stub_server(routes) as (address, _seen):
        seen = rp.observe_server(address, expected=expected, chosen=expected)
        assert seen["mismatches"] == seen["refuse"] == []
        assert seen["settings"][backend] == ("deepseek" if source == "deepseek" else "plugin:withheld")
        routes["/api/settings"][STARTERS] = '["builtin/a", "builtin/other"]'
        assert rp.observe_server(address, expected=expected, chosen=expected)["refuse"] == [STARTERS]


def test_local_task_mcp_exception_accepts_the_string_flag(tmp_path, capsys):
    document = rp.fresh_settings({**rp.no_web_deviations(), "MCP_ENABLED": ("true", "local task tools")})[0]
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps(document), encoding="utf-8")
    routes = _serving(document)
    routes["/api/extensions"] = {"skills": []}
    with stub_server(routes) as (address, _seen):
        args = ["observe", "--url", address, "--settings", str(settings), "--no-web", ",".join(rp.NO_WEB_TOOLS)]
        assert rp.main(args) == rp.REFUSED_EXIT
        assert json.loads(capsys.readouterr().out)["refuse"] == ["web:mcp_servers"]
        assert rp.main([*args, "--task-mcp"]) == 0
        assert json.loads(capsys.readouterr().out)["declared_web_routes"] == ["web:mcp_servers"]


def test_nothing_an_operator_typed_is_published(measured):
    """Every published field gets a fake secret in turn; the projection must not repeat one."""
    document, asked = measured
    secrets = ["sk-or-v1-0123456789abcdef0123456789abcdef", "https://private.example.invalid/v1", "/Users/someone/private",
               "openai-compatible@office::office-model", "openai/sk-0123456789abcdef0123",
               "vendor/0123456789abcdef0123456789abcdef", "11111111-2222-3333-4444-555555555555"]
    for secret in secrets:
        hostile = {key: secret for key in rp.OBSERVED_KEYS}
        hostile["OUROBOROS_SUBAGENTS"] = json.dumps({"enabled": True, "items": [
            {"subagent_id": "private-name", "recommended_use": secret, "review_eligible": True,
             "route": {"kind": "agent_session", "target_id": "codex", "credential_profile_id": "private-profile"}},
            {"subagent_id": "other-name", "recommended_use": secret,
             "route": {"kind": "api_model", "target_id": secret}}]})
        routes = _serving(document, **hostile, OPENROUTER_API_KEY=secret, GITHUB_TOKEN=secret)
        routes["/api/health"]["runtime_version"] = routes["/api/state"]["runtime_mode"] = secret
        with stub_server(routes) as (address, _seen):
            published = json.dumps(rp.observe_server(address, **asked))
        published += json.dumps(rp.task_receipt({
            "task_id": secret, "model_execution": {"used_model": secret, "reported_model": secret}}, model=MODEL))
        for private in (secret, address, "private-name", "other-name", "private-profile", "office", "0123456789abcdef"):
            assert private not in published, private


@pytest.mark.parametrize("route, public", [
    ("openrouter::vendor/model-1", "vendor/model-1"), ("vendor/model-1:online", "vendor/model-1:online"),
    ("anthropic::claude-synthetic-5", "anthropic::claude-synthetic-5"), ("", ""),
    ("claudexor::claude=claude-synthetic-5[1m]", "claudexor::claude=claude-synthetic-5[1m]"),
    ("openai-compatible::my-house-model", "openai-compatible::withheld"),
    ("anthropic::my-house-model", "anthropic::withheld"),
])
def test_a_model_is_published_by_its_public_id_or_withheld(route, public):
    assert rp.public_model(route) == public


def _read_twice(document, first, second, **asked):
    """Two readings of a server whose settings moved between them: the records, and the served values."""
    records, served = [], ({}, {})
    for changes, raw in zip((first, second), served):
        with stub_server(_serving(document, **changes)) as (address, _seen):
            records.append(rp.observe_server(address, raw=raw, **asked))
    return records, served


def test_settings_that_moved_during_the_run_are_named(measured):
    document, asked = measured
    _records, (before, after) = _read_twice(document, {}, {ROUNDS: 50}, **asked)
    assert rp.settings_changed(before, after) == [ROUNDS]
    assert rp.settings_changed(before, dict(before)) == []
    assert rp.settings_changed(before, {}) == "unknown", "the server could not be read again"


def test_a_setting_the_server_never_said_leaves_the_answer_unknown(measured):
    document, _asked = measured
    routes, readings = _serving(document), ({}, {})
    routes["/api/settings"].pop(ROUNDS)
    with stub_server(routes) as (address, _seen):
        for raw in readings:
            assert ROUNDS in rp.observe_server(address, raw=raw)["unknown"]
    assert rp.settings_changed(*readings) == "unknown"


def test_a_private_model_that_moved_is_named_by_its_setting_and_written_nowhere(measured):
    document, _asked = measured
    records, served = _read_twice(document, *({"OUROBOROS_MODEL": f"openai-compatible::{name}"}
                                              for name in ("private-first-model", "private-second-model")))
    assert records[0]["settings"] == records[1]["settings"]
    assert rp.settings_changed(*served) == ["OUROBOROS_MODEL"]
    assert "private-" not in json.dumps(records)


def test_a_task_receipt_separates_what_ran_from_what_was_asked():
    ran = {"task_id": "0123456789abcdef", "model_execution": {"used_model": MODEL, "reported_model": "vendor/model-1"},
           "task_contract": {"disabled_tools": ["web_search"]}}
    receipt = rp.task_receipt(ran, model=MODEL, withheld_tools="web_search")
    assert receipt == {"available": True, "task_id": "0123456789abcdef", "used_model": "vendor/model-1",
                       "reported_model": "vendor/model-1", "provider_failure": "unknown",
                       "used_model_is_the_pinned_one": True, "tools_withheld": True}
    other = rp.task_receipt(ran, model="vendor/model-2", withheld_tools="web_search,browse_page")
    assert (other["used_model_is_the_pinned_one"], other["tools_withheld"]) == (False, False)
    silent = rp.task_receipt({"task_id": "0123456789abcdef"}, model=MODEL, withheld_tools="web_search")
    assert (silent["used_model"], silent["used_model_is_the_pinned_one"], silent["tools_withheld"]) == ("unknown",) * 3
    assert rp.task_receipt({}) == rp.task_receipt(None) == {"available": False}


@pytest.mark.parametrize("usage, expected", [
    ({"execution_status": "infra_failed", "reason_code": "provider_unavailable"}, "provider_unavailable"),
    ({"execution_status": "infra_failed", "reason_code": "llm_api_error"}, "llm_api_error"),
    ({"execution_status": "infra_failed", "reason_code": "llm_api_error", "_last_llm_error_kind": "context_overflow"}, ""),
    ({"execution_status": "infra_failed", "reason_code": "task_exception"}, ""),
    ({"execution_status": "failed", "reason_code": "round_limit"}, ""),
    ({}, ""),
])
def test_a_task_the_model_service_ended_says_so_in_the_products_own_terms(usage, expected):
    from ouroboros.outcomes import derive_loop_outcome, infra_failed_axes

    axes = derive_loop_outcome("", usage, {})["outcome_axes"]
    assert rp.task_receipt({"outcome_axes": axes})["provider_failure"] == expected
    # A worker that died is closed by the host, which does not say whose fault it was.
    assert rp.task_receipt({"outcome_axes": infra_failed_axes("worker_crash")})["provider_failure"] == "unknown"


# --------------------------------------------------------------------------- #
# The throwaway installation
# --------------------------------------------------------------------------- #

def test_only_an_empty_or_benchmark_made_data_root_is_used(tmp_path):
    root = tmp_path / "root"
    assert rp.claim_data_root(root) == "new"
    assert rp.claim_data_root(root) == "benchmark_owned", "a second run on the same root"

    from supervisor.state_initialization import initialization_decision

    lived_in, desktop = tmp_path / "lived-in", tmp_path / "desktop"
    lived_in.mkdir()
    (lived_in / "settings.json").write_text('{"TOTAL_BUDGET": 1}', encoding="utf-8")
    desktop.mkdir()
    initialization_decision(desktop, origin="first_boot")
    for foreign in (lived_in, desktop, lived_in / "settings.json"):
        before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        with pytest.raises(rp.ForeignDataRoot):
            rp.claim_data_root(foreign)
        assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before, "refused before any write"


def test_the_server_checkout_carries_tracked_edits_and_leaves_private_files_behind(tmp_path):
    def git(*args: str, cwd: pathlib.Path) -> str:
        return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()

    repo, clone = tmp_path / "repo", tmp_path / "run" / "seed" / "repo"
    repo.mkdir()
    git("init", "-q", "-b", "work", cwd=repo)
    (repo / "code.py").write_text("one\n", encoding="utf-8")
    git("add", ".", cwd=repo)
    git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "seed", cwd=repo)
    (repo / "code.py").write_text("two\n", encoding="utf-8")
    (repo / "announced.py").write_text("new\n", encoding="utf-8")
    git("add", "-N", "announced.py", cwd=repo)
    (repo / "private-notes.txt").write_text("synthetic-secret", encoding="utf-8")

    assert rp.clone_checkout(repo, clone) == 1
    assert (clone / "code.py").read_text(encoding="utf-8") == "two\n"
    assert (clone / "announced.py").read_text(encoding="utf-8") == "new\n"
    assert not (clone / "private-notes.txt").exists()
    assert git("rev-parse", "HEAD", cwd=clone) == git("rev-parse", "HEAD", cwd=repo)
    assert (git("branch", "--show-current", cwd=clone), git("remote", cwd=clone)) == ("ouroboros", "")


def test_a_settings_file_that_can_hold_a_key_is_private_and_never_replaced(tmp_path):
    path = rp.write_private_settings(tmp_path / "run" / "settings.json", {"OPENROUTER_API_KEY": "synthetic"})
    if os.name == "posix":
        assert path.stat().st_mode & 0o077 == 0
    with pytest.raises(FileExistsError):
        rp.write_private_settings(path, {})

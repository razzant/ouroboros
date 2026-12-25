"""Automatic model and reviewer defaults follow the connection a key belongs to (#2969).

One rule (owner, 8 Nov 2026): automation proposes for the selected connection — the
built-in key first when it serves, else the only serving named connection of that kind;
several serving named connections and no built-in one leave the choice to the owner (Main
is named, nothing is invented). Saved models, catalogs, blanks and Off are never rewritten.
Keys are fixtures; nothing here sends a request.
"""

from __future__ import annotations

import json

import pytest

from ouroboros import review_pool_migration as m
from ouroboros.kimi_code import BASE_URL as KIMI_URL
from ouroboros.llm_routing import resolve_target
from ouroboros.provider_models import (
    ANTHROPIC_DIRECT_DEFAULTS,
    CONNECTIONS_KEY,
    compute_direct_review_seats,
)
from ouroboros.server_runtime import apply_runtime_provider_defaults, provider_slot_proposals
from ouroboros.subscription_install_presets import factory_actor_rows, factory_review_rows

MODEL_SLOTS = ("OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_FALLBACKS")
WORK = {"kind": "openai", "name": "work", "api_key": "row-work"}
HOME = {"kind": "openai", "name": "home", "api_key": "row-home"}
BYOK = {"kind": "openrouter", "name": "byok", "api_key": "row-or", "provider_routing": "repro"}


def _doc(*rows, **flat):
    return {CONNECTIONS_KEY: [dict(row) for row in rows], **flat}


def _targets(rows):
    return [row["route"]["target_id"] for row in rows]


@pytest.fixture(autouse=True)
def _clean_migration_cache():
    m._MIGRATIONS_SEEN.clear()
    yield
    m._MIGRATIONS_SEEN.clear()


# --- the rule ----------------------------------------------------------------

def test_the_proposal_connection_is_the_built_in_first_then_the_only_named_one():
    from ouroboros.provider_models import proposal_connection

    assert proposal_connection("openai", _doc(WORK)) == "work"
    assert proposal_connection("openai", _doc(WORK, OPENAI_API_KEY="k")) == ""  # the built-in key stays first
    assert proposal_connection("openai", _doc(WORK, HOME)) is None  # the owner chooses
    disabled_builtin = {"kind": "openai", "name": "default", "enabled": False}
    assert proposal_connection("openai", _doc(WORK, disabled_builtin, OPENAI_API_KEY="k")) == "work"
    assert proposal_connection("openai", _doc({**HOME, "enabled": False}, WORK)) == "work"
    assert proposal_connection("openai", {}) == ""  # nothing serves: the shipped spelling stands


# --- F1: a named-only direct key ---------------------------------------------

def test_a_named_only_direct_key_proposes_its_models_on_that_connection():
    proposals = provider_slot_proposals(_doc(WORK))
    assert all(proposals[key].startswith("openai@work::") for key in MODEL_SLOTS if proposals[key])
    assert proposals["OUROBOROS_MODEL"].startswith("openai@work::")
    # The built-in twin is unchanged.
    assert provider_slot_proposals({"OPENAI_API_KEY": "k"})["OUROBOROS_MODEL"].startswith("openai::")
    assert provider_slot_proposals(_doc(WORK, OPENAI_API_KEY="k"))["OUROBOROS_MODEL"].startswith("openai::")


def test_a_named_only_direct_key_gets_reviewers_and_a_generalist_paid_by_that_key():
    doc = _doc(WORK)
    reviewers, actors = factory_review_rows(doc), factory_actor_rows(doc)
    assert reviewers and all(target.startswith("openai@work::") for target in _targets(reviewers))
    assert actors and actors[0]["subagent_id"] == "primary-builder"
    assert all(target.startswith("openai@work::") for target in _targets(actors))
    assert resolve_target(_targets(reviewers)[0], doc)["api_key"] == "row-work"


def test_two_named_connections_of_one_kind_leave_main_to_the_owner():
    doc = _doc(WORK, HOME)
    assert factory_review_rows(doc) == [] and factory_actor_rows(doc) == []
    assert "@" not in provider_slot_proposals(doc)["OUROBOROS_MODEL"]  # no connection is guessed
    # Once the owner chooses, everything follows that choice.
    chosen = {**doc, "OUROBOROS_MODEL": "openai@home::gpt-5.6-sol"}
    assert _targets(factory_review_rows(chosen)) == ["openai@home::gpt-5.6-sol"]


def test_headless_names_the_keys_main_waits_for(caplog):
    loaded = _doc(WORK, HOME)
    with caplog.at_level("WARNING", logger="ouroboros.review_pool_migration"):
        m.apply_at_read_seam(loaded, merged=True)
    assert "OUROBOROS_MODEL" in caplog.text and "Serving connections: openai@work, openai@home." in caplog.text


# --- F2: a named OpenRouter Main ---------------------------------------------

def test_a_named_openrouter_main_reviews_on_its_own_connection():
    from ouroboros.settings_defaults import OPENROUTER_REVIEW_DEFAULTS

    main = "openrouter@byok::google/gemini-3.8-flash"
    for doc in (_doc(BYOK, OUROBOROS_MODEL=main), _doc(BYOK, OUROBOROS_MODEL=main, OPENROUTER_API_KEY="k")):
        rows = factory_review_rows(doc)
        assert _targets(rows) == [f"openrouter@byok::{model}" for model in OPENROUTER_REVIEW_DEFAULTS["triad"]]
        target = resolve_target(_targets(rows)[0], doc)
        assert (target["api_key"], target["provider_routing"]) == ("row-or", "repro")
    # The built-in OpenRouter Main keeps the bare shipped panel.
    assert _targets(factory_review_rows({"OPENROUTER_API_KEY": "k"})) == list(OPENROUTER_REVIEW_DEFAULTS["triad"])


def test_a_named_only_openrouter_key_proposes_and_reviews_on_that_connection():
    doc = _doc(BYOK)
    assert provider_slot_proposals(doc)["OUROBOROS_MODEL"].startswith("openrouter@byok::")
    rows = factory_review_rows(doc)
    assert len(rows) == 3 and all(target.startswith("openrouter@byok::") for target in _targets(rows))


def test_the_openrouter_helpers_join_any_main_on_the_connection_the_router_resolves():
    """Owner 16.11: GLM, DeepSeek and Kimi join the factory actors beside any reachable OpenRouter as plain Auto rows,
    never marked. A named OpenRouter Main pays for them with its own key even beside the built-in one, another Main
    takes the router's proposal connection, and two named router keys with no Main on either add none."""
    from ouroboros.settings_defaults import OPENROUTER_HELPER_DEFAULTS

    ids = [row_id for row_id, _model, _use in OPENROUTER_HELPER_DEFAULTS]
    models = [model for _row_id, model, _use in OPENROUTER_HELPER_DEFAULTS]

    def helpers(doc):
        return [row for row in factory_actor_rows(doc) if row["subagent_id"] in ids]

    built_in = helpers({"OPENROUTER_API_KEY": "k"})
    assert _targets(built_in) == models
    assert all(not row.get("review_eligible") and not row.get("effort") for row in built_in)
    named_main = _doc(BYOK, OPENROUTER_API_KEY="k", OUROBOROS_MODEL="openrouter@byok::google/gemini-4-hydrogen")
    assert _targets(helpers(named_main)) == [f"openrouter@byok::{model}" for model in models]
    direct_main = _doc(BYOK, OPENAI_API_KEY="k", OUROBOROS_MODEL="openai::gpt-5.6-terra")
    assert _targets(helpers(direct_main)) == [f"openrouter@byok::{model}" for model in models]
    home = {**BYOK, "name": "home", "api_key": "row-home"}
    ambiguous = _doc(BYOK, home, OPENAI_API_KEY="k", OUROBOROS_MODEL="openai::gpt-5.6-terra")
    assert helpers(ambiguous) == [] and factory_actor_rows(ambiguous), "the direct Main keeps its own helper"
    chosen = _doc(BYOK, home, OUROBOROS_MODEL="openrouter@home::google/gemini-4-hydrogen")
    assert _targets(helpers(chosen)) == [f"openrouter@home::{model}" for model in models]


def _actor_targets(doc):
    return {row["subagent_id"]: row["route"]["target_id"] for row in factory_actor_rows(doc)}


def test_a_local_main_lends_the_helpers_no_router_key_its_id_still_names():
    """A local Main keeps the router id it was chosen under but runs on the local lane (``role_route_binding``), so it
    chose no OpenRouter key: the helpers take the router's proposal connection, the built-in key first, and two named
    router keys with no built-in one add none rather than the stale name's. Unticked, the same Main pays for them."""
    from ouroboros.settings_defaults import OPENROUTER_HELPER_DEFAULTS

    ids = [row_id for row_id, _model, _use in OPENROUTER_HELPER_DEFAULTS]
    models = [model for _row_id, model, _use in OPENROUTER_HELPER_DEFAULTS]
    main = "openrouter@byok::google/gemini-4-hydrogen"
    local = {"OUROBOROS_MODEL": main, "USE_LOCAL_MAIN": True, "LOCAL_MODEL_SOURCE": "/models/m.gguf"}

    beside_built_in = _actor_targets(_doc(BYOK, OPENROUTER_API_KEY="k", **local))
    assert beside_built_in["primary-builder"] == f"{main} (local)"
    assert [beside_built_in[row_id] for row_id in ids] == models
    home = {**BYOK, "name": "home", "api_key": "row-home"}
    ambiguous = _actor_targets(_doc(BYOK, home, **local))
    assert ambiguous["primary-builder"] == f"{main} (local)"
    assert not set(ids) & set(ambiguous), "several named router keys and Main on none: nothing is guessed"
    remote = _actor_targets(_doc(BYOK, OPENROUTER_API_KEY="k", **{**local, "USE_LOCAL_MAIN": False}))
    assert [remote[row_id] for row_id in ids] == [f"openrouter@byok::{model}" for model in models]


@pytest.mark.parametrize(("rows", "connection"), [
    ((WORK, HOME), "openai@home::"), ((BYOK, {**BYOK, "name": "home"}), "openrouter@home::"),
], ids=["direct-keys", "router-keys"])
def test_a_local_main_that_names_none_of_several_keys_keeps_light_beside_it(rows, connection):
    """Beside a local Main under its own name nothing says which of several named keys pays: Light follows Main onto
    this computer and no spare model is named, rather than ids on a built-in key the install does not hold. An id Main
    still keeps on one of the keys names that key, and one key alone needs no naming."""
    def roles(main, *rows):
        proposals = provider_slot_proposals(_doc(*rows, OUROBOROS_MODEL=main, USE_LOCAL_MAIN=True, LOCAL_MODEL_SOURCE="/m.gguf"))
        return [proposals[key] for key in MODEL_SLOTS[1:]]

    assert roles("qwen", *rows) == ["", ""]
    assert all(model.startswith(connection) for model in (*roles(f"{connection}fixture", *rows), *roles("qwen", rows[1])))


def test_no_row_stands_in_for_a_network_main_that_a_row_would_run_on_this_computer():
    """An agent row has no local box, so its label is its lane. A network Main whose native id ends in that label gets
    no row (the factory's, or the migration's stand-in for Light) even with a local model set up; the same text with
    Main's box on, and any other network Main, keep theirs."""
    from ouroboros.configured_subagents import resolve_configured_subagents

    labelled, plain = "openai::fixture (local)", "openai::fixture"
    for main, box, row in ((labelled, False, None), (labelled, True, labelled), (plain, False, plain)):
        doc = {"OPENAI_API_KEY": "k", "LOCAL_MODEL_SOURCE": "/models/m.gguf", "OUROBOROS_MODEL": main,
               "USE_LOCAL_MAIN": box, "OUROBOROS_MODEL_LIGHT": ""}
        assert _actor_targets(doc).get("primary-builder") == row, (main, box)
        migrated = resolve_configured_subagents({**doc, "OUROBOROS_SUBAGENT_HARNESS": "claude=claude-opus-5:high"}).config
        assert {item.subagent_id: item.route.target_id for item in migrated.items}.get("fast-scout") == row, (main, box)


def test_a_helper_on_mains_route_is_one_row_however_the_route_is_spelled():
    """Bare, ``openrouter::`` and ``openrouter@default::`` spell one route on the built-in key: Main keeps its saved
    spelling and the GLM helper adds no twin. A local lane, a processing preference or a named connection is another
    route, so the helper stays beside it."""
    glm = "z-ai/glm-5.3"
    for spelling in (glm, f"openrouter::{glm}", f"openrouter@default::{glm}"):
        same = _actor_targets({"OPENROUTER_API_KEY": "k", "OUROBOROS_MODEL": spelling})
        assert same["primary-builder"] == spelling and "analysis-critic" not in same, spelling
    local = _actor_targets({"OPENROUTER_API_KEY": "k", "OUROBOROS_MODEL": glm,
                            "USE_LOCAL_MAIN": True, "LOCAL_MODEL_SOURCE": "/models/m.gguf"})
    assert (local["primary-builder"], local["analysis-critic"]) == (f"{glm} (local)", glm)
    processed = {"OPENROUTER_API_KEY": "k", "OUROBOROS_MODEL": glm,
                 "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"main": "fast"}}
    rows = {row["subagent_id"]: row for row in factory_actor_rows(processed)}
    assert rows["primary-builder"]["processing_preference"] == "fast"
    critic = rows["analysis-critic"]
    assert critic["route"]["target_id"] == glm and not critic.get("processing_preference")
    named = _actor_targets(_doc(BYOK, OPENROUTER_API_KEY="k", OUROBOROS_MODEL="google/gemini-4-hydrogen",
                                OUROBOROS_MODEL_LIGHT=f"openrouter@byok::{glm}"))
    assert (named["fast-scout"], named["analysis-critic"]) == (f"openrouter@byok::{glm}", glm)


def test_a_rows_identity_reads_the_route_grammar_and_keeps_every_other_axis():
    """The dedup identity (``_row_identity``): one route in three spellings is one; connection, local lane, model,
    account pin, processing and route kind each still separate rows."""
    from ouroboros.route_spec import ROUTE_KIND_AGENT_SESSION, ROUTE_KIND_API_MODEL, RouteSpec
    from ouroboros.subscription_install_presets import _row_identity

    def api(target, pin="", processing=""):
        return _row_identity(RouteSpec(ROUTE_KIND_API_MODEL, target, pin), processing)

    assert api("z-ai/glm-5.3") == api("openrouter::z-ai/glm-5.3") == api("openrouter@default::z-ai/glm-5.3")
    assert api("openai::gpt-6-luna") == api("openai@default::gpt-6-luna") != api("openai/gpt-6-luna")
    distinct = [api("z-ai/glm-5.3"), api("openrouter@byok::z-ai/glm-5.3"), api("z-ai/glm-5.3 (local)"),
                api("z-ai/glm-5.3-flash"), api("z-ai/glm-5.3", processing="fast"),
                api("claudexor::codex=gpt-6-astra"), api("claudexor::codex=gpt-6-astra", pin="lagoon"),
                _row_identity(RouteSpec(ROUTE_KIND_AGENT_SESSION, "z-ai/glm-5.3"))]
    assert len(set(distinct)) == len(distinct)


# --- F3: MiniMax's mixed panel on a named connection --------------------------

def test_a_named_minimax_main_keeps_its_mixed_panel_on_its_connection():
    seats = compute_direct_review_seats("minimax", "minimax@cn::MiniMax-M3")
    assert [role for role, _model in seats] == ["main", "", ""]
    assert [model for _role, model in seats][1:] == ["minimax@cn::MiniMax-M3.1-Flash"] * 2
    named_light = compute_direct_review_seats("minimax", "minimax@cn::MiniMax-M3", "minimax@cn::MiniMax-M3.1-Flash")
    assert named_light == [("main", "minimax@cn::MiniMax-M3"), ("light", "minimax@cn::MiniMax-M3.1-Flash"),
                           ("light", "minimax@cn::MiniMax-M3.1-Flash")]
    # The built-in twin is byte for byte the shipped panel.
    assert compute_direct_review_seats("minimax", "minimax::MiniMax-M3") == [
        ("main", "minimax::MiniMax-M3"), ("", "minimax::MiniMax-M3.1-Flash"), ("", "minimax::MiniMax-M3.1-Flash")]


# --- F4: a saved id is not respelled onto a key the install lacks -------------

def test_a_saved_router_id_is_not_respelled_onto_a_missing_built_in_key():
    saved = _doc(WORK, OUROBOROS_MODEL="openai/gpt-5.5")
    normalized, changed, keys = apply_runtime_provider_defaults(saved)
    assert normalized["OUROBOROS_MODEL"] == "openai/gpt-5.5" and "OUROBOROS_MODEL" not in keys
    # The built-in key keeps its respelling.
    builtin = apply_runtime_provider_defaults({"OPENAI_API_KEY": "k", "OUROBOROS_MODEL": "openai/gpt-5.5"})
    assert builtin[0]["OUROBOROS_MODEL"] == "openai::gpt-5.5"


# --- F5: the migration digest sees a connection's readiness -------------------

def test_enabling_a_named_connection_is_a_new_migration_input():
    main = {"OUROBOROS_MODEL": "openai@work::gpt-5.6-sol"}
    off, on = _doc({**WORK, "enabled": False}, **main), _doc(WORK, **main)
    assert m.input_sha256(off) != m.input_sha256(on)
    assert m.input_sha256(_doc(WORK, **main)) == m.input_sha256(_doc(WORK, **main))
    # The digest carries no secret: a rotated key is the same input.
    assert m.input_sha256(on) == m.input_sha256(_doc({**WORK, "api_key": "rotated"}, **main))
    first = dict(off)
    m.apply_at_read_seam(first, merged=True)
    assert not [row for row in json.loads(first.get("OUROBOROS_SUBAGENTS") or '{"items": []}')["items"]
                if row.get("review_eligible")]
    second = dict(on)
    m.apply_at_read_seam(second, merged=True)
    assert _targets(r for r in json.loads(second["OUROBOROS_SUBAGENTS"])["items"]
                    if r.get("review_eligible")) == ["openai@work::gpt-5.6-sol"]


LAB = {"kind": "openai-compatible", "name": "lab", "base_url": "http://127.0.0.1:9/v1", "api_key": "row-lab"}
LAB_MAIN = {"OUROBOROS_MODEL": "openai-compatible@lab::m"}


@pytest.mark.parametrize("base,variant", [
    (_doc(BYOK), _doc({**BYOK, "provider_routing": "other"})),  # read at dispatch: the same rows
    (_doc(LAB, **LAB_MAIN), _doc({**LAB, "base_url": "http://127.0.0.1:10/v1"}, **LAB_MAIN)),
    (_doc(LAB, **LAB_MAIN), _doc({**LAB, "base_url": ""}, **LAB_MAIN)),  # no longer serves
    (_doc(WORK), _doc({**WORK, "enabled": False})),
    (_doc(WORK), _doc(WORK, HOME)),  # a second key: Main waits for the owner
], ids=["provider_routing", "base_url", "base_url-removed", "disabled", "second-key"])
def test_a_warm_migration_cache_never_replays_another_connections_catalog(base, variant):
    def catalog(doc):
        loaded = json.loads(json.dumps(doc))
        m.apply_at_read_seam(loaded, merged=True)
        return loaded.get("OUROBOROS_SUBAGENTS")

    cold = catalog(variant)
    m._MIGRATIONS_SEEN.clear()
    catalog(base)
    assert catalog(variant) == cold


# --- P3: Safety's lane is the one its resolved model names --------------------

def test_an_empty_light_sends_the_supervisor_where_its_own_local_box_says(monkeypatch):
    """Owner, 15.11 (#3292): the box of an empty Light is the owner's choice for every Light call, the Supervisor
    that inherits it included. Ticked under a cloud Main it is an explicit local route (a failing local runtime
    holds); unticked, the Supervisor follows Main's lane, and a local Main it merely inherits tolerates an outage."""
    from ouroboros.model_slots import get_safety_model
    from ouroboros.safety import _resolve_safety_routing
    from ouroboros.safety_config import safety_configuration

    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture")
    monkeypatch.setenv("OUROBOROS_MODEL", "google/gemini-3.8-flash")
    for key in ("OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_SAFETY"):
        monkeypatch.setenv(key, "")
    document = {"OUROBOROS_MODEL": "google/gemini-3.8-flash", "OUROBOROS_MODEL_LIGHT": "", "OUROBOROS_MODEL_SAFETY": "",
                "USE_LOCAL_MAIN": False, "USE_LOCAL_LIGHT": True}
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    monkeypatch.setenv("USE_LOCAL_LIGHT", "true")
    assert get_safety_model() == "google/gemini-3.8-flash (local)"
    assert _resolve_safety_routing() == (True, False, None)
    assert safety_configuration(document)[:2] == ("google/gemini-3.8-flash", True)  # the owner guard's snapshot agrees
    # The still-working direction: unticked, the Supervisor stays on the cloud Main.
    monkeypatch.setenv("USE_LOCAL_LIGHT", "false")
    assert get_safety_model() == "google/gemini-3.8-flash"
    assert _resolve_safety_routing() == (False, False, None)
    # A box is read as its reader's values come: a settings document by the loader's spellings (a hand-written
    # "yes" is what the loader types as ticked), the live settings as the Safety routing reads them, so the rule and
    # safety.py never name two lanes for one value.
    for spelling in ("yes", "on"):
        assert safety_configuration({**document, "USE_LOCAL_LIGHT": spelling})[:2] == ("google/gemini-3.8-flash", True)
        monkeypatch.setenv("USE_LOCAL_LIGHT", spelling)  # untyped in the environment: not a tick for either reader
        assert get_safety_model() == "google/gemini-3.8-flash"
        assert _resolve_safety_routing() == (False, False, None)
    assert safety_configuration({**document, "USE_LOCAL_LIGHT": False})[:2] == ("google/gemini-3.8-flash", False)
    # A Light of its own on the local lane checks locally; so does a local Main an unticked Light inherits.
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "owner/light")
    monkeypatch.setenv("USE_LOCAL_LIGHT", "true")
    assert _resolve_safety_routing() == (True, False, None)
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "")
    monkeypatch.setenv("USE_LOCAL_LIGHT", "false")
    monkeypatch.setenv("USE_LOCAL_MAIN", "true")
    assert _resolve_safety_routing() == (True, True, None)


# --- the loader every reader shares (startup, Settings GET, headless) ---------

def test_the_settings_loader_runs_a_named_only_install_on_its_own_key(tmp_path, monkeypatch):
    from ouroboros import config as cfg

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setattr(cfg, "DATA_DIR", data_dir, raising=True)
    monkeypatch.setattr(cfg, "SETTINGS_PATH", data_dir / "settings.json", raising=True)
    for key in (*cfg.SETTINGS_DEFAULTS, CONNECTIONS_KEY, "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    cfg.reset_runtime_mode_baseline_for_tests()
    (data_dir / "settings.json").write_text(json.dumps({CONNECTIONS_KEY: [WORK]}), encoding="utf-8")
    try:
        loaded = cfg.load_settings()
    finally:
        cfg.reset_runtime_mode_baseline_for_tests()
    assert loaded["OUROBOROS_MODEL"].startswith("openai@work::")
    items = json.loads(loaded["OUROBOROS_SUBAGENTS"])["items"]
    assert [row for row in items if row.get("review_eligible")]
    assert all(row["route"]["target_id"].startswith("openai@work::") for row in items)
    assert "OUROBOROS_MODEL" not in json.loads((data_dir / "settings.json").read_text(encoding="utf-8"))


# --- the owner is asked: several named keys, an unauthored Main ----------------

def settings_read(tmp_path, monkeypatch, document, **environ):
    """The real ``GET /api/settings`` body for ``document`` on disk (temp data dir, no network)."""
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    import server as srv
    from ouroboros import config as cfg
    from ouroboros import pricing

    data_dir = tmp_path / "data"
    data_dir.mkdir(exist_ok=True)
    monkeypatch.setattr(cfg, "DATA_DIR", data_dir, raising=True)
    monkeypatch.setattr(cfg, "SETTINGS_PATH", data_dir / "settings.json", raising=True)
    for key in (*cfg.SETTINGS_DEFAULTS, CONNECTIONS_KEY, "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    for key, value in environ.items():
        monkeypatch.setenv(key, value)
    # An installation that has read no catalogue: neither the record in the run's shared folder nor the prices this
    # process holds, which other tests leave there (a price for a picture makes Vision one the limits cannot count).
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data_dir))
    monkeypatch.setattr(pricing, "_cached_pricing", {})
    (data_dir / "settings.json").write_text(json.dumps(document), encoding="utf-8")
    app = Starlette(routes=[Route("/api/settings", endpoint=srv.api_settings_get, methods=["GET"])])
    app.state.drive_root, app.state.repo_dir = data_dir, tmp_path
    cfg.reset_runtime_mode_baseline_for_tests()
    try:
        with TestClient(app) as client:
            return client.get("/api/settings").json()
    finally:
        cfg.reset_runtime_mode_baseline_for_tests()


def test_settings_asks_the_owner_to_choose_mains_key_among_several_named_ones(tmp_path, monkeypatch):
    body = settings_read(tmp_path, monkeypatch, {CONNECTIONS_KEY: [WORK, HOME]})
    assert body["_meta"]["main_connection_choice"] == ["openai@work", "openai@home"]
    assert body["OUROBOROS_MODEL"].startswith("openai::")  # the shipped id, on no key: nothing guessed
    assert not [row for row in json.loads(body["OUROBOROS_SUBAGENTS"] or '{"items": []}')["items"]
                if row.get("review_eligible")]


@pytest.mark.parametrize("document,environ", [
    ({CONNECTIONS_KEY: [WORK, HOME], "OUROBOROS_MODEL": "openai@home::gpt-5.6-sol"}, {}),  # the owner's choice
    ({CONNECTIONS_KEY: [WORK, HOME], "OUROBOROS_MODEL": ""}, {}),  # a saved blank is a choice too
    ({CONNECTIONS_KEY: [WORK, HOME]}, {"OUROBOROS_MODEL": "openai@work::gpt-5.6-sol"}),  # an operator's variable
    ({CONNECTIONS_KEY: [WORK]}, {}),  # one key: proposals use it
    ({CONNECTIONS_KEY: [WORK, HOME], "OPENAI_API_KEY": "k"}, {}),  # the built-in key comes first
    ({CONNECTIONS_KEY: [WORK, BYOK]}, {}),  # OpenRouter beside it: the shipped router id runs
])
def test_no_choice_is_asked_when_main_is_chosen_or_unambiguous(tmp_path, monkeypatch, document, environ):
    assert settings_read(tmp_path, monkeypatch, document, **environ)["_meta"]["main_connection_choice"] == []


def test_settings_names_what_the_limits_cannot_count(tmp_path, monkeypatch):
    """`_meta.known_spend_gaps`, said under the limits on Dashboard › Costs (pricing.spend_coverage)."""
    direct = settings_read(tmp_path, monkeypatch, {"OPENAI_API_KEY": "k", "OUROBOROS_MODEL": "openai::gpt-5.6-sol"})
    assert direct["_meta"]["known_spend_gaps"][0] == "all model roles", "a direct key has no catalog price"
    routed = settings_read(tmp_path, monkeypatch, {"OPENROUTER_API_KEY": "k"})
    assert routed["_meta"]["known_spend_gaps"] == [], "OpenRouter states a price for every route here"


def test_after_the_owner_picks_a_key_the_question_ends_and_the_factory_rows_use_it(tmp_path, monkeypatch):
    body = settings_read(tmp_path, monkeypatch, {CONNECTIONS_KEY: [WORK, HOME],
                                                 "OUROBOROS_MODEL": "openai@work::gpt-5.6-sol"})
    assert body["_meta"]["main_connection_choice"] == []
    rows = json.loads(body["OUROBOROS_SUBAGENTS"])["items"]
    assert [row for row in rows if row.get("review_eligible")]
    assert all(row["route"]["target_id"].startswith("openai@work::") for row in rows)
    # Unauthored Light and Fallbacks follow the key the owner chose for Main; nothing else is written.
    assert body["OUROBOROS_MODEL_LIGHT"].startswith("openai@work::")
    assert all(model.strip().startswith("openai@work::") for model in body["OUROBOROS_MODEL_FALLBACKS"].split(",")
               if model.strip())
    assert set(json.loads((tmp_path / "data" / "settings.json").read_text(encoding="utf-8"))) == {
        CONNECTIONS_KEY, "OUROBOROS_MODEL"}


# --- the wizard: what it may propose is carried per slot, and every direct provider has its defaults ------

def test_the_bootstrap_names_the_slots_no_document_or_operator_variable_sets(monkeypatch):
    """``automaticModels``: the wizard proposes and retargets these alone. A saved value, blank included, and an
    operator's own variable are choices; this process tree's own projection of a value is not an operator's."""
    from ouroboros import settings_integrity as integrity
    from ouroboros.settings_setup_contract import build_setup_bootstrap

    def automatic(document, **environ):
        for key in ("OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_VISION", "OUROBOROS_MODEL_FALLBACKS",
                    "OUROBOROS_MODEL_SAFETY", "OUROBOROS_MODEL_CONSCIOUSNESS",
                    integrity.PROJECTED_PROPOSALS_ENV, integrity.PROJECTED_SETTINGS_ENV):
            monkeypatch.delenv(key, raising=False)
        for key, value in environ.items():
            monkeypatch.setenv(key, value)
        return build_setup_bootstrap({**document, "OUROBOROS_MODEL": "x"}, "web", document=document)[
            "initialState"]["automaticModels"]

    every = ["mainModel", "lightModel", "safetyModel", "visionModel", "consciousnessModel", "fallbackModel"]
    assert automatic({}) == every
    assert automatic({CONNECTIONS_KEY: [WORK, HOME]}) == every  # keys are no model choice
    blanks = {"OUROBOROS_MODEL": "", "OUROBOROS_MODEL_LIGHT": "", "OUROBOROS_MODEL_FALLBACKS": ""}
    assert automatic(blanks) == ["safetyModel", "visionModel", "consciousnessModel"]
    assert automatic({**blanks, "OUROBOROS_MODEL_CONSCIOUSNESS": ""}) == ["safetyModel", "visionModel"]
    assert automatic({}, OUROBOROS_MODEL_LIGHT="openai@work::owner-light") == [key for key in every if key != "lightModel"]
    assert automatic({}, OUROBOROS_MODEL_LIGHT="") == every  # a blank variable sets nothing
    echo = json.dumps({"OUROBOROS_MODEL_LIGHT": "openai::gpt-5.6-luna"})
    assert automatic({}, OUROBOROS_MODEL_LIGHT="openai::gpt-5.6-luna", **{integrity.PROJECTED_PROPOSALS_ENV: echo}) == every
    mirrored = json.dumps({"OUROBOROS_MODEL_VISION": integrity._value_digest("shipped-vision")})
    assert automatic({}, OUROBOROS_MODEL_VISION="shipped-vision", **{integrity.PROJECTED_SETTINGS_ENV: mirrored}) == every
    # A caller with no stored document reads the settings it passed: a loaded mapping carries every slot.
    assert build_setup_bootstrap({"OUROBOROS_MODEL": "x", "OUROBOROS_MODEL_LIGHT": "", "OUROBOROS_MODEL_VISION": "",
                                  "OUROBOROS_MODEL_FALLBACKS": "", "OUROBOROS_MODEL_SAFETY": "",
                                  "OUROBOROS_MODEL_CONSCIOUSNESS": ""}, "web")["initialState"]["automaticModels"] == []


def test_the_wizard_has_every_direct_providers_own_defaults():
    from ouroboros.provider_models import DIRECT_PROVIDER_DEFAULTS
    from ouroboros.settings_setup_contract import build_setup_bootstrap

    shipped = build_setup_bootstrap({}, "web")["modelDefaults"]
    for kind, defaults in DIRECT_PROVIDER_DEFAULTS.items():
        assert kind in shipped, kind
        assert {key: value for key, value in shipped[kind].items() if value} == {
            key: value for key, value in defaults.items() if key != "heavy" and value}, kind


def test_the_wizard_reads_every_way_a_built_in_key_is_ready():
    """Each field a canonical kind needs to be ready (``PROVIDER_KINDS[kind].ready``) is a wizard provider field, so
    its built-in access reaches the bootstrap, the draft and both onboarding endpoints; and each direct kind has
    its own profile copy."""
    from ouroboros.provider_models import DIRECT_PROVIDER_DEFAULTS, PROVIDER_KINDS
    from ouroboros.settings_setup_contract import build_setup_contract

    contract = build_setup_contract("web")
    fields = {field["settingKey"] for field in contract["providerFields"]}
    for kind, spec in PROVIDER_KINDS.items():
        needed = {spec.flat_key(field) for group in spec.ready for field in group}
        assert needed <= fields, (kind, needed - fields)
    assert set(DIRECT_PROVIDER_DEFAULTS) <= set(contract["providerProfiles"])


# --- the key's own API decides which defaults it proposes (OpenAI Responses) ----

RESPONSES_LAB = {"kind": "openai", "name": "lab", "api_key": "row-lab", "api_surface": "responses"}


def test_a_proposal_takes_the_defaults_of_the_api_its_own_key_chose():
    """One table per key, never one for the kind: the only named key on Responses proposes its profile, a key that
    never chose keeps the earlier one, and among several named keys the one Main runs on decides. A saved Main stays."""
    assert provider_slot_proposals(_doc(RESPONSES_LAB))["OUROBOROS_MODEL"] == "openai@lab::gpt-6.1-terra"
    assert provider_slot_proposals(_doc(WORK))["OUROBOROS_MODEL"] == "openai@work::gpt-5.6-terra"
    mixed = _doc(RESPONSES_LAB, WORK)
    assert "@" not in provider_slot_proposals(mixed)["OUROBOROS_MODEL"]  # no key, no API is guessed
    assert provider_slot_proposals({**mixed, "OUROBOROS_MODEL": "openai@lab::gpt-6.1-sol"})["OUROBOROS_MODEL_LIGHT"] == \
        "openai@lab::gpt-6-luna"
    assert provider_slot_proposals({**mixed, "OUROBOROS_MODEL": "openai@work::gpt-5.6-sol"})["OUROBOROS_MODEL_LIGHT"] == \
        "openai@work::gpt-5.6-luna"


@pytest.mark.parametrize(("rows", "main"), [((RESPONSES_LAB,), "openai@lab::gpt-6.1-terra"), ((WORK,), "openai@work::gpt-5.6-terra")])
def test_the_wizard_bootstrap_proposes_on_the_api_of_the_only_named_key(tmp_path, monkeypatch, rows, main):
    """The real ``GET /api/onboarding/bootstrap`` of a document holding one named OpenAI key: the wizard starts from
    the proposal of that key's own API, and its masked row keeps the stored word the browser resolves it by."""
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros import config as cfg
    from ouroboros.gateway import onboarding_host

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setattr(cfg, "DATA_DIR", data_dir, raising=True)
    monkeypatch.setattr(cfg, "SETTINGS_PATH", data_dir / "settings.json", raising=True)
    for key in (*cfg.SETTINGS_DEFAULTS, CONNECTIONS_KEY, "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    (data_dir / "settings.json").write_text(json.dumps(_doc(*rows)), encoding="utf-8")
    app = Starlette(routes=[Route("/api/onboarding/bootstrap", onboarding_host.api_onboarding_bootstrap)])
    app.state.drive_root = data_dir
    cfg.reset_runtime_mode_baseline_for_tests()
    try:
        with TestClient(app) as client:
            state = client.get("/api/onboarding/bootstrap").json()["bootstrap"]["initialState"]
    finally:
        cfg.reset_runtime_mode_baseline_for_tests()
    assert state["mainModel"] == main
    assert [row.get("api_surface") for row in state["connections"]] == [row.get("api_surface") for row in rows]


# --- the profile the bootstrap proposes (``initialState``) follows the connections that serve now ----
# The wizard mirrors it in ``setupProviderProfile``: one enabled named key of a kind is a source, a key the default
# override switched off is not, and a named OpenAI key's own API surface decides the Responses profile.

_FIXTURE_KEY = "test-key-not-real"


def _key(kind, name, **extra):
    return {"kind": kind, "name": name, "api_key": _FIXTURE_KEY, "enabled": True, **extra}


def _initial(settings):
    from ouroboros.settings_setup_contract import build_initial_setup_state

    return build_initial_setup_state(settings)


def test_a_single_named_aimlapi_key_proposes_its_profile_and_defaults():
    from ouroboros.provider_models import DIRECT_PROVIDER_DEFAULTS

    state = _initial(_doc(_key("aimlapi", "work")))
    assert (state["providerProfile"], state["connections"][0]["kind"]) == ("aimlapi", "aimlapi")
    assert state["mainModel"] == DIRECT_PROVIDER_DEFAULTS["aimlapi"]["main"] == "aimlapi::anthropic/claude-sonnet-5.5"
    assert state["lightModel"] == DIRECT_PROVIDER_DEFAULTS["aimlapi"]["light"]
    # No separate Vision is proposed (an empty one follows Main); a saved choice stays as saved, as does a saved Main.
    assert state["visionModel"] == "" and "vision" not in DIRECT_PROVIDER_DEFAULTS["aimlapi"]
    chosen = _doc(_key("aimlapi", "work"), OUROBOROS_MODEL_VISION=state["lightModel"])
    assert _initial(chosen)["visionModel"] == state["lightModel"]
    saved = _initial(_doc(_key("aimlapi", "work"), OUROBOROS_MODEL="openai::gpt-x"))
    assert (saved["providerProfile"], saved["mainModel"]) == ("aimlapi", "openai::gpt-x")


def test_only_a_serving_key_is_a_profile_source():
    def profile(*rows, **flat):
        return _initial(_doc(*rows, **flat))["providerProfile"]

    off_builtin = {"kind": "openai", "name": "default", "enabled": False}  # the built-in key's default override, off
    assert profile(off_builtin, _key("aimlapi", "work"), OPENAI_API_KEY=_FIXTURE_KEY) == "aimlapi"
    assert profile(_key("deepseek", "off", enabled=False), AIMLAPI_API_KEY=_FIXTURE_KEY) == "aimlapi"
    assert profile(_key("aimlapi", "off", enabled=False)) == "openrouter"
    # Several keys of one kind are one kind; a flat key beside a named one of another kind is a multi setup.
    assert profile(_key("aimlapi", "a"), _key("aimlapi", "b"), AIMLAPI_API_KEY=_FIXTURE_KEY) == "aimlapi"
    assert profile(_key("aimlapi", "work"), DEEPSEEK_API_KEY=_FIXTURE_KEY) == "direct-multi"


def test_openrouter_a_compatible_endpoint_and_a_local_source_rank_as_before():
    named = _key("aimlapi", "work")
    assert _initial(_doc(named, OPENROUTER_API_KEY=_FIXTURE_KEY))["providerProfile"] == "openrouter"
    endpoint = _key("openai-compatible", "lab", base_url="https://models.example.test/v1")
    assert _initial(_doc(named, endpoint))["providerProfile"] == "openai-compatible"
    legacy = _doc(named, OPENAI_API_KEY=_FIXTURE_KEY, OPENAI_BASE_URL="https://models.example.test/v1")
    assert _initial(legacy)["providerProfile"] == "openai-compatible"
    assert _initial({})["providerProfile"] == "openrouter"
    assert _initial({"LOCAL_MODEL_SOURCE": "org/model"})["providerProfile"] == "local"
    assert _initial(_doc(named, LOCAL_MODEL_SOURCE="org/model"))["providerProfile"] == "aimlapi"


@pytest.mark.parametrize("profiled", [
    _key("openai-compatible", "qwen", profile="qwencloud", base_url="https://maas.qwencloudapi.com/compatible-mode/v1"),
    _key("openai-compatible", "kimi", profile="kimi-code", base_url=KIMI_URL),
], ids=["qwencloud", "kimi-code"])
def test_a_profiled_compatible_key_counts_only_when_nothing_else_serves(profiled):
    """QwenCloud and Kimi Code alike, as ``setupProviderProfile`` and ``exclusive_direct_kind`` count them: beside
    AI/ML API, flat or named, its profile and defaults are proposed; alone it is a compatible setup, as is a server."""
    from ouroboros.provider_models import DIRECT_PROVIDER_DEFAULTS

    main = DIRECT_PROVIDER_DEFAULTS["aimlapi"]["main"]
    for aimlapi in (_doc(profiled, _key("aimlapi", "work")), _doc(profiled, AIMLAPI_API_KEY=_FIXTURE_KEY)):
        state = _initial(aimlapi)
        assert (state["providerProfile"], state["mainModel"]) == ("aimlapi", main)
    assert _initial(_doc(profiled))["providerProfile"] == "openai-compatible"
    lab = _key("openai-compatible", "lab", base_url="https://models.example.test/v1")
    assert _initial(_doc(profiled, lab, _key("aimlapi", "work")))["providerProfile"] == "openai-compatible"


@pytest.mark.parametrize("surface, profile", [
    ("responses", "openai-responses"), ("chat_completions", "openai"), ("", "openai")])
def test_a_named_openai_keys_own_surface_picks_the_openai_profile(surface, profile):
    from ouroboros.provider_models import OPENAI_RESPONSES_DIRECT_DEFAULTS
    from ouroboros.settings_setup_contract import model_defaults_for_profile

    row = _key("openai", "work", **({"api_surface": surface} if surface else {}))
    assert _initial(_doc(row))["providerProfile"] == profile
    if profile == "openai-responses":
        assert model_defaults_for_profile(profile)["main"] == OPENAI_RESPONSES_DIRECT_DEFAULTS["main"]


@pytest.mark.parametrize("order", [("a", "b"), ("b", "a")])
def test_several_named_openai_keys_leave_the_surface_unguessed_whatever_their_order(order):
    rows = {"a": _key("openai", "a", api_surface="responses"), "b": _key("openai", "b")}
    assert _initial(_doc(*(rows[name] for name in order)))["providerProfile"] == "openai"
    # The built-in key decides alone, whatever named rows stand beside it.
    assert _initial(_doc(*(rows[name] for name in order), OPENAI_API_KEY=_FIXTURE_KEY))["providerProfile"] == "openai"


# --- several direct kinds and no router: unauthored Light follows Main, Fallbacks stay off (owner 2026-11-22) ---

ANTHROPIC_WORK = {"kind": "anthropic", "name": "work", "api_key": "row-anthropic"}
DEEPSEEK_WORK = {"kind": "deepseek", "name": "work", "api_key": "row-deepseek"}
OPUS, OPUS_WORK = "anthropic::claude-opus-5-5", "anthropic@work::claude-opus-5-5"
TWO_DIRECT = {"ANTHROPIC_API_KEY": "k-a", "DEEPSEEK_API_KEY": "k-d", "OUROBOROS_MODEL": OPUS}
STRAY_URL = "http://127.0.0.1:9/v1"
COMPATIBLE_MAIN = "openai-compatible::served-model"
COMPATIBLE_OFF = {"kind": "openai-compatible", "name": "default", "enabled": False}


def _clear_provider_and_slot_env(monkeypatch):
    """Absent provider and slot variables, each recorded so the projection a task start writes is undone."""
    from ouroboros import config as cfg
    from ouroboros import settings_integrity as integrity

    for key in (*cfg.SETTINGS_DEFAULTS, CONNECTIONS_KEY,
                integrity.PROJECTED_PROPOSALS_ENV, integrity.PROJECTED_SETTINGS_ENV):
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)


@pytest.mark.parametrize(("document", "environ", "main"), [
    (TWO_DIRECT, {}, OPUS),
    (_doc(ANTHROPIC_WORK, DEEPSEEK_WORK, OUROBOROS_MODEL=OPUS_WORK), {}, OPUS_WORK),
    (_doc(DEEPSEEK_WORK, ANTHROPIC_API_KEY="k-a", OUROBOROS_MODEL=OPUS), {}, OPUS),
    (_doc({"kind": "openrouter", "name": "default", "enabled": False}, OPENROUTER_API_KEY="k-or", **TWO_DIRECT),
     {}, OPUS),
    (_doc({**BYOK, "enabled": False}, ANTHROPIC_WORK, DEEPSEEK_WORK, OUROBOROS_MODEL=OPUS_WORK), {}, OPUS_WORK),
    # The legacy OPENAI_BASE_URL is compatible access only with OPENAI_API_KEY and that connection on.
    ({**TWO_DIRECT, "OPENAI_BASE_URL": STRAY_URL}, {}, OPUS),
    (TWO_DIRECT, {"OPENAI_BASE_URL": STRAY_URL}, OPUS),
    (_doc(WORK, **TWO_DIRECT, OPENAI_BASE_URL=STRAY_URL), {}, OPUS),
    (_doc(COMPATIBLE_OFF, **TWO_DIRECT, OPENAI_API_KEY="k-o", OPENAI_BASE_URL=STRAY_URL), {}, OPUS),
    (_doc(COMPATIBLE_OFF, ANTHROPIC_API_KEY="k-a", OPENAI_API_KEY="k-o", OPENAI_BASE_URL=STRAY_URL,
          OUROBOROS_MODEL=OPUS), {}, OPUS),
], ids=["built-in", "named", "built-in-and-named", "built-in-router-off", "named-router-off", "saved-url-no-key",
        "operator-url-no-key", "named-openai-beside-url", "legacy-pair-connection-off",
        "legacy-key-beside-one-kind-connection-off"])
def test_several_direct_kinds_without_a_router_leave_unauthored_light_and_fallbacks_blank(
        tmp_path, monkeypatch, document, environ, main):
    """Several serving direct kinds and no OpenRouter or compatible endpoint (``direct_only_kinds``, read from the
    serving connections): Settings shows unauthored Light and Fallbacks blank and leaves them off the disk, no
    OpenRouter scout is minted, and a task runs Light on Main with no fallback chain."""
    from ouroboros.model_slots import get_light_model, parse_fallback_chain
    from ouroboros.route_choice import following_route
    from ouroboros.settings_integrity import task_settings_scope
    from ouroboros.subagent_runtime import apply_task_start_settings

    _clear_provider_and_slot_env(monkeypatch)
    body = settings_read(tmp_path, monkeypatch, document, **environ)
    assert (body["OUROBOROS_MODEL"], body["OUROBOROS_MODEL_LIGHT"], body["OUROBOROS_MODEL_FALLBACKS"]) == (main, "", "")
    assert body["_meta"]["main_connection_choice"] == []
    on_disk = json.loads((tmp_path / "data" / "settings.json").read_text(encoding="utf-8"))
    assert not {"OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_FALLBACKS"} & set(on_disk)
    assert _actor_targets({**document, **environ}) == {"primary-builder": main}
    with task_settings_scope(apply_task_start_settings()):
        assert get_light_model() == main and following_route("light") == (main, False)
        assert parse_fallback_chain() == []


def test_several_direct_kinds_keep_saved_values_blank_main_operator_variables_and_local_lanes(tmp_path, monkeypatch):
    """Only unauthored slots follow the rule: an absent Main keeps the shipped id (the wizard asks), saved values and
    an operator's variables win, and a lane routed local while Main is not keeps the shipped id it runs."""
    from ouroboros import config as cfg

    _clear_provider_and_slot_env(monkeypatch)
    base = {"ANTHROPIC_API_KEY": "k-a", "DEEPSEEK_API_KEY": "k-d"}
    shipped = cfg.SETTINGS_DEFAULTS
    absent_main = settings_read(tmp_path, monkeypatch, base)
    assert [absent_main[key] for key in MODEL_SLOTS] == [shipped["OUROBOROS_MODEL"], "", ""]
    blank_main = settings_read(tmp_path, monkeypatch, {**base, "OUROBOROS_MODEL": ""})
    assert [blank_main[key] for key in MODEL_SLOTS] == ["", "", ""]
    saved = {"OUROBOROS_MODEL_LIGHT": "deepseek::deepseek-chat", "OUROBOROS_MODEL_FALLBACKS": "deepseek::deepseek-reasoner"}
    kept = settings_read(tmp_path, monkeypatch, {**base, "OUROBOROS_MODEL": OPUS, **saved})
    assert {key: kept[key] for key in saved} == saved
    operator = settings_read(tmp_path, monkeypatch, {**base, "OUROBOROS_MODEL": OPUS}, **saved)
    assert {key: operator[key] for key in saved} == saved
    local = {**base, "LOCAL_MODEL_SOURCE": "/m.gguf"}
    assert provider_slot_proposals({**local, "USE_LOCAL_MAIN": True}) == {
        "OUROBOROS_MODEL": shipped["OUROBOROS_MODEL"], "OUROBOROS_MODEL_LIGHT": "", "OUROBOROS_MODEL_FALLBACKS": ""}
    local_fallback = provider_slot_proposals({**local, "USE_LOCAL_FALLBACK": True})
    assert (local_fallback["OUROBOROS_MODEL_LIGHT"], local_fallback["OUROBOROS_MODEL_FALLBACKS"]) == (
        "", shipped["OUROBOROS_MODEL_FALLBACKS"])
    local_light = provider_slot_proposals({**local, "USE_LOCAL_LIGHT": True})
    assert (local_light["OUROBOROS_MODEL_LIGHT"], local_light["OUROBOROS_MODEL_FALLBACKS"]) == (
        shipped["OUROBOROS_MODEL_LIGHT"], "")


def _router(name=""):
    """The shipped Light and Fallbacks, on the OpenRouter connection ``name`` ('' = the built-in key)."""
    from ouroboros.provider_models import route_on_connection
    from ouroboros.settings_defaults import SETTINGS_DEFAULTS

    return tuple(route_on_connection(str(SETTINGS_DEFAULTS[key]), "openrouter", name)
                 for key in ("OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_FALLBACKS"))


@pytest.mark.parametrize(("document", "expected"), [
    ({"OPENROUTER_API_KEY": "k-or", **TWO_DIRECT}, _router()),
    (_doc(BYOK, ANTHROPIC_WORK, DEEPSEEK_WORK, OUROBOROS_MODEL=OPUS_WORK), _router("byok")),
    # A compatible endpoint beside a usable router: the router's ids run, as they always did.
    ({"OPENROUTER_API_KEY": "k-or", "OPENAI_COMPATIBLE_BASE_URL": STRAY_URL, "OUROBOROS_MODEL": COMPATIBLE_MAIN}, _router()),
    (_doc(BYOK, LAB, OUROBOROS_MODEL=LAB_MAIN["OUROBOROS_MODEL"]), _router("byok")),
    (_doc({"kind": "deepseek", "name": "default", "enabled": False}, **TWO_DIRECT),
     (ANTHROPIC_DIRECT_DEFAULTS["light"], ANTHROPIC_DIRECT_DEFAULTS["fallback"])),
    # The legacy address without its key is nobody's access: the one direct kind, named or not, proposes its own ids.
    ({"ANTHROPIC_API_KEY": "k-a", "OPENAI_BASE_URL": STRAY_URL},
     (ANTHROPIC_DIRECT_DEFAULTS["light"], ANTHROPIC_DIRECT_DEFAULTS["fallback"])),
    (_doc(WORK, OPENAI_BASE_URL=STRAY_URL), ("openai@work::gpt-5.6-luna", "openai@work::gpt-5.6-sol")),
], ids=["router", "named-router", "compatible-beside-router", "named-compatible-beside-named-router",
        "second-kind-off", "one-kind-beside-url", "one-named-kind-beside-url"])
def test_a_router_or_one_direct_kind_keeps_its_proposals(tmp_path, monkeypatch, document, expected):
    _clear_provider_and_slot_env(monkeypatch)
    body = settings_read(tmp_path, monkeypatch, document)
    assert (body["OUROBOROS_MODEL_LIGHT"], body["OUROBOROS_MODEL_FALLBACKS"]) == expected


# --- a compatible server and no router: the shipped OpenRouter ids reach no key (owner 2026-11-29, "3") ------------

COMPATIBLE_ONLY = [
    # (document, operator environment, Main the install runs). The address is the only credential a compatible
    # endpoint needs (its key is optional), whichever way it is saved.
    ({"OPENAI_COMPATIBLE_BASE_URL": STRAY_URL, "OUROBOROS_MODEL": COMPATIBLE_MAIN}, {}, COMPATIBLE_MAIN),
    (_doc(LAB, **LAB_MAIN), {}, LAB_MAIN["OUROBOROS_MODEL"]),
    ({"OPENAI_API_KEY": "k-o", "OPENAI_BASE_URL": STRAY_URL, "OUROBOROS_MODEL": COMPATIBLE_MAIN}, {}, COMPATIBLE_MAIN),
    ({"OPENAI_COMPATIBLE_BASE_URL": STRAY_URL}, {"OUROBOROS_MODEL": COMPATIBLE_MAIN}, COMPATIBLE_MAIN),  # operator Main
    ({"OPENAI_COMPATIBLE_BASE_URL": STRAY_URL, "ANTHROPIC_API_KEY": "k-a", "OUROBOROS_MODEL": COMPATIBLE_MAIN},
     {}, COMPATIBLE_MAIN),
    ({"OPENAI_COMPATIBLE_BASE_URL": STRAY_URL, **TWO_DIRECT}, {}, OPUS),  # Main on a direct key beside it
]
COMPATIBLE_ONLY_IDS = ["built-in", "named", "legacy-pair", "operator-main", "beside-one-direct-key",
                       "beside-two-direct-keys"]


@pytest.mark.parametrize(("document", "environ", "main"), COMPATIBLE_ONLY, ids=COMPATIBLE_ONLY_IDS)
def test_a_compatible_server_without_a_router_leaves_unauthored_light_and_fallbacks_blank(
        tmp_path, monkeypatch, document, environ, main):
    """A compatible server (built-in, named or the legacy pair) and no serving OpenRouter, as the wizard's
    ``openai-compatible`` profile reads it: Settings shows unauthored Light and Fallbacks blank and leaves them off
    the disk, and a Light call is sent where Main's is, with no fallback chain. Nothing is sent: the transport is a fake."""
    from ouroboros.llm import LLMClient
    from ouroboros.model_slots import get_light_model, parse_fallback_chain
    from ouroboros.settings_integrity import task_settings_scope
    from ouroboros.subagent_runtime import apply_task_start_settings

    _clear_provider_and_slot_env(monkeypatch)
    body = settings_read(tmp_path, monkeypatch, document, **environ)
    assert (body["OUROBOROS_MODEL"], body["OUROBOROS_MODEL_LIGHT"], body["OUROBOROS_MODEL_FALLBACKS"]) == (main, "", "")
    on_disk = json.loads((tmp_path / "data" / "settings.json").read_text(encoding="utf-8"))
    assert not {"OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_FALLBACKS"} & set(on_disk)
    sent = []

    def fake_transport(self, target, *args, **kwargs):
        sent.append(target)
        return {"role": "assistant", "content": "ok"}, {}

    monkeypatch.setattr(LLMClient, "_chat_remote", fake_transport)
    with task_settings_scope(apply_task_start_settings()):
        assert get_light_model() == main and parse_fallback_chain() == []
        LLMClient(api_key="unused").chat([{"role": "user", "content": "name this"}], get_light_model(), model_role="light")
        where = LLMClient()._resolve_remote_target(main)
        assert [(t["provider"], t["base_url"], t["resolved_model"]) for t in sent] == [
            (where["provider"], where["base_url"], where["resolved_model"])]


def test_a_compatible_server_keeps_saved_values_operator_variables_and_local_lanes(tmp_path, monkeypatch):
    """Only unauthored slots follow the rule, as without a router beside several direct kinds: an absent Main keeps the
    shipped id (the wizard asks), saved values and an operator's variables win, and a lane routed local while Main is
    not keeps the shipped id it runs."""
    from ouroboros import config as cfg

    _clear_provider_and_slot_env(monkeypatch)
    base = {"OPENAI_COMPATIBLE_BASE_URL": STRAY_URL}
    shipped = cfg.SETTINGS_DEFAULTS
    assert [settings_read(tmp_path, monkeypatch, base)[key] for key in MODEL_SLOTS] == [shipped["OUROBOROS_MODEL"], "", ""]
    blank_main = settings_read(tmp_path, monkeypatch, {**base, "OUROBOROS_MODEL": ""})
    assert [blank_main[key] for key in MODEL_SLOTS] == ["", "", ""]
    saved = {"OUROBOROS_MODEL_LIGHT": "openai-compatible::light", "OUROBOROS_MODEL_FALLBACKS": "openai-compatible::spare"}
    kept = settings_read(tmp_path, monkeypatch, {**base, "OUROBOROS_MODEL": COMPATIBLE_MAIN, **saved})
    assert {key: kept[key] for key in saved} == saved
    operator = settings_read(tmp_path, monkeypatch, {**base, "OUROBOROS_MODEL": COMPATIBLE_MAIN}, **saved)
    assert {key: operator[key] for key in saved} == saved
    blank_saved = settings_read(tmp_path, monkeypatch, {**base, "OUROBOROS_MODEL": COMPATIBLE_MAIN,
                                                        "OUROBOROS_MODEL_LIGHT": "", "OUROBOROS_MODEL_FALLBACKS": ""})
    assert (blank_saved["OUROBOROS_MODEL_LIGHT"], blank_saved["OUROBOROS_MODEL_FALLBACKS"]) == ("", "")
    local = {**base, "LOCAL_MODEL_SOURCE": "/m.gguf"}
    assert provider_slot_proposals({**local, "USE_LOCAL_MAIN": True}) == {
        "OUROBOROS_MODEL": shipped["OUROBOROS_MODEL"], "OUROBOROS_MODEL_LIGHT": "", "OUROBOROS_MODEL_FALLBACKS": ""}
    local_fallback = provider_slot_proposals({**local, "USE_LOCAL_FALLBACK": True})
    assert (local_fallback["OUROBOROS_MODEL_LIGHT"], local_fallback["OUROBOROS_MODEL_FALLBACKS"]) == (
        "", shipped["OUROBOROS_MODEL_FALLBACKS"])
    local_light = provider_slot_proposals({**local, "USE_LOCAL_LIGHT": True})
    assert (local_light["OUROBOROS_MODEL_LIGHT"], local_light["OUROBOROS_MODEL_FALLBACKS"]) == (
        shipped["OUROBOROS_MODEL_LIGHT"], "")
    # A compatible endpoint that is switched off, and no key of any kind, are no access to be matched.
    assert provider_slot_proposals({"OPENAI_COMPATIBLE_BASE_URL": STRAY_URL, CONNECTIONS_KEY: [COMPATIBLE_OFF],
                                    "ANTHROPIC_API_KEY": "k-a"})["OUROBOROS_MODEL_LIGHT"] == ANTHROPIC_DIRECT_DEFAULTS["light"]
    assert provider_slot_proposals({}) == {key: shipped[key] for key in MODEL_SLOTS}


# --- a subscription Main keeps unauthored service roles off a paid key (#3766) ---

SUB_MAIN = "claudexor::codex=fixture-main"


def _resolved_routes(values, monkeypatch):
    """(Light's route, Safety's route, the fallback chain) as the runtime reads ``values``."""
    from ouroboros.model_slots import parse_fallback_chain
    from ouroboros.route_choice import following_route

    monkeypatch.setattr("ouroboros.model_slots.runtime_setting", values.get)
    return following_route("light", read=values.get), following_route("safety", read=values.get), parse_fallback_chain()


@pytest.mark.parametrize("main", [SUB_MAIN, "claudexor@default::codex=fixture-main", "claudexor@studio::codex=fixture-main"],
                         ids=["owned", "owned-default-spelling", "named-engine"])
def test_an_old_documents_unauthored_roles_follow_the_subscription_not_a_paid_key(tmp_path, monkeypatch, main):
    """Owned (``@default`` is the owned engine's long spelling) or on a named engine, an unwritten document's Light and
    Safety follow Main and no fallback is recruited, though an unrelated API key is configured."""
    _clear_provider_and_slot_env(monkeypatch)
    body = settings_read(tmp_path, monkeypatch, {"OUROBOROS_MODEL": main, "OPENAI_API_KEY": "fixture-only"})
    assert _resolved_routes(body, monkeypatch) == ((main, False), (main, False), [])
    assert body["OPENAI_API_KEY"]  # the key stays configured; the GET masks its text
    proposals = provider_slot_proposals({"OUROBOROS_MODEL": main, "OPENAI_API_KEY": "fixture-only"})
    assert proposals["OUROBOROS_MODEL_LIGHT"] == "" and proposals["OUROBOROS_MODEL_FALLBACKS"] == ""


def test_a_saved_blank_chain_disables_while_an_unauthored_lane_runs_only_local(tmp_path, monkeypatch):
    _clear_provider_and_slot_env(monkeypatch)
    base = {"OUROBOROS_MODEL": SUB_MAIN, "OPENAI_API_KEY": "fixture-only", "USE_LOCAL_FALLBACK": "true"}
    saved_blank = settings_read(tmp_path, monkeypatch, {**base, "OUROBOROS_MODEL_FALLBACKS": ""})
    assert _resolved_routes(saved_blank, monkeypatch)[2] == []  # a saved blank chain is off (a7)
    unauthored = settings_read(tmp_path, monkeypatch, dict(base))
    assert _resolved_routes(unauthored, monkeypatch)[2] == [f"{SUB_MAIN} (local)"]


def test_a_labelled_subscription_main_serves_claudexor_and_keeps_roles_off_the_paid_key(tmp_path, monkeypatch):
    main = "claudexor::codex=demo (local)"  # the label keeps the remote head execution resolves (a7)
    assert resolve_target(main)["provider"] == "claudexor"
    _clear_provider_and_slot_env(monkeypatch)
    body = settings_read(tmp_path, monkeypatch, {"OUROBOROS_MODEL": main, "OPENAI_API_KEY": "fixture-only"})
    assert _resolved_routes(body, monkeypatch) == ((main, False), (main, False), [])


def test_use_local_light_takes_light_and_safety_local_beside_the_cloud_subscription(tmp_path, monkeypatch):
    _clear_provider_and_slot_env(monkeypatch)
    body = settings_read(tmp_path, monkeypatch, {"OUROBOROS_MODEL": SUB_MAIN, "OPENAI_API_KEY": "fixture-only",
                                                "USE_LOCAL_LIGHT": "true"})
    light, safety, _chain = _resolved_routes(body, monkeypatch)
    assert light == safety == (SUB_MAIN, True)  # the empty slot keeps its own box (a7)


def test_a_foreign_save_leaves_roles_unauthored_and_an_operator_variable_wins(monkeypatch):
    from ouroboros.route_choice import following_route
    from ouroboros.server_runtime import repropose_unedited_slots

    _clear_provider_and_slot_env(monkeypatch)
    document = {"OUROBOROS_MODEL": SUB_MAIN, "OPENAI_API_KEY": "fixture-only"}
    settings = {**document, "OUROBOROS_MODEL_LIGHT": "openai::stale-projection", "OUROBOROS_MODEL_FALLBACKS": ""}
    unauthored = repropose_unedited_slots(settings, document, written={"TOTAL_BUDGET": 30.0}, shown={})
    assert unauthored == {"OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_FALLBACKS",
                         "OUROBOROS_MODEL_VISION", "OUROBOROS_MODEL_CONSCIOUSNESS"}
    assert following_route("light", read=settings.get) == (SUB_MAIN, False)  # re-proposed, not the stale API id
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "openai@team::reserve")
    settings = {**document}
    repropose_unedited_slots(settings, document, written={}, shown={})
    assert following_route("light", read=settings.get) == (SUB_MAIN, False)
    assert settings["OUROBOROS_MODEL_FALLBACKS"] == "openai@team::reserve"  # the operator's variable acts (a7)


# --- an explicit Main on a removed named row recruits no paid Light or Fallbacks (removed-row QA, 2026-12-12) ---

GONE_MAIN = "openai-compatible@plain::fixture-model"
PLAIN = {"kind": "openai-compatible", "name": "plain", "base_url": STRAY_URL, "api_key": "row-plain"}
KIMI = {"kind": "openai-compatible", "name": "kimi-code", "profile": "kimi-code", "base_url": KIMI_URL,
        "api_key": "fixture-membership"}


@pytest.fixture
def settings_page(tmp_path, monkeypatch):
    """``(read, post, saved)`` on the real Settings GET and POST over a temp data dir; no save side effect, no network."""
    import socket

    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros import config as cfg
    from ouroboros.gateway import settings as gateway

    path = tmp_path / "data" / "settings.json"
    path.parent.mkdir()
    monkeypatch.setattr(cfg, "DATA_DIR", path.parent, raising=True)
    monkeypatch.setattr(cfg, "SETTINGS_PATH", path, raising=True)
    _clear_provider_and_slot_env(monkeypatch)
    for name in ("_start_supervisor_if_needed_for_request", "_apply_settings_to_env", "_apply_settings_save_side_effects"):
        monkeypatch.setattr(gateway, name, lambda *_a, **_k: None)
    real_connect = socket.socket.connect

    def loopback_only(sock, address, *args):  # a UDP connect (the save's route probe) sends nothing
        if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1") and sock.type != socket.SOCK_DGRAM:
            raise OSError(f"settings_page: no network to {address!r}")
        return real_connect(sock, address, *args)

    monkeypatch.setattr(socket.socket, "connect", loopback_only)
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, *_a, **_k: (_ for _ in ()).throw(
        OSError(f"settings_page: no lookup of {host!r}")))
    app = Starlette(routes=[Route("/api/settings", gateway.api_settings_get, methods=["GET"]),
                            Route("/api/settings", gateway.api_settings_post, methods=["POST"])])
    app.state.drive_root, app.state.repo_dir = path.parent, tmp_path
    cfg.reset_runtime_mode_baseline_for_tests()

    def read(document=None):
        if document is not None:
            path.write_text(json.dumps(document), encoding="utf-8")
        return client.get("/api/settings").json()

    with TestClient(app) as client:
        yield read, lambda body: client.post("/api/settings", json=body), lambda: json.loads(path.read_text("utf-8"))
    cfg.reset_runtime_mode_baseline_for_tests()


@pytest.mark.parametrize("access", [{"OPENROUTER_API_KEY": "k-or"}, {"ANTHROPIC_API_KEY": "k-a"}],
                         ids=["router", "one-direct-kind"])
def test_an_explicit_main_on_a_removed_row_keeps_unauthored_roles_off_the_remaining_key(settings_page, monkeypatch, access):
    """Main saved on a named row that is gone (Remove): unauthored Light and Fallbacks show blank and stay off the disk
    instead of turning into the remaining access's paid ids. A row turned off, a saved value, an operator's variable
    and a lane ticked local keep what they had; Main moved onto working access brings the proposals back, unsaved."""
    read, post, saved = settings_page
    usual = provider_slot_proposals(dict(access))
    gone = {**access, CONNECTIONS_KEY: [], "OUROBOROS_MODEL": GONE_MAIN}
    shown = read(gone)
    assert [shown[key] for key in MODEL_SLOTS] == [GONE_MAIN, "", ""]
    off = read({**gone, CONNECTIONS_KEY: [{**PLAIN, "enabled": False}]})
    assert [off[key] for key in MODEL_SLOTS[1:]] == [usual[key] for key in MODEL_SLOTS[1:]]
    kept = read({**gone, "OUROBOROS_MODEL_LIGHT": OPUS, "USE_LOCAL_FALLBACK": True})
    assert (kept["OUROBOROS_MODEL_LIGHT"], kept["OUROBOROS_MODEL_FALLBACKS"]) == (OPUS, usual["OUROBOROS_MODEL_FALLBACKS"])
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "openai@team::reserve")
    assert read(gone)["OUROBOROS_MODEL_FALLBACKS"] == "openai@team::reserve"
    monkeypatch.delenv("OUROBOROS_MODEL_FALLBACKS")
    answer = post({**{key: shown[key] for key in MODEL_SLOTS}, "OUROBOROS_MODEL": usual["OUROBOROS_MODEL"]})
    assert answer.status_code == 200, answer.text
    assert saved()["OUROBOROS_MODEL"] == usual["OUROBOROS_MODEL"] and not set(MODEL_SLOTS[1:]) & set(saved())
    assert [read()[key] for key in MODEL_SLOTS] == [usual[key] for key in MODEL_SLOTS]


def test_replacing_the_only_named_key_moves_unauthored_roles_with_it(settings_page):
    """Main, Light and Fallbacks nobody chose follow the only named key. Replacing it in one save, the page posting
    them back as shown, moves all three onto the new key: none is written, none stays on the old one's name."""
    read, post, saved = settings_page
    shown = read({CONNECTIONS_KEY: [WORK]})
    assert all(shown[key].startswith("openai@work::") for key in MODEL_SLOTS)
    answer = post({**{key: shown[key] for key in MODEL_SLOTS}, CONNECTIONS_KEY: [HOME]})
    assert answer.status_code == 200, answer.text
    assert not set(MODEL_SLOTS) & set(saved())
    assert all(read()[key].startswith("openai@home::") for key in MODEL_SLOTS)


@pytest.mark.parametrize(("row", "main"), [(KIMI, "openai-compatible@kimi-code::k3.1-pro"), (PLAIN, GONE_MAIN)],
                         ids=["kimi-code", "ordinary"])
def test_removing_the_row_main_chose_keeps_its_roles_off_the_router(settings_page, monkeypatch, row, main):
    """Settings › Remove on the row the saved Main runs on (a Kimi Code membership, or an ordinary named key), beside an
    OpenRouter key: Main stays as chosen and unavailable, unauthored Light and Fallbacks follow it rather than become
    router ids, a saved blank or choice stays, and Main moved onto the router brings the router's proposals back."""
    from ouroboros import config as cfg

    read, post, saved = settings_page
    router = {"OPENROUTER_API_KEY": "k-or"}
    usual, chose = provider_slot_proposals(dict(router)), {**router, CONNECTIONS_KEY: [row], "OUROBOROS_MODEL": main}
    before = read(chose)
    assert [before[key] for key in MODEL_SLOTS[1:]] == (["", ""] if row is KIMI else [usual[key] for key in MODEL_SLOTS[1:]])
    assert post({CONNECTIONS_KEY: []}).status_code == 200
    assert saved()[CONNECTIONS_KEY] == [] and saved()["OUROBOROS_MODEL"] == main and not set(MODEL_SLOTS[1:]) & set(saved())
    shown = read()
    assert [shown[key] for key in MODEL_SLOTS] == [main, "", ""]
    assert _resolved_routes(cfg.load_settings(), monkeypatch) == ((main, False), (main, False), [])
    answer = post({**{key: shown[key] for key in MODEL_SLOTS}, "OUROBOROS_MODEL": usual["OUROBOROS_MODEL"]})
    assert answer.status_code == 200, answer.text
    assert not set(MODEL_SLOTS[1:]) & set(saved()) and [read()[key] for key in MODEL_SLOTS] == [usual[key] for key in MODEL_SLOTS]
    chosen = {"OUROBOROS_MODEL_LIGHT": "", "OUROBOROS_MODEL_FALLBACKS": OPUS}
    read({**chose, **chosen})
    assert post({CONNECTIONS_KEY: []}).status_code == 200
    assert {key: read()[key] for key in chosen} == chosen == {key: saved()[key] for key in chosen}


def test_a_labelled_kimi_main_on_the_network_keeps_roles_off_the_paid_key(tmp_path, monkeypatch):
    """A legacy `` (local)`` label on a network Kimi Code Main is part of its model ID, as the send resolves it: the
    settings read finds the membership row on Main's own lane and proposes no paid Light or Fallbacks beside it."""
    from ouroboros.kimi_code import is_kimi_code

    main = "openai-compatible@kimi-code::k3.1-pro (local)"
    assert is_kimi_code(resolve_target(main, settings={CONNECTIONS_KEY: [KIMI]}))
    _clear_provider_and_slot_env(monkeypatch)
    body = settings_read(tmp_path, monkeypatch, {"OUROBOROS_MODEL": main, CONNECTIONS_KEY: [KIMI],
                                                "OPENROUTER_API_KEY": "fixture-router"})
    assert _resolved_routes(body, monkeypatch) == ((main, False), (main, False), [])


def _named_connections(body):
    return {row["id"]: row for row in body["_meta"]["connections"] if row["name"]}


def test_a_launch_key_reads_launch_backed_saved_or_not_and_an_ordinary_row_does_not(settings_page, monkeypatch):
    """A named key the operator's launch ``OUROBOROS_CONNECTIONS`` supplies is marked ``launch_backed`` (a flag, no
    value) while only the launch shows it and after Turn off saved it off; an ordinary named row is not marked."""
    read, post, saved = settings_page
    monkeypatch.setenv(CONNECTIONS_KEY, json.dumps([KIMI]))
    launched = _named_connections(read({"OPENROUTER_API_KEY": "k-or"}))["openai-compatible@kimi-code"]
    assert (launched["launch_backed"], launched["source"], launched["enabled"]) == (True, "environment", True)
    answer = post({CONNECTIONS_KEY: [{**KIMI, "enabled": False}]})  # Turn off: the current row, saved off
    assert answer.status_code == 200, answer.text
    assert [(row["name"], row.get("enabled")) for row in saved()[CONNECTIONS_KEY]] == [("kimi-code", False)]
    body = read()
    off = _named_connections(body)["openai-compatible@kimi-code"]
    assert (off["launch_backed"], off["source"], off["enabled"]) == (True, "settings", False)
    assert KIMI["api_key"] not in json.dumps(body["_meta"]["connections"])
    ordinary = _named_connections(read({CONNECTIONS_KEY: [PLAIN]}))
    assert set(ordinary) == {"openai-compatible@plain"} and "launch_backed" not in ordinary["openai-compatible@plain"]


def test_launch_ids_come_from_the_operators_own_variable_never_our_projection(monkeypatch):
    from ouroboros import settings_integrity as integrity
    from ouroboros.provider_connections import launch_connection_ids
    from ouroboros.settings_setup_contract import build_initial_setup_state

    raw = json.dumps([KIMI, {"kind": "openai", "name": "default", "api_key": "k"}, {"kind": "unknown", "name": "x"}])
    assert launch_connection_ids({CONNECTIONS_KEY: raw}) == {"openai-compatible@kimi-code"}
    _clear_provider_and_slot_env(monkeypatch)
    monkeypatch.setenv(CONNECTIONS_KEY, raw)
    assert launch_connection_ids() == {"openai-compatible@kimi-code"}
    shown = build_initial_setup_state({CONNECTIONS_KEY: [KIMI, PLAIN]}, "desktop")
    assert shown["launchBackedConnections"] == ["openai-compatible@kimi-code"]
    assert build_initial_setup_state({CONNECTIONS_KEY: [PLAIN]}, "desktop")["launchBackedConnections"] == []
    monkeypatch.setenv(integrity.PROJECTED_SETTINGS_ENV, json.dumps({CONNECTIONS_KEY: integrity._value_digest(raw)}))
    assert launch_connection_ids() == set()  # a value this tree mirrored is no launch


# --- the wizard's offer map and Start's open slots (gateway/onboarding, G41's propose_models) ---

_ROLES = ("OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_SAFETY", "OUROBOROS_MODEL_VISION",
          "OUROBOROS_MODEL_CONSCIOUSNESS", "OUROBOROS_MODEL_DEEP_SELF_REVIEW", "OUROBOROS_WEBSEARCH_MODEL",
          "OUROBOROS_MODEL_FALLBACKS")


def test_start_fills_only_what_a_body_leaves_open_and_never_an_authored_slot():
    from ouroboros.gateway.onboarding import _start_leaves_open

    wizard = {key: "" for key in _ROLES} | {"OUROBOROS_MODEL": SUB_MAIN}  # Start posts every slot it shows
    assert _start_leaves_open(wizard, set()) == set()
    partial = {"OUROBOROS_MODEL": SUB_MAIN}  # an older or headless body
    assert _start_leaves_open(partial, set()) == set(_ROLES) - {"OUROBOROS_MODEL"}
    assert "OUROBOROS_MODEL_LIGHT" not in _start_leaves_open(partial, {"OUROBOROS_MODEL_LIGHT"})  # saved or operator Light
    first_run = {key: "" for key in _ROLES}  # an empty Main asks the first-run catalog, with the empties beside it
    assert _start_leaves_open(first_run, set()) == {
        "OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_VISION", "OUROBOROS_MODEL_CONSCIOUSNESS"}
    assert "OUROBOROS_MODEL_VISION" not in _start_leaves_open(first_run, {"OUROBOROS_MODEL_VISION"})
    chosen = first_run | {"OUROBOROS_MODEL_VISION": "openai::vision"}
    assert "OUROBOROS_MODEL_VISION" not in _start_leaves_open(chosen, set())  # a sent value is the owner's


@pytest.mark.parametrize("main", [SUB_MAIN, "claudexor@default::codex=fixture-main", "claudexor@studio::codex=fixture-main"],
                         ids=["owned", "owned-default-spelling", "named-engine"])
def test_the_offer_map_gives_a_subscription_main_no_paid_service_role(main):
    from ouroboros.gateway.onboarding import _offered_models

    held = {"OUROBOROS_MODEL": main, "OUROBOROS_MODEL_LIGHT": "openai::paid-light",
            "OUROBOROS_MODEL_FALLBACKS": "openai::paid-spare", "OPENAI_API_KEY": "fixture-only"}
    service = {"OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_FALLBACKS"}
    assert _offered_models({}, held, service) == {"OUROBOROS_MODEL_LIGHT": "", "OUROBOROS_MODEL_FALLBACKS": ""}
    assert _offered_models({}, held, {"OUROBOROS_MODEL_FALLBACKS"}) == {"OUROBOROS_MODEL_FALLBACKS": ""}  # Light is not ours
    assert _offered_models({}, {**held, "USE_LOCAL_FALLBACK": True}, service)["OUROBOROS_MODEL_FALLBACKS"] == f"{main} (local)"
    same_source = {**held, "OUROBOROS_MODEL_LIGHT": main.replace("fixture-main", "fixture-mini")}
    assert "OUROBOROS_MODEL_LIGHT" not in _offered_models({}, same_source, service)  # free on Main's own source
    api_main = {**held, "OUROBOROS_MODEL": "openai::gpt-api"}
    assert _offered_models({}, api_main, service) == {}


def test_the_offer_map_keeps_the_catalogs_own_light_and_its_main():
    from ouroboros.gateway.onboarding import _offered_models

    found = {"OUROBOROS_MODEL": SUB_MAIN, "OUROBOROS_MODEL_LIGHT": "claudexor::codex=fixture-mini",
             "OUROBOROS_MODEL_FALLBACKS": "", "OUROBOROS_MODEL_VISION": "claudexor::codex=fixture-eye"}
    current = {"OUROBOROS_MODEL": "", "OUROBOROS_MODEL_LIGHT": "", "OPENAI_API_KEY": "fixture-only"}
    everything = set(_ROLES)
    assert _offered_models(found, current, everything) == found
    assert _offered_models(found, current, set()) == {}  # propose_models: [] compiles the draft as sent


# --- a labelled network id keeps its account; only the local lane drops it ---

LABELLED = "claudexor::codex=gpt-main (local)"


def test_a_labelled_network_id_keeps_its_pin_and_a_local_lane_names_none(monkeypatch):
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, model_role_option, route_binding

    values = {"OUROBOROS_MODEL": LABELLED, "OUROBOROS_MODEL_LIGHT": "", MODEL_ACCOUNTS_KEY: {"main": "studio-01", "light": "studio-02"}}
    monkeypatch.setattr("ouroboros.model_slots.runtime_setting", lambda key, default="": values.get(key, default))
    assert model_role_option(MODEL_ACCOUNTS_KEY, "main", model=LABELLED, use_local=False) == "studio-01"
    assert route_binding(LABELLED, False, "main") == (LABELLED, False, "studio-01")
    assert route_binding("gpt-main", True, "light") == ("gpt-main", True, "")  # this computer's runtime has no account


def test_keep_refuses_a_labelled_network_checker_with_its_reason():
    from ouroboros.remote_recipients import _not_kept

    why = _not_kept({}, {}, LABELLED, "", "unknown", True, local=False)
    assert "ends in “ (local)”" in why and "Settings › Models" in why
    assert "ends in" not in _not_kept({}, {}, "gpt-main", "", "configured", True, local=True)


def test_a_labelled_subscription_main_is_configured_access_unless_main_runs_local():
    """Startup readiness reads Main as a send does: `` (local)`` is part of a network id."""
    from ouroboros.server_runtime import has_remote_provider, has_startup_ready_provider

    assert has_remote_provider({"OUROBOROS_MODEL": LABELLED}) and has_startup_ready_provider({"OUROBOROS_MODEL": LABELLED})
    assert not has_remote_provider({"OUROBOROS_MODEL": LABELLED, "USE_LOCAL_MAIN": True})

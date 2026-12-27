"""GAIA: a launch plans the model its server will serve, over one whole connection, in folders of its own.

Made-up keys and a stand-in for Inspect; no server, dataset or model."""

from __future__ import annotations

import contextlib
import json
import pathlib
import subprocess
from types import SimpleNamespace

import pytest

from devtools.benchmarks.common import run_profile
from devtools.benchmarks.gaia import run_gaia, score_gaia
from ouroboros.config import settings_of_document
from ouroboros.llm_attempt import ConnectionUnavailable
from ouroboros.llm_routing import resolve_target
from ouroboros.provider_models import ALL_PROVIDER_CREDENTIAL_KEYS, model_has_credentials_in_settings
from ouroboros.search_routes import resolve_web_search_route
from ouroboros.server_runtime import apply_runtime_provider_defaults

ROUTED = "openai/gpt-5.5"
GATEWAY = "https://gateway.invalid/v1"
CLOUD_KEY, CLOUD_URL = "CLOUDRU_FOUNDATION_MODELS_API_KEY", "CLOUDRU_FOUNDATION_MODELS_BASE_URL"
CLOUD_DEFAULT = run_gaia.SETTINGS_DEFAULTS[CLOUD_URL]


@pytest.fixture
def launch(tmp_path, monkeypatch):
    """The launcher end to end up to Inspect: ``run(...)`` returns its code, manifest, files and Inspect's environment."""
    real, started = subprocess.run, []
    monkeypatch.setattr("devtools.benchmarks.common.manifests.repo_provenance", lambda _repo: {"head": "synthetic"})
    for key in ALL_PROVIDER_CREDENTIAL_KEYS | {"OPENROUTER_BASE_URL"}:
        monkeypatch.delenv(key, raising=False)
    # The launcher looks for the saved settings beside its checkout; here nothing lies there but this test's file.
    read_text = pathlib.Path.read_text
    saved = run_gaia.REPO.parent / "data" / "settings.json"
    kept: dict = {}
    monkeypatch.setattr(pathlib.Path, "read_text", lambda self, *a, **k: json.dumps(kept) if self == saved
                        else read_text(self, *a, **k))

    @contextlib.contextmanager
    def server(home, _repo, settings_path, *, user_files, **_kwargs):
        started.append(SimpleNamespace(home=home, settings=json.loads(read_text(settings_path)), user_files=user_files,
                                       manifest=json.loads(read_text(home / "run_manifest.json"))))
        yield

    def inspect(argv, *args, **kwargs):
        if "inspect_ai" not in argv:
            return real(argv, *args, **kwargs)
        started[-1].env = kwargs["env"]
        if "--sample-id" in argv:
            sample_id = argv[argv.index("--sample-id") + 1]
            logs = pathlib.Path(argv[argv.index("--log-dir") + 1])
            logs.mkdir()
            (logs / "toy.json").write_text(json.dumps({
                "status": "success", "eval": {"dataset": {"sample_ids": [sample_id]}},
                "samples": [{"id": sample_id, "scores": {"gaia": {"value": "C"}}}],
            }), encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(run_gaia, "own_server", server)
    monkeypatch.setattr(run_gaia.subprocess, "run", inspect)
    monkeypatch.setattr(run_gaia, "_free_port", lambda: 1)

    def run(model: str, *extra: str, env: dict | None = None, file: dict | None = None, template: dict | None = None):
        kept.clear()
        kept.update(file or {})
        for key, value in (env or {}).items():
            monkeypatch.setenv(key, value)
        if template is not None:
            base = tmp_path / "template.json"
            base.write_text(json.dumps(template), encoding="utf-8")
            extra = (*extra, "--settings", str(base))
        out, before = tmp_path / "run", len(started)
        try:
            code = run_gaia.main(["--allow-dirty-seed", "--out-dir", str(out), "--solve-model", model,
                                  "--shared-files-root", str(tmp_path), *extra])
        except SystemExit as exc:
            code = exc.code
        manifest = json.loads(read_text(out / "run_manifest.json"))
        return SimpleNamespace(code=code, manifest=manifest, out=out, home=out / manifest["extra"]["launch"],
                               server=started[-1] if len(started) > before else None)

    return run


# --- One name for the measured model, the one the server serves ---------------------------------- #

@pytest.mark.parametrize("typed, keys, served", [
    ("anthropic::claude-opus-5.5", ["ANTHROPIC_API_KEY"], "anthropic::claude-opus-5-5"),
    ("anthropic/claude-opus-5.5", ["ANTHROPIC_API_KEY"], "anthropic::claude-opus-5-5"),
    (ROUTED, ["OPENAI_API_KEY"], "openai::gpt-5.5"),
    # The server gets the one key its model needs, whatever else this machine holds.
    ("anthropic::claude-opus-5.5", ["ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"], "anthropic::claude-opus-5-5"),
    (ROUTED, ["OPENAI_API_KEY", "OPENROUTER_API_KEY"], ROUTED),
])
def test_the_plan_names_the_model_the_way_its_server_serves_it(launch, typed, keys, served):
    run = launch(typed, "--websearch-backend", "ddgs", env={key: "FAKE" for key in keys})
    # What the product makes of the very file the server is started on.
    serves = apply_runtime_provider_defaults(settings_of_document(dict(run.server.settings)))[0]
    planned = json.loads((run.home / "planned_settings.json").read_text())
    expected = run_profile.expected_values(planned, run.server.env)
    roles = [key for key in run_gaia._GAIA_PINNED_MODEL_KEYS if key in expected]
    assert {"OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_FALLBACKS"} <= {*roles}
    assert {str(serves[key]) for key in roles} == {str(expected[key]) for key in roles} == {served}
    assert run.server.env["GAIA_OUROBOROS_SOLVE_MODEL"] == served
    assert (run.manifest["extra"]["solve_model"], run.manifest["extra"]["solve_model_served_as"]) == (typed, served)
    assert run.manifest["model_slots"]["OUROBOROS_MODEL"] == served
    assert "FAKE" not in json.dumps([planned, run.manifest])


def test_a_dry_run_names_the_served_model_and_writes_no_key(launch):
    run = launch(ROUTED, "--dry-run", env={"OPENAI_API_KEY": "FAKE"})
    assert (run.code, run.server, run.manifest["extra"]["solve_model_served_as"]) == (0, None, "openai::gpt-5.5")
    assert not any("FAKE" in path.read_text() for path in run.out.rglob("*.json"))


@pytest.mark.parametrize("enabled", [False, True])
def test_saved_builtin_choice_precedes_migration_without_importing_named_keys(launch, enabled):
    saved = {"OPENAI_API_KEY": "FAKE-saved", "OUROBOROS_CONNECTIONS": json.dumps([
        {"kind": "openai", "name": "default", "enabled": enabled},
        {"kind": "openrouter", "name": "private", "api_key": "FAKE-unrelated"}])}
    run = launch(ROUTED, file=saved)
    assert run.manifest["extra"]["solve_model_served_as"] == ("openai::gpt-5.5" if enabled else ROUTED)
    assert run.server.settings.get("OPENAI_API_KEY") == ("FAKE-saved" if enabled else None)
    assert "FAKE-unrelated" not in str(run.server.settings)


def test_template_can_disable_a_saved_builtin_for_all_roles(launch):
    off = {"kind": "openai", "name": "default", "enabled": False}
    run = launch(ROUTED, "--websearch-backend", "auto", file={"OPENAI_API_KEY": "FAKE"},
                 template={"OUROBOROS_CONNECTIONS": [off]})
    assert run.server.settings["OUROBOROS_MODEL"] == ROUTED
    assert "OPENAI_API_KEY" not in run.server.settings
    assert run.server.settings["OUROBOROS_CONNECTIONS"] == [off]


@pytest.mark.parametrize("contents", [None, '{"OPENAI_API_KEY":"FAKE"', '["FAKE"]'])
def test_bad_settings_are_a_refusal_before_any_assignment(launch, tmp_path, contents):
    path = tmp_path / "broken.json"
    if contents is not None:
        path.write_text(contents, encoding="utf-8")
    run = launch(ROUTED, "--settings", str(path), "--sample-id", "skipped")
    extra = run.manifest["extra"]
    assert (run.code, run.server, extra["outcome"], extra["refusal"]["stage"]) == (1, None, "refused", "settings_template")
    assert "FAKE" not in str(extra) and not (run.home / "settings.json").exists()
    again = launch(ROUTED, "--sample-id", "answered", env={"OPENROUTER_API_KEY": "FAKE"})
    assert again.code == 0 and score_gaia.summarize(again.out)["raw_accuracy"] == 1


def test_a_killed_launch_already_recorded_what_it_ran_with(launch):
    """A re-run is matched by the models in the manifest, and a killed launch writes nothing afterwards."""
    recorded, again = (launch(ROUTED, env={"OPENROUTER_API_KEY": "FAKE"}).server.manifest for _ in range(2))
    assert recorded["settings_source"] == again["settings_source"] and recorded["extra"]["sample_timeout_sec"] == 7200
    assert recorded["model_slots"]["OUROBOROS_MODEL"] == ROUTED and recorded["available_subagents"]["items"]


# --- A connection goes through whole, or the launch is refused before anything starts ------------ #

@pytest.mark.parametrize("source", ["env", "file"])
@pytest.mark.parametrize("model, key, address, picked", [
    ("openai::toy", "OPENAI_API_KEY", "OPENAI_BASE_URL", GATEWAY),
    ("openai-compatible::toy", "OPENAI_COMPATIBLE_API_KEY", "OPENAI_COMPATIBLE_BASE_URL", GATEWAY),
    (ROUTED, "OPENROUTER_API_KEY", "OPENROUTER_BASE_URL", GATEWAY),
    ("cloudru::toy", CLOUD_KEY, CLOUD_URL, GATEWAY),
    ("gigachat::toy", "GIGACHAT_CREDENTIALS", "GIGACHAT_BASE_URL", GATEWAY),
    ("gigachat::toy", "GIGACHAT_CREDENTIALS", "GIGACHAT_SCOPE", "GIGACHAT_API_CORP"),
    ("gigachat::toy", "GIGACHAT_PASSWORD", "GIGACHAT_USER", "another-user"),
    ("minimax::toy", "MINIMAX_API_KEY", "MINIMAX_REGION", "cn_zh"),
    ("zai::toy", "ZAI_API_KEY", "ZAI_PLAN", "coding"),
])
def test_a_template_key_cannot_lose_a_separate_binding(launch, source, model, key, address, picked):
    run = launch(model, template={key: "FAKE-template", address: " "}, **{source: {address: picked}})
    refusal = run.manifest["extra"]["refusal"]
    assert (run.code, run.server, refusal["stage"]) == (1, None, "connection")
    assert all(name in refusal["reason"] for name in (key, address, "--settings"))
    assert "FAKE" not in json.dumps(run.manifest) and picked not in refusal["reason"]
    assert not (run.home / "settings.json").exists()


def test_a_complete_template_connection_wins_over_two_other_addresses(launch):
    pair = {"OPENAI_API_KEY": "FAKE-template", "OPENAI_BASE_URL": GATEWAY}
    run = launch("openai-compatible::toy", template=pair, env={"OPENAI_BASE_URL": "https://env.invalid"},
                 file={"OPENAI_BASE_URL": "https://saved.invalid", "OPENAI_API_KEY": "FAKE-file"})
    assert run.server.settings.items() >= pair.items()
    assert not pair.keys() & run.server.env.keys()


def test_a_keyless_endpoint_cannot_borrow_a_different_endpoints_key(launch):
    run = launch("openai-compatible::toy", template={"OPENAI_COMPATIBLE_BASE_URL": GATEWAY},
                 file={"OPENAI_COMPATIBLE_BASE_URL": "https://other.invalid", "OPENAI_COMPATIBLE_API_KEY": "FAKE"})
    assert run.server.settings["OPENAI_COMPATIBLE_BASE_URL"] == GATEWAY
    assert not run.server.settings.get("OPENAI_COMPATIBLE_API_KEY")


@pytest.mark.parametrize("flag", ["--vision-model", "--review-models"])
def test_explicit_auxiliary_slash_ids_need_openrouter_even_if_main_can_migrate(launch, flag):
    direct = {"OPENAI_API_KEY": "FAKE"}
    run = launch(ROUTED, flag, "openai/gpt-4o", env=direct)
    assert (run.code, run.server, run.manifest["extra"]["solve_model_served_as"]) == (1, None, "openai::gpt-5.5")
    reason = run.manifest["extra"]["refusal"]["reason"]
    assert flag in reason and "OPENROUTER_API_KEY" in reason and "openai::gpt-4o" in reason
    assert launch(ROUTED, flag, "openai::gpt-4o", env=direct).server
    assert launch("openai::gpt-5.5", flag, "openai/gpt-4o", env={"OPENROUTER_API_KEY": "FAKE-router"}).server


@pytest.mark.parametrize("flag", ["--vision-model", "--review-models"])
def test_explicit_auxiliary_slash_ids_need_a_router_with_several_direct_keys(launch, flag):
    run = launch("openai::toy", flag, "openai/gpt-4o", env={"OPENAI_API_KEY": "FAKE", "ANTHROPIC_API_KEY": "FAKE"},
                 template={"OUROBOROS_MODEL_SAFETY": "anthropic::check"})
    assert run.server is None and flag in run.manifest["extra"]["refusal"]["reason"]


def test_a_named_auxiliary_route_can_use_its_own_openrouter_key(launch):
    row = {"kind": "openrouter", "name": "work", "api_key": "FAKE-row"}
    run = launch("openai::toy", "--vision-model", "openrouter@work::openai/gpt-4o",
                 template={"OUROBOROS_CONNECTIONS": [row], "OPENAI_API_KEY": "FAKE"})
    assert run.server.settings["OUROBOROS_MODEL_VISION"] == "openrouter@work::openai/gpt-4o"


@pytest.mark.parametrize("extra, model", [((), "openai::gpt-5.5"), (("--vision-model", "openai::gpt-4o"), ROUTED),
                                          (("--review-models", "openai::gpt-5.5"), ROUTED)])
def test_an_openai_model_over_a_gateways_key_is_refused_with_the_reason(launch, extra, model):
    env = {"OPENAI_API_KEY": "FAKE", "OPENAI_BASE_URL": GATEWAY, "OPENROUTER_API_KEY": "FAKE-router"}
    run = launch(model, *extra, env=env)
    refusal = run.manifest["extra"]["refusal"]
    assert (run.code, run.server, run.manifest["extra"]["outcome"], refusal["stage"]) == (1, None, "refused", "connection")
    assert "OPENAI_BASE_URL" in refusal["reason"] and "openai-compatible::" in refusal["reason"]
    assert not (run.home / "settings.json").exists() and "FAKE" not in json.dumps(run.manifest)


def test_the_same_gateway_serves_its_own_route_whole(launch):
    env = {"OPENAI_API_KEY": "FAKE", "OPENAI_BASE_URL": GATEWAY}
    settings = launch("openai-compatible::toy", "--websearch-backend", "auto", env=env).server.settings
    assert settings.items() >= env.items()
    assert resolve_target("openai-compatible::toy", settings, require_configured=True)["base_url"] == GATEWAY
    with pytest.raises(ConnectionUnavailable, match="disabled"):
        resolve_target("openai::other", settings, require_configured=True)
    assert "openai" not in {leg["source"] for leg in resolve_web_search_route(settings=settings)["legs"]}


@pytest.mark.parametrize("enabled", [True, False])
def test_a_gateway_keeps_an_explicit_openai_switch_without_lending_it_the_key(launch, enabled):
    switch = {"kind": "openai", "name": "default", "enabled": enabled}
    settings = launch("openai-compatible::toy", template={"OUROBOROS_CONNECTIONS": [switch]},
                      env={"OPENAI_API_KEY": "FAKE-gateway", "OPENAI_BASE_URL": GATEWAY}).server.settings
    assert settings["OUROBOROS_CONNECTIONS"] == [switch]
    assert not model_has_credentials_in_settings("openai::other", settings)
    target = resolve_target("openai-compatible::toy", settings, require_configured=True)
    assert (target["base_url"], target["api_key"]) == (GATEWAY, "FAKE-gateway")


@pytest.mark.parametrize("extra, template", [
    ((), {"OUROBOROS_MODEL_SAFETY": "openai::check"}),
    ((), {"OUROBOROS_MODEL_SAFETY_RECHECK": "openai@default::check"}),
    (("--review-models", "openai-compatible::toy, openai::judge"), {}),
    (("--websearch-backend", "openai"), {}),
    (("--websearch-backend", "auto"), {"OUROBOROS_WEBSEARCH_MODEL": "openai::find"}),
])
def test_gateway_solve_refuses_a_builtin_openai_role_before_launch(launch, extra, template):
    run = launch("openai-compatible::toy", *extra, template=template,
                 file={"OPENAI_API_KEY": "FAKE-gateway", "OPENAI_BASE_URL": GATEWAY})
    assert run.server is None and run.manifest["extra"]["outcome"] == "refused"
    assert "OPENAI_BASE_URL" in run.manifest["extra"]["refusal"]["reason"]
    assert "FAKE" not in str(run.manifest) and GATEWAY not in str(run.manifest)


@pytest.mark.parametrize("named", [True, False])
def test_separate_openai_key_and_gateway_reach_only_their_own_destinations(launch, named):
    direct = "openai@work::check" if named else "openai::check"
    template = {"OUROBOROS_MODEL_SAFETY": direct, "OUROBOROS_WEBSEARCH_MODEL": direct}
    if named:
        template.update(OPENAI_API_KEY="FAKE-gateway", OPENAI_BASE_URL=GATEWAY,
                        OUROBOROS_CONNECTIONS=[{"kind": "openai", "name": "work", "api_key": "FAKE-direct"}])
    else:
        template.update(OPENAI_COMPATIBLE_API_KEY="FAKE-gateway", OPENAI_COMPATIBLE_BASE_URL=GATEWAY,
                        OPENAI_API_KEY="FAKE-direct")
    run = launch("openai-compatible::toy", "--websearch-backend", "openai", template=template)
    settings = apply_runtime_provider_defaults(settings_of_document(run.server.settings))[0]
    for model, url, key in [(direct, "https://api.openai.com/v1", "FAKE-direct"),
                            ("openai-compatible::toy", GATEWAY, "FAKE-gateway")]:
        target = resolve_target(model, settings, require_configured=True)
        assert (target["base_url"], target["api_key"]) == (url, key)
    assert resolve_web_search_route(settings=settings)["legs"][0].get("connection", "") == ("work" if named else "")


def test_a_key_left_out_for_its_address_refuses_the_launch_that_needs_it(launch):
    run = launch("openai::gpt-5.5", env={"OPENAI_API_KEY": "FAKE"}, file={"OPENAI_BASE_URL": GATEWAY})
    assert (run.code, run.server, run.manifest["extra"]["refusal"]["stage"]) == (1, None, "connection")
    assert "OPENAI_API_KEY" in run.manifest["extra"]["refusal"]["reason"]
    # The same conflict in a connection no model uses stops nothing.
    assert launch(ROUTED, env={"OPENROUTER_API_KEY": "FAKE-router"}).server


@pytest.mark.parametrize("source", ["env", "template"])
@pytest.mark.parametrize("choice", [
    {"OUROBOROS_CONNECTIONS": [{"kind": "openai-compatible", "name": "default", "enabled": False}]},
    {"OPENAI_COMPATIBLE_BASE_URL": "https://dedicated.invalid/v1", "OPENAI_COMPATIBLE_API_KEY": "FAKE-dedicated"},
])
def test_hidden_saved_gateway_still_binds_a_separately_supplied_key(launch, source, choice):
    key = {"OPENAI_API_KEY": "FAKE-legacy"}
    saved = {**choice, **key, "OPENAI_BASE_URL": GATEWAY}
    run = launch("openai::toy", file=saved, **{source: key})
    assert (run.code, run.server, run.manifest["extra"]["refusal"]["stage"]) == (1, None, "connection")
    assert "OPENAI_BASE_URL" in run.manifest["extra"]["refusal"]["reason"]
    assert "FAKE" not in str(run.manifest) and GATEWAY not in str(run.manifest)


@pytest.mark.parametrize("dedicated", [False, True])
def test_hidden_saved_address_is_only_binding_evidence(launch, dedicated):
    saved = {"OPENAI_API_KEY": "FAKE-legacy", "OPENAI_BASE_URL": GATEWAY}
    if dedicated:
        saved.update(OPENAI_COMPATIBLE_BASE_URL="https://dedicated.invalid/v1",
                     OPENAI_COMPATIBLE_API_KEY="FAKE-dedicated")
    else:
        saved["OUROBOROS_CONNECTIONS"] = [{"kind": "openai-compatible", "name": "default", "enabled": False}]
    model = "openai-compatible::toy" if dedicated else ROUTED
    run = launch(model, file=saved)
    available, _ = run_gaia._bound_connections({}, (model,), "auto")
    assert not (run_gaia.LEGACY_OPENAI_KEYS & available.keys())
    settings = run.server.settings
    assert not (run_gaia.LEGACY_OPENAI_KEYS & settings.keys())
    if dedicated:
        target = resolve_target("openai-compatible::toy", settings, require_configured=True)
        assert (target["base_url"], target["api_key"]) == ("https://dedicated.invalid/v1", "FAKE-dedicated")
    else:
        assert settings["OUROBOROS_MODEL"] == ROUTED


@pytest.mark.parametrize("env, file, written", [
    # The product's own address, written out: this key was named with it.
    ({CLOUD_KEY: "FAKE-env", CLOUD_URL: CLOUD_DEFAULT}, {CLOUD_KEY: "FAKE-file", CLOUD_URL: GATEWAY},
     {CLOUD_KEY: "FAKE-env", CLOUD_URL: CLOUD_DEFAULT}),
    # A settings file that spells out every default names no address of its own.
    ({CLOUD_KEY: "FAKE-env"}, {CLOUD_KEY: "FAKE-file", CLOUD_URL: CLOUD_DEFAULT}, {CLOUD_KEY: "FAKE-env"}),
    ({CLOUD_URL: CLOUD_DEFAULT}, {CLOUD_KEY: "FAKE-file"}, {CLOUD_KEY: "FAKE-file"}),
    ({CLOUD_URL: GATEWAY}, {CLOUD_KEY: "FAKE-file", CLOUD_URL: CLOUD_DEFAULT}, None),
])
def test_an_address_equal_to_the_products_default_is_still_an_address(launch, env, file, written):
    run = launch("cloudru::toy", env=env, file=file)
    if written is None:
        assert run.server is None and run.manifest["extra"]["refusal"]["stage"] == "connection"
        return
    wanted = {CLOUD_URL: CLOUD_DEFAULT, **written}
    assert {CLOUD_URL: CLOUD_DEFAULT, **{key: run.server.settings[key] for key in (CLOUD_KEY, CLOUD_URL)
                                         if run.server.settings.get(key)}} == wanted


def test_an_option_that_names_no_service_leaves_the_saved_connection_whole(launch):
    run = launch("gigachat::toy", env={"GIGACHAT_VERIFY_SSL_CERTS": "false"}, file={"GIGACHAT_CREDENTIALS": "FAKE-file"})
    assert run.server.settings["GIGACHAT_CREDENTIALS"] == "FAKE-file"
    assert str(run.server.settings["GIGACHAT_VERIFY_SSL_CERTS"]).lower() == "false"


@pytest.mark.parametrize("model, env, option", [
    ("openai::gpt-5.5", {"OPENAI_API_KEY": "FAKE"}, "OPENAI_API_SURFACE"),
    ("gigachat::toy", {"GIGACHAT_CREDENTIALS": "FAKE"}, "GIGACHAT_VERIFY_SSL_CERTS"),
    ("openai-compatible::toy", {"OPENAI_COMPATIBLE_API_KEY": "FAKE", "OPENAI_COMPATIBLE_BASE_URL": GATEWAY},
     "OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED"),
    ("openai-compatible::toy", {"OPENAI_COMPATIBLE_API_KEY": "FAKE", "OPENAI_COMPATIBLE_BASE_URL": GATEWAY},
     "OPENAI_COMPATIBLE_OLLAMA_KEEP_ALIVE")])
def test_an_option_in_the_settings_file_keeps_the_connection_and_wins(launch, model, env, option):
    chosen = {"OPENAI_API_SURFACE": "responses", "GIGACHAT_VERIFY_SSL_CERTS": "false",
              "OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED": "true", "OPENAI_COMPATIBLE_OLLAMA_KEEP_ALIVE": "7m"}[option]
    other = {"OPENAI_API_SURFACE": "chat_completions", "GIGACHAT_VERIFY_SSL_CERTS": "true",
             "OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED": "false", "OPENAI_COMPATIBLE_OLLAMA_KEEP_ALIVE": "1m"}[option]
    defaults = {key: value for key, value in run_gaia.SETTINGS_DEFAULTS.items() if key in run_gaia._PLACES}
    # Beside the option, the addresses a settings file spells out are only the product's defaults.
    for template in ({option: chosen}, {**defaults, option: chosen}):
        for named in (env, {**env, option: other}):
            run = launch(model, env=named, template=template)
            assert run.server.settings.items() >= env.items()
            assert str(run.server.settings[option]).lower() == chosen


def test_an_option_in_the_settings_file_lends_no_address_to_another_key(launch):
    template = {"GIGACHAT_VERIFY_SSL_CERTS": "false", "GIGACHAT_BASE_URL": run_gaia.SETTINGS_DEFAULTS["GIGACHAT_BASE_URL"]}
    env = {"GIGACHAT_CREDENTIALS": "FAKE", "GIGACHAT_BASE_URL": GATEWAY}
    assert launch("gigachat::toy", env=env, template=template).server.settings.items() >= env.items()


def test_a_blank_key_is_no_key(launch):
    web = ("--profile", "quality_openrouter_web")
    run = launch("openai/gpt-5.5", *web, template={"OPENROUTER_API_KEY": "  "})
    assert run.server is None and run.manifest["extra"]["refusal"]["stage"] == "main_web_search_route"


def test_a_named_connection_needs_no_built_in_key(launch):
    row = {"kind": "openrouter", "name": "work", "api_key": "FAKE-row", "enabled": True}
    run = launch("openrouter@work::openai/gpt-5.5", "--profile", "quality_openrouter_web",
                 template={"OUROBOROS_CONNECTIONS": json.dumps([row])})
    assert run.server.settings["OUROBOROS_MODEL"] == "openrouter@work::openai/gpt-5.5"
    assert "FAKE-row" in json.dumps(run.server.settings["OUROBOROS_CONNECTIONS"])
    assert run.manifest["extra"]["websearch_backend"] == run.server.settings["OUROBOROS_WEBSEARCH_BACKEND"]


def test_named_solver_and_ddgs_never_open_saved_settings(launch, monkeypatch, tmp_path):
    saved = run_gaia.REPO.parent / "data" / "settings.json"
    read = pathlib.Path.read_text

    def guarded(path, *args, **kwargs):
        assert path != saved, "named-only launch tried to read flat credentials"
        return read(path, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", guarded)
    model = "openrouter@work::test/model"
    row = {"kind": "openrouter", "name": "work", "api_key": "FAKE-row"}
    template = {"OUROBOROS_CONNECTIONS": [row]}
    rendered = run_gaia._render_run_settings(tmp_path / "base", model, tmp_path, template=template,
                                             websearch_backend="ddgs")
    run = launch(model, "--websearch-backend", "ddgs", template=template, env={"OPENROUTER_API_KEY": "FAKE-unused"})
    for settings in (json.loads(rendered.read_text()), run.server.settings):
        assert settings["OUROBOROS_CONNECTIONS"] == [row]
        assert "OPENROUTER_API_KEY" not in settings


def test_named_search_and_builtin_safety_can_use_their_own_keys(launch):
    row = {"kind": "openai", "name": "work", "api_key": "FAKE-search"}
    run = launch("openai@work::solve", "--websearch-backend", "openai",
                 env={"OPENAI_API_KEY": "FAKE-unneeded", "ANTHROPIC_API_KEY": "FAKE-check"},
                 template={"OUROBOROS_CONNECTIONS": [row], "OUROBOROS_WEBSEARCH_MODEL": "openai@work::find",
                           "OUROBOROS_MODEL_SAFETY_RECHECK": "anthropic@default::check"})
    assert "OPENAI_API_KEY" not in run.server.settings
    assert run.server.settings["ANTHROPIC_API_KEY"] == "FAKE-check"


@pytest.mark.parametrize("kind", ["openai", "openrouter", "anthropic", "deepseek", "openai-compatible"])
def test_named_routes_leave_the_builtin_connection_behind(launch, kind):
    row = {"kind": kind, "name": "work", "api_key": "FAKE-row"}
    if kind == "openai-compatible":
        row["base_url"] = GATEWAY
    key = kind.upper().replace("-", "_") + "_API_KEY"
    env = {key: "FAKE-builtin", "OPENAI_API_KEY": "FAKE-legacy", "OPENAI_BASE_URL": GATEWAY}
    model = f"{kind}@work::test"
    assert run_gaia._credential_keys_for_model(model) == set()
    run = launch(model, env=env, template={"OUROBOROS_CONNECTIONS": json.dumps([row])})
    assert "FAKE-row" in str(run.server.settings["OUROBOROS_CONNECTIONS"])
    assert not env.keys() & run.server.settings.keys()
    assert not env.keys() & run_gaia._sanitized_host_env(model).keys()
    assert "FAKE" not in json.dumps(run.manifest)


@pytest.mark.parametrize("extra", [("--websearch-backend", "openai"), ("--vision-model", "openai@default::image"),
                                   ("--review-models", "openai::review")])
def test_a_separate_role_can_still_choose_the_builtin(launch, extra):
    row = {"kind": "openai", "name": "work", "api_key": "FAKE-row"}
    run = launch("openai@work::solve", *extra, env={"OPENAI_API_KEY": "FAKE-flat"},
                 template={"OUROBOROS_CONNECTIONS": [row]})
    assert run.server.settings["OPENAI_API_KEY"] == "FAKE-flat"


@pytest.mark.parametrize("named", [False, True])
def test_rerun_compares_the_actual_endpoint_and_key_before_any_task(launch, named):
    def start(address, key):
        template = ({"OUROBOROS_CONNECTIONS": [{"kind": "openai-compatible", "name": "work",
                                               "base_url": address, "api_key": key}]} if named else
                    {"OPENAI_COMPATIBLE_BASE_URL": address, "OPENAI_COMPATIBLE_API_KEY": key})
        run = launch("openai-compatible" + ("@work" if named else "") + "::toy", template=template)
        record = run.server.manifest
        assert key not in json.dumps(record) and address not in json.dumps(record)
        assert record["provider_credentials"]["available"] is True
        return {"record": record}

    first = start(GATEWAY, "FAKE-one")
    assert score_gaia._one_run(first, start(GATEWAY, "FAKE-one"), {})
    assert not score_gaia._one_run(first, start(GATEWAY, "FAKE-two"), {})
    assert not score_gaia._one_run(first, start("https://other.invalid", "FAKE-one"), {})


# --- A folder per launch, a named one included ----------------------------------------------------- #

def test_a_reused_user_files_root_shows_a_launch_no_earlier_deliverable(launch, tmp_path):
    root, env = tmp_path / "scratch", {"OPENROUTER_API_KEY": "FAKE"}
    first = launch(ROUTED, "--user-files-root", str(root), env=env).server
    (pathlib.Path(first.env["OUROBOROS_DELIVERABLES_ROOT"]) / "answer.txt").write_text("forty-two")
    again = launch(ROUTED, "--user-files-root", str(root), env=env).server
    for place in ("OUROBOROS_USER_FILES_ROOT", "OUROBOROS_DELIVERABLES_ROOT"):
        folder = pathlib.Path(again.env[place])
        assert root.resolve() in folder.resolve().parents and not list(folder.rglob("answer.txt"))
    assert str(again.user_files) == again.env["OUROBOROS_USER_FILES_ROOT"] != first.env["OUROBOROS_USER_FILES_ROOT"]

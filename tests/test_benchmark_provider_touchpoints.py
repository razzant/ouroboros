"""Benchmark surfaces must recognize every registered direct provider.

Wave-2 scope review (DeepSeek sprint) found three benchmark enumerations that
silently missed DeepSeek (and, in two of them, MiniMax): the CyberGym
settings-authoritative env sweep, ProgramBench's exclusive-direct-provider
mirror, and Terminal-Bench's container network preflight. These regressions pin
the fixes registry-first, so the NEXT provider cannot repeat the class.
"""

import asyncio
import contextlib
import io
import json
import re
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ouroboros.provider_models import (
    DEEPSEEK_BASE_URL,
    PROVIDER_CREDENTIAL_GROUPS,
    resolve_minimax_base_url,
)


def test_authoritative_env_prefixes_cover_every_registered_credential():
    """The settings-authoritative sweep promises to remove "provider/SDK
    families" — so every credential key the runtime registry knows must match
    one of its strip prefixes (or be an explicit exact/keep entry). DeepSeek's
    ambient key survived the sweep because DEEPSEEK_ was missing here."""
    from devtools.benchmarks.common.server_runner import (
        _AUTHORITATIVE_ENV_EXACT,
        _AUTHORITATIVE_ENV_KEEP,
        _AUTHORITATIVE_ENV_PREFIXES,
    )

    for provider, group in PROVIDER_CREDENTIAL_GROUPS.items():
        for key in group:
            covered = (
                key in _AUTHORITATIVE_ENV_KEEP
                or key in _AUTHORITATIVE_ENV_EXACT
                or key.startswith(_AUTHORITATIVE_ENV_PREFIXES)
            )
            assert covered, f"{provider}: ambient {key} would survive the authoritative sweep"


def test_programbench_mirror_recognizes_deepseek_and_minimax(monkeypatch):
    from devtools.benchmarks.programbench.run_programbench_e2e import _active_direct_provider

    for group in PROVIDER_CREDENTIAL_GROUPS.values():
        for key in group:
            monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("OUROBOROS_CONNECTIONS", raising=False)

    assert _active_direct_provider({"DEEPSEEK_API_KEY": "sk-x"}) == "deepseek"
    assert _active_direct_provider({"MINIMAX_API_KEY": "mm-x"}) == "minimax"
    # Two configured direct providers are ambiguous — the OpenRouter-style route.
    assert _active_direct_provider(
        {"DEEPSEEK_API_KEY": "sk-x", "OPENAI_API_KEY": "sk-o"}
    ) == ""


@pytest.mark.parametrize(("settings", "model", "kind"), [
    # A named OpenRouter connection keeps router-style ids beside a flat direct key.
    pytest.param({"DEEPSEEK_API_KEY": "FAKE-ds-flat-000001",
                  "OUROBOROS_CONNECTIONS": [{"kind": "openrouter", "name": "control", "api_key": "FAKE-or-row-000002"}]},
                 "deepseek/test-model", "", id="named-router-beside-direct-key"),
    # A turned-off built-in OpenRouter leaves the one direct key the server respells onto.
    pytest.param({"OPENROUTER_API_KEY": "FAKE-or-flat-000003", "OPENAI_API_KEY": "FAKE-oa-flat-000004",
                  "OUROBOROS_CONNECTIONS": [{"kind": "openrouter", "name": "default", "enabled": False}]},
                 "openai/test-model", "openai", id="router-turned-off"),
    # OpenAI reached only through a named connection: its saved ids stay as written.
    pytest.param({"OPENAI_API_KEY": "FAKE-oa-flat-000005", "OUROBOROS_CONNECTIONS": [
        {"kind": "openai", "name": "default", "enabled": False},
        {"kind": "openai", "name": "work", "api_key": "FAKE-oa-row-000006"}]},
                 "openai/test-model", "", id="named-only-openai"),
    # Every registered direct kind counts, AI/ML API included: two direct kinds are ambiguous.
    pytest.param({"OPENAI_API_KEY": "FAKE-oa-flat-000007", "AIMLAPI_API_KEY": "FAKE-aiml-flat-000008"},
                 "openai/test-model", "", id="aimlapi-beside-openai"),
])
def test_programbench_mirror_respells_exactly_as_the_server(monkeypatch, settings, model, kind):
    """ProgramBench's preflight predicts the id respelling of the server it launches against; it reads
    the server's own decision (``apply_runtime_provider_defaults``), not a hand-kept key list."""
    from devtools.benchmarks.programbench.run_programbench_e2e import _active_direct_provider
    from ouroboros.provider_models import ROUTE_CREDENTIAL_SETTING_KEYS, migrate_model_value
    from ouroboros.server_runtime import apply_runtime_provider_defaults

    for key in ROUTE_CREDENTIAL_SETTING_KEYS:
        monkeypatch.delenv(key, raising=False)
    saved = {**settings, "OUROBOROS_MODEL": model}
    normalized, _changed, _keys = apply_runtime_provider_defaults(dict(saved))
    assert _active_direct_provider(saved) == kind
    assert (migrate_model_value(kind, model) if kind else model) == normalized["OUROBOROS_MODEL"]


@pytest.mark.parametrize(("saved_rows", "env_rows", "main", "reject"), [
    pytest.param([{"kind": "openrouter", "name": "default", "enabled": False}], None,
                 "openai::test/main", False, id="blank-light-shadows-environment"),
    pytest.param([], [{"kind": "openrouter", "name": "control", "api_key": "FAKE-router-row"}],
                 "openai/test-main", False, id="save-empty-list-takes-named-router-from-launch"),
    pytest.param([], [{"kind": "openrouter", "name": "default", "enabled": False}],
                 "openai/test-main", True, id="save-empty-list-takes-launch-disable"),
    pytest.param([{"kind": "openrouter", "name": "default", "enabled": False}],
                 [{"kind": "openrouter", "name": "control", "api_key": "FAKE-router-row"}],
                 "openai/test-main", True, id="nonempty-save-shadows-launch-list"),
])
def test_programbench_preflight_respects_settings_precedence(monkeypatch, tmp_path, saved_rows, env_rows, main, reject):
    from devtools.benchmarks.common.model_slots import single_model_subagents_setting
    from devtools.benchmarks.programbench.run_programbench_e2e import preflight_model_slots
    from ouroboros.provider_models import MODEL_SETTING_KEYS, ROUTE_CREDENTIAL_SETTING_KEYS

    for key in ROUTE_CREDENTIAL_SETTING_KEYS | set(MODEL_SETTING_KEYS):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "openai/ambient-light")
    if env_rows is not None:
        monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps(env_rows))
    direct_only = env_rows is None or reject
    saved = {"OUROBOROS_MODEL": main, "OUROBOROS_MODEL_LIGHT": "", "OUROBOROS_WEBSEARCH_BACKEND": "ddgs",
             "OPENAI_API_KEY": "FAKE-official-key", "OUROBOROS_CONNECTIONS": saved_rows,
             "OUROBOROS_SUBAGENTS": single_model_subagents_setting(main, review_delivery="packet")}
    if direct_only:
        saved["OPENROUTER_API_KEY"] = "FAKE-disabled-router"
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(saved), encoding="utf-8")
    if reject:
        with pytest.raises(SystemExit, match=r"OUROBOROS_MODEL: .*openai::test-main"):
            preflight_model_slots(path, solve_model=main)
    else:
        assert preflight_model_slots(path, solve_model=main) == {"OUROBOROS_MODEL": main}


class _PreflightEnv:
    """Replays the container-side probe script in-process (same harness the
    existing openai preflight test uses)."""

    def __init__(self) -> None:
        self.command = ""

    async def exec(self, *, command, timeout_sec=None, env=None, cwd=None):
        self.command = command
        script = command.split("python3 -I - <<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
        stdout = io.StringIO()
        code = 0
        try:
            with contextlib.redirect_stdout(stdout):
                exec(script, {})
        except SystemExit as exc:
            code = int(exc.code or 0)
        return SimpleNamespace(return_code=code, stdout=stdout.getvalue(), stderr="")


def _run_preflight(tmp_path, monkeypatch, env):
    import devtools.benchmarks.terminal_bench.harbor_installed_agent as tb_agent

    def fake_urlopen(req, timeout=0):
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", hdrs=None, fp=None)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    harness = _PreflightEnv()
    agent = tb_agent.OuroborosTerminalBenchAgent(logs_dir=tmp_path)
    asyncio.run(agent._network_preflight(harness, env))
    report = (tmp_path / "network-preflight.txt").read_text(encoding="utf-8")
    return harness.command, report


def test_terminal_bench_preflight_probes_deepseek(tmp_path, monkeypatch):
    command, report = _run_preflight(tmp_path, monkeypatch, {"DEEPSEEK_API_KEY": "sk-x"})
    assert DEEPSEEK_BASE_URL.rstrip("/") + "/models" in command
    assert "deepseek_preflight_status 401" in report


def test_terminal_bench_preflight_probes_minimax_by_region(tmp_path, monkeypatch):
    command, _report = _run_preflight(
        tmp_path, monkeypatch, {"MINIMAX_API_KEY": "mm-x", "MINIMAX_REGION": "cn_zh"}
    )
    assert resolve_minimax_base_url("cn_zh").rstrip("/") + "/models" in command

    command, report = _run_preflight(tmp_path, monkeypatch, {"MINIMAX_API_KEY": "mm-x"})
    assert resolve_minimax_base_url("").rstrip("/") + "/models" in command
    assert "minimax_preflight_status 401" in report


def test_terminal_bench_container_env_forwards_minimax_region(tmp_path, monkeypatch):
    """The container resolves the MiniMax endpoint from MINIMAX_REGION; without
    the forward, a cn_zh owner silently probes and routes the global host."""
    import devtools.benchmarks.terminal_bench.harbor_installed_agent as tb_agent

    agent = tb_agent.OuroborosTerminalBenchAgent(logs_dir=tmp_path)
    monkeypatch.setattr(agent, "_host_settings", lambda: {})
    monkeypatch.setattr(agent, "_container_secret_injection_allowed", lambda settings: False)
    monkeypatch.setenv("MINIMAX_REGION", "cn_zh")
    env = agent._container_env()
    assert env.get("MINIMAX_REGION") == "cn_zh"


def test_inherited_added_key_rows_never_reach_a_benchmark_task():
    """``OUROBOROS_CONNECTIONS`` carries the added keys' secrets in its rows: a benchmark task's shell
    must not inherit it, while the built-in provider keys the server authenticates from stay."""
    from devtools.benchmarks.common.server_runner import _is_secret_env_key

    assert _is_secret_env_key("OUROBOROS_CONNECTIONS") is True
    assert _is_secret_env_key("OPENROUTER_API_KEY") is False and _is_secret_env_key("OUROBOROS_MODEL") is False


_STRIP_FLAT = "FAKE-runtime-flat-011111"
_STRIP_ROW = {"kind": "aimlapi", "name": "test-lane", "api_key": 'FAKE-runtime-row-02222"я'}
_ROUTER_ROW = {"kind": "openrouter", "name": "control", "api_key": "FAKE-router-row-033333"}
_ROUTER_ROUTE = "openrouter@control::test/model"
_STRIP_ROUTE = "aimlapi@test-lane::test/model"


_UNUSED_ROW = {"kind": "openai", "name": "unused", "api_key": "FAKE-unused-row-012345"}
_WORK_ROW = {"kind": "openai", "name": "work", "api_key": "FAKE-work-row-023456"}
_WORK_SHADOW = {"kind": "openai", "name": "work", "api_key": "FAKE-work-shadow-034567"}
_CONTROL_SHADOW = {"kind": "openrouter", "name": "control", "api_key": "FAKE-control-shadow-090123"}
_ALT_STRIP_ROW = {"kind": "aimlapi", "name": "alt", "api_key": "FAKE-alt-row-045678"}
_DISABLED_OVERRIDE_ROW = {**_UNUSED_ROW, "enabled": False}
# A built-in route's override row: only its enabled choice is the route's; a stray field stays behind.
_BUILTIN_CHOICE = {"kind": "openrouter", "name": "default", "enabled": False, "label": "test",
                   "api_key": "FAKE-stray-default-056789"}
_BUILTIN_CHOICE_ONLY = {"kind": "openrouter", "name": "default", "enabled": False}
# Main and Light on two supported named connections; the other slots stay on the built-in OpenRouter.
_TWO_NAMED = {"OUROBOROS_MODEL": _ROUTER_ROUTE, "OUROBOROS_MODEL_LIGHT": "openai@work::test/light",
              "OUROBOROS_MODEL_FALLBACKS": "aimlapi@alt::test/model"}


def _isolated_slots(main, **extra):
    from ouroboros.provider_models import MODEL_SETTING_KEYS

    return {**dict.fromkeys(MODEL_SETTING_KEYS, main), "OUROBOROS_WEBSEARCH_MODEL": "",
            "OUROBOROS_WEBSEARCH_BACKEND": "ddgs", **extra}


# The saved list turns the built-in OpenRouter connection off (``_BUILTIN_CHOICE``): that choice travels, and
# its flat key, which nothing else reads, stays behind although the other slots name the built-in route.
@pytest.mark.parametrize(("serialized", "slots", "overrides", "credentials", "rows"), [
    pytest.param(  # flat Main, the only named route an AI/ML API fallback: no named row of the saved list travels
        True, {"OUROBOROS_MODEL_FALLBACKS": "aimlapi@alt::test/model,aimlapi::test/flat"}, {},
        set(), [_BUILTIN_CHOICE_ONLY], id="flat-main-named-aimlapi-fallback"),
    # Two chosen supported named connections travel as their exact first rows, beside the built-in choice;
    # their later duplicates, the unnamed row and the AI/ML API row stay behind, in either carrier. The flat
    # OpenAI key serves only the built-in OpenAI connection, which no route uses, so it stays behind too.
    pytest.param(False, _TWO_NAMED, {}, set(),
                 [_ROUTER_ROW, _WORK_ROW, _BUILTIN_CHOICE_ONLY], id="two-named-connections-list"),
    pytest.param(True, _TWO_NAMED, {}, set(),
                 [_ROUTER_ROW, _WORK_ROW, _BUILTIN_CHOICE_ONLY], id="two-named-connections-string"),
    pytest.param(  # a full override keeps even its disabled rows verbatim for supported providers
        True, {}, {"OUROBOROS_CONNECTIONS": json.dumps([_DISABLED_OVERRIDE_ROW, _ALT_STRIP_ROW]),
                   "OPENAI_API_KEY": "FAKE-override-flat-067890", "AIMLAPI_API_KEY": "FAKE-override-strip-078901"},
        {"OPENROUTER_API_KEY", "OPENAI_API_KEY"}, [_DISABLED_OVERRIDE_ROW], id="intentional-override"),
])
def test_isolated_settings_carry_only_the_connections_the_declared_routes_select(
        serialized, slots, overrides, credentials, rows):
    from devtools.benchmarks.common.server_runner import build_isolated_settings
    from ouroboros.provider_models import CONNECTIONS_KEY, ROUTE_CREDENTIAL_SETTING_KEYS

    saved_rows = [_UNUSED_ROW, _ROUTER_ROW, _WORK_ROW, _ALT_STRIP_ROW, _CONTROL_SHADOW, _BUILTIN_CHOICE, _WORK_SHADOW]
    live = {
        "OPENROUTER_API_KEY": "FAKE-router-flat-044444", "OPENAI_API_KEY": "FAKE-openai-flat-089012",
        "OPENAI_BASE_URL": "https://openai.invalid/v1", "AIMLAPI_API_KEY": _STRIP_FLAT,
        CONNECTIONS_KEY: json.dumps(saved_rows) if serialized else list(saved_rows),
    }
    before = json.dumps(live, sort_keys=True)
    out = build_isolated_settings(live, **_isolated_slots("openrouter::test/main", **slots), **overrides)

    assert {key for key in out if key in ROUTE_CREDENTIAL_SETTING_KEYS} == credentials | {CONNECTIONS_KEY}
    projected = out[CONNECTIONS_KEY]
    assert isinstance(projected, str) is serialized
    assert (json.loads(projected) if serialized else projected) == rows
    if "OPENAI_API_KEY" in credentials:  # the deliberate flat choice wins over the derived one
        assert out["OPENAI_API_KEY"] == overrides.get("OPENAI_API_KEY", live["OPENAI_API_KEY"])
    # No value of an unselected row or of an AI/ML API credential reaches the document in any form.
    granted = json.dumps(rows)
    text = json.dumps(out, ensure_ascii=False)
    for value in (_STRIP_FLAT, _ALT_STRIP_ROW["api_key"], _BUILTIN_CHOICE["api_key"], _WORK_SHADOW["api_key"],
                  _CONTROL_SHADOW["api_key"], _UNUSED_ROW["api_key"], _WORK_ROW["api_key"], _ROUTER_ROW["api_key"],
                  "FAKE-override-strip-078901"):
        assert (value in text) == (value in granted), value
    assert json.dumps(live, sort_keys=True) == before


_OPENAI_OFF = {"kind": "openai", "name": "default", "enabled": False}
_LEGACY_ALIAS = "https://legacy.invalid/v1"


def _legacy_server(settings_path):
    """An env-first ``IsolatedServer`` (the default, as CL-Bench's host engine runs it) reading ``settings_path``."""
    return SimpleNamespace(
        clone=Path("isolated/clone"), data_root=Path("isolated/data"), settings_path=settings_path,
        host="127.0.0.1", port=18001, host_service_port=18002, settings_authoritative_env=False,
    )


@pytest.mark.parametrize(("light", "overrides", "flat", "rows"), [
    # Only a named OpenAI connection, search on ddgs: the flat key serves no route; the owner's off choice travels.
    pytest.param("openai@work::test/light", {}, set(), [_OPENAI_OFF, _WORK_ROW], id="named-only"),
    # A route on the built-in connection the owner turned off: refused there, so its key is not sourced either.
    pytest.param("openai::test/light", {}, set(), [_OPENAI_OFF], id="declared-off-built-in"),
    # An explicit flat override is kept as given; it does not turn the built-in connection back on.
    pytest.param("openai@work::test/light", {"OPENAI_API_KEY": "FAKE-override-flat-067890"},
                 {"OPENAI_API_KEY"}, [_OPENAI_OFF, _WORK_ROW], id="flat-override"),
    # No remote slot at all keeps the documented fallback, every connection that is on, under the same choice.
    pytest.param("test model (local)", {}, set(), [_OPENAI_OFF], id="no-declared-slot"),
])
def test_isolated_flat_keys_serve_built_in_routes_and_never_undo_an_off_choice(
        monkeypatch, tmp_path, light, overrides, flat, rows):
    """A built-in connection reads its kind's flat keys, a named one its own row: a flat key is granted
    only for a built-in connection a route of the run takes and the owner left on. Its off choice travels
    whatever was granted, and the env-first server's inherited environment loses the key as well."""
    from devtools.benchmarks.common import server_runner
    from ouroboros.provider_connections import configured_connections
    from ouroboros.provider_models import CONNECTIONS_KEY

    live = {"OPENROUTER_API_KEY": "FAKE-router-flat-044444", "OPENAI_API_KEY": "FAKE-openai-flat-089012",
            "OPENAI_API_SURFACE": "responses", CONNECTIONS_KEY: [_UNUSED_ROW, _OPENAI_OFF, _WORK_ROW]}
    main = "test model (local)" if light.endswith("(local)") else "openrouter::test/main"
    out = server_runner.build_isolated_settings(
        live, **_isolated_slots(main, OUROBOROS_MODEL_LIGHT=light), **overrides)
    assert out["OPENROUTER_API_KEY"] == live["OPENROUTER_API_KEY"]  # the built-in OpenRouter stays on
    assert {key for key in out if key.startswith("OPENAI_")} == flat
    if flat:
        assert out["OPENAI_API_KEY"] == overrides["OPENAI_API_KEY"]
    assert out[CONNECTIONS_KEY] == rows
    (tmp_path / "settings.json").write_text(json.dumps(out), encoding="utf-8")
    monkeypatch.setattr(server_runner, "os", SimpleNamespace(environ={"OPENAI_API_KEY": "FAKE-ambient-flat-078901"}))
    env = server_runner.IsolatedServer._env(_legacy_server(tmp_path / "settings.json"))
    assert "OPENAI_API_KEY" not in env
    served = {name for kind, name in configured_connections({**env, **out}) if kind == "openai"}
    assert served == ({"work"} if _WORK_ROW in rows else set())


@pytest.mark.parametrize(("light", "live", "ambient", "kept"), [
    # An env-first driver's built-in route still reads the key its settings file leaves empty.
    pytest.param("openai::test/light", {}, {"OPENAI_API_KEY": "FAKE-ambient-flat-078901"}, {"OPENAI_API_KEY"},
                 id="built-in-route"),
    # The compatible lane reads the legacy OpenAI pair while no dedicated endpoint replaces it ...
    pytest.param("openai-compatible::test/light", {},
                 {"OPENAI_API_KEY": "FAKE-ambient-flat-078901", "OPENAI_BASE_URL": "https://legacy.invalid/v1"},
                 {"OPENAI_API_KEY", "OPENAI_BASE_URL"}, id="compatible-legacy-pair"),
    # ... but not beside a dedicated endpoint, which replaces that pair.
    pytest.param("openai-compatible::test/light", {"OPENAI_COMPATIBLE_BASE_URL": "https://dedicated.invalid/v1"},
                 {"OPENAI_API_KEY": "FAKE-ambient-flat-078901", "OPENAI_BASE_URL": "https://legacy.invalid/v1"},
                 set(), id="compatible-dedicated-endpoint"),
    # A slot the file leaves out is read from the environment, and so is the key of its built-in route.
    pytest.param(None, {}, {"OUROBOROS_MODEL_LIGHT": "anthropic::test/light"}, {"ANTHROPIC_API_KEY"},
                 id="slot-from-the-environment"),
])
def test_legacy_env_keeps_only_the_flat_keys_the_written_routes_read(monkeypatch, tmp_path, light, live, ambient, kept):
    from devtools.benchmarks.common import server_runner
    from ouroboros.provider_models import ALL_PROVIDER_CREDENTIAL_KEYS

    out = server_runner.build_isolated_settings(
        live, **_isolated_slots("openrouter::test/main", OUROBOROS_MODEL_LIGHT=light or ""))
    if light is None:
        out.pop("OUROBOROS_MODEL_LIGHT", None)
    (tmp_path / "settings.json").write_text(json.dumps(out), encoding="utf-8")
    monkeypatch.setattr(server_runner, "os", SimpleNamespace(environ={
        **ambient, "OPENROUTER_API_KEY": "FAKE-ambient-router-089012", "ANTHROPIC_API_KEY": "FAKE-ambient-other-090123"}))
    env = server_runner.IsolatedServer._env(_legacy_server(tmp_path / "settings.json"))
    assert {key for key in env if key in ALL_PROVIDER_CREDENTIAL_KEYS} == kept | {"OPENROUTER_API_KEY"}


@pytest.mark.parametrize("projection", ["settings", "environment"])
@pytest.mark.parametrize(("legacy", "light", "official_leg"), [
    pytest.param(True, "", False, id="unselected-legacy-pair-stays-behind"),
    pytest.param(True, "openai-compatible::test/light", False, id="selected-legacy-pair-stays-together"),
    pytest.param(False, "", True, id="official-key-keeps-its-search-leg"),
])
def test_auto_search_never_unbinds_legacy_pair(monkeypatch, tmp_path, projection, legacy, light, official_leg):
    from devtools.benchmarks.common import server_runner
    from ouroboros.search_routes import resolve_web_search_route

    slots = _isolated_slots("openrouter::test/main", OUROBOROS_MODEL_LIGHT=light, OUROBOROS_WEBSEARCH_BACKEND="auto")
    creds = {"OPENAI_API_KEY": "FAKE-openai-key", "OPENROUTER_API_KEY": "FAKE-router-key"}
    if legacy:
        creds["OPENAI_BASE_URL"] = "https://legacy.invalid/v1"
    if projection == "environment":
        path = tmp_path / "settings.json"
        path.write_text(json.dumps(slots), encoding="utf-8")
        monkeypatch.setattr(server_runner, "os", SimpleNamespace(environ=creds))
        projected = server_runner.IsolatedServer._env(_legacy_server(path))
    else:
        projected = server_runner.build_isolated_settings(creds, **slots)
    keep_legacy = legacy and bool(light)
    assert projected.get("OPENAI_API_KEY") == (creds["OPENAI_API_KEY"] if keep_legacy or official_leg else None)
    assert projected.get("OPENAI_BASE_URL") == (creds["OPENAI_BASE_URL"] if keep_legacy else None)
    sources = {leg["source"] for leg in resolve_web_search_route(settings={**slots, **projected})["legs"]}
    assert "openrouter" in sources
    assert ("openai" in sources) is official_leg


def test_legacy_address_survives_environment_projection_if_key_is_already_saved(monkeypatch, tmp_path):
    from devtools.benchmarks.common import server_runner
    from ouroboros.search_routes import resolve_web_search_route

    path = tmp_path / "settings.json"
    saved = {"OUROBOROS_MODEL": "openrouter::test/main", "OPENAI_API_KEY": "FAKE-already-saved"}
    path.write_text(json.dumps(saved), encoding="utf-8")
    alias = "https://legacy.invalid/v1"
    monkeypatch.setattr(server_runner, "os", SimpleNamespace(environ={"OPENAI_BASE_URL": alias}))
    env = server_runner.IsolatedServer._env(_legacy_server(path))
    assert env["OPENAI_BASE_URL"] == alias
    assert "openai" not in {leg["source"] for leg in resolve_web_search_route(settings={**env, **saved})["legs"]}


def test_explicit_legacy_pair_keeps_its_key_and_address():
    from devtools.benchmarks.common.server_runner import build_isolated_settings

    explicit = {"OPENAI_API_KEY": "FAKE-explicit", "OPENAI_BASE_URL": "https://explicit.invalid/v1"}
    live = {"OPENAI_API_KEY": "FAKE-other", "OPENAI_BASE_URL": "https://other.invalid/v1"}
    slots = _isolated_slots("openai-compatible::test/main")
    out = build_isolated_settings(live, **slots, **explicit)
    assert {key: out[key] for key in explicit} == explicit
    out = build_isolated_settings(live, **slots, OPENAI_BASE_URL=explicit["OPENAI_BASE_URL"])
    assert "OPENAI_API_KEY" not in out
    out = build_isolated_settings(live, **_isolated_slots("openai::test/main"), OPENAI_BASE_URL="")
    assert "OPENAI_API_KEY" not in out


@pytest.mark.parametrize(("saved", "overrides", "launch", "official_leg"), [
    # The unselected saved address stays behind without turning its launch key into an official key.
    pytest.param({"OPENAI_BASE_URL": _LEGACY_ALIAS}, {}, {"OPENAI_API_KEY": "FAKE-launch-key"},
                 False, id="saved-address-launch-key"),
    pytest.param({"OPENAI_API_KEY": "FAKE-saved-key", "OPENAI_BASE_URL": _LEGACY_ALIAS}, {},
                 {"OPENAI_API_KEY": "FAKE-launch-key"}, False, id="saved-pair-launch-key"),
    # A key with no address anywhere keeps official search, and a deliberate key override stays official too.
    pytest.param({}, {}, {"OPENAI_API_KEY": "FAKE-launch-key"}, True, id="official-launch-key"),
    pytest.param({"OPENAI_BASE_URL": _LEGACY_ALIAS}, {"OPENAI_API_KEY": "FAKE-override-key"}, {},
                 True, id="override-key"),
])
def test_withheld_legacy_address_does_not_make_launch_key_official(
        monkeypatch, tmp_path, saved, overrides, launch, official_leg):
    from devtools.benchmarks.common import server_runner
    from ouroboros.config import settings_of_document
    from ouroboros.search_routes import resolve_web_search_route
    from ouroboros.settings_integrity import settings_read_environ

    slots = _isolated_slots("openrouter::test/main", OUROBOROS_WEBSEARCH_BACKEND="auto")
    out = server_runner.build_isolated_settings({**saved, "OPENROUTER_API_KEY": "FAKE-router-key"}, **slots, **overrides)
    assert out.get("OPENAI_API_KEY") == overrides.get("OPENAI_API_KEY")
    assert _LEGACY_ALIAS not in json.dumps(out) and "OPENAI_BASE_URL" not in out
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(out), encoding="utf-8")
    monkeypatch.setattr(server_runner, "os", SimpleNamespace(environ=launch))
    env = server_runner.IsolatedServer._env(_legacy_server(path))
    assert ("OPENAI_API_KEY" in env) is bool(launch and official_leg)
    with settings_read_environ(env):
        effective = settings_of_document(out)
    sources = {leg["source"] for leg in resolve_web_search_route(settings=effective)["legs"]}
    assert ("openai" in sources) is official_leg


_DEDICATED = "https://dedicated.invalid/v1"
_COMPATIBLE_LIGHT = "openai-compatible::test/light"
_OFFICIAL_LIGHT = "openai::test/light"


# Only a file-selected compatible route grants the saved legacy endpoint. A late Light may not revive
# a withheld endpoint, including a legacy endpoint shadowed by a withheld dedicated one.
@pytest.mark.parametrize(("selected", "extra", "light", "launch_address", "kept"), [
    pytest.param(False, {}, _OFFICIAL_LIGHT, "", False, id="late-official"),
    pytest.param(False, {}, _COMPATIBLE_LIGHT, "", False, id="late-compatible-incomplete"),
    pytest.param(False, {}, _COMPATIBLE_LIGHT, _LEGACY_ALIAS, False, id="late-pair-withheld"),
    pytest.param(False, {"OPENAI_COMPATIBLE_BASE_URL": _DEDICATED}, _OFFICIAL_LIGHT, "", False,
                 id="shadowed-official"),
    pytest.param(False, {"OPENAI_COMPATIBLE_BASE_URL": _DEDICATED}, _COMPATIBLE_LIGHT, "", False,
                 id="shadowed-compatible"),
    pytest.param(False, {"OPENAI_COMPATIBLE_BASE_URL": _DEDICATED}, _COMPATIBLE_LIGHT, _LEGACY_ALIAS, False,
                 id="shadowed-launch-pair"),
    pytest.param(False, {"OPENAI_BASE_URL": ""}, _OFFICIAL_LIGHT, "", True, id="explicit-blank-address"),
    pytest.param(True, {}, _COMPATIBLE_LIGHT, "", True, id="selected-address-launch-key"),
    pytest.param(True, {}, _COMPATIBLE_LIGHT, _LEGACY_ALIAS, True, id="selected-same-launch-pair"),
    pytest.param(True, {}, _COMPATIBLE_LIGHT, "https://launch.invalid/v1", False, id="selected-foreign-launch-pair"),
])
def test_launch_legacy_key_never_reaches_a_shadowed_or_foreign_endpoint(
        monkeypatch, tmp_path, selected, extra, light, launch_address, kept):
    from devtools.benchmarks.common import server_runner
    from ouroboros.config import settings_of_document
    from ouroboros.provider_models import compatible_endpoint
    from ouroboros.settings_integrity import settings_read_environ

    live = {"OPENROUTER_API_KEY": "FAKE-router-key", "OPENAI_BASE_URL": _LEGACY_ALIAS}
    overrides = extra if "OPENAI_BASE_URL" in extra else {}
    if not overrides:
        live.update(extra)
    slots = _isolated_slots("openrouter::test/main", OUROBOROS_MODEL_LIGHT=light if selected else "")
    out = server_runner.build_isolated_settings(live, **slots, **overrides)
    if not selected:
        out.pop("OUROBOROS_MODEL_LIGHT")
    assert "OPENAI_API_KEY" not in out and _DEDICATED not in json.dumps(out)
    assert out.get("OPENAI_BASE_URL") == (_LEGACY_ALIAS if selected else overrides.get("OPENAI_BASE_URL"))
    launch_key = "FAKE-launch-key"
    launch = {"OUROBOROS_MODEL_LIGHT": light, "OPENAI_API_KEY": launch_key}
    if launch_address:
        launch["OPENAI_BASE_URL"] = launch_address
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(out), encoding="utf-8")
    monkeypatch.setattr(server_runner, "os", SimpleNamespace(environ=launch))
    env = server_runner.IsolatedServer._env(_legacy_server(path))
    assert ("OPENAI_API_KEY" in env) is kept
    with settings_read_environ(env):
        effective = settings_of_document(out)
    assert compatible_endpoint(effective.__getitem__) == (
        launch_key if kept else "", _LEGACY_ALIAS if selected else "",
    )


@pytest.mark.parametrize("fallback", ["OUROBOROS_MODEL_FALLBACK", "OUROBOROS_MODEL_FALLBACKS"])
@pytest.mark.parametrize("prefix", ["OPENAI_COMPATIBLE_", "OPENAI_"])
@pytest.mark.parametrize(("saved_key", "saved_url", "launch_url", "expected_key"), [
    pytest.param(None, _LEGACY_ALIAS, "https://launch.invalid/v1", "", id="absent-key-conflicting-pair"),
    pytest.param("", _LEGACY_ALIAS, "https://launch.invalid/v1", "", id="blank-key-conflicting-pair"),
    pytest.param("***", _LEGACY_ALIAS, "https://launch.invalid/v1", "", id="masked-key-conflicting-pair"),
    pytest.param(None, _LEGACY_ALIAS, _LEGACY_ALIAS, "FAKE-launch-key", id="same-address"),
    pytest.param("***", _LEGACY_ALIAS, "", "FAKE-launch-key", id="launch-key-without-another-address"),
    pytest.param("FAKE-saved-key", _LEGACY_ALIAS, "https://launch.invalid/v1", "FAKE-saved-key", id="saved-pair-wins"),
    pytest.param(None, _LEGACY_ALIAS, _LEGACY_ALIAS + "/", "FAKE-launch-key", id="launch-trailing-slash"),
    pytest.param(None, _LEGACY_ALIAS + "/", _LEGACY_ALIAS, "FAKE-launch-key", id="saved-trailing-slash"),
    pytest.param(None, "https://legacy.invalid", "https://legacy.invalid/", "FAKE-launch-key", id="root-path-slash"),
    # After SDK URL parsing, appending one slash to the input can still change the request path.
    pytest.param(None, _LEGACY_ALIAS + "//.", _LEGACY_ALIAS + "//./", "", id="launch-slash-after-dot-segment"),
    pytest.param(None, _LEGACY_ALIAS + "//./", _LEGACY_ALIAS + "//.", "", id="saved-slash-after-dot-segment"),
    pytest.param(None, _LEGACY_ALIAS, "https://legacy.invalid/other/v1/", "", id="other-path-same-host"),
    pytest.param(None, _LEGACY_ALIAS + "/", _LEGACY_ALIAS + "//", "", id="extra-trailing-slash"),
    pytest.param(None, _LEGACY_ALIAS + "?", _LEGACY_ALIAS + "?/", "", id="query"),
    pytest.param(None, _LEGACY_ALIAS + "#", _LEGACY_ALIAS + "#/", "", id="fragment"),
    pytest.param(None, "https:///v1", "https:///v1/", "", id="missing-host"),
    pytest.param(None, "https://legacy.invalid:65536/v1", "https://legacy.invalid:65536/v1/", "", id="invalid-port"),
])
def test_isolated_fallback_never_borrows_a_key_from_another_address(
        monkeypatch, tmp_path, fallback, prefix, saved_key, saved_url, launch_url, expected_key):
    from devtools.benchmarks.common import server_runner
    from ouroboros.config import settings_of_document
    from ouroboros.provider_models import compatible_endpoint
    from ouroboros.settings_integrity import settings_read_environ

    key, address = f"{prefix}API_KEY", f"{prefix}BASE_URL"
    saved = {"OUROBOROS_MODEL": "openrouter::test/main", "OUROBOROS_WEBSEARCH_BACKEND": "ddgs",
             fallback: "openai-compatible::test/fallback", address: saved_url}
    if saved_key is not None:
        saved[key] = saved_key
    out = server_runner.build_isolated_settings(saved)
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(out), encoding="utf-8")
    monkeypatch.setattr(server_runner, "os", SimpleNamespace(environ={key: "FAKE-launch-key", address: launch_url}))
    env = server_runner.IsolatedServer._env(_legacy_server(path))
    if not expected_key:
        assert key not in env
    with settings_read_environ(env):
        effective = settings_of_document(out)
    assert effective["OUROBOROS_MODEL_FALLBACKS"] == "openai-compatible::test/fallback"
    assert compatible_endpoint(effective.__getitem__) == (expected_key, saved_url)


@pytest.mark.parametrize(("fields", "fallback"), [
    pytest.param({"OUROBOROS_MODEL_FALLBACK": "anthropic::test/fallback"}, "anthropic::test/fallback",
                 id="legacy-spelling"),
    pytest.param({"OUROBOROS_MODEL_FALLBACKS": "anthropic::test/fallback"}, "anthropic::test/fallback",
                 id="current-spelling"),
    pytest.param({"OUROBOROS_MODEL_FALLBACK": "anthropic::test/fallback", "OUROBOROS_MODEL_FALLBACKS": ""}, "",
                 id="saved-blank-wins"),
])
def test_legacy_fallback_spelling_is_declared_as_the_runtime_reads_it(monkeypatch, tmp_path, fields, fallback):
    from devtools.benchmarks.common import server_runner
    from devtools.benchmarks.common.model_slots import single_model_subagents_setting
    from devtools.benchmarks.common.secrets import declared_settings_view
    from devtools.benchmarks.programbench.run_programbench_e2e import preflight_model_slots
    from ouroboros.provider_models import MODEL_SETTING_KEYS, ROUTE_CREDENTIAL_SETTING_KEYS

    for key in ROUTE_CREDENTIAL_SETTING_KEYS | set(MODEL_SETTING_KEYS):
        monkeypatch.delenv(key, raising=False)
    main = "openrouter::test/main"
    slots = {key: value for key, value in _isolated_slots(main).items()
             if not key.startswith("OUROBOROS_MODEL_FALLBACK")}
    saved = {**slots, "OPENROUTER_API_KEY": "FAKE-router-key",
             "OUROBOROS_SUBAGENTS": single_model_subagents_setting(main, review_delivery="packet"), **fields}
    launch = {"ANTHROPIC_API_KEY": "FAKE-launch-anthropic"}
    declared = bool(fallback)
    assert declared_settings_view(saved, launch).get("OUROBOROS_MODEL_FALLBACKS") == fallback
    # Membership follows the slot rename only: a factory roster the raw read may mint for a document whose
    # review lanes are blank and whose catalog is absent is a default, never a declaration of that document.
    monkeypatch.delenv("OUROBOROS_SUBAGENTS", raising=False)
    unauthored = {key: value for key, value in saved.items() if key != "OUROBOROS_SUBAGENTS"}
    assert "OUROBOROS_SUBAGENTS" not in declared_settings_view({**unauthored, "OUROBOROS_REVIEWER_SLOTS": ""}, launch)
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(saved), encoding="utf-8")
    monkeypatch.setattr(server_runner, "os", SimpleNamespace(environ=launch))
    assert ("ANTHROPIC_API_KEY" in server_runner.IsolatedServer._env(_legacy_server(path))) is declared
    assert preflight_model_slots(path, solve_model=main).get("OUROBOROS_MODEL_FALLBACKS", "") == fallback
    # Seeding reads the slots the same way: the legacy spelling becomes the slot, never a stale grant.
    out = server_runner.build_isolated_settings({**saved, "ANTHROPIC_API_KEY": "FAKE-saved-anthropic"}, **slots)
    assert "OUROBOROS_MODEL_FALLBACK" not in out and out["OUROBOROS_MODEL_FALLBACKS"] == fallback
    assert ("ANTHROPIC_API_KEY" in out) is declared


@pytest.mark.parametrize(("role", "saved", "keep"), [
    pytest.param("LIGHT", "", False, id="saved-blank-light"),
    pytest.param("LIGHT", None, True, id="absent-light"),
    pytest.param("SAFETY", None, False, id="ambient-safety-is-disk-only"),
    pytest.param("SAFETY", "openai::test/service", True, id="saved-nonblank-safety"),
])
def test_legacy_env_respects_model_role_authorship(monkeypatch, tmp_path, role, saved, keep):
    from devtools.benchmarks.common import server_runner
    from ouroboros.provider_models import CONNECTIONS_KEY

    slot = f"OUROBOROS_MODEL_{role}"
    slots = {"OUROBOROS_MODEL": "openai@work::test/main", "OUROBOROS_WEBSEARCH_BACKEND": "ddgs",
             "OUROBOROS_MODEL_LIGHT": ""}
    if saved is None:
        slots.pop(slot, None)
    else:
        slots[slot] = saved
    out = server_runner.build_isolated_settings({CONNECTIONS_KEY: [_WORK_ROW]}, **slots)
    settings_path = tmp_path / "settings.json"
    settings_path.write_text(json.dumps(out), encoding="utf-8")
    monkeypatch.setattr(server_runner, "os", SimpleNamespace(environ={
        slot: "openai::test/service", "OPENAI_API_KEY": "FAKE-ambient-flat-078901"}))

    assert "OPENAI_API_KEY" not in out  # no automatic key was copied to disk
    env = server_runner.IsolatedServer._env(_legacy_server(settings_path))
    assert ("OPENAI_API_KEY" in env) is keep


_MAIN_ROW = {"kind": "openrouter", "name": "main", "api_key": "FAKE-main-row-0123456"}
_JUDGE_ROW = {"kind": "anthropic", "name": "judge", "api_key": "FAKE-judge-row-0234567"}
_ACTOR_ROW = {"kind": "deepseek", "name": "actor", "api_key": "FAKE-actor-row-0345678"}
_RETIRED_ROW = {"kind": "zai", "name": "retired", "api_key": "FAKE-retired-row-0456789"}


def _api_roster(*, enabled):
    """Named reviewer and actor, a switched-off row, and a flat provider selected only by the roster."""
    rows = [("judge", "anthropic@judge::test/judge", {"review_eligible": True}),
            ("actor", "deepseek@actor::test/actor", {}),
            ("retired", "zai@retired::test/retired", {"enabled": False}),
            ("flat", "minimax::test/actor", {})]
    return json.dumps({"enabled": enabled, "items": [
        {"subagent_id": row_id, "recommended_use": "test", "route": {"kind": "api_model", "target_id": target}, **extra}
        for row_id, target, extra in rows]})


@pytest.mark.parametrize(("roster_on", "mode", "delegating"), [
    pytest.param(True, None, True, id="delegation-on"),
    pytest.param(False, None, False, id="roster-switched-off"),
    pytest.param(True, "off", False, id="subagents-mode-off"),
])
@pytest.mark.parametrize(("main", "fallbacks", "named"), [
    pytest.param("openrouter@main::test/main", "openrouter::test/main", True, id="named-main"),
    pytest.param("openrouter::test/main", "openrouter::test/main", False, id="flat-main"),
    pytest.param("openrouter::test/main", _STRIP_ROUTE, False, id="strip-only-fallback-not-a-grant"),
])
def test_isolated_rows_follow_the_runnable_roster(roster_on, mode, delegating, main, fallbacks, named):
    """A roster can select named rows only within a declared connection grant, even when its marked
    reviewer still seats the automatic review pool with delegation off. It cannot add a new flat kind."""
    from devtools.benchmarks.common.secrets import credential_fingerprint, isolated_credential_grants
    from devtools.benchmarks.common.server_runner import build_isolated_settings
    from ouroboros.provider_models import CONNECTIONS_KEY

    saved = [_UNUSED_ROW, _MAIN_ROW, _JUDGE_ROW, _RETIRED_ROW, _ACTOR_ROW, _STRIP_ROW]
    live = {"OPENROUTER_API_KEY": "FAKE-router-flat-044444", CONNECTIONS_KEY: json.dumps(saved),
            "OUROBOROS_SUBAGENTS": _api_roster(enabled=roster_on), "MINIMAX_API_KEY": "FAKE-extra-flat-0567890",
            "MINIMAX_REGION": "cn_zh", "AIMLAPI_API_KEY": _STRIP_FLAT}
    out = build_isolated_settings(live, **_isolated_slots("openrouter::test/main", OUROBOROS_MODEL=main,
                                                        OUROBOROS_MODEL_FALLBACKS=fallbacks),
                                  **({"OUROBOROS_SUBAGENTS_MODE": mode} if mode else {}))
    rows = [_MAIN_ROW, _JUDGE_ROW, *([_ACTOR_ROW] if delegating else [])] if named else []
    assert out.get(CONNECTIONS_KEY) == (json.dumps(rows, ensure_ascii=False) if named else None)
    assert out["OPENROUTER_API_KEY"] == live["OPENROUTER_API_KEY"]  # the other slots' built-in route
    assert not {"ANTHROPIC_API_KEY", "DEEPSEEK_API_KEY", "ZAI_API_KEY", "MINIMAX_API_KEY",
                "MINIMAX_REGION", "AIMLAPI_API_KEY"} & out.keys()
    # The record names each carried connection and fingerprints its fields; no value appears in it.
    disclosure = isolated_credential_grants(out)["granted_connections"]
    assert disclosure == [{"connection": f"{row['kind']}@{row['name']}", "enabled": True, "fields": {
        "api_key": {"present": True, "fingerprint": credential_fingerprint(row["api_key"])}}} for row in rows]
    assert not [row for row in saved if row["api_key"] in json.dumps(disclosure)]


@pytest.mark.parametrize("leave_light_absent", [False, True], ids=["authored-blank", "absent-default"])
def test_named_main_and_judge_do_not_make_blank_slots_grant_flat_keys(monkeypatch, tmp_path, leave_light_absent):
    from devtools.benchmarks.common import server_runner
    from ouroboros.provider_models import CONNECTIONS_KEY, ROUTE_CREDENTIAL_SETTING_KEYS

    slots = _isolated_slots("", OUROBOROS_MODEL="openrouter@main::test/main",
                            OUROBOROS_WEBSEARCH_MODEL="openai::inactive-under-ddgs")
    if leave_light_absent:
        slots.pop("OUROBOROS_MODEL_LIGHT")
    flat = {"OPENROUTER_API_KEY": "FAKE-unrelated-flat", "MINIMAX_API_KEY": "FAKE-roster-only",
            "OPENAI_API_KEY": "FAKE-search-only"}
    live = {**flat, CONNECTIONS_KEY: [_MAIN_ROW, _ACTOR_ROW, _JUDGE_ROW, _RETIRED_ROW],
            "OUROBOROS_SUBAGENTS": _api_roster(enabled=True)}
    expected = {"OPENROUTER_API_KEY"} if leave_light_absent else set()

    out = server_runner.build_isolated_settings(live, **slots)
    assert out[CONNECTIONS_KEY] == [_MAIN_ROW, _ACTOR_ROW, _JUDGE_ROW]
    assert set(flat) & out.keys() == expected
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({key: val for key, val in out.items() if key not in flat}), encoding="utf-8")
    monkeypatch.setattr(server_runner, "os", SimpleNamespace(environ=flat))
    env = server_runner.IsolatedServer._env(_legacy_server(path))
    assert ROUTE_CREDENTIAL_SETTING_KEYS & env.keys() == expected


def test_authored_blanks_do_not_activate_fail_open_for_subscription_main():
    from devtools.benchmarks.common.server_runner import build_isolated_settings
    from ouroboros.provider_models import provider_credential_plan

    slots = _isolated_slots("", OUROBOROS_MODEL="claudexor::codex=test")
    assert not provider_credential_plan(slots)["fail_open"]
    out = build_isolated_settings({"OPENAI_API_KEY": "FAKE-unrelated-key"}, **slots)
    assert "OPENAI_API_KEY" not in out


@pytest.mark.parametrize("enabled", [False, "off"])
def test_disabled_roster_connection_keeps_the_refusal_without_its_secret(enabled):
    from devtools.benchmarks.common.server_runner import build_isolated_settings
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.provider_connections import connection_values
    from ouroboros.provider_models import CONNECTIONS_KEY, parse_model_route

    disabled = {"kind": "anthropic", "name": "judge", "enabled": enabled}
    live = {CONNECTIONS_KEY: [_MAIN_ROW, {**_JUDGE_ROW, **disabled}, _JUDGE_ROW],
            "OUROBOROS_SUBAGENTS": _api_roster(enabled=False)}
    out = build_isolated_settings(live, **_isolated_slots("openrouter@main::test/main"))

    assert out[CONNECTIONS_KEY] == [_MAIN_ROW, disabled]  # a later enabled duplicate does not become first
    with pytest.raises(ConnectionUnavailable) as refused:
        connection_values(parse_model_route("anthropic@judge::test/judge"), out.get, out[CONNECTIONS_KEY])
    assert refused.value.reason == "disabled"


def test_live_secret_env_leaves_keys_of_built_in_connections_turned_off(monkeypatch, tmp_path):
    """CL-Bench's child takes the provider keys from the environment first, else from the live settings
    file, but not a key that file keeps only for a built-in connection it turned off."""
    from devtools.benchmarks.common.secrets import SECRET_KEYS, load_secret_env

    for key in SECRET_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "FAKE-exported-0567890")  # an export stays the operator's choice
    path = tmp_path / "settings.json"
    saved = {"OPENROUTER_API_KEY": "FAKE-router-flat-044444", "OPENAI_API_KEY": "FAKE-openai-flat-089012",
             "DEEPSEEK_API_KEY": "FAKE-deepseek-flat-012340",
             "OUROBOROS_CONNECTIONS": [_OPENAI_OFF, {"kind": "deepseek", "name": "default", "enabled": False}]}
    path.write_text(json.dumps(saved), encoding="utf-8")
    assert load_secret_env(path) == {"OPENROUTER_API_KEY": saved["OPENROUTER_API_KEY"],
                                     "ANTHROPIC_API_KEY": "FAKE-exported-0567890"}
    # The compatible lane's legacy pair still reads the OpenAI key, whatever the OpenAI connection's choice.
    path.write_text(json.dumps({**saved, "OPENAI_BASE_URL": "https://legacy.invalid/v1"}), encoding="utf-8")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    projected = load_secret_env(path)
    assert projected["OPENAI_API_KEY"] == saved["OPENAI_API_KEY"]
    assert projected["OPENAI_BASE_URL"] == "https://legacy.invalid/v1"
    monkeypatch.setenv("OPENAI_BASE_URL", "https://different.invalid/v1")
    assert "OPENAI_API_KEY" not in load_secret_env(path)


def test_isolated_no_remote_routes_keep_legacy_grants_but_never_aimlapi():
    from devtools.benchmarks.common.server_runner import build_isolated_settings
    from ouroboros.provider_models import MODEL_SETTING_KEYS, provider_credential_plan

    overrides = {key: "test model (local)" for key in MODEL_SETTING_KEYS}
    overrides["OUROBOROS_WEBSEARCH_BACKEND"] = "ddgs"
    assert provider_credential_plan(overrides)["fail_open"]
    out = build_isolated_settings({"AIMLAPI_API_KEY": _STRIP_FLAT, "OPENAI_API_KEY": "FAKE-openai-066666"},
                                  **overrides)
    assert out["OPENAI_API_KEY"] == "FAKE-openai-066666"
    assert "AIMLAPI_API_KEY" not in out


def test_isolated_legacy_env_drops_aimlapi_and_keeps_authorized_flat_keys(monkeypatch):
    from devtools.benchmarks.common import server_runner

    monkeypatch.setattr(server_runner, "os", SimpleNamespace(environ={
        "AIMLAPI_API_KEY": _STRIP_FLAT,
        "OUROBOROS_CONNECTIONS": json.dumps([_STRIP_ROW, _ROUTER_ROW]),
        "OPENROUTER_API_KEY": "FAKE-router-flat-044444",
    }))
    server = SimpleNamespace(
        clone=Path("isolated/clone"), data_root=Path("isolated/data"),
        settings_path=Path("isolated/settings.json"), host="127.0.0.1",
        port=18001, host_service_port=18002, settings_authoritative_env=False,
    )
    env = server_runner.IsolatedServer._env(server)
    assert env["OPENROUTER_API_KEY"] == "FAKE-router-flat-044444"
    assert "AIMLAPI_API_KEY" not in env and "OUROBOROS_CONNECTIONS" not in env


def test_gaia_projects_only_supported_credentials_from_template_and_host(monkeypatch):
    from devtools.benchmarks.gaia import run_gaia

    template = {
        "AIMLAPI_API_KEY": _STRIP_FLAT,
        "OUROBOROS_CONNECTIONS": json.dumps([_STRIP_ROW, _ROUTER_ROW]),
    }
    router_key = "FAKE-router-flat-044444"
    ambient = {**template, "OPENROUTER_API_KEY": router_key}
    monkeypatch.setattr(run_gaia, "os", SimpleNamespace(environ=ambient))
    reads = []

    def resolve_synthetic(needed):
        reads.append(needed)
        return {key: ambient[key] for key in needed if key in ambient}

    monkeypatch.setattr(run_gaia, "_resolve_provider_keys", resolve_synthetic)
    write = Mock()
    monkeypatch.setattr(run_gaia, "write_private_settings", write)
    base = SimpleNamespace(read_text=lambda **_: json.dumps(template))
    out_path = run_gaia._render_run_settings(
        base, _ROUTER_ROUTE, Path("isolated"), vision_model="aimlapi::test/flat",
        review_models=_STRIP_ROUTE, websearch_backend="ddgs",
    )
    written_path, written = write.call_args.args
    assert written_path == out_path
    # Only the named connection is in use: no flat key is needed, even of the same provider.
    assert reads == [set()]
    assert "OPENROUTER_API_KEY" not in written
    assert written["OUROBOROS_MODEL"] == _ROUTER_ROUTE
    assert "AIMLAPI_API_KEY" not in written
    assert json.loads(written["OUROBOROS_CONNECTIONS"]) == [_ROUTER_ROW]
    assert run_gaia._sanitized_host_env(
        _STRIP_ROUTE, "aimlapi::test/flat", websearch_backend="ddgs",
    ) == {}
    assert run_gaia._sanitized_host_env(
        _ROUTER_ROUTE, _STRIP_ROUTE, websearch_backend="ddgs",
    ) == {}
    # This projection must also handle a supplied template with serialized rows,
    # independently of the normal render path having cleaned the settings already.
    env = run_gaia._settings_env(base, _ROUTER_ROUTE, Path("isolated"), main_port=18001)
    assert "OUROBOROS_CONNECTIONS" not in env and "AIMLAPI_API_KEY" not in env
    assert env["OUROBOROS_MODEL"] == _ROUTER_ROUTE


@pytest.mark.parametrize("backend", ["auto", "openai"])
@pytest.mark.parametrize("bindings", ["saved-address", "launch-address", "official", "compatible"])
def test_gaia_search_does_not_unbind_a_legacy_key(monkeypatch, tmp_path, backend, bindings):
    from devtools.benchmarks.gaia import run_gaia
    from ouroboros.search_routes import resolve_web_search_route

    key, alias = "FAKE-openai-key", "https://legacy.invalid/v1"
    # The saved settings and the environment. A key goes out only with the address its own source names.
    disk, env = {
        "saved-address": ({"OPENAI_BASE_URL": alias}, {"OPENAI_API_KEY": key}),
        "launch-address": ({"OPENAI_API_KEY": key}, {"OPENAI_BASE_URL": alias}),
        "official": ({"OPENAI_API_KEY": key}, {}),
        "compatible": ({}, {"OPENAI_API_KEY": key, "OPENAI_BASE_URL": alias}),
    }[bindings]
    env.update(OPENROUTER_API_KEY="FAKE-route-key", AIMLAPI_API_KEY=_STRIP_FLAT)
    monkeypatch.setattr(run_gaia, "os", SimpleNamespace(environ=env))
    (tmp_path / "repo").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "settings.json").write_text(json.dumps(disk), encoding="utf-8")
    monkeypatch.setattr(run_gaia, "REPO", tmp_path / "repo")
    template = tmp_path / "base.json"
    template.write_text("{}", encoding="utf-8")
    solve = "openai-compatible::test/main" if bindings == "compatible" else "openrouter::test/main"
    path = run_gaia._render_run_settings(template, solve, tmp_path, websearch_backend=backend,
                                        review_models=_STRIP_ROUTE)
    settings = json.loads(path.read_text(encoding="utf-8"))
    launch = {**run_gaia._sanitized_host_env(solve, _STRIP_ROUTE, websearch_backend=backend, legacy_from_settings=True),
              **run_gaia._settings_env(path, solve, tmp_path, main_port=18001)}
    assert "OPENAI_API_KEY" not in launch and "OPENAI_BASE_URL" not in launch
    assert "AIMLAPI_API_KEY" not in launch and "AIMLAPI_API_KEY" not in settings
    assert settings.get("OPENAI_API_KEY") == (key if bindings in {"official", "compatible"} else None)
    assert settings.get("OPENAI_BASE_URL") == (alias if bindings == "compatible" else None)
    sources = {leg["source"] for leg in resolve_web_search_route(settings={**launch, **settings})["legs"]}
    assert ("openai" in sources) is (bindings == "official")


@pytest.mark.parametrize(("serialized_rows", "short"), [(False, False), (True, False), (False, True)])
def test_submission_scrub_clears_settings_and_copies_of_named_provider_values(
        tmp_path, monkeypatch, capsys, serialized_rows, short):
    from devtools.benchmarks.common.server_runner import _settings_json_bytes
    from devtools.benchmarks.terminal_bench import scrub_submission_secrets as scrub

    source_key = "FAKE-source-row-055555"
    source = tmp_path / "source.json"
    source.write_text(json.dumps({
        "OUROBOROS_CONNECTIONS": [{**_STRIP_ROW, "api_key": source_key}],
    }), encoding="utf-8")
    root = tmp_path / "job"
    settings = root / "ouroboros-data" / "settings.json"
    settings.parent.mkdir(parents=True)
    embedded_key = "x9Q7" if short else _STRIP_ROW["api_key"]
    giga_row = {"kind": "gigachat", "name": "test-giga", "user": "test-user", "credentials": "FAKE-giga-row-077777"}
    rows = [{**_STRIP_ROW, "api_key": embedded_key}, _ROUTER_ROW, giga_row]
    # Only the embedded copy supplies these values; the separately supplied source does not.
    flat_secrets = {
        "AIMLAPI_API_KEY": _STRIP_FLAT,
        "OPENROUTER_API_KEY": 'FAKE-flat-router-044444"é',
        "GIGACHAT_CREDENTIALS": "FAKE-giga-flat-088888",
        "GITHUB_TOKEN": "FAKE-flat-github-099999",
        "OUROBOROS_NETWORK_PASSWORD": "FAKE-flat-network-066666",
        "TELEGRAM_BOT_TOKEN": "FAKE-flat-telegram-011000",
    }
    public_settings = {"OUROBOROS_MODEL": _ROUTER_ROUTE, "GIGACHAT_SCOPE": "test-scope"}
    # Saved as the isolated settings writer saves it, rows in the carrier the builder keeps.
    settings.write_bytes(_settings_json_bytes({
        **flat_secrets,
        **public_settings,
        "OUROBOROS_CONNECTIONS": json.dumps(rows, ensure_ascii=False) if serialized_rows else rows,
    }))
    values = [*flat_secrets.values(), embedded_key, _ROUTER_ROW["api_key"], giga_row["credentials"], source_key]
    trace = root / "trace.json"
    trace.write_text(json.dumps({"events": [*values, public_settings["GIGACHAT_SCOPE"], giga_row["user"]]}),
                     encoding="utf-8")
    # The saved document echoed into an agent's JSON trajectory encodes every value once more: twice in all, and
    # three times for a row kept in a JSON string, where a quote or a non-ASCII character takes a form that no
    # shallower needle matches.
    echo = root / "agent" / "trajectory.json"
    echo.parent.mkdir()
    echo.write_text(json.dumps({"tool_output": settings.read_text(encoding="utf-8")}), encoding="utf-8")
    before = (settings.read_bytes(), trace.read_bytes(), echo.read_bytes())
    monkeypatch.setattr(scrub.sys, "argv", ["scrub", "--root", str(root), "--secrets-from", str(source)])

    result = scrub.main()
    if short:
        assert result == 2
        assert (settings.read_bytes(), trace.read_bytes(), echo.read_bytes()) == before
        err = capsys.readouterr().err
        assert "OUROBOROS_CONNECTIONS:AIMLAPI_API_KEY" in err and embedded_key not in err
        assert "remove the field and every copy of its value" in err  # blanking alone leaves the echoes unverified
        return
    assert result == 0
    blanked_rows = [{**_STRIP_ROW, "api_key": ""}, {**_ROUTER_ROW, "api_key": ""}, {**giga_row, "credentials": ""}]
    exported = json.loads(settings.read_text(encoding="utf-8"))
    exported_rows = exported["OUROBOROS_CONNECTIONS"]
    assert (json.loads(exported_rows) if serialized_rows else exported_rows) == blanked_rows
    assert all(exported[key] == "" for key in flat_secrets)
    assert {key: exported[key] for key in public_settings} == public_settings
    events = json.loads(trace.read_text(encoding="utf-8"))["events"]
    # A swept value is exactly one marker; a prefix check would also pass a marker followed by a remainder.
    marker = re.compile(r"<REDACTED:[^<>]+>")
    assert all(marker.fullmatch(event) for event in events[:len(values)])
    assert events[len(values):] == [public_settings["GIGACHAT_SCOPE"], giga_row["user"]]
    assert json.loads(source.read_text(encoding="utf-8"))["OUROBOROS_CONNECTIONS"][0]["api_key"] == source_key
    # Decoded back level by level, the echo still parses, each credential field is exactly one marker and no longer
    # holds the written value, and every other field is as written: the verify pass shares the sweep's needles, so
    # only this read is independent.
    echoed = json.loads(json.loads(echo.read_text(encoding="utf-8"))["tool_output"])
    assert echoed.keys() == {*flat_secrets, *public_settings, "OUROBOROS_CONNECTIONS"}
    for key, value in flat_secrets.items():
        assert marker.fullmatch(echoed[key]) and value not in echoed[key], key
    assert {key: echoed[key] for key in public_settings} == public_settings
    echoed_rows = echoed["OUROBOROS_CONNECTIONS"]
    echoed_rows = json.loads(echoed_rows) if serialized_rows else echoed_rows
    secret_fields = {"api_key", "credentials"}
    assert [{**row, **dict.fromkeys(row.keys() & secret_fields, "")} for row in echoed_rows] == blanked_rows
    for row, written in zip(echoed_rows, rows, strict=True):
        for field in row.keys() & secret_fields:
            assert marker.fullmatch(row[field]) and written[field] not in row[field], (row["name"], field)

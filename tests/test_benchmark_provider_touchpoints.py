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

    assert _active_direct_provider({"DEEPSEEK_API_KEY": "sk-x"}) == "deepseek"
    assert _active_direct_provider({"MINIMAX_API_KEY": "mm-x"}) == "minimax"
    # Two configured direct providers are ambiguous — the OpenRouter-style route.
    assert _active_direct_provider(
        {"DEEPSEEK_API_KEY": "sk-x", "OPENAI_API_KEY": "sk-o"}
    ) == ""


class _PreflightEnv:
    """Replays the container-side probe script in-process (same harness the
    existing openai preflight test uses)."""

    def __init__(self) -> None:
        self.command = ""

    async def exec(self, *, command, timeout_sec=None, env=None, cwd=None):
        self.command = command
        script = command.split("python3 - <<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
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


@pytest.mark.parametrize("explicit_connections", [False, True])
def test_isolated_settings_keep_known_routes_but_never_grant_aimlapi(explicit_connections):
    from devtools.benchmarks.common.server_runner import build_isolated_settings

    settings = {
        "AIMLAPI_API_KEY": _STRIP_FLAT,
        "OPENROUTER_API_KEY": "FAKE-router-flat-044444",
        "OUROBOROS_CONNECTIONS": [_STRIP_ROW, _ROUTER_ROW],
    }
    overrides = {"OUROBOROS_CONNECTIONS": json.dumps(settings["OUROBOROS_CONNECTIONS"]),
                 "AIMLAPI_API_KEY": _STRIP_FLAT} if explicit_connections else {}
    out = build_isolated_settings(
        settings, OUROBOROS_MODEL=_ROUTER_ROUTE,
        OUROBOROS_MODEL_FALLBACKS=f"{_STRIP_ROUTE},aimlapi::test/flat", **overrides,
    )
    rows = out["OUROBOROS_CONNECTIONS"]
    assert (json.loads(rows) if explicit_connections else rows) == [_ROUTER_ROW]
    assert out["OPENROUTER_API_KEY"] == settings["OPENROUTER_API_KEY"]
    assert out["OUROBOROS_MODEL"] == _ROUTER_ROUTE
    assert "AIMLAPI_API_KEY" not in out
    assert settings["OUROBOROS_CONNECTIONS"] == [_STRIP_ROW, _ROUTER_ROW]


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
    monkeypatch.setattr(run_gaia, "write_json", write)
    base = SimpleNamespace(read_text=lambda **_: json.dumps(template))
    out_path = run_gaia._render_run_settings(
        base, _ROUTER_ROUTE, Path("isolated"), vision_model="aimlapi::test/flat",
        review_models=_STRIP_ROUTE, websearch_backend="ddgs",
    )
    written_path, written = write.call_args.args
    assert written_path == out_path
    assert reads == [{"OPENROUTER_API_KEY"}]
    assert written["OPENROUTER_API_KEY"] == router_key
    assert written["OUROBOROS_MODEL"] == _ROUTER_ROUTE
    assert "AIMLAPI_API_KEY" not in written
    assert json.loads(written["OUROBOROS_CONNECTIONS"]) == [_ROUTER_ROW]
    assert run_gaia._sanitized_host_env(
        _STRIP_ROUTE, "aimlapi::test/flat", websearch_backend="ddgs",
    ) == {}
    assert run_gaia._sanitized_host_env(
        _ROUTER_ROUTE, _STRIP_ROUTE, websearch_backend="ddgs",
    ) == {"OPENROUTER_API_KEY": router_key}
    # This projection must also handle a supplied template with serialized rows,
    # independently of the normal render path having cleaned the settings already.
    env = run_gaia._settings_env(base, _ROUTER_ROUTE, Path("isolated"), main_port=18001)
    assert "OUROBOROS_CONNECTIONS" not in env and "AIMLAPI_API_KEY" not in env
    assert env["OUROBOROS_MODEL"] == _ROUTER_ROUTE


@pytest.mark.parametrize(("serialized_rows", "short"), [(False, False), (True, False), (False, True)])
def test_submission_scrub_clears_settings_and_copies_of_named_provider_values(tmp_path, monkeypatch, serialized_rows, short):
    from devtools.benchmarks.terminal_bench import scrub_submission_secrets as scrub

    source_key = "FAKE-source-row-055555"
    source = tmp_path / "source.json"
    source.write_text(json.dumps({
        "OUROBOROS_CONNECTIONS": [{**_STRIP_ROW, "api_key": source_key}],
    }), encoding="utf-8")
    root = tmp_path / "job"
    settings = root / "ouroboros-data" / "settings.json"
    settings.parent.mkdir(parents=True)
    embedded_key = "short" if short else _STRIP_ROW["api_key"]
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
    settings.write_text(json.dumps({
        **flat_secrets,
        **public_settings,
        "OUROBOROS_CONNECTIONS": json.dumps(rows) if serialized_rows else rows,
    }), encoding="utf-8")
    values = [*flat_secrets.values(), embedded_key, _ROUTER_ROW["api_key"], giga_row["credentials"], source_key]
    trace = root / "trace.json"
    trace.write_text(json.dumps({"events": [*values, public_settings["GIGACHAT_SCOPE"], giga_row["user"]]}),
                     encoding="utf-8")
    before = (settings.read_bytes(), trace.read_bytes())
    monkeypatch.setattr(scrub.sys, "argv", ["scrub", "--root", str(root), "--secrets-from", str(source)])

    result = scrub.main()
    if short:
        assert result == 2
        assert (settings.read_bytes(), trace.read_bytes()) == before
        return
    assert result == 0
    exported = json.loads(settings.read_text())
    exported_rows = exported["OUROBOROS_CONNECTIONS"]
    assert (json.loads(exported_rows) if serialized_rows else exported_rows) == [
        {**_STRIP_ROW, "api_key": ""}, {**_ROUTER_ROW, "api_key": ""}, {**giga_row, "credentials": ""},
    ]
    assert all(exported[key] == "" for key in flat_secrets)
    assert {key: exported[key] for key in public_settings} == public_settings
    events = json.loads(trace.read_text())["events"]
    assert all(value.startswith("<REDACTED:") for value in events[:len(values)])
    assert events[len(values):] == [public_settings["GIGACHAT_SCOPE"], giga_row["user"]]
    assert json.loads(source.read_text())["OUROBOROS_CONNECTIONS"][0]["api_key"] == source_key

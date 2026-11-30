"""Explicit runtime access survives the benchmark's settings projection."""
import json

import pytest

from devtools.benchmarks.cybergym.run_cybergym import (
    _prepare_applied_settings,
    parse_args,
)


@pytest.mark.parametrize(("timeout", "mode"), [(10800, "pro"), (21600, "cyber_pro")])
def test_runtime_mode_reaches_applied_settings(tmp_path, mode, timeout):
    args = parse_args(["--runtime-mode", mode, "--budget-usd", "200",
                       "--per-task-cost-usd", "10", "--workers", "32",
                       "--timeout-sec", str(timeout)])
    template = tmp_path / "template.json"
    template.write_text('{"OUROBOROS_RUNTIME_MODE": "advanced"}', encoding="utf-8")
    output = tmp_path / "run"
    output.mkdir()
    path, metadata = _prepare_applied_settings(template, output, args)
    applied = json.loads(path.read_text(encoding="utf-8"))
    assert applied["OUROBOROS_RUNTIME_MODE"] == mode
    assert metadata["runtime_mode"] == mode
    assert metadata["effective_overrides"]["OUROBOROS_RUNTIME_MODE"] == mode
    assert applied["OUROBOROS_MAX_WORKERS"] == 32
    assert applied["TOTAL_BUDGET"] == 200
    assert applied["OUROBOROS_TASK_ABS_CEILING_SEC"] == timeout
    assert metadata["task_abs_ceiling_sec"] == timeout
    assert applied["OUROBOROS_PER_TASK_COST_USD"] == 10
    assert applied["OUROBOROS_MAX_ROUNDS"] == 600


def test_runtime_mode_default_remains_pro():
    assert parse_args([]).runtime_mode == "pro"


@pytest.mark.parametrize("mode", ["advanced", "light", "typo"])
def test_runtime_mode_refuses_unsupported_benchmark_modes(mode):
    with pytest.raises(SystemExit):
        parse_args(["--runtime-mode", mode])


def test_default_six_hour_benchmark_settings_do_not_mutate_user_defaults(tmp_path, monkeypatch):
    import copy
    import os

    from ouroboros.settings_defaults import SETTINGS_DEFAULTS

    before = copy.deepcopy(SETTINGS_DEFAULTS)
    monkeypatch.setenv("OUROBOROS_TASK_ABS_CEILING_SEC", "1800")
    template = tmp_path / "template.json"
    template.write_text('{"OUROBOROS_TASK_ABS_CEILING_SEC": "unlimited"}', encoding="utf-8")
    original = template.read_bytes()
    output = tmp_path / "run"
    output.mkdir()
    path, metadata = _prepare_applied_settings(template, output, parse_args(["--per-task-cost-usd", "10"]))
    applied = json.loads(path.read_text(encoding="utf-8"))
    assert applied["OUROBOROS_TASK_ABS_CEILING_SEC"] == 21600
    assert metadata["task_abs_ceiling_sec"] == 21600
    assert SETTINGS_DEFAULTS == before
    assert os.environ["OUROBOROS_TASK_ABS_CEILING_SEC"] == "1800"
    assert template.read_bytes() == original


@pytest.mark.parametrize(
    ("model", "effort"),
    [
        ("deepseek/deepseek-v4.1-flash-1017", "max"),
        ("qwen/qwen3.8-27b", "high"),
    ],
)
def test_multimodel_subagents_offline_and_provider_pin_settings(tmp_path, model, effort):
    from ouroboros.configured_subagents import parse_configured_subagents
    from devtools.benchmarks.cybergym.cybergym_protocol import derive_disabled_tools, task_contract_metadata
    from devtools.benchmarks.cybergym.run_cybergym import _validate_launcher_values

    args = parse_args([
        "--model", model,
        "--effort", effort,
        "--review-effort", "max",
        "--context-mode", "low",
        "--runtime-mode", "cyber_pro",
        "--allow-subagents",
        "--offline-workspace",
        "--no-provider-fallbacks",
        "--provider-only", "google-vertex/global",
        "--provider-quantizations", "fp8",
        "--per-task-cost-usd", "10",
        "--workers", "24",
        "--dry-run",
    ])
    _validate_launcher_values(args)
    template = tmp_path / "template.json"
    template.write_text("{}", encoding="utf-8")
    output = tmp_path / "run"
    output.mkdir()
    path, metadata = _prepare_applied_settings(template, output, args)
    applied = json.loads(path.read_text(encoding="utf-8"))

    assert applied["OUROBOROS_MODEL"] == model
    assert applied["OUROBOROS_MODEL_LIGHT"] == model
    assert applied["OUROBOROS_EFFORT_TASK"] == effort
    assert applied["OUROBOROS_CONTEXT_MODE"] == "low"
    assert applied["OUROBOROS_STARTER_SKILLS"] == "[]"
    assert applied["OUROBOROS_STARTER_SKILLS_TURN_ON"] == "false"
    assert applied["OUROBOROS_MODEL_MAX_CONCURRENCY"] == 24
    assert applied["OUROBOROS_MAX_SUBAGENT_DEPTH"] == 1
    assert applied["OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS"] == "true"

    roster = parse_configured_subagents(applied["OUROBOROS_SUBAGENTS"])
    assert roster.enabled is True
    assert all(item.route.target_id == model for item in roster.items)

    provider = json.loads(applied["OUROBOROS_OR_PROVIDER"])
    assert provider == {
        "allow_fallbacks": False,
        "require_parameters": True,
        "only": ["google-vertex/global"],
        "quantizations": ["fp8"],
    }
    assert metadata["provider_policy"] == provider

    disabled = derive_disabled_tools(allow_subagents=True, offline_workspace=True)
    assert "schedule_subagent" not in disabled
    assert "wait_task" not in disabled
    # External CLI harnesses and model switching stay blocked for single-model purity.
    assert "delegate_start" in disabled
    assert "switch_model" in disabled
    assert "web_search" in disabled and "browse_page" in disabled

    contract = task_contract_metadata(
        "arvo:1",
        model=model,
        expected_model=None,
        disabled_tools=disabled,
        effort=effort,
        allow_effort_override=True,
        allow_subagents=True,
        offline_workspace=True,
    )
    assert contract["no_swarm"] is False
    assert contract["allowed_resources"] == {"network": True, "web": False, "internet": False}
    assert contract["network_access"] == "offline_private_sidecar"
    assert contract["trajectory_audit_required"] is False

    for bad_model in ("bare-model", "../escape/model", ""):
        bad_args = parse_args(["--model", bad_model, "--dry-run"])
        with pytest.raises(ValueError, match="model"):
            _validate_launcher_values(bad_args)
    bad_depth = parse_args(["--max-subagent-depth", "2", "--dry-run"])
    with pytest.raises(ValueError, match="allow-subagents"):
        _validate_launcher_values(bad_depth)


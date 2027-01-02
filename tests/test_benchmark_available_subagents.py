"""Fixed-model benchmark profiles use the canonical Available-subagents wire."""

from __future__ import annotations

import json
import pathlib
import shlex
import sys
import types

import pytest

from devtools.benchmarks.common.manifests import MODEL_SLOT_KEYS, model_slot_snapshot
from devtools.benchmarks.common.model_slots import (
    BENCHMARK_SUBAGENT_ID,
    CLEANROOM_REVIEW_DELIVERY,
    InvalidBenchmarkRoster,
    configured_subagents_snapshot,
    container_subagents_setting,
    declared_review_delivery,
    disabled_subagents_setting,
    fixed_model_actor_snapshot,
    fixed_model_roster_mismatches,
    host_pool_session_targets,
    pin_single_model,
    review_pool_projection,
    runtime_actor_snapshot,
    single_model_slot_snapshot,
    single_model_subagents_setting,
)
from devtools.benchmarks.common.server_runner import (
    STALE_INHERITED_ENV_KEYS,
    build_isolated_settings,
)
from devtools.benchmarks.common import run_profile
from ouroboros.configured_subagents import (
    REVIEW_DELIVERY_NATIVE as DEFAULT_DELIVERY,
    parse_configured_subagents,
    serialize_configured_subagents,
)
from ouroboros.provider_models import provider_for_model, review_model_uses_local
from ouroboros.reviewer_slot_config import review_pool_rows, review_pool_slots
from tests.review_pool_rosters import pool_roster, pool_seat, set_review_pool
from tests.test_cybergym_benchmark import RETIRED_REVIEW_KEYS

REVIEWER_SLOTS_ENV = "OUROBOROS_REVIEWER_SLOTS"  # the lane-era panel key: inert bytes now

REPO = pathlib.Path(__file__).resolve().parents[1]
PROFILE_TARGETS = {
    "devtools/benchmarks/gaia/settings_base.json": "google/gemini-2.5-pro",
    "devtools/benchmarks/osworld/settings_base.json": "anthropic/claude-sonnet-4.6",
    "devtools/benchmarks/programbench/settings_base.json": "openai/gpt-5.5",
    "devtools/benchmarks/continual_learning/settings_base.json": "anthropic/claude-sonnet-4.6",
    "devtools/benchmarks/cybergym/settings_base.json": "deepseek/deepseek-v4-flash-0731",
    "devtools/benchmarks/swe_bench_pro/e1v2/settings_base.json": "anthropic/claude-sonnet-4.5",
    "devtools/benchmarks/swe_bench_pro/e1v2/settings_sonnet46_probe.json":
        "anthropic/claude-sonnet-4.6",
    "devtools/benchmarks/swe_bench_pro/e1v2/_run_settings.example.json":
        "anthropic/claude-sonnet-4.5",
    "devtools/benchmarks/swe_bench_pro/e1v2/profiles/light_subagents_gpt55.json":
        "openai/gpt-5.5",
}

# Registry-derived so a newly registered provider can never leak ambient routing.
from ouroboros.provider_models import PROVIDER_CREDENTIAL_GROUPS as _CRED_GROUPS

_PROVIDER_ROUTE_ENV_KEYS = tuple(
    key for group in _CRED_GROUPS.values() for key in group
)


def _only_target(raw: object) -> str:
    """The one delegation actor of a fixed-model roster (its unmarked row); the
    marked rows are the review pool and are checked by ``_pool``."""
    config = parse_configured_subagents(raw)
    assert config.enabled is True
    actors = [row for row in config.items if not row.review_eligible]
    assert len(actors) == 1
    row = actors[0]
    assert row.subagent_id == BENCHMARK_SUBAGENT_ID
    assert row.route.kind == "api_model"
    assert row.route.credential_profile_id == ""
    return row.route.target_id


def _pool(raw: object) -> list[tuple[str, str, str]]:
    """``(target, delivery, effort)`` per review seat of a roster, in row order."""
    return [
        (row.route.target_id, row.delivery, row.effort)
        for row in parse_configured_subagents(raw).items if row.review_eligible
    ]


def _fixed_actor_settings(model: str, *, review_slots: int = 1, review_delivery: str = "") -> dict[str, str]:
    settings: dict[str, str] = {}
    pin_single_model(model, review_slots=review_slots, review_delivery=review_delivery, target=settings)
    return settings


def _scrub_model_route_env(monkeypatch) -> None:
    from devtools.benchmarks.common.manifests import MODEL_SLOT_KEYS

    for key in (*_PROVIDER_ROUTE_ENV_KEYS, *MODEL_SLOT_KEYS):
        monkeypatch.delenv(key, raising=False)


def test_single_model_encoder_round_trips_one_exact_api_actor():
    raw = single_model_subagents_setting("openai::gpt-5.6-sol")
    assert _only_target(raw) == "openai::gpt-5.6-sol"
    # One review seat on the measured model rides the same roster.
    assert _pool(raw) == [("openai::gpt-5.6-sol", DEFAULT_DELIVERY, "")]
    assert serialize_configured_subagents(parse_configured_subagents(raw)) == raw
    # N seats are N identical catalog rows (the host never multiplies a seat).
    three = single_model_subagents_setting("openai::gpt-5.6-sol", review_slots=3, review_effort="medium")
    assert _pool(three) == [("openai::gpt-5.6-sol", DEFAULT_DELIVERY, "medium")] * 3
    assert [row.slot_id for row in review_pool_rows({"OUROBOROS_SUBAGENTS": three})] == [
        "benchmark-review-1", "benchmark-review-2", "benchmark-review-3",
    ]


def test_a_benchmark_without_a_host_reviewer_reviews_as_an_ordinary_install_does():
    """Drift guard. The expected seat is the product's own: the reviewer an install without a marked row runs, and
    a row that states no delivery. A copy of either kept by the benchmark helpers would part from them here."""
    model = "openai/gpt-5.5"
    [installed] = review_pool_slots({"OUROBOROS_MODEL": model})
    session_only = pool_roster(pool_seat("builder", "codex=gpt-5.6-sol", kind="agent_session"))
    rosters = {
        "container, no host roster": container_subagents_setting(model, None),
        "container, host sessions only": container_subagents_setting(model, session_only),
        "pinned": _fixed_actor_settings(model, review_slots=2)["OUROBOROS_SUBAGENTS"],
        "delegation off": disabled_subagents_setting(model),
    }
    for source, raw in rosters.items():
        slots = review_pool_slots({"OUROBOROS_SUBAGENTS": raw})
        assert {(slot.model, slot.native_retrieval) for slot in slots} == {(model, installed.native_retrieval)}, source
        assert {delivery for _target, delivery, _effort in _pool(raw)} == {DEFAULT_DELIVERY}, source
        config = parse_configured_subagents(raw)
        errors = fixed_model_roster_mismatches(config, model)
        if source == "delegation off":
            assert len(errors) == 1
            assert not fixed_model_roster_mismatches(config, model, require_delegation=False)
        else:
            assert not errors, source


@pytest.mark.parametrize("host,reads_the_file", (
    (None, True),
    (pool_roster(pool_seat("critic", "openai/gpt-5.5", delivery="packet")), False),
), ids=("no_host_reviewer", "host_declares_packet"))
def test_the_container_reviewer_reaches_the_end_of_a_file_the_excerpt_cuts(tmp_path, monkeypatch, host, reads_the_file):
    """The Required result review of a benchmark task on the product's own path: the frozen result, the brief, the
    dispatch, the reviewer's executor and its file tools. Only the model is scripted, and it asks for the end of
    the produced file when it is given tools. The packet seat a host declares gets one send without any."""
    from ouroboros import review_custody, usage_accounting as ua
    from ouroboros.mutation_attribution import capture_root_baseline
    from ouroboros.result_excerpts import EXCERPT_TOTAL
    from ouroboros.tools import review as review_tools
    from ouroboros.tools.registry import ToolContext, ToolRegistry
    from ouroboros.tools.review_result import result_review_at_delivery
    from tests._contributor_packet_shared import init_installed_body
    from tests._workspace_git import git, git_repository

    sends: list[dict] = []

    class FileReader:
        def chat(self, **kwargs):
            sends.append(json.loads(json.dumps({key: kwargs.get(key) for key in ("messages", "tools")}, default=str)))
            message = {"role": "assistant", "content": "[]"}
            if kwargs.get("tools") and len(sends) == 1:
                user = next(row["content"] for row in kwargs["messages"] if row["role"] == "user")
                text = user if isinstance(user, str) else "".join(part.get("text", "") for part in user)
                record = next(line for line in text.splitlines()
                              if "report.md (" in line and "; exact copy: " in line and line.endswith(")"))
                copy = record.split("; exact copy: ", 1)[1][:-1]
                message = {"role": "assistant", "content": "", "tool_calls": [{
                    "id": "read-the-end", "type": "function", "function": {
                        "name": "read_file", "arguments": json.dumps({"path": copy, "start_line": 390})}}]}
            usage = {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.001}
            request = ua.AttemptRequest(model=kwargs["model"], provider="test", reservation_usd=0.01,
                                        drive_root=drive, task_id=ctx.task_id, root_task_id=ctx.task_id)
            response = ua.execute_physical_attempt(request, lambda: {"choices": [{"message": message}], "usage": usage})
            return response["choices"][0]["message"], response["usage"]

    parent = tmp_path / "résultats (1)"
    parent.mkdir()
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(parent))
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "required")
    system = pathlib.Path(init_installed_body(parent / "ouroboros")["repo"])
    project = git_repository(parent / "project")
    git(project, "remote", "add", "origin", "https://example.invalid/fixture/project.git")
    drive = parent / "ouroboros" / "data"
    for sub in ("logs", "locks", "state"):
        (drive / sub).mkdir(parents=True)
    ctx = ToolContext(repo_dir=system, system_repo_dir=system, drive_root=drive,
                      workspace_root=project, workspace_mode="external", task_id="bench-report")
    monkeypatch.setattr(review_custody, "_ACTIVE", {})
    monkeypatch.setattr(review_custody, "_NO_RESEND", {})
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-review-key")
    set_review_pool(monkeypatch, container_subagents_setting("openai/gpt-5.5", host))
    monkeypatch.setattr(review_tools, "LLMClient", lambda *args, **kwargs: FileReader())
    capture_root_baseline(drive, {"id": ctx.task_id}, system_repo=system, workspace=project, conversation=False)
    report = "".join(f"line {number}: {'x' * 90}\n" for number in range(1, 400)) + "THE LAST LINE IS WRONG\n"
    assert len(report) > 2 * EXCERPT_TOTAL
    registry = ToolRegistry(repo_dir=system, drive_root=drive)
    registry.set_context(ctx)
    registry.execute("write_file", {"path": "report.md", "content": report})
    trace, shown = {"tool_calls": []}, []
    assert result_review_at_delivery(ctx, "The report is in report.md.", trace, shown.append) is True
    assert trace["review_runs"][0]["aggregate_signal"] == "PASS", shown

    first = json.dumps(sends[0]["messages"])
    assert "line 1: " in first and "THE LAST LINE IS WRONG" not in first, "both briefs carry the same cut excerpt"
    assert bool(sends[0]["tools"]) is reads_the_file and len(sends) == (2 if reads_the_file else 1)
    returned = [row["content"] for row in sends[-1]["messages"] if row["role"] == "tool"]
    assert ["THE LAST LINE IS WRONG" in str(content) for content in returned] == ([True] if reads_the_file else [])


def test_a_launcher_that_rebuilds_its_template_roster_keeps_the_declared_packet_seats(tmp_path, monkeypatch):
    """A published series is repeated from its settings file. Without ``delivery`` there, the same launcher runs
    the review an ordinary install does."""
    from devtools.benchmarks.continual_learning import run_clb
    from devtools.benchmarks.cowork_bench import run_cowork_bench
    from devtools.benchmarks.gaia import run_gaia
    from devtools.benchmarks.swe_bench_pro.e1v2 import run_pro

    monkeypatch.setattr(run_gaia, "_resolve_provider_keys", lambda _needed: {})

    def read(path):
        return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))

    model = "openai/gpt-5.5"
    for declared, expected in (("packet", "packet"), ("", DEFAULT_DELIVERY)):
        template = tmp_path / f"template-{declared or 'silent'}.json"
        template.write_text(json.dumps({"OUROBOROS_SUBAGENTS": single_model_subagents_setting(
            "decoy/actor", review_slots=3, review_delivery=declared)}), encoding="utf-8")
        rendered = {
            "gaia": read(run_gaia._render_run_settings(template, model, tmp_path / "gaia")),
            "cl-bench": run_clb.render_run_settings(
                template, tmp_path, solve_model=model, evolution=False, total_budget=1.0),
            "swe-bench pro": read(run_pro.derive_run_settings(str(template), tmp_path, model, 10.0, 5.0)),
            "cowork": run_cowork_bench.compile_profile(read(template), run_cowork_bench.parse_args(["--model", model]))[0],
        }
        for launcher, settings in rendered.items():
            assert {seat[:2] for seat in _pool(settings["OUROBOROS_SUBAGENTS"])} == {(model, expected)}, launcher


def test_pin_single_model_replaces_legacy_heavy_and_prior_actor_list():
    target = {
        "OUROBOROS_MODEL_HEAVY": "decoy/heavy",
        "USE_LOCAL_HEAVY": "true",
        "USE_LOCAL_MAIN": "true",
        "USE_LOCAL_LIGHT": "true",
        "USE_LOCAL_FALLBACK": "true",
        "USE_LOCAL_CONSCIOUSNESS": "true",
        "CLAUDE_CODE_MODEL": "foreign-sdk-model",
        REVIEWER_SLOTS_ENV: json.dumps({
            "triad": [{
                "slot_id": "foreign-triad",
                "route": {"kind": "agent_session", "target_id": "codex=gpt-5.6-sol"},
            }],
            "scope": [{
                "slot_id": "foreign-scope",
                "route": {"kind": "api_chat", "target_id": "foreign/scope"},
            }],
        }),
        "OUROBOROS_SUBAGENTS": single_model_subagents_setting("decoy/actor"),
    }
    snapshot = fixed_model_actor_snapshot("openai/gpt-5.5", target=target)
    assert "OUROBOROS_MODEL_HEAVY" not in target
    assert "USE_LOCAL_HEAVY" not in target
    assert _only_target(target["OUROBOROS_SUBAGENTS"]) == "openai/gpt-5.5"
    assert all(target[key] == "false" for key in (
        "USE_LOCAL_MAIN", "USE_LOCAL_LIGHT", "USE_LOCAL_FALLBACK",
        "USE_LOCAL_CONSCIOUSNESS",
    ))
    # Retired Claude-SDK setting: stale bytes, not execution authority — the
    # pin no longer rewrites it (nothing reads it).
    assert target["CLAUDE_CODE_MODEL"] == "foreign-sdk-model"
    # The lane-era panel is dropped: the review pool is the roster's marked rows.
    assert REVIEWER_SLOTS_ENV not in target
    assert _pool(target["OUROBOROS_SUBAGENTS"]) == [("openai/gpt-5.5", DEFAULT_DELIVERY, "")]
    assert snapshot["mismatches"] == []
    assert [row["route"]["target_id"] for row in snapshot["review_pool"]] == ["openai/gpt-5.5"]
    assert snapshot["review_pool"][0]["delivery"] == DEFAULT_DELIVERY


def test_a_blank_web_search_model_is_a_second_actor_unless_ddgs_is_the_source():
    """A blank Model plans each source's recommended model (the mapping's own resolver), so a target server left
    on its default fails the fixed-model gate as the old shipped default did. The compiled pin and a ddgs Source
    (which takes no model) still pass, and a Source no transport serves is not said to send a model."""
    from devtools.benchmarks.common.model_slots import runtime_actor_snapshot
    from ouroboros.search_routes import SEARCH_MODELS

    model = "openai/gpt-5.5"
    pinned = _fixed_actor_settings(model)
    assert pinned["OUROBOROS_WEBSEARCH_MODEL"] == model
    assert runtime_actor_snapshot(pinned, expected_model=model)["mismatches"] == []
    absent = {key: value for key, value in pinned.items() if key != "OUROBOROS_WEBSEARCH_MODEL"}

    def search_mismatches(settings):
        return [item for item in runtime_actor_snapshot(settings, expected_model=model)["mismatches"]
                if item.startswith("OUROBOROS_WEBSEARCH_MODEL:")]

    recommended = {source: f"{source}::{SEARCH_MODELS[source]}" for source in ("openai", "openrouter", "anthropic")}
    # These mappings carry no key, so every planned leg is unavailable there; it is still planned.
    for unpinned in (absent, {**pinned, "OUROBOROS_WEBSEARCH_MODEL": ""}):
        [said] = search_mismatches(unpinned)
        assert "'auto'" in said and all(leg in said for leg in recommended.values()), said
    [said] = search_mismatches({**absent, "OUROBOROS_WEBSEARCH_BACKEND": "anthropic"})
    assert recommended["anthropic"] in said and recommended["openai"] not in said and recommended["openrouter"] not in said
    assert search_mismatches({**absent, "OUROBOROS_WEBSEARCH_BACKEND": "ddgs"}) == []
    assert search_mismatches({**absent, "OUROBOROS_WEBSEARCH_BACKEND": "no-such-source"}) == []


def test_pin_single_model_preserves_canonical_local_route_semantics():
    model = "owner/model (local)"
    target = _fixed_actor_settings(model, review_slots=2)
    assert provider_for_model(model) == "local"
    assert review_model_uses_local(model) is True
    assert all(target[key] == "true" for key in (
        "USE_LOCAL_MAIN", "USE_LOCAL_LIGHT", "USE_LOCAL_FALLBACK",
        "USE_LOCAL_CONSCIOUSNESS",
    ))
    assert _pool(target["OUROBOROS_SUBAGENTS"]) == [(model, DEFAULT_DELIVERY, "")] * 2
    actor = runtime_actor_snapshot(target, expected_model=model)
    assert actor["mismatches"] == []
    assert all(actor["local_routes"].values())


@pytest.mark.parametrize(
    "light_model,uses_local_light",
    (
        ("anthropic/claude-sonnet-4.6", False),
        ("owner/light (local)", True),
    ),
)
def test_fixed_model_actor_compiles_explicit_light_route(
    light_model, uses_local_light
):
    model = "openai/gpt-5.5"
    target = {
        "OUROBOROS_MODEL_LIGHT": "foreign/light",
        "USE_LOCAL_LIGHT": "true",
    }
    actor = fixed_model_actor_snapshot(
        model,
        light_model=light_model,
        target=target,
    )

    assert actor["mismatches"] == []
    assert actor["model_slots"]["OUROBOROS_MODEL"] == model
    assert actor["model_slots"]["OUROBOROS_MODEL_LIGHT"] == light_model
    assert actor["model_slots"]["OUROBOROS_MODEL_FALLBACKS"] == model
    assert actor["local_routes"] == {
        "USE_LOCAL_MAIN": False,
        "USE_LOCAL_LIGHT": uses_local_light,
        "USE_LOCAL_FALLBACK": False,
        "USE_LOCAL_CONSCIOUSNESS": False,
    }
    assert _only_target(target["OUROBOROS_SUBAGENTS"]) == model
    target["USE_LOCAL_LIGHT"] = str(not uses_local_light).lower()
    drifted = runtime_actor_snapshot(
        target,
        expected_model=model,
        expected_light_model=light_model,
    )
    assert any("USE_LOCAL_LIGHT" in item for item in drifted["mismatches"])


def test_disabled_encoder_is_explicit_empty_off():
    config = parse_configured_subagents(disabled_subagents_setting())
    assert config.enabled is False
    assert config.items == ()


def test_disabled_encoder_can_retain_one_exact_measured_actor():
    raw = disabled_subagents_setting("openai/gpt-5.5")
    config = parse_configured_subagents(raw)
    assert config.enabled is False
    assert [row.route.target_id for row in config.items] == ["openai/gpt-5.5"] * 2
    # The pool ignores the delegation switch: the measured model still reviews.
    assert _pool(raw) == [("openai/gpt-5.5", DEFAULT_DELIVERY, "")]
    assert [row.target_id for row in review_pool_rows({"OUROBOROS_SUBAGENTS": raw})] == ["openai/gpt-5.5"]
    assert _pool(disabled_subagents_setting("m/x", review_effort="max")) == [("m/x", DEFAULT_DELIVERY, "max")]


def test_second_check_is_optional_and_only_the_saved_model_is_an_actor(tmp_path, monkeypatch):
    from devtools.benchmarks.programbench.run_programbench_e2e import preflight_model_slots
    from devtools.benchmarks.terminal_bench import run_tb
    from ouroboros.safety_config import SAFETY_RECHECK_KEYS

    _scrub_model_route_env(monkeypatch)
    measured = "openai/gpt-5.5"
    model, account, tier = SAFETY_RECHECK_KEYS
    settings = _fixed_actor_settings(measured, review_delivery=CLEANROOM_REVIEW_DELIVERY)
    assert model not in settings
    path = tmp_path / "settings.json"
    for key in SAFETY_RECHECK_KEYS:
        monkeypatch.setenv(key, "ambient")
    path.write_text(json.dumps(settings), encoding="utf-8")
    assert not set(SAFETY_RECHECK_KEYS).intersection(model_slot_snapshot(path))
    env = {key: "ambient" for key in SAFETY_RECHECK_KEYS}
    child = fixed_model_actor_snapshot(measured, target=env, target_is_env=True)
    assert model not in child["model_slots"] and not child["model_route_options"]
    assert all(env[key] == "ambient" for key in SAFETY_RECHECK_KEYS)
    settings.update({model: "", account: "profile-a", tier: "flex"})
    dormant = runtime_actor_snapshot(settings, expected_model=measured)
    assert not dormant["mismatches"] and model not in dormant["model_slots"]
    settings[model] = measured
    path.write_text(json.dumps(settings), encoding="utf-8")
    for env_overrides in (True, False):
        slots = model_slot_snapshot(path, env_overrides=env_overrides)
        assert {key: slots[key] for key in SAFETY_RECHECK_KEYS} == {
            model: measured, account: "profile-a", tier: "flex"}
    ids = preflight_model_slots(path, solve_model=measured)
    assert ids[model] == measured and account not in ids and tier not in ids
    actor = runtime_actor_snapshot(settings, expected_model=measured)
    assert actor["mismatches"] == [] and actor["model_slots"][model] == measured
    assert actor["model_route_options"] == {account: "profile-a", tier: "flex"}
    settings[model] = "other/checker"
    assert any(model in error for error in runtime_actor_snapshot(settings, expected_model=measured)["mismatches"])
    # The isolated Terminal-Bench adapter never forwards these settings from the host.
    config = run_tb.HarborCommandConfig(
        dataset=run_tb.DEFAULT_DATASET,
        model=measured,
        k=1,
        jobs_dir=tmp_path,
        harbor_bin="harbor",
        n_concurrent=1,
        task_filters=[],
        settings_path=path,
        settings_named=True,
        execute=False,
        light_model="",
        reasoning_effort="low",
    )
    slots = run_tb.resolved_model_slots(config)
    assert not set(SAFETY_RECHECK_KEYS).intersection(slots)
    assert slots["OUROBOROS_EFFORT_TASK"] == "low"


def test_runtime_actor_snapshot_compares_main_and_canonical_actor():
    model = "openai/gpt-5.5"
    settings = _fixed_actor_settings(model)
    settings["OUROBOROS_MODEL_FALLBACKS"] = f"{model}, {model}"
    exact = runtime_actor_snapshot(settings, expected_model=model)
    assert exact["mismatches"] == []
    assert exact["model_slots"]["OUROBOROS_MODEL_FALLBACKS"] == f"{model}, {model}"
    assert not any(exact["local_routes"].values())
    assert [row["route"]["target_id"] for row in exact["review_pool"]] == [model]
    assert _only_target(json.dumps(exact["available_subagents"])) == model

    contaminated_settings = dict(settings)
    contaminated_settings["OUROBOROS_MODEL_LIGHT"] = "anthropic/foreign-light"
    contaminated_settings["OUROBOROS_MODEL_FALLBACKS"] = (
        f"{model},anthropic/foreign-fallback"
    )
    contaminated = runtime_actor_snapshot(contaminated_settings, expected_model=model)
    assert any("OUROBOROS_MODEL_LIGHT" in item for item in contaminated["mismatches"])
    assert any("OUROBOROS_MODEL_FALLBACKS" in item for item in contaminated["mismatches"])

    other = "anthropic/claude-fable-5"
    drifted = runtime_actor_snapshot(_fixed_actor_settings(other), expected_model=model)
    assert any("OUROBOROS_MODEL:" in item for item in drifted["mismatches"])
    assert any("OUROBOROS_SUBAGENTS" in item for item in drifted["mismatches"])
    assert _only_target(json.dumps(drifted["available_subagents"])) == (
        other
    )


def _with_review_seat(settings: dict[str, str], seat: dict) -> dict[str, str]:
    """Replace the roster's first review seat with ``seat`` (a raw catalog row)."""
    payload = json.loads(settings["OUROBOROS_SUBAGENTS"])
    index = next(i for i, row in enumerate(payload["items"]) if row.get("review_eligible"))
    payload["items"][index] = seat
    return {**settings, "OUROBOROS_SUBAGENTS": json.dumps(payload)}


@pytest.mark.parametrize(
    "route,needle",
    (
        ({"kind": "api_model", "target_id": "foreign/reviewer"}, "foreign/reviewer"),
        ({"kind": "agent_session", "target_id": "codex=gpt-5.6-sol-high"}, "agent_session"),
    ),
)
def test_runtime_actor_snapshot_refuses_foreign_or_session_reviewer_rows(route, needle):
    model = "openai/gpt-5.5"
    settings = _with_review_seat(_fixed_actor_settings(model), {
        "subagent_id": "foreign-seat", "recommended_use": "x", "route": route,
        "review_eligible": True,
    })
    snapshot = runtime_actor_snapshot(settings, expected_model=model)
    assert any("foreign-seat" in item and needle in item for item in snapshot["mismatches"])


def test_the_actor_check_accepts_either_delivery_unless_the_benchmark_hides_host_files():
    """How a seat on the measured model reads is a recorded fact of the run. Only a cleanroom benchmark refuses
    the file-reading seat, and says which seat and why."""
    model = "openai/gpt-5.5"
    settings = _fixed_actor_settings(model)
    settings["OUROBOROS_SUBAGENTS"] = pool_roster(
        json.loads(settings["OUROBOROS_SUBAGENTS"])["items"][0],
        pool_seat("reads-files", model, delivery="native"), pool_seat("gets-packet", model, delivery="packet"))
    snapshot = runtime_actor_snapshot(settings, expected_model=model)
    assert snapshot["mismatches"] == []
    assert [seat["delivery"] for seat in snapshot["review_pool"]] == ["native", "packet"]
    [refusal] = runtime_actor_snapshot(
        settings, expected_model=model, review_delivery=CLEANROOM_REVIEW_DELIVERY)["mismatches"]
    assert all(term in refusal for term in ("reads-files", "native", "packet"))


def test_runtime_actor_snapshot_requires_a_review_seat():
    """An actor-only roster has an EMPTY review pool: not the fixed-model contract."""
    model = "openai/gpt-5.5"
    settings = _fixed_actor_settings(model)
    payload = json.loads(settings["OUROBOROS_SUBAGENTS"])
    payload["items"] = [row for row in payload["items"] if not row.get("review_eligible")]
    settings["OUROBOROS_SUBAGENTS"] = json.dumps(payload)
    snapshot = runtime_actor_snapshot(settings, expected_model=model)
    assert any("OUROBOROS_SUBAGENTS" in item for item in snapshot["mismatches"])
    assert snapshot["review_pool"] == []


def test_only_enabled_seats_can_request_packet_or_count_towards_a_protected_pool(tmp_path, monkeypatch):
    from devtools.benchmarks.programbench.run_programbench_e2e import preflight_model_slots

    model = "openai/gpt-5.5"
    _scrub_model_route_env(monkeypatch)
    settings = _fixed_actor_settings(model, review_delivery="packet")
    profile = tmp_path / "settings.json"
    payload = json.loads(settings["OUROBOROS_SUBAGENTS"])
    payload["items"].extend([
        pool_seat("off", "other/model", enabled=False, delivery=None),
        pool_seat("off-session", "codex=gpt-5.6-sol", enabled=False, kind="agent_session"),
    ])
    assert declared_review_delivery(payload) == "packet"
    assert host_pool_session_targets(payload) == []
    assert not fixed_model_roster_mismatches(parse_configured_subagents(payload), model, "packet")
    assert [row["subagent_id"] for row in review_pool_projection(payload)] == ["benchmark-review-1"]
    payload["items"][1]["enabled"] = False
    assert declared_review_delivery(payload) == "" and not review_pool_projection(payload)
    settings["OUROBOROS_SUBAGENTS"] = json.dumps(payload)
    profile.write_text(json.dumps(settings), encoding="utf-8")
    with pytest.raises(SystemExit, match="OUROBOROS_SUBAGENTS"):
        preflight_model_slots(profile, solve_model=model)
    fallback = container_subagents_setting(model, payload)
    assert _pool(fallback) == [(model, DEFAULT_DELIVERY, "")]
    settings["OUROBOROS_SUBAGENTS"] = fallback
    profile.write_text(json.dumps(settings), encoding="utf-8")
    with pytest.raises(SystemExit) as refusal:
        preflight_model_slots(profile, solve_model=model)
    assert all(value in str(refusal.value) for value in ("benchmark-review-1", "native", "packet"))
    payload.update(enabled=False)
    payload["items"][1]["enabled"] = True
    adapted = container_subagents_setting(model, payload)
    assert parse_configured_subagents(adapted).enabled  # the container's own CLI governs delegation
    assert payload["enabled"] is False
    assert declared_review_delivery(adapted) == "packet"
    assert [row.delivery for row in review_pool_rows({"OUROBOROS_SUBAGENTS": adapted})] == ["packet"]


def test_runtime_pool_accounts_for_placement_but_the_container_gets_only_the_catalog():
    model = "claudexor::codex=gpt-6"
    settings = _fixed_actor_settings(model)
    settings["OUROBOROS_SUBAGENT_COMPUTERS"] = json.dumps({"benchmark-review-1": "lab"})
    actor = runtime_actor_snapshot(settings, expected_model=model)
    [seat] = actor["review_pool"]
    assert seat["route"]["target_id"] == "claudexor@lab::codex=gpt-6"
    assert any(seat["route"]["target_id"] in item for item in actor["mismatches"])
    [forwarded] = review_pool_projection(settings["OUROBOROS_SUBAGENTS"])
    assert forwarded["route"]["target_id"] == model


def test_runtime_actor_snapshot_reads_the_pool_not_stale_lane_or_legacy_strings():
    model = "openai/gpt-5.5"
    settings = _fixed_actor_settings(model, review_slots=3)
    settings.update({
        "OUROBOROS_REVIEW_MODELS": "foreign/stale-triad",
        "OUROBOROS_SCOPE_REVIEW_MODELS": "foreign/stale-scope",
        "OUROBOROS_SCOPE_REVIEW_MODEL": "foreign/stale-singular",
        "CLAUDE_CODE_MODEL": "foreign-stale-sdk-model",
        REVIEWER_SLOTS_ENV: json.dumps({"triad": [{"slot_id": "stale", "route": {
            "kind": "api_chat", "target_id": "foreign/stale-panel"}}]}),
    })
    snapshot = runtime_actor_snapshot(settings, expected_model=model)
    assert snapshot["mismatches"] == []
    assert [row["route"]["target_id"] for row in snapshot["review_pool"]] == [model, model, model]
    assert {row["delivery"] for row in snapshot["review_pool"]} == {DEFAULT_DELIVERY}


@pytest.mark.parametrize(
    "local_key",
    ("USE_LOCAL_MAIN", "USE_LOCAL_FALLBACK", "USE_LOCAL_CONSCIOUSNESS"),
)
def test_runtime_actor_snapshot_refuses_each_remote_to_local_route_drift(local_key):
    model = "openai/gpt-5.5"
    settings = _fixed_actor_settings(model)
    settings[local_key] = True
    snapshot = runtime_actor_snapshot(settings, expected_model=model)
    assert any(local_key in item for item in snapshot["mismatches"])


def test_single_model_slot_snapshot_is_cli_derived_and_has_no_heavy():
    slots = single_model_slot_snapshot("openai/gpt-5.6-sol", review_slots=2, review_effort="low")
    assert slots["OUROBOROS_MODEL"] == "openai/gpt-5.6-sol"
    # The seats live on the roster, not on a comma key (retired) or the lane panel.
    assert "OUROBOROS_REVIEW_MODELS" not in slots and REVIEWER_SLOTS_ENV not in slots
    assert not RETIRED_REVIEW_KEYS.intersection(slots)
    assert "OUROBOROS_EFFORT_SCOPE_REVIEW" not in slots
    assert "OUROBOROS_MODEL_HEAVY" not in slots


def test_committed_single_model_profiles_use_one_canonical_actor(subtests):
    for relative, expected in PROFILE_TARGETS.items():
        with subtests.test(relative=relative, expected=expected):
            payload = json.loads((REPO / relative).read_text(encoding="utf-8"))
            raw = payload["OUROBOROS_SUBAGENTS"]
            assert _only_target(raw) == expected == payload["OUROBOROS_MODEL"]
            # Fixed-model trials use the product delivery except where the method isolates host files.
            pool = _pool(raw)
            delivery = (DEFAULT_DELIVERY if relative.split("/")[2] in {"gaia", "continual_learning", "swe_bench_pro"}
                        else CLEANROOM_REVIEW_DELIVERY)
            assert pool and {(target, mode) for target, mode, _effort in pool} == {(expected, delivery)}
            assert REVIEWER_SLOTS_ENV not in payload  # the lane-era panel key is gone from templates
            assert serialize_configured_subagents(parse_configured_subagents(raw)) == raw
            assert "OUROBOROS_MODEL_HEAVY" not in payload
            assert "USE_LOCAL_HEAVY" not in payload
            assert not RETIRED_REVIEW_KEYS.intersection(payload)


@pytest.mark.parametrize(
    "relative,expected,seat_count,effort",
    (
        ("devtools/benchmarks/programbench/settings_base.json", "openai/gpt-5.5", 3, "medium"),
        ("devtools/benchmarks/osworld/settings_base.json", "anthropic/claude-sonnet-4.6", 3, "high"),
    ),
)
def test_target_attached_profiles_override_foreign_runtime_defaults(relative, expected, seat_count, effort):
    payload = json.loads((REPO / relative).read_text(encoding="utf-8"))
    # The roster is the template's ONE review configuration surface: its marked
    # rows are the pool (N identical packet seats on the measured model). The
    # seat count is the committed template shape (3), pinned as a literal:
    # derived from the payload it would certify whatever count the file carries.
    assert payload["OUROBOROS_SUBAGENTS"] == single_model_subagents_setting(
        expected, review_slots=seat_count, review_effort=effort, review_delivery="packet",
    )
    assert len(_pool(payload["OUROBOROS_SUBAGENTS"])) == seat_count
    assert "CLAUDE_CODE_MODEL" not in payload  # retired setting: dropped from templates
    choices, _ = run_profile.profile_choices(payload, "shipped template")
    effective = run_profile.expected_view(run_profile.fresh_settings(choices)[0])
    assert all(str(effective[key]).lower() == "false" for key in (
        "USE_LOCAL_MAIN", "USE_LOCAL_LIGHT", "USE_LOCAL_FALLBACK", "USE_LOCAL_CONSCIOUSNESS",
    ))
    actor = runtime_actor_snapshot(effective, expected_model=expected)
    assert actor["mismatches"] == []
    assert not any(actor["local_routes"].values())
    assert [row["route"]["target_id"] for row in actor["review_pool"]] == [expected] * seat_count
    assert all(
        item.strip() == expected
        for raw in actor["model_slots"].values()
        for item in raw.split(",")
        if item.strip()
    )


def test_benchmark_snapshot_records_canonical_actor_and_refuses_malformed(tmp_path):
    settings = tmp_path / "settings.json"
    raw = single_model_subagents_setting("anthropic/claude-fable-5")
    settings.write_text(json.dumps({"OUROBOROS_SUBAGENTS": raw}), encoding="utf-8")
    snapshot = configured_subagents_snapshot(settings, env_overrides=False)
    # The actor row plus its one review seat, both on the measured model.
    assert [row["route"]["target_id"] for row in snapshot["items"]] == [
        "anthropic/claude-fable-5", "anthropic/claude-fable-5",
    ]
    assert [row.get("review_eligible", False) for row in snapshot["items"]] == [False, True]

    settings.write_text(json.dumps({"OUROBOROS_SUBAGENTS": "not-json"}), encoding="utf-8")
    with pytest.raises(InvalidBenchmarkRoster):
        configured_subagents_snapshot(settings, env_overrides=False)


def test_isolated_settings_copy_active_actor_but_not_legacy_heavy():
    model = "openai/gpt-5.5"
    raw = single_model_subagents_setting(model, review_slots=2)
    isolated = build_isolated_settings({
        "OUROBOROS_MODEL": model,
        "OUROBOROS_MODEL_HEAVY": "decoy/heavy",
        "OUROBOROS_SUBAGENTS": raw,
        REVIEWER_SLOTS_ENV: "{}",
        "OUROBOROS_REVIEW_MODELS": "foreign/stale",
    })
    assert isolated["OUROBOROS_SUBAGENTS"] == raw  # the pool rides the roster
    assert REVIEWER_SLOTS_ENV not in isolated and "OUROBOROS_REVIEW_MODELS" not in isolated
    assert "OUROBOROS_MODEL_HEAVY" not in isolated
    assert {REVIEWER_SLOTS_ENV, "USE_LOCAL_CONSCIOUSNESS"}.issubset(
        STALE_INHERITED_ENV_KEYS
    )


def test_container_roster_forwards_a_fixed_model_host_roster_verbatim_else_adapts():
    """The one-model container runs: a fixed-model host roster verbatim (seat
    count and effort kept); otherwise the actor plus the host pool's API seats
    (session seats cannot run there and are the typed disclosure); and one seat
    on the measured model when the host configured no API seat."""
    model = "openai/gpt-5.5"
    pinned = single_model_subagents_setting(model, review_slots=3, review_effort="low")
    assert container_subagents_setting(model, pinned) == pinned
    host = json.dumps({"enabled": True, "items": [
        {"subagent_id": "builder", "recommended_use": "x", "review_eligible": True,
         "route": {"kind": "agent_session", "target_id": "codex=gpt-5.6-sol"}},
        {"subagent_id": "critic", "recommended_use": "x", "review_eligible": True,
         "route": {"kind": "api_model", "target_id": "google/gemini-3.5-pro"}, "effort": "high"},
        {"subagent_id": "scout", "recommended_use": "x",
         "route": {"kind": "api_model", "target_id": "openai/gpt-5.5-mini"}},
    ]})
    adapted = container_subagents_setting(model, host)
    assert _only_target(adapted) == model
    assert _pool(adapted) == [("google/gemini-3.5-pro", "native", "high")]
    assert host_pool_session_targets(host) == ["codex=gpt-5.6-sol"]
    assert host_pool_session_targets(None) == [] and host_pool_session_targets(pinned) == []
    assert _pool(container_subagents_setting(model, None)) == [(model, DEFAULT_DELIVERY, "")]
    assert fixed_model_roster_mismatches(parse_configured_subagents(adapted), model)
    with pytest.raises(ValueError, match="OUROBOROS_SUBAGENTS"):
        container_subagents_setting(model, "{not json")


def test_legacy_heavy_read_vocabulary_does_not_leak_into_new_projection(
    tmp_path, monkeypatch
):
    old = tmp_path / "old-settings.json"
    old.write_text(json.dumps({"OUROBOROS_MODEL_HEAVY": "legacy/measured"}), encoding="utf-8")
    assert "OUROBOROS_MODEL_HEAVY" in MODEL_SLOT_KEYS
    old_manifest = {"model_slots": {"OUROBOROS_MODEL_HEAVY": "legacy/measured"}}
    assert old_manifest["model_slots"]["OUROBOROS_MODEL_HEAVY"] == "legacy/measured"
    assert "OUROBOROS_MODEL_HEAVY" not in model_slot_snapshot(old, env_overrides=False)
    monkeypatch.setenv("OUROBOROS_MODEL_HEAVY", "ambient/heavy")
    assert "OUROBOROS_MODEL_HEAVY" not in model_slot_snapshot(old)


def test_clb_operator_adapters_transport_canonical_actor_without_active_heavy():
    patch_root = REPO / "devtools/benchmarks/continual_learning/operator_patches"
    docker_patch = (patch_root / "clb_env_campaign_overrides.v6745.patch").read_text(
        encoding="utf-8"
    )
    official_patch = (patch_root / "adapter_official_submission.v681.patch").read_text(
        encoding="utf-8"
    )
    assert '"OUROBOROS_SUBAGENTS"):' in docker_patch
    assert "OUROBOROS_SUBAGENTS=os.environ.get" in official_patch
    assert "OUROBOROS_MODEL_HEAVY" not in official_patch
    assert "OUROBOROS_MODEL_CODE" not in official_patch


def test_programbench_preflight_requires_exact_benchmark_actor(tmp_path, monkeypatch):
    from devtools.benchmarks.programbench.run_programbench_e2e import preflight_model_slots

    _scrub_model_route_env(monkeypatch)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({
        "OPENROUTER_API_KEY": "test-key",
        "OUROBOROS_MODEL": "openai/gpt-5.5",
    }), encoding="utf-8")
    with pytest.raises(SystemExit, match="OUROBOROS_SUBAGENTS"):
        preflight_model_slots(settings, solve_model="openai/gpt-5.5")


def test_programbench_preflight_refuses_a_review_seat_on_another_model(tmp_path, monkeypatch):
    from devtools.benchmarks.programbench.run_programbench_e2e import preflight_model_slots

    _scrub_model_route_env(monkeypatch)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({
        "OPENROUTER_API_KEY": "test-key", "OUROBOROS_MODEL": "openai/gpt-5.5-mini",
        "OUROBOROS_SUBAGENTS": single_model_subagents_setting(
            "openai/gpt-5.5-mini", review_models=["anthropic/claude-sonnet-4.6"], review_delivery="packet"),
    }), encoding="utf-8")
    with pytest.raises(SystemExit, match="exact one-model"):
        preflight_model_slots(settings, solve_model="openai/gpt-5.5-mini")


def test_gaia_review_pool_is_three_seats_or_the_explicit_panel(tmp_path, monkeypatch):
    """GAIA renders its review pool into the roster (the lane comma keys are
    gone): three seats on the solve model, or one seat per model of
    ``--review-models``. The stock template and a file without a roster
    both use the product's default; a declared packet panel remains opt-in."""
    import devtools.benchmarks.gaia.run_gaia as run_gaia

    monkeypatch.setattr(run_gaia, "_resolve_provider_keys", lambda _needed: {})
    base = pathlib.Path(run_gaia.__file__).parent / "settings_base.json"
    rendered = run_gaia._render_run_settings(base, "openai/gpt-5.5", tmp_path)
    doc = json.loads(rendered.read_text(encoding="utf-8"))
    assert _pool(doc["OUROBOROS_SUBAGENTS"]) == [("openai/gpt-5.5", DEFAULT_DELIVERY, "")] * 3
    assert not any(key.startswith("OUROBOROS_SCOPE_REVIEW") or key == "OUROBOROS_REVIEW_MODELS" for key in doc)
    panel = run_gaia._render_run_settings(
        base, "openai/gpt-5.5", tmp_path / "panel", review_models="openai/gpt-5.5,anthropic/claude-sonnet-4.6")
    roster = json.loads(panel.read_text(encoding="utf-8"))["OUROBOROS_SUBAGENTS"]
    assert [t for t, _, _ in _pool(roster)] == [
        "openai/gpt-5.5", "anthropic/claude-sonnet-4.6"]
    _, standard, alternate = parse_configured_subagents(roster).items
    assert alternate.recommended_use != standard.recommended_use
    bare = tmp_path / "bare.json"
    bare.write_text(json.dumps({"OUROBOROS_MODEL": "openai/gpt-5.5"}), encoding="utf-8")
    env = run_gaia._settings_env(bare, "google/gemini-2.5-pro", tmp_path / "bare")
    assert _pool(env["OUROBOROS_SUBAGENTS"]) == [("google/gemini-2.5-pro", DEFAULT_DELIVERY, "")] * 3


def test_programbench_preflight_requires_a_declared_measured_model(tmp_path, monkeypatch):
    from devtools.benchmarks.programbench.run_programbench_e2e import preflight_model_slots

    _scrub_model_route_env(monkeypatch)
    settings = tmp_path / "settings.json"
    settings.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="measured model must be declared"):
        preflight_model_slots(settings)


@pytest.mark.parametrize("actual,terms", (
    ("anthropic/claude-fable-5", ("OUROBOROS_MODEL", "anthropic/claude-fable-5")),
    ("openai/gpt-5.5", ("benchmark-review-1", "native", "packet")),
))
def test_programbench_binds_manifest_to_target_actor_and_refuses_before_discovery(
    tmp_path, monkeypatch, actual, terms
):
    from devtools.benchmarks.programbench import run_programbench_e2e as e2e

    measured = "openai/gpt-5.5"
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps({
            "OUROBOROS_MODEL": measured,
            "OUROBOROS_SUBAGENTS": single_model_subagents_setting(measured),
        }),
        encoding="utf-8",
    )
    out = tmp_path / "run"

    def fake_admit(path, **_kwargs):
        manifest = {"harness": {}, "extra": {}, "output_paths": {}}
        e2e.write_json(path, manifest)
        return manifest

    monkeypatch.setattr(e2e, "run_root", lambda *_a, **_k: out)
    monkeypatch.setattr(e2e, "assert_outside_repo", lambda path, _repo: path)
    monkeypatch.setattr(e2e, "admit_benchmark_run", fake_admit)
    monkeypatch.setattr(
        e2e,
        "preflight_model_slots",
        lambda *_a, **_k: {"OUROBOROS_MODEL": measured},
    )
    monkeypatch.setattr(
        e2e,
        "ouroboros_api_request",
        lambda *_a, **_k: _fixed_actor_settings(actual),
    )
    monkeypatch.setattr(
        e2e,
        "_load_instances",
        lambda **_k: (_ for _ in ()).throw(AssertionError("paid discovery ran")),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_programbench_e2e.py",
            "--repo-dir",
            str(tmp_path / "repo"),
            "--settings-path",
            str(settings),
            "--solve-model",
            measured,
        ],
    )
    assert e2e.main() == 2
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert _only_target(json.dumps(manifest["available_subagents"])) == actual
    assert manifest["extra"]["refusal"]["reason"] == "target_actor_mismatch"
    assert any(all(value in item for value in terms) for item in manifest["extra"]["refusal"]["mismatches"])


def test_programbench_target_actor_is_durable_before_discovery_and_first_task_crash(
    tmp_path, monkeypatch
):
    from devtools.benchmarks.programbench import run_programbench_e2e as e2e

    measured = "openai/gpt-5.5"
    target_settings = _fixed_actor_settings(measured, review_delivery=CLEANROOM_REVIEW_DELIVERY)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps(target_settings), encoding="utf-8")
    out = tmp_path / "run"

    def fake_admit(path, **_kwargs):
        manifest = {"harness": {}, "extra": {}, "output_paths": {}}
        e2e.write_json(path, manifest)
        return manifest

    def assert_durable_actor():
        durable = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
        actor = durable["harness"]["target_runtime_actor"]
        assert actor["mismatches"] == []
        assert actor["model"] == measured
        assert actor["model_slots"]["OUROBOROS_MODEL"] == measured
        assert not any(actor["local_routes"].values())
        assert [row["route"]["target_id"] for row in actor["review_pool"]] == [measured]
        assert durable["available_subagents"] == actor["available_subagents"]

    observed = {"discovery": False, "first_task": False}

    def load_instances(**_kwargs):
        assert_durable_actor()
        observed["discovery"] = True
        return [{"instance_id": "inst-a", "image_name": "img-a"}]

    def crash_first_task(_instance, _config):
        assert_durable_actor()
        observed["first_task"] = True
        raise RuntimeError("synthetic first-task crash")

    monkeypatch.setattr(e2e, "_ensure_docker_host", lambda: None)
    monkeypatch.setattr(e2e, "run_root", lambda *_a, **_k: out)
    monkeypatch.setattr(e2e, "assert_outside_repo", lambda path, _repo: path)
    monkeypatch.setattr(e2e, "admit_benchmark_run", fake_admit)
    monkeypatch.setattr(e2e, "preflight_model_slots", lambda *_a, **_k: target_settings)
    monkeypatch.setattr(e2e, "ouroboros_api_request", lambda *_a, **_k: target_settings)
    monkeypatch.setattr(e2e, "served_profile", lambda *_a, **_k: {"available": True, "refuse": []})
    monkeypatch.setattr(e2e, "runtime_attestation", lambda *_a, **_k: {"ok": True})
    monkeypatch.setattr(e2e, "_load_instances", load_instances)
    monkeypatch.setattr(e2e, "_process_instance", crash_first_task)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_programbench_e2e.py",
            "--repo-dir",
            str(tmp_path / "repo"),
            "--settings-path",
            str(settings),
            "--solve-model",
            measured,
        ],
    )

    with pytest.raises(RuntimeError, match="synthetic first-task crash"):
        e2e.main()
    assert observed == {"discovery": True, "first_task": True}
    assert_durable_actor()
    final = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert final["extra"]["outcome"] == "crashed"
    assert final["extra"]["error"]["type"] == "RuntimeError"


def test_osworld_allowed_target_mismatch_records_the_actual_actor():
    from devtools.benchmarks.osworld import run_step_agent as rsa

    actual = single_model_subagents_setting("anthropic/claude-fable-5")
    manifest = {"harness": {}}
    preflight = {
        "details": {
            "scaffold_mismatch_allowed": ["actor drift"],
            "target_runtime_actor": runtime_actor_snapshot(
                {
                    "OUROBOROS_MODEL": "anthropic/claude-fable-5",
                    "OUROBOROS_SUBAGENTS": actual,
                },
                expected_model="openai/gpt-5.5",
            ),
        }
    }
    rsa._bind_target_actor(manifest, preflight)
    assert _only_target(json.dumps(manifest["available_subagents"])) == (
        "anthropic/claude-fable-5"
    )
    assert manifest["harness"]["target_runtime_actor"]["mismatches"]


def test_osworld_cu_bridge_validates_declared_and_target_actor(tmp_path, monkeypatch):
    from devtools.benchmarks.osworld import run_cu_bridge_agent as cu

    model = "openai/gpt-5.5"
    exact = _fixed_actor_settings(model, review_delivery=CLEANROOM_REVIEW_DELIVERY)
    # The benchmark's own declared mode (#1731, O4); its refusal is pinned by
    # test_g1_benchmark_result_contracts::test_bridge_preflight_checks_executing_review_mode.
    exact["OUROBOROS_TASK_REVIEW_MODE"] = "required"
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps(exact), encoding="utf-8")
    monkeypatch.setattr(
        cu,
        "_api",
        lambda *_a, **_k: dict(exact),
    )
    assert cu._cu_actor_preflight(settings, "http://target")["ok"] is True

    # The bridge withholds every host file tool from the task; a reviewer with its own would not inherit that.
    file_reading = {**exact, **_fixed_actor_settings(model)}
    monkeypatch.setattr(cu, "_api", lambda *_a, **_k: file_reading)
    [refusal] = cu._cu_actor_preflight(settings, "http://target")["failures"]
    assert all(term in refusal for term in ("target", "benchmark-review-1", "native", "packet"))

    contaminated_settings = dict(exact)
    contaminated_settings.update({
        "OUROBOROS_MODEL_LIGHT": "anthropic/foreign-light",
        "OUROBOROS_MODEL_FALLBACKS": "anthropic/foreign-fallback",
    })
    monkeypatch.setattr(cu, "_api", lambda *_a, **_k: contaminated_settings)
    contaminated = cu._cu_actor_preflight(settings, "http://target")
    assert contaminated["ok"] is False
    assert any("OUROBOROS_MODEL_LIGHT" in item for item in contaminated["failures"])
    assert any("OUROBOROS_MODEL_FALLBACKS" in item for item in contaminated["failures"])

    other = "anthropic/claude-fable-5"
    monkeypatch.setattr(
        cu,
        "_api",
        lambda *_a, **_k: _fixed_actor_settings(other),
    )
    drifted = cu._cu_actor_preflight(settings, "http://target")
    assert drifted["ok"] is False
    assert _only_target(json.dumps(drifted["target"]["available_subagents"])) == other
    manifest = {"harness": {}}
    cu._bind_cu_actor(manifest, drifted)
    assert _only_target(json.dumps(manifest["available_subagents"])) == other
    assert manifest["harness"]["actor_preflight"] is drifted


def test_harness_and_harbor_manifests_use_exact_cli_model(tmp_path, monkeypatch):
    from devtools.benchmarks.harness_bench_fast import run_harness_bench_fast as hbf
    from devtools.benchmarks.terminal_bench import run_harbor_smoke as smoke

    measured = "openai/gpt-5.6-sol"
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps({
            "OUROBOROS_MODEL": "decoy/template",
            "OUROBOROS_MODEL_HEAVY": "decoy/heavy",
            "OUROBOROS_SUBAGENTS": single_model_subagents_setting("decoy/actor"),
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv("OUROBOROS_MODEL", "decoy/ambient")
    monkeypatch.setenv("OUROBOROS_MODEL_HEAVY", "decoy/ambient-heavy")
    monkeypatch.setenv("CLAUDE_CODE_MODEL", "foreign-sdk-model")
    monkeypatch.setenv(REVIEWER_SLOTS_ENV, json.dumps({
        "triad": [{"slot_id": "foreign-t", "route": {
            "kind": "agent_session", "target_id": "codex=gpt-5.6-sol"}}],
        "scope": [{"slot_id": "foreign-s", "route": {
            "kind": "api_chat", "target_id": "foreign/scope"}}],
        "advisory": {"enabled": True, "route": {
            "kind": "api_chat", "target_id": "foreign-advisory"}},
    }))
    for key in ("USE_LOCAL_MAIN", "USE_LOCAL_LIGHT", "USE_LOCAL_FALLBACK",
                "USE_LOCAL_CONSCIOUSNESS"):
        monkeypatch.setenv(key, "true")

    def assert_complete_actor(manifest):
        actor = manifest["harness"]["fixed_model_actor"]
        assert actor["mismatches"] == []
        assert not any(actor["local_routes"].values())
        assert {row["route"]["target_id"] for row in actor["review_pool"]} == {measured}
        assert {row["delivery"] for row in actor["review_pool"]} == {DEFAULT_DELIVERY}

    hbf_root = tmp_path / "hbf"

    def repeated_launch():
        """The refused launch keeps its folder; the next one writes into an ``attempt_*`` of its own."""
        [path] = hbf_root.glob("attempt_*/run_manifest.json")
        return json.loads(path.read_text(encoding="utf-8"))

    def discover_hbf(*_a, **_k):
        assert_complete_actor(repeated_launch())
        return ["task_1"]

    monkeypatch.setattr(hbf, "_read_task_ids", discover_hbf)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_harness_bench_fast.py",
            "--repo-dir",
            str(REPO),
            "--bench-root",
            str(tmp_path / "bench"),
            "--run-root",
            str(hbf_root),
            "--settings-path",
            str(settings),
            "--model",
            measured,
            "--allow-dirty-seed",
            "--dry-run",
        ],
    )
    # Unlike a fresh Harbor container, a CLI server uses saved model choices before
    # environment pins. Refuse this decoy rather than reporting an unexecuted model.
    assert hbf.main() == 1
    refusal = json.loads((hbf_root / "run_manifest.json").read_text(encoding="utf-8"))["extra"]
    assert refusal["outcome"] == "refused" and refusal["refusal"]["stage"] == "fixed_model_actor"
    original = settings.read_bytes()
    settings.write_text("{}", encoding="utf-8")
    assert hbf.main() == 0
    hbf_manifest = repeated_launch()
    assert set(hbf_manifest["model_slots"].values()) == {measured}
    assert "OUROBOROS_MODEL_HEAVY" not in hbf_manifest["model_slots"]
    assert _only_target(json.dumps(hbf_manifest["available_subagents"])) == measured
    assert_complete_actor(hbf_manifest)

    settings.write_bytes(original)
    smoke_root = tmp_path / "smoke"
    monkeypatch.setattr(smoke, "repo_root_from_devtools", lambda: REPO)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_harbor_smoke.py",
            "--run-root",
            str(smoke_root),
            "--settings-path",
            str(settings),
            "--model",
            measured,
            "--allow-dirty-seed",
        ],
    )
    assert smoke.main() == 0
    smoke_manifest = json.loads(
        (smoke_root / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert set(smoke_manifest["model_slots"].values()) == {measured}
    assert "OUROBOROS_MODEL_HEAVY" not in smoke_manifest["model_slots"]
    assert _only_target(json.dumps(smoke_manifest["available_subagents"])) == measured
    assert_complete_actor(smoke_manifest)


@pytest.mark.parametrize("saved,ambient,expected", [("packet", "", "packet"), ("", "packet", DEFAULT_DELIVERY),
                                                    ("packet", None, "packet"),
                                                    (None, "packet", "packet")])
def test_cli_wrapper_and_launcher_record_the_pool_read_by_the_server(tmp_path, monkeypatch, saved, ambient, expected):
    from devtools.benchmarks.harness_bench_fast import ouroboros_cli_wrapper as wrapper
    from devtools.benchmarks.harness_bench_fast import run_harness_bench_fast as hbf
    from tests._benchmark_servers import OwnServer
    from devtools.benchmarks.common import server_runner

    model = "openai/gpt-5.5"
    path, root = tmp_path / "operator" / "settings.json", tmp_path / "run"
    path.parent.mkdir()
    document = {"OPENROUTER_API_KEY": "private-fixture-value"}
    if saved is not None:
        document.update(_fixed_actor_settings(model, review_delivery=saved, review_slots=2))
    if ambient is None:  # the saved list may disable delegation but still require review
        document["OUROBOROS_SUBAGENTS"] = disabled_subagents_setting(model, review_delivery=saved, review_slots=2)
    before = json.dumps(document)
    path.write_text(before, encoding="utf-8")
    monkeypatch.chdir(path.parent)
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", path.name)
    monkeypatch.setenv("OUROBOROS_SUBAGENTS", "{bad" if ambient is None else
                       single_model_subagents_setting(model, review_delivery=ambient))
    monkeypatch.setattr(sys, "argv", ["hbf", "--model", model, "--data-dir", str(tmp_path / "data"),
                                     "--run-root", str(root), "--task", "example", "--settings-path", path.name,
                                     "--allow-dirty-seed", "--dry-run"])
    assert hbf.main() == 0
    manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
    command = shlex.split(manifest["harness"]["cli_command"])
    monkeypatch.chdir(root)
    assert pathlib.Path(command[command.index("--settings-path") + 1]).samefile(path)
    monkeypatch.setattr(wrapper, "_ensure_workspace_git_root", lambda _path: {})
    monkeypatch.setattr(OwnServer, "started", [])
    monkeypatch.setattr(server_runner, "IsolatedServer", OwnServer)
    monkeypatch.setattr(run_profile, "clone_checkout", lambda _repo, clone: clone.mkdir(parents=True) or 0)
    seen = []

    def cli(_cmd, *, env, **kwargs):
        server = OwnServer.started[-1]
        assert _cmd[_cmd.index("--url") + 1] == server.base_url
        assert "OUROBOROS_SUBAGENTS" not in env and "OUROBOROS_SETTINGS_PATH" not in env
        actual = run_profile.expected_view(server.document)
        if ambient is None:
            assert not parse_configured_subagents(actual["OUROBOROS_SUBAGENTS"]).enabled
        seen.extend(review_pool_projection(actual["OUROBOROS_SUBAGENTS"]))
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(wrapper.subprocess, "run", cli)
    assert wrapper.main([*command[2:], "sample"]) == 0
    assert [seat["delivery"] for seat in seen] == [expected] * (1 if saved is None else 2)
    for file in (root / "run_manifest.json", next(root.glob("per_task_logs/*/summary.json"))):
        text = file.read_text(encoding="utf-8")
        assert "private-fixture-value" not in text
        record = json.loads(text)
        assert record.get("harness", record)["fixed_model_actor"]["review_pool"] == seen
    assert path.read_text(encoding="utf-8") == before

    # A standalone invocation also selects the profile explicitly, relative to its caller.
    monkeypatch.chdir(path.parent)
    seen.clear()
    assert wrapper.main(["--model", model, "--settings-path", path.name, "--log-root", str(tmp_path / "logs"),
                         "--data-dir", str(tmp_path / "standalone"), "sample"]) == 0
    assert seen == manifest["harness"]["fixed_model_actor"]["review_pool"]


@pytest.mark.parametrize("which", ["harbor", "harness"])
def test_fixed_launchers_refuse_invalid_rosters_before_discovery(tmp_path, monkeypatch, which):
    from devtools.benchmarks.harness_bench_fast import run_harness_bench_fast as hbf
    from devtools.benchmarks.terminal_bench import run_harbor_smoke as smoke

    root = tmp_path / "run"
    monkeypatch.setenv("OUROBOROS_SUBAGENTS", "{bad")
    (tmp_path / "absent").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [which, "--run-root", str(root), "--allow-dirty-seed",
                                     "--model", "openai/gpt-5.5", "--settings-path", str(tmp_path / "absent")])
    monkeypatch.setattr(hbf, "_read_task_ids", lambda *_: pytest.fail("undisclosed discovery"))
    assert (smoke if which == "harbor" else hbf).main() == 1
    extra = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))["extra"]
    assert extra["outcome"] == "refused" and extra["exit_code"] == 1
    assert "OUROBOROS_SUBAGENTS" in extra["refusal"]["reason"]
    assert list(root.iterdir()) == [root / "run_manifest.json"]


def test_swe_pro_derived_profile_overrides_actor_without_heavy(tmp_path):
    from devtools.benchmarks.swe_bench_pro.e1v2.run_pro import derive_run_settings

    template = tmp_path / "template.json"
    template.write_text(json.dumps({
        "OUROBOROS_MODEL": "decoy/main",
        "OUROBOROS_MODEL_HEAVY": "decoy/heavy",
        "OUROBOROS_SUBAGENTS": single_model_subagents_setting("decoy/actor"),
    }), encoding="utf-8")
    out = tmp_path / "run"
    out.mkdir()
    derived = derive_run_settings(str(template), out, "openai/gpt-5.6-sol", 10.0, 5.0)
    payload = json.loads(derived.read_text(encoding="utf-8"))
    assert _only_target(payload["OUROBOROS_SUBAGENTS"]) == "openai/gpt-5.6-sol"
    assert "OUROBOROS_MODEL_HEAVY" not in payload


def test_swe_pro_all_resume_manifest_keeps_exact_actor_and_slots(tmp_path, monkeypatch):
    from devtools.benchmarks.common.run_profile import with_no_web_tools
    from devtools.benchmarks.swe_bench_pro import run_records
    from devtools.benchmarks.swe_bench_pro.e1v2 import run_pro

    out = tmp_path / "run"
    out.mkdir()
    ids = ["inst__a", "inst__b"]
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps({
            "OUROBOROS_MODEL": "decoy/template",
            "OUROBOROS_MODEL_HEAVY": "decoy/heavy",
            "OUROBOROS_SUBAGENTS": single_model_subagents_setting("decoy/actor", review_delivery="packet"),
        }),
        encoding="utf-8",
    )
    args = types.SimpleNamespace(
        full_set=True,
        csv="",
        start=1,
        limit=2,
        allow_dirty_seed=True,
        solve_timeout=0,
        settings=str(settings),
        solve_model="openai/gpt-5.6-sol",
        self_improve=False,
        cadence="off",
        reset_state=False,
        model_name="ouroboros-test",
        memory_mode="empty",
        disable_tools=with_no_web_tools(""),
        review_slots=3,
        review_effort="medium",
        runtime_mode="",
        image_input_mode="",
        total_budget=100.0,
        per_task_cost=10.0,
        pretask_evolution=False,
        pause_on_api_err=-1,
    )
    row = {"dockerhub_tag": "unused", "base_commit": "1" * 40}
    # Bind each synthetic capture to the same source, actor and method as the resumed request.
    requested_run = run_pro.requested_run

    def with_captures(request, source):
        profile = requested_run(request, source)
        folder = run_records.RunFolder(out, profile[-1])
        folder.open({})
        folder.assign(ids)
        for cid in ids:
            folder.begin(cid, row["base_commit"])
            task_dir = out / cid
            patch = f"diff --git a/{cid} b/{cid}\n"
            (task_dir / "patch.diff").write_bytes(patch.encode())
            capture = {"attempt_id": run_records.attempt_id(task_dir), **run_records.patch_digest(patch)}
            (task_dir / run_records.CAPTURE).write_text(json.dumps(capture), encoding="utf-8")
            folder.finish(cid, {"n_events": 2})
        return profile

    monkeypatch.setattr(run_pro, "requested_run", with_captures)
    monkeypatch.setattr(run_pro, "read_full_order", lambda: ids)
    monkeypatch.setattr(run_pro, "load_pro_rows", lambda selected: {i: row for i in selected})
    monkeypatch.setattr(run_pro, "assert_seed_is_git_directory", lambda _path: None)
    for name in ("ensure_util_image", "derive_run_settings", "run_instance", "docker_pull_if_missing"):
        monkeypatch.setattr(run_pro, name, lambda *_a, **_k: pytest.fail("resumed a captured task as a new one"))
    original_run = run_pro.subprocess.run

    def no_docker(cmd, **kwargs):
        assert cmd[0] != "docker"
        return original_run(cmd, **kwargs)

    monkeypatch.setattr(run_pro.subprocess, "run", no_docker)
    assert run_pro._run_schedule(args, out, "", "key") == 0
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["model_slots"]["OUROBOROS_MODEL"] == "openai/gpt-5.6-sol"
    assert "OUROBOROS_MODEL_HEAVY" not in manifest["model_slots"]
    assert _only_target(json.dumps(manifest["available_subagents"])) == (
        "openai/gpt-5.6-sol"
    )
    assert _pool(manifest["available_subagents"]) == [("openai/gpt-5.6-sol", "packet", "medium")] * 3
    assert manifest["harness"]["available_subagents_basis"] == "current_request"
    assert [p["instance_id"] for p in run_records.read_rows(out / "predictions.jsonl")] == ids
    timeline = (out / "timeline.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["original_review_pool"] for line in timeline] == ["unknown"] * len(ids)


def test_editbench_seed_disables_but_records_effective_main_actor(tmp_path, monkeypatch):
    from devtools.benchmarks.editbench import run_editbench

    fake_home = tmp_path / "home"
    (fake_home / "Ouroboros" / "data").mkdir(parents=True)
    (fake_home / "Ouroboros" / "data" / "settings.json").write_text(
        json.dumps({"OUROBOROS_MODEL": "anthropic/claude-fable-5"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(run_editbench.pathlib.Path, "home", lambda: fake_home)
    settings_path = run_editbench._seed_settings(tmp_path / "data", model="vendor/measured")
    payload = json.loads(settings_path.read_text(encoding="utf-8"))
    config = parse_configured_subagents(payload["OUROBOROS_SUBAGENTS"])
    assert config.enabled is False
    assert {row.route.target_id for row in config.items} == {payload["OUROBOROS_MODEL"]}
    assert _pool(payload["OUROBOROS_SUBAGENTS"]) == [(payload["OUROBOROS_MODEL"], DEFAULT_DELIVERY, "")]
    assert payload["OUROBOROS_MODEL"] == "vendor/measured"
    assert "OUROBOROS_MODEL_HEAVY" not in payload


def test_editbench_seed_omits_installation_routing_record(tmp_path, monkeypatch):
    from devtools.benchmarks.editbench import run_editbench

    model = "openrouter::test/bench"
    router = {"model": "openrouter::test/router", "use_local": False}
    live_settings = {
        "OUROBOROS_MODEL": "openrouter::test/main",
        "OUROBOROS_MODEL_LIGHT": "openrouter::test/light",
        "OUROBOROS_EFFORT_TASK": "high",
        "TOTAL_BUDGET": 17.0,
        "OUROBOROS_MODEL_ROUTING": {
            "policy": {
                "router": "test-skill:route", "rules": "Synthetic routing rules", "evaluator": router,
                "options": [{"id": "lead", "name": "Lead", "model": "openrouter::test/main", "use_local": False}],
                "default": "lead", "reads": [],
            },
            "tool_models": {"test-skill": {"model": "openrouter::test/tool", "use_local": False, "reads": []}},
            "approvals": {"router:test-skill:route": {"recipient": {"origin": "https://router.invalid"}}},
            "revision": "synthetic-revision",
            "policy_version": "synthetic-version",
        },
    }
    fake_home = tmp_path / "home"
    source = fake_home / "Ouroboros" / "data" / "settings.json"
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps(live_settings), encoding="utf-8")
    monkeypatch.setattr(run_editbench.pathlib.Path, "home", lambda: fake_home)

    path = run_editbench._seed_settings(tmp_path / "isolated", model=model)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert "OUROBOROS_MODEL_ROUTING" not in payload
    assert payload["OUROBOROS_MODEL"] == payload["OUROBOROS_MODEL_FALLBACKS"] == model
    assert payload["OUROBOROS_MODEL_LIGHT"] == model
    effective = run_profile.expected_view(payload)
    fresh = run_profile.expected_view(run_profile.fresh_settings({})[0])
    for key in ("OUROBOROS_EFFORT_TASK", "TOTAL_BUDGET"):
        assert effective[key] == fresh[key]


@pytest.mark.parametrize("effort", ["", "low", "max"])
def test_new_benchmark_settings_drop_retired_review_keys_and_keep_pool(effort):
    model = "vendor/measured"
    stale = {key: "foreign/stale" for key in RETIRED_REVIEW_KEYS}
    pinned = pin_single_model(model, review_slots=2, review_effort=effort, target=dict(stale))
    assert not RETIRED_REVIEW_KEYS.intersection(pinned)
    assert _pool(pinned["OUROBOROS_SUBAGENTS"]) == [(model, DEFAULT_DELIVERY, effort)] * 2
    # Seeding an isolated runtime cannot copy an old template's inert fields.
    isolated = build_isolated_settings({**stale, **pinned}, **stale)
    assert not RETIRED_REVIEW_KEYS.intersection(isolated)
    assert isolated["OUROBOROS_SUBAGENTS"] == pinned["OUROBOROS_SUBAGENTS"]


@pytest.mark.parametrize("env_overrides", [False, True])
def test_manifest_keeps_retired_review_keys_historical_only(tmp_path, monkeypatch, env_overrides):
    from devtools.benchmarks.common.manifests import ACTIVE_MODEL_SLOT_KEYS

    assert RETIRED_REVIEW_KEYS.issubset(MODEL_SLOT_KEYS)
    assert not RETIRED_REVIEW_KEYS.intersection(ACTIVE_MODEL_SLOT_KEYS)
    settings = {key: "foreign/stale" for key in RETIRED_REVIEW_KEYS}
    settings["OUROBOROS_MODEL"] = "vendor/measured"
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(settings), encoding="utf-8")
    for key, value in settings.items():
        monkeypatch.setenv(key, value)
    snapshot = model_slot_snapshot(path, env_overrides=env_overrides)
    assert snapshot["OUROBOROS_MODEL"] == "vendor/measured"
    assert not RETIRED_REVIEW_KEYS.intersection(snapshot)

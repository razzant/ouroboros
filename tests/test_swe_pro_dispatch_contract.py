"""Keyless tests of the SWE-Pro host driver's settings, receivers and dispatch."""
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from devtools.benchmarks.swe_bench_pro.e1v2 import orchestrate_probe, run_pro
from devtools.benchmarks.swe_bench_pro.e1v2.run_settings import RunChoices, build_run_settings
from devtools.benchmarks.common.run_profile import expected_values, expected_view
from devtools.benchmarks.common.model_slots import single_model_subagents_setting
from devtools.benchmarks.common.secrets import roster_routes
from ouroboros.llm_routing import resolve_target
from ouroboros.provider_models import declared_model_settings
from ouroboros.server_runtime import apply_runtime_provider_defaults
from tests._swe_pro_fixtures import record_answer


def test_probe_passes_the_sorted_position_instead_of_the_csv_index(tmp_path, monkeypatch):
    order = tmp_path / "order.csv"
    order.write_text("idx,instance_id,verdict\n20,second,FAIL\n4,first,FAIL\n", encoding="utf-8")
    dispatched = []

    def child(cmd, **_kwargs):
        start = int(cmd[cmd.index("--start") + 1])
        dispatched.extend(run_pro.read_csv_order(order)[start - 1:start])
        return SimpleNamespace(wait=lambda **_kw: 78)

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS", "1")
    monkeypatch.setattr(orchestrate_probe, "resolve_tags", lambda *_a: {})
    monkeypatch.setattr(subprocess, "Popen", child)
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_kw: SimpleNamespace(stdout=""))
    monkeypatch.setattr(orchestrate_probe.sys, "argv", ["probe", "--run-csv", str(order),
        "--out-dir", str(tmp_path / "run"), "--workers", "1", "--start", "2", "--limit", "1"])
    assert orchestrate_probe.main() == 78
    assert dispatched == ["second"]


@pytest.mark.parametrize("model", ["openai::synthetic", "openai/synthetic"])
def test_gateway_key_cannot_authorize_a_direct_solve(tmp_path, monkeypatch, model):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "gateway-only-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.invalid/private")
    args = run_pro.parse_args(["--out-dir", str(tmp_path), "--solve-model", model])
    with pytest.raises(run_pro.SettingsRefused, match="openai-compatible") as error:
        run_pro.requested_run(args, {})
    for secret in ("gateway-only-key", "gateway.invalid"):
        assert secret not in str(error.value) + json.dumps(error.value.refusal)


@pytest.mark.parametrize("slot,value", [
    ("OUROBOROS_MODEL_SAFETY_RECHECK", "openai::other"),
    ("OUROBOROS_MODEL_FALLBACKS", "openai-compatible::m,openai::other"),
    ("OUROBOROS_SUBAGENTS", single_model_subagents_setting("openai::other", review_slots=1)),
])
def test_gateway_admission_checks_non_main_routes(monkeypatch, slot, value):
    monkeypatch.setenv("OPENAI_API_KEY", "gateway-only-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.invalid/private")
    monkeypatch.setenv("OPENROUTER_API_KEY", "separate-key")
    providers = run_pro.provider_environment()
    document, _ = build_run_settings({}, RunChoices("openai-compatible::m", 5), 10)
    with pytest.raises(ValueError, match="openai-compatible"):
        run_pro.gateway_identity({**document, slot: value}, providers)
    routed, _ = build_run_settings({}, RunChoices("openai/m", 5), 10)
    assert run_pro.gateway_identity(routed, providers) == {}
    assert resolve_target(routed["OUROBOROS_MODEL"], providers)["api_key"] == "separate-key"


def test_resume_binds_the_compatible_address_but_allows_key_rotation(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "gateway-only-key")
    address = "https://gateway.invalid/private"
    monkeypatch.setenv("OPENAI_BASE_URL", address)
    args = run_pro.parse_args(["--out-dir", str(tmp_path), "--solve-model", "openai-compatible::m"])
    records = run_pro.run_records

    def request():
        return run_pro.requested_run(args, {"head": "synthetic"})

    first = request()
    folder = records.RunFolder(tmp_path, first[-1])
    folder.assign(["a"])
    record_answer(folder, "a", "synthetic patch")
    monkeypatch.setenv("OPENAI_API_KEY", "rotated-key")
    assert records.RunFolder(tmp_path, request()[-1]).open({"a": "synthetic-base"}) == {"a"}
    monkeypatch.setenv("OPENAI_BASE_URL", address + "-other-tenant")
    second = request()
    with pytest.raises(records.ResultsFromAnotherRun, match="another_configuration") as error:
        records.RunFolder(tmp_path, second[-1]).open({})
    another = records.begin_attempt(tmp_path / "other", "a", "synthetic-base", second[-1])
    assert another["configuration_sha256"] != json.loads((tmp_path / "a/attempt.json").read_text())["configuration_sha256"]
    report = json.dumps([first, second, error.value.refusal]) + "".join(
        p.read_text() for p in tmp_path.rglob("*") if p.is_file())
    for secret in ("gateway.invalid", "gateway-only-key", "rotated-key"):
        assert secret not in report


@pytest.mark.parametrize("model,gateway", [
    ("openai-compatible::m", True), ("openai::synthetic", False), ("openai/synthetic", False),
])
def test_pro_container_routes_each_role_to_the_keys_receiver(tmp_path, monkeypatch, model, gateway):
    key, address = "fake-key", "https://synthetic.invalid/v1"
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", key)
    if gateway:
        monkeypatch.setenv("OPENAI_BASE_URL", address)
    else:
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS", "1")
    monkeypatch.setattr(run_pro, "docker_pull_if_missing", lambda _: True)
    monkeypatch.setattr(run_pro, "image_libc", lambda _: "glibc")
    monkeypatch.setattr(run_pro, "volume_exists", lambda _: True)
    monkeypatch.setattr(run_pro, "kill_container", lambda _: None)
    monkeypatch.setattr(run_pro, "read_outputs", lambda *_a, **_kw: {})
    args = run_pro.parse_args(["--out-dir", str(tmp_path), "--solve-model", model])
    template, _, _, _ = run_pro.requested_run(args, {})
    seed = run_pro.derive_run_settings(template, tmp_path, args.solve_model, 5, 5)
    launch = []

    def observe(cmd, **kwargs):
        if cmd[:2] == ["docker", "run"]:
            launch.append((cmd, kwargs["env"]))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", observe)
    run_pro.run_instance("test", {"base_commit": "synthetic", "dockerhub_tag": "test"}, args, "", seed, 5)
    [(cmd, env)] = launch
    assert key not in " ".join(cmd) and address not in " ".join(cmd)
    passed = {}
    for flag, value in zip(cmd, cmd[1:]):
        if flag == "-e":
            name, sep, literal = value.partition("=")
            passed[name] = literal if sep else env[name]
    view = apply_runtime_provider_defaults(expected_view(json.loads(seed.read_text()), passed))[0]
    roles = [*declared_model_settings(view).values(), *roster_routes(view)]
    assert roster_routes(view) and view["OUROBOROS_MODEL"] in roles
    for role in roles:
        for route in role.split(","):
            receiver = resolve_target(route, view)
            assert receiver["api_key"] == key
            assert receiver["base_url"] == (address if gateway else "https://api.openai.com/v1")
    if gateway:
        assert not resolve_target("openai::unrelated", view)["api_key"]


def test_pro_observation_accepts_the_runtime_default_direct_main_spellings(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    document, _ = build_run_settings({}, RunChoices("openai/gpt-5.5", 5), 10)
    assert expected_values(document, {"OPENAI_API_KEY": "test-key"})["OUROBOROS_MODEL"] == "openai::gpt-5.5"


def test_default_solve_model_binds_direct_only_reviewers_to_the_same_provider(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    for key in ("OPENROUTER_API_KEY", "OPENAI_BASE_URL", "OPENAI_COMPATIBLE_BASE_URL", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    document, _ = build_run_settings({}, RunChoices("openai/gpt-5.5", 5), 10)
    assert document["OUROBOROS_SUBAGENTS"] == single_model_subagents_setting("openai::gpt-5.5", review_slots=3)


def test_unqualified_run_uses_its_own_volume_namespace(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    scopes = []
    monkeypatch.setattr(run_pro, "_run_schedule", lambda _args, _root, suffix, _key: scopes.append(suffix) or 0)
    for folder, extra in (("first", []), ("second", []), ("first", []), ("first", ["--volume-suffix=-named"])):
        monkeypatch.setattr(run_pro.sys, "argv", ["run_pro", "--out-dir", str(tmp_path / folder), *extra])
        assert run_pro.main() == 0
    assert scopes[0] == scopes[2] and scopes[0] != scopes[1]
    assert scopes[3] == "-named"


def test_probe_keeps_reset_failure_local_and_exports_other_answers(tmp_path, monkeypatch):
    ledger = run_pro.run_records
    order = tmp_path / "order.csv"
    order.write_text("idx,instance_id,verdict\n1,first,FAIL\n2,second,FAIL\n", encoding="utf-8")
    launches = []

    def child(cmd, **_kwargs):
        position = int(cmd[cmd.index("--start") + 1])
        launches.append(position)
        folder = Path(cmd[cmd.index("--out-dir") + 1])
        if position == 1:
            ledger.write_json(folder / "run_manifest.json", {"extra": {"outcome": "refused", "exit_code": 2,
                "refusal": {"stage": "volume_reset", "reason": "volume_reset_failed", "exit_code": 2}}})
            return SimpleNamespace(wait=lambda **_kw: 2)
        ledger.write_rows(folder / "timeline.jsonl", [{"instance_id": "second", "spent_after_usd": 0.2}])
        return SimpleNamespace(wait=lambda **_kw: 0)

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS", "1")
    monkeypatch.setattr(orchestrate_probe, "resolve_tags", lambda *_a: {})
    monkeypatch.setattr(subprocess, "Popen", child)
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_kw: SimpleNamespace(stdout=""))
    root = tmp_path / "run"
    monkeypatch.setattr(orchestrate_probe.sys, "argv", ["probe", "--run-csv", str(order),
        "--out-dir", str(root), "--workers", "1", "--no-grade"])
    orchestrate_probe.main()
    assert launches == [1, 2]
    assert (root / "predictions.jsonl").exists()
    assert ledger.read_ledger(root / ledger.LEDGER)["first"]["reason_code"] == "volume_reset_failed"


@pytest.mark.parametrize("rechecked", [None, 0.25, 500.0], ids=["still-unreadable", "recovered", "exhausted"])
def test_pro_rechecks_spend_before_the_next_solve_and_preserves_the_first_answer(tmp_path, monkeypatch, rechecked):
    out = tmp_path / "solve"
    settings = tmp_path / "settings.json"
    settings.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture")
    monkeypatch.setattr(run_pro.sys, "argv", ["run_pro", "--full-set", "--out-dir", str(out),
        "--settings", str(settings), "--allow-dirty-seed", "--solve-model", "openai/gpt-synthetic"])
    monkeypatch.setattr(run_pro, "read_full_order", lambda: ["a", "b"])
    monkeypatch.setattr(run_pro, "load_pro_rows", lambda ids: {i: {"dockerhub_tag": "fixture"} for i in ids})
    for name in ("assert_seed_is_git_directory", "ensure_util_image", "docker_pull_if_missing", "dump_state"):
        monkeypatch.setattr(run_pro, name, lambda *_: None)
    monkeypatch.setattr(run_pro, "volume_exists", lambda _: False)
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_kw: SimpleNamespace(returncode=0, stdout="", stderr=""))
    spends = iter([0.0, None, rechecked, 0.5])
    monkeypatch.setattr(run_pro, "read_spent_usd", lambda _: next(spends))
    solved = []

    def solve(cid, *_args):
        solved.append(cid)
        records = run_pro.run_records
        dest = records.task_folder(out, cid)
        patch = f"fixture-{cid}"
        (dest / "patch.diff").write_text(patch, encoding="utf-8")
        records.write_json(dest / records.CAPTURE,
                           {"attempt_id": records.attempt_id(dest), **records.patch_digest(patch)})
        return {"model_patch": patch, "n_events": 2, "task": {"provider_failure": ""}}

    monkeypatch.setattr(run_pro, "run_instance", solve)
    assert run_pro.main() == (2 if rechecked is None else 75 if rechecked == 500.0 else 0)
    assert solved == (["a", "b"] if rechecked == 0.25 else ["a"])
    records = run_pro.run_records
    assert [p["model_patch"] for p in records.read_rows(out / "predictions.jsonl")] == [f"fixture-{i}" for i in solved]
    assert records.read_rows(out / "timeline.jsonl")[0]["spent_after_usd"] is None
    extra = json.loads((out / "run_manifest.json").read_text())["extra"]
    if rechecked != 0.25:
        code, reason = (2, run_pro.BUDGET_UNOBSERVED) if rechecked is None else (75, "budget_exhausted")
        assert (extra["outcome"], extra["exit_code"], extra["stop_reason"]) == ("stopped_early", code, reason)
        assert records.read_ledger(out / records.LEDGER)["b"]["status"] == "not_attempted"
    else:
        assert extra["outcome"] == "completed"


@pytest.mark.parametrize("first, recovered, cap, launches, known, counted, unknown", [
    ("no-ledger", None, 3, [1, 2], 0.25, 0.25, 0),
    ("unattempted", None, 3, [1, 2], 0.25, 0.25, 0),
    ("timeout", 0.5, 3, [1, 2], 0.75, 0.75, 0),
    ("timeout", None, 3, [1, 2], 0.25, 2.25, 1),
    ("timeout", None, 2, [1], 0.0, 2.0, 1),
])
def test_probe_budgets_from_the_workers_reset_volume_without_discarding_answers(
        tmp_path, monkeypatch, first, recovered, cap, launches, known, counted, unknown):
    root = tmp_path / "run"
    order = tmp_path / "order.csv"
    order.write_text("idx,instance_id,verdict\n1,a,FAIL\n2,b,FAIL\n", encoding="utf-8")
    records = run_pro.run_records
    seen, reads = [], []
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture")
    monkeypatch.setenv("OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS", "1")
    monkeypatch.setattr(orchestrate_probe, "resolve_tags", lambda *_: {})
    monkeypatch.setattr(orchestrate_probe, "reap_timed_out_runpro", lambda *_a, **_kw: -9)
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_kw: SimpleNamespace(stdout=""))
    monkeypatch.setattr(orchestrate_probe, "read_spent_usd", lambda volume: reads.append(volume) or recovered, raising=False)

    def child(cmd, **_kwargs):
        position = int(cmd[cmd.index("--start") + 1])
        seen.append(position)
        assert "--reset-state" in cmd
        dest = Path(cmd[cmd.index("--out-dir") + 1])
        if position == 1 and first != "timeout":
            if first == "unattempted":
                records.write_rows(dest / records.LEDGER, [records.unanswered_row("a")])
            return SimpleNamespace(wait=lambda **_: 1)
        iid = "a" if position == 1 else "b"
        record_answer(records.RunFolder(dest, {"model_label": "fixture"}), iid, "new-" + iid)
        records.write_rows(dest / "timeline.jsonl", [{"instance_id": iid, "spent_after_usd": None if position == 1 else 0.25}])

        def wait(**kwargs):
            if position == 1:
                raise subprocess.TimeoutExpired("fixture", kwargs["timeout"])
            return 0

        return SimpleNamespace(wait=wait)

    monkeypatch.setattr(subprocess, "Popen", child)
    monkeypatch.setattr(orchestrate_probe.sys, "argv", ["probe", "--run-csv", str(order), "--out-dir", str(root),
        "--workers", "1", "--no-grade", "--per-task-cost", "2", "--total-budget", str(cap)])
    assert orchestrate_probe.main() == 0
    assert seen == launches
    assert reads == ([f"obo-data{run_pro.run_volume_suffix(root)}-w0"] if first == "timeout" else [])
    manifest = json.loads((root / "manifest.json").read_text())
    assert (manifest["known_spent_usd"], manifest["cum_spent_usd"], manifest["budget_accounted_usd"],
            manifest["n_spend_unknown"], manifest["stopped_on_budget"]) == (
        known, None if unknown else known, counted, unknown, counted >= cap)
    assert [p["model_patch"] for p in records.read_rows(root / "predictions.jsonl")] == (
        (["new-a"] if first == "timeout" else []) + (["new-b"] if 2 in launches else []))

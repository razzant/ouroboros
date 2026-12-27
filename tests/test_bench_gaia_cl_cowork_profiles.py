"""GAIA, CoWork Bench and CL-Bench run a fresh install plus named choices and report what the server confirms.

Synthetic settings and stand-in processes only: no server, model, container or benchmark data."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from devtools.benchmarks.common import run_profile
from devtools.benchmarks.common.model_slots import review_pool_projection
from devtools.benchmarks.continual_learning import run_clb
from devtools.benchmarks.cowork_bench import run_cowork_bench as cowork
from devtools.benchmarks.cowork_bench import run_settings as cowork_settings
from devtools.benchmarks.cowork_bench.container import main_ouroboros as adapter
from devtools.benchmarks.gaia import run_gaia
from ouroboros.configured_subagents import REVIEW_DELIVERY_NATIVE
from ouroboros.settings_defaults import SETTINGS_DEFAULTS
from tests._benchmark_servers import committed_template

BENCH = Path(run_gaia.__file__).resolve().parents[1]
MODEL = "openai/gpt-5.5"
NAMES = ("gaia", "cowork_bench", "continual_learning")


def _template(name: str) -> dict:
    return json.loads((BENCH / name / "settings_base.json").read_text(encoding="utf-8"))


def _packet(template: dict) -> dict:
    roster = json.loads(template["OUROBOROS_SUBAGENTS"])
    for row in roster["items"]:
        if row.get("review_eligible"):
            row["delivery"] = "packet"
    return {**template, "OUROBOROS_SUBAGENTS": json.dumps(roster)}


def _profile(name: str, template: dict) -> tuple[dict, dict]:
    if name == "gaia":
        return run_gaia._settings_profile(template, MODEL)
    if name == "cowork_bench":
        return run_profile.fresh_settings(cowork.setting_choices(template, cowork.parse_args(["--model", MODEL])))
    return run_profile.fresh_settings(run_clb.setting_choices(
        template, solve_model=MODEL, evolution=False, total_budget=5, effort="low"))


@pytest.mark.parametrize("name", NAMES)
def test_only_the_shipped_template_publishes_its_own_reasons(name, tmp_path, monkeypatch):
    """The shipped file's `_why` is this repository's reviewed text; an operator's file is not."""
    shipped, neutral = _template(name), "chosen in the settings template"
    path = committed_template(tmp_path, monkeypatch, name)
    if name == "cowork_bench":
        monkeypatch.setattr(cowork_settings, "SETTINGS_TEMPLATE", path)
    else:
        monkeypatch.setattr(run_gaia if name == "gaia" else run_clb, "HERE", path.parent)
    # The same values with reasons an operator wrote: the file is no longer the shipped one, so
    # its free-form words stay out of the record and the neutral description stands in.
    theirs = {**shipped, "_why": {key: "operator note sk-live-0123456789abcdef" for key in shipped["_why"]}}
    record = _profile(name, theirs)[1]
    # Settings the template itself decides (a flag such as --solve-model brings its own reason).
    owned = [key for key, row in record["deviations"].items() if row["reason"] == neutral and key in shipped["_why"]]
    assert owned
    published = _profile(name, shipped)[1]["deviations"]
    assert {key: published[key]["reason"] for key in owned} == {key: shipped["_why"][key] for key in owned}
    assert "sk-live" not in json.dumps(record)
    path.write_text(json.dumps(theirs), encoding="utf-8")
    edited = _profile(name, json.loads(path.read_text(encoding="utf-8")))[1]
    assert edited["deviations"] == record["deviations"]


@pytest.mark.parametrize("name", NAMES)
def test_a_profile_is_a_fresh_install_plus_reasoned_choices(name):
    document, record = _profile(name, _template(name))
    fresh, _ = run_profile.fresh_settings({})
    seen, plain = run_profile.expected_view(document), run_profile.expected_view(fresh)

    named = set(record["deviations"]) | set(record["implied_by_deviations"])
    assert record["source"] == "product_fresh_install"
    assert all(row["reason"].strip() for row in record["deviations"].values())
    changed = {key for key in seen if not key.startswith("_") and seen[key] != plain.get(key)}
    assert changed - {"OUROBOROS_CONTEXT_MODE_AUTO_LOW"} <= named
    # The older install's 200 rounds never return by omission.
    if name != "cowork_bench":
        assert seen["OUROBOROS_MAX_ROUNDS"] == plain["OUROBOROS_MAX_ROUNDS"]
        assert seen["OUROBOROS_CONTEXT_MODE"] == plain["OUROBOROS_CONTEXT_MODE"]


@pytest.mark.parametrize("name", NAMES)
def test_a_template_names_only_known_settings_and_says_why(name):
    template = _template(name)
    chosen = {key for key in template if key != "_why" and not run_clb._is_secret(key)
              and key != run_clb.DISABLED_TOOLS_KEY}
    assert chosen <= set(SETTINGS_DEFAULTS)
    assert set(template["_why"]) == chosen


@pytest.mark.parametrize("name", NAMES)
def test_packet_reviewers_are_an_explicit_choice_the_run_keeps(name):
    def seats(template):
        return review_pool_projection(_profile(name, template)[0]["OUROBOROS_SUBAGENTS"])

    stock, chosen = seats(_template(name)), seats(_packet(_template(name)))
    assert len(stock) == len(chosen) == 3
    assert {row["delivery"] for row in stock} == {REVIEW_DELIVERY_NATIVE}
    assert {row["delivery"] for row in chosen} == {"packet"}


# --- CoWork: the container adapter reads the started server before it sends the task ---------- #

@pytest.mark.parametrize("outcome, reason", [
    (0, ""), (run_profile.REFUSED_EXIT, "server_settings_refused"), (run_profile.UNOBSERVED_EXIT, "server_not_observed"),
    (1, "server_not_observed"), (OSError("no interpreter"), "server_not_observed"),
])
def test_cowork_sends_nothing_to_a_server_that_was_not_confirmed(monkeypatch, tmp_path, outcome, reason):
    asked = []

    def run(argv, **_kwargs):
        asked.append(argv)
        if isinstance(outcome, OSError):
            raise outcome
        return SimpleNamespace(returncode=outcome, stdout="", stderr="mismatch: OUROBOROS_SAFETY_MODE")

    monkeypatch.setattr(adapter.subprocess, "run", run)
    call = lambda: adapter.observe_server("http://127.0.0.1:1", tmp_path / "s.json", tmp_path / "o.json", {})  # noqa: E731
    if reason:
        with pytest.raises(adapter.EngineFailure) as failed:
            call()
        assert failed.value.reason == reason
    else:
        call()
    assert asked[0][asked[0].index("--url") + 1] == "http://127.0.0.1:1"
    assert adapter.OBSERVE_REFUSED_EXIT == run_profile.REFUSED_EXIT


def test_cowork_ledger_carries_what_the_server_and_the_task_confirmed(tmp_path):
    row = lambda: cowork.ledger_row("one", tmp_path, {"status": "success"}, protocol="legacy")["details"]  # noqa: E731
    assert row()["server_observation"] == {"available": "unknown"}
    assert row()["task_receipt"] == {"available": False}
    (tmp_path / cowork.OBSERVATION_NAME).write_text(json.dumps(
        {"available": True, "refuse": ["OUROBOROS_SAFETY_MODE"], "mismatches": [{"key": "OUROBOROS_SAFETY_MODE"}]}))
    assert row()["server_observation"] == {
        "available": True, "refuse": ["OUROBOROS_SAFETY_MODE"], "mismatches": [{"key": "OUROBOROS_SAFETY_MODE"}]}


# --- CL-Bench: an external runner starts the servers ------------------------------------------ #

def _clb(tmp_path, template: dict | None = None):
    args = argparse.Namespace(ouroboros_clone=str(tmp_path), effort="low", or_provider="", docker=True,
                              path="bridge", model=MODEL, evolution=False)
    settings = run_clb.render_run_settings(Path("unused"), tmp_path, solve_model=MODEL, evolution=False,
                                           total_budget=5, template=template or _template("continual_learning"))
    return settings, args


def test_clb_exports_safety_the_review_count_and_the_whole_panel(tmp_path):
    settings, args = _clb(tmp_path)
    env = run_clb._sanitized_child_env(tmp_path, settings, args)
    assert (env["OUROBOROS_SAFETY_MODE"], env["OUROBOROS_REVIEW_MAX_CYCLES"]) == ("light", "unlimited")
    assert env["OUROBOROS_TASK_REVIEW_MODE"] == "required"
    assert len(review_pool_projection(env["OUROBOROS_SUBAGENTS"])) == 3
    assert set(run_profile.NO_WEB_TOOLS) <= set(env["CLBENCH_SOLVE_DISABLED_TOOLS"].split(","))

    settings, _ = _clb(tmp_path, {**_template("continual_learning"), "OUROBOROS_SAFETY_MODE": "full",
                                  "OUROBOROS_REVIEW_MAX_CYCLES": "3"})
    env = run_clb._sanitized_child_env(tmp_path, settings, args)
    assert (env["OUROBOROS_SAFETY_MODE"], env["OUROBOROS_REVIEW_MAX_CYCLES"]) == ("full", "3")


def test_clb_says_which_settings_it_cannot_confirm(tmp_path):
    settings, args = _clb(tmp_path, {**_template("continual_learning"), "OUROBOROS_SAFETY_MODE": "full"})
    unpatched = run_clb._fidelity_report(settings, args)
    assert unpatched["exported_but_not_confirmed"]["OUROBOROS_REVIEW_MAX_CYCLES"]["declared"] == "unlimited"
    assert "OUROBOROS_CONTEXT_MODE" in unpatched["exported_but_not_confirmed"]

    patched = run_clb._fidelity_report(settings, args, {"patches": {"clb_env_campaign_overrides.v6745": True}})
    assert "OUROBOROS_CONTEXT_MODE" in patched["enforced_via_operator_patch"]
    assert "OUROBOROS_REVIEW_MAX_CYCLES" in patched["exported_but_not_confirmed"]
    # The host adapter writes Safety "light" into the server's file, whatever was declared.
    args.docker = False
    host = run_clb._fidelity_report(settings, args, {"patches": {"clb_host_available_subagents.phase1d": True}})
    assert host["declared_only_pinned_adapter_gap"]["OUROBOROS_SAFETY_MODE"]["declared"] == "full"


def test_clb_rows_carry_the_tasks_own_record(tmp_path):
    folder = tmp_path / "traces" / "stateless" / "toy" / "q000"
    folder.mkdir(parents=True)
    (folder / "task_outcome.json").write_text(json.dumps({"domain": "toy", "instance_index": 0, "reward": 1.0}))
    (tmp_path / "run_manifest.json").write_text(json.dumps(
        {"requested_task_ids": ["toy:q000"], "extra": {"phases": "stateless", "solve_model": f"openrouter/{MODEL}"}}))

    def receipt():
        run_clb.collect_results(tmp_path)
        return json.loads((tmp_path / "result_index.jsonl").read_text().splitlines()[0])["task_receipt"]

    assert receipt() == {"available": False}
    (folder / "ouroboros_task_final.json").write_text(json.dumps(
        {"task_id": "0123456789abcdef", "model_execution": {"used_model": MODEL}}))
    assert receipt()["used_model_is_the_pinned_one"] is True


# --- GAIA: a profile that forbids the web shuts every door, and a dry run spends nothing ------ #

def _gaia_args(**over) -> SimpleNamespace:
    args = SimpleNamespace(profile="web_off_baseline", disable_tools=None, websearch_backend="",
                           main_web_search="off", main_web_search_engine="auto")
    for key, value in over.items():
        setattr(args, key, value)
    run_gaia._apply_profile_defaults(args)
    return args


@pytest.mark.parametrize("named", [None, "web_search", "claude_code_edit,vlm_query"])
def test_the_no_web_gaia_profile_leaves_no_web_route_open(named):
    args = _gaia_args(disable_tools=named)
    withheld = set(args.disable_tools.split(","))
    # The task half: `web_search` alone left browse_page, github_read and skill_install open, and a
    # list the operator named is completed too — this profile's method forbids the web.
    assert set(run_profile.NO_WEB_TOOLS) <= withheld
    assert withheld >= set((named or "").split(",")) - {""}
    assert (args.websearch_backend, args.main_web_search) == ("ddgs", "off")
    # The settings half: starter skills, MCP servers and provider search are doors of their own.
    document, record = run_gaia._settings_profile(_template("gaia"), MODEL, no_web=True,
                                                  websearch_backend=args.websearch_backend,
                                                  main_web_search=args.main_web_search)
    assert run_profile.open_web_routes(document, args.disable_tools) == []
    assert document["OUROBOROS_STARTER_SKILLS"] == "[]"
    assert all(row["reason"].strip() for row in record["deviations"].values())


def test_the_searching_gaia_profiles_keep_their_web():
    assert _gaia_args(profile="strict_ddgs").disable_tools == "claude_code_edit"
    quality = _gaia_args(profile="quality_openrouter_web")
    assert quality.main_web_search == "openrouter" and "browse_page" not in quality.disable_tools
    open_doors = run_profile.open_web_routes(
        run_gaia._settings_profile(_template("gaia"), MODEL)[0], "claude_code_edit")
    assert "provider_search" in open_doors or "starter_skills" in open_doors


def test_a_gaia_dry_run_writes_no_credential_and_binds_no_port(tmp_path, monkeypatch):
    bound: list[int] = []
    monkeypatch.setattr(run_gaia, "_free_port", lambda: bound.append(1) or 1)
    monkeypatch.setattr(run_gaia, "_resolve_provider_keys",
                        lambda keys: {key: "live-provider-key" for key in keys})
    out = tmp_path / "run"
    with contextlib.redirect_stdout(io.StringIO()):
        assert run_gaia.main(["--dry-run", "--allow-dirty-seed", "--out-dir", str(out),
                              "--solve-model", MODEL]) == 0
    # A refused or unspent run leaves the dir holding its record and nothing else.
    assert not (out / "settings.json").exists()
    assert bound == []
    assert "live-provider-key" not in "\n".join(
        path.read_text(encoding="utf-8") for path in out.rglob("*.json"))
    # The record still carries every settings-derived fact, read from the credential-free document.
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["extra"]["outcome"] == "dry_run"
    assert manifest["model_slots"]["OUROBOROS_MODEL"] == MODEL
    assert manifest["available_subagents"]["items"][0]["route"]["target_id"] == MODEL

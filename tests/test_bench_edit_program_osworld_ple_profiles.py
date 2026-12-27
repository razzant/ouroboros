"""EditBench, ProgramBench, OSWorld and PLE take their settings from a fresh install plus reasoned
deviations, and report what the server that ran the tasks actually served.

Everything here is inert: synthetic keys, a loopback stub in place of a server, no model call.
"""

from __future__ import annotations

import contextlib
import json
import pathlib
import sys
import tempfile
import threading

import pytest

from devtools.benchmarks.common import run_profile as rp
from devtools.benchmarks.common.model_slots import pin_single_model
from devtools.benchmarks.editbench import run_editbench
from devtools.benchmarks.osworld import served_profile as osworld
from devtools.benchmarks.programbench import run_programbench_e2e as programbench
from devtools.benchmarks.programbench.schemas import task_body
from devtools.benchmarks.swe_bench_pro import run_records
from tests._benchmark_servers import stub_server as http_server

BENCH = pathlib.Path(rp.__file__).resolve().parents[1]
KEY = "synthetic-provider-key-0001"
ROUNDS, STARTERS, ROSTER = "OUROBOROS_MAX_ROUNDS", "OUROBOROS_STARTER_SKILLS", "OUROBOROS_SUBAGENTS"


@pytest.fixture(autouse=True)
def no_ambient_connection(monkeypatch):
    """The developer's own provider variables are not part of any profile under test."""
    for key in rp.ALL_PROVIDER_CREDENTIAL_KEYS:
        monkeypatch.delenv(key, raising=False)


@contextlib.contextmanager
def stub_server(settings: dict, *, runtime_mode: str = ""):
    """A loopback server that answers the requests of ``observe_server`` with ``settings``."""
    routes = {
        "/api/health": {"status": "ok", "runtime_version": "7.14.8"},
        "/api/state": {"supervisor_ready": True, "workers_total": 1,
                       "context_mode": settings.get("OUROBOROS_CONTEXT_MODE", "low"),
                       "runtime_mode": runtime_mode or settings.get("OUROBOROS_RUNTIME_MODE", "advanced")},
        "/api/settings": settings,
        "/api/extensions": {"skills": []},
    }

    with http_server(routes) as (address, _seen):
        yield address


def served(document: dict, **changes) -> dict:
    """What a server started on ``document`` answers, with a credential it must never echo onward."""
    return {**rp.expected_view(document), "OPENROUTER_API_KEY": KEY, **changes}


def template(bench: str) -> dict:
    return json.loads((BENCH / bench / "settings_base.json").read_text(encoding="utf-8"))


def rendered(bench: str, tmp_path: pathlib.Path, *, no_web: bool = False) -> tuple[pathlib.Path, dict]:
    """The settings file ``run_profile render`` writes from a committed template."""
    choices, withheld = rp.profile_choices(template(bench), "chosen in the settings template")
    assert withheld == []
    document, _record = rp.fresh_settings({**choices, **(rp.no_web_deviations() if no_web else {})})
    return rp.write_private_settings(tmp_path / f"{bench}-settings.json", document), document


def review_seats(view: dict) -> list[dict]:
    return [row for row in rp.public_value(ROSTER, view[ROSTER])["rows"] if row["reviews"]]


# --------------------------------------------------------------------------- #
# The committed templates: deviations with reasons, nothing copied
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("bench", ["programbench", "osworld"])
def test_a_template_names_only_reasoned_deviations(bench):
    raw = template(bench)
    why = raw["_why"]
    keys = set(raw) - {"_why"}
    assert keys == set(why) and all(str(reason).strip() for reason in why.values())
    # No blank credential, no restated default, no local-routing switch: those are a fresh install's.
    assert not keys & set(rp.ALL_PROVIDER_CREDENTIAL_KEYS)
    assert not {key for key in keys if key.startswith("USE_LOCAL_")}
    assert "OUROBOROS_POST_TASK_EVOLUTION" not in keys
    choices, withheld = rp.profile_choices(raw, "unused", trusted_reasons=True)
    assert set(choices) == keys and withheld == []
    assert {key: reason for key, (_value, reason) in choices.items()} == why
    _document, record = rp.fresh_settings(choices)
    assert set(record["deviations"]) == keys
    # The reviewers' packet is a stated choice of this method, never an inherited one.
    view = rp.expected_view(_document)
    assert [row.get("delivery") for row in review_seats(view)] == ["packet"] * 3
    assert "packet" in why[ROSTER]


def test_osworld_keeps_its_declared_limits_and_installs_no_starter_skill():
    raw = template("osworld")
    assert (raw[ROUNDS], raw["OUROBOROS_MAX_WORKERS"]) == (200, 4)
    assert (raw["OUROBOROS_TASK_REVIEW_MODE"], raw["OUROBOROS_RUNTIME_MODE"], raw["OUROBOROS_SAFETY_MODE"]) == (
        "required", "pro", "light")
    assert raw[STARTERS] == "[]"


# --------------------------------------------------------------------------- #
# EditBench: its own server, no web
# --------------------------------------------------------------------------- #

def test_editbench_borrows_a_connection_and_nothing_else():
    source = {"OPENROUTER_API_KEY": KEY, "OUROBOROS_MODEL": "vendor/another-installation", "TOTAL_BUDGET": 17,
              ROUNDS: 7, STARTERS: "", "GITHUB_TOKEN": "synthetic-token"}
    document, record = run_editbench.run_settings(source=source)
    view, fresh = rp.expected_view(document), rp.expected_view(rp.fresh_settings({})[0])

    assert document["OPENROUTER_API_KEY"] == KEY and "GITHUB_TOKEN" not in document
    assert view["OUROBOROS_MODEL"] and view["OUROBOROS_MODEL"] != "vendor/another-installation"
    assert (view["TOTAL_BUDGET"], view[ROUNDS]) == (fresh["TOTAL_BUDGET"], fresh[ROUNDS])
    assert (view["OUROBOROS_TASK_REVIEW_MODE"], view["OUROBOROS_SAFETY_MODE"]) == ("off", "off")
    assert rp.public_value(ROSTER, view[ROSTER])["delegation"] is False
    assert all(row["reason"].strip() for row in record["deviations"].values())
    assert KEY not in json.dumps(record) and "synthetic-token" not in json.dumps(record)


def test_editbench_closes_every_web_route_from_a_clean_start():
    document, _record = run_editbench.run_settings(source={"OPENROUTER_API_KEY": KEY})
    view = rp.expected_view(document)
    # "[]" selects no starter skill; a blank value would install the recommended set.
    assert (view[STARTERS], view["OUROBOROS_MAIN_WEB_SEARCH"], view["MCP_ENABLED"]) == ("[]", "off", False)
    assert set(rp.NO_WEB_TOOLS) <= set(run_editbench.BASE_DISABLED)
    assert {"run_command", "schedule_subagent", "review_change"} <= set(run_editbench.BASE_DISABLED)
    assert rp.open_web_routes(view, run_editbench.BASE_DISABLED) == []
    # The settings alone do not close it: without the withheld tools the doors are named.
    assert "tool:web_search" in rp.open_web_routes(view, [])


def test_editbench_model_pin_reaches_every_role():
    model = "openrouter::vendor/measured"
    document, record = run_editbench.run_settings(model, source={"OPENROUTER_API_KEY": KEY})
    view = rp.expected_view(document)
    assert {view[key] for key in ("OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_FALLBACKS")} == {model}
    assert "--model" in record["deviations"]["OUROBOROS_MODEL"]["reason"]


class _FirstTask(Exception):
    pass


def _editbench_main(monkeypatch, tmp_path, *, serve):
    """``main()`` up to the first task, on a stub in place of the isolated server."""
    started: list = []

    class Server:
        def __init__(self, clone, data_root, settings_path, **_options):
            self.document = json.loads(pathlib.Path(settings_path).read_text(encoding="utf-8"))
            self.data_root, self.stopped = data_root, False
            self._stub = stub_server(serve(self.document))
            self.base_url = self._stub.__enter__()
            started.append(self)

        def start(self, ready_timeout=0):
            return self

        def stop(self):
            self.stopped = True
            self._stub.__exit__(None, None, None)
            return []

    def first_task(*_args, **_kwargs):
        raise _FirstTask

    home = tmp_path / "home"
    (home / "Ouroboros" / "data").mkdir(parents=True)
    (home / "Ouroboros" / "data" / "settings.json").write_text(
        json.dumps({"OPENROUTER_API_KEY": KEY, "OUROBOROS_MODEL": "vendor/another-installation"}), encoding="utf-8")
    monkeypatch.setattr(run_editbench.pathlib.Path, "home", lambda: home)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(run_editbench, "_clone_working_tree", lambda run_root: run_root / "clone")
    monkeypatch.setattr(run_editbench, "IsolatedServer", Server)
    monkeypatch.setattr(run_editbench, "_one_run", first_task)
    monkeypatch.setattr("ouroboros.server_process.serves_data_root",
                        lambda url, root: any((s.base_url, s.data_root) == (url, root) for s in started))
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["run_editbench.py", "--tasks", "t1_rename", "--configs", "full", "--runs", "1",
                                      "--out", str(out), "--allow-dirty-seed"])
    return started, out


def test_editbench_reads_its_server_back_before_the_first_task(monkeypatch, tmp_path):
    started, out = _editbench_main(monkeypatch, tmp_path, serve=served)
    with pytest.raises(_FirstTask):
        run_editbench.main()
    text = (out / "run_manifest.json").read_text(encoding="utf-8")
    extra = json.loads(text)["extra"]
    assert extra["settings_source"]["source"] == "product_fresh_install"
    assert extra["own_server"] == {"data_root": "new"}
    seen = extra["server_observation"]
    assert (seen["available"], seen["refuse"], seen["open_web_routes"], seen["serves_expected_data_root"]) == (
        True, [], [], True)
    assert seen["settings"][STARTERS] == {"listed": 0}
    assert KEY not in text and "another-installation" not in text
    assert started[0].stopped


@pytest.mark.parametrize("changes, refused", [
    ({STARTERS: ""}, [STARTERS, "web:starter_skills"]),
    ({"MCP_ENABLED": True}, ["MCP_ENABLED", "web:mcp_servers"]),
    ({"OUROBOROS_TASK_REVIEW_MODE": "required"}, ["OUROBOROS_TASK_REVIEW_MODE"]),
])
def test_editbench_spends_nothing_on_a_server_that_serves_another_profile(monkeypatch, tmp_path, changes, refused):
    started, out = _editbench_main(monkeypatch, tmp_path, serve=lambda document: served(document, **changes))
    assert run_editbench.main() == 3
    extra = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))["extra"]
    assert (extra["outcome"], extra["refusal"]["stage"]) == ("refused", "server_observation")
    assert set(refused) <= set(extra["refusal"]["refuse"]) == set(extra["server_observation"]["refuse"])
    assert started[0].stopped


# --------------------------------------------------------------------------- #
# ProgramBench: the operator's server, held to the rendered template
# --------------------------------------------------------------------------- #

def test_programbench_task_withholds_the_web_tools_beside_its_own():
    body = task_body(description="", workspace_root="", executor_ref={}, protected_paths=[])
    assert body["disabled_tools"][:2] == ["claude_code_edit", "schedule_subagent"]
    assert set(rp.NO_WEB_TOOLS) <= set(body["disabled_tools"])
    assert body["allowed_resources"] == {"web": False, "network": False, "internet": False}


def test_programbench_rendered_profile_leaves_no_web_route(tmp_path):
    _path, document = rendered("programbench", tmp_path, no_web=True)
    body = task_body(description="", workspace_root="", executor_ref={}, protected_paths=[])
    assert rp.open_web_routes(rp.expected_view(document), body["disabled_tools"]) == []
    # Without --no-web the render leaves the starter set to a fresh install's recommendation.
    _path, plain = rendered("programbench", tmp_path / "plain")
    assert "starter_skills" in rp.open_web_routes(rp.expected_view(plain), body["disabled_tools"])


def test_programbench_accepts_the_server_its_settings_file_describes(tmp_path):
    path, document = rendered("programbench", tmp_path, no_web=True)
    with stub_server(served(document)) as address:
        seen = programbench.served_profile(address, path)
    assert (seen["server"], seen["available"], seen["refuse"], seen["open_web_routes"]) == ("attached", True, [], [])
    assert (seen["settings"][ROUNDS], seen["settings"]["OUROBOROS_RUNTIME_MODE"]) == (1000, "pro")
    assert KEY not in json.dumps(seen)


@pytest.mark.parametrize("changes, refused", [
    ({ROUNDS: 200}, ROUNDS),
    ({STARTERS: ""}, "web:starter_skills"),
    ({"OUROBOROS_MAIN_WEB_SEARCH": "on"}, "web:provider_search"),
    ({"OUROBOROS_MODEL": "openai/gpt-5.5:online"}, "web:online_model"),
])
def test_programbench_refuses_a_server_that_differs_or_opens_the_web(tmp_path, changes, refused):
    path, document = rendered("programbench", tmp_path, no_web=True)
    with stub_server(served(document, **changes)) as address:
        seen = programbench.served_profile(address, path)
    assert refused in seen["refuse"]


def test_programbench_does_not_take_silence_or_a_restart_pending_mode_for_agreement(tmp_path):
    path, document = rendered("programbench", tmp_path, no_web=True)
    with stub_server(served(document)) as address:
        pass  # closed again: nothing answers at this address
    silent = programbench.served_profile(address, path)
    assert (silent["available"], silent["refuse"]) == (False, ["server_not_observed"])
    with stub_server(served(document), runtime_mode="advanced") as address:
        waiting = programbench.served_profile(address, path)
    assert "runtime_mode_waits_for_restart" in waiting["refuse"]


@pytest.mark.parametrize("contents", [None, "[]", "{invalid"], ids=["missing", "not_object", "broken"])
def test_programbench_refuses_unreadable_settings_without_observing(tmp_path, monkeypatch, contents):
    named = tmp_path / "settings.json"
    if contents is not None:
        named.write_text(contents, encoding="utf-8")
    monkeypatch.setattr(rp, "observe_server", lambda *_a, **_kw: pytest.fail("no settings to compare"))
    seen = programbench.served_profile("unused", named)
    assert (seen["available"], seen["refuse"]) == (False, ["declared_settings_unreadable"])
    with pytest.raises(SystemExit, match="unable to read --settings-path"):
        programbench.preflight_model_slots(named, solve_model="fixture")


@pytest.fixture
def programbench_run(tmp_path, monkeypatch):
    """One ProgramBench run id: its folder, ``launch`` for the e2e CLI on it, and the tasks it solved.

    The server, Docker and the dataset are stand-ins; ``launch(**served)`` names what the server serves."""
    root, repo, settings = tmp_path / "runs" / "programbench" / "same-id", tmp_path / "repo", tmp_path / "settings.json"
    repo.mkdir()
    target, solved = {}, []
    pin_single_model("openai/gpt-5.5", review_delivery="packet", target=target)
    settings.write_text(json.dumps(target), encoding="utf-8")

    def solve(instance, cfg):
        solved.append(instance["instance_id"])
        folder = cfg.out_root / instance["instance_id"]
        folder.mkdir(exist_ok=True)
        (folder / "submission.tar.gz").write_bytes(b"submission")
        return programbench.task_result_row(benchmark="programbench", instance_id=instance["instance_id"],
                                            status="completed", reason_code="submission_prepared")

    monkeypatch.setenv("OUROBOROS_BENCH_RUNS_ROOT", str(tmp_path / "runs"))
    for name, stand_in in {"_ensure_docker_host": lambda: None, "runtime_attestation": lambda *_a: {"ok": True},
                           "ouroboros_api_request": lambda *_a, **_kw: target, "_process_instance": solve,
                           "_load_instances": lambda **_kw: [{"instance_id": "case", "image_name": "image"}]}.items():
        monkeypatch.setattr(programbench, name, stand_in)

    def launch(*argv, **served):
        def served_profile(*_a, raw=None):
            if raw is not None:
                raw.update(served)
            return {"available": True, "refuse": [], "settings": served}

        monkeypatch.setattr(programbench, "served_profile", served_profile)
        monkeypatch.setattr(programbench.sys, "argv", [
            "programbench", "--repo-dir", str(repo), "--run-id", "same-id", "--settings-path", str(settings),
            "--allow-dirty-seed", *argv])
        return programbench.main()

    return root, launch, solved


@pytest.mark.parametrize("redo", [[], ["--redo-existing"]], ids=["resume", "redo"])
@pytest.mark.parametrize("damage, reason", [
    (lambda path: None, "another_configuration"),
    (lambda path: path.write_text("{broken", encoding="utf-8"), "unreadable_run_configuration"),
    (lambda path: path.unlink(), "results_without_configuration"),
], ids=["another", "unreadable", "none"])
def test_programbench_adds_nothing_to_results_made_another_way(programbench_run, damage, reason, redo):
    root, launch, solved = programbench_run
    assert launch(**{ROUNDS: 1000}) == 0
    damage(root / run_records.CONFIGURATION)
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}

    assert launch(*redo, **{ROUNDS: 200}) == 2

    after = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    assert before.items() <= after.items() and solved == ["case"]
    [own] = after.keys() - before.keys()  # the refused launch's record, under a name of its own
    refusal = json.loads(after[own])["extra"]["refusal"]
    assert (refusal["stage"], refusal["reason"], refusal["exit_code"]) == ("resume_identity", reason, 2)
    assert refusal.get("fields", []) == (["served_settings_sha256", f"settings.{ROUNDS}"]
                                         if reason == "another_configuration" else [])


def test_programbench_continues_the_same_run_and_keeps_the_earlier_launch_record(programbench_run):
    root, launch, solved = programbench_run
    assert launch(**{ROUNDS: 1000, "TOTAL_BUDGET": 10}) == 0
    first = (root / "run_manifest.json").read_bytes()

    assert launch(**{ROUNDS: 1000, "TOTAL_BUDGET": 20}) == 0  # a raised money cap is the same run

    assert solved == ["case"]  # the finished submission is taken over, never solved twice
    assert [path.read_bytes() for path in root.glob("run_manifest_*.json")] == [first]
    latest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
    assert pathlib.Path(latest["output_paths"]["manifest"]).name == "run_manifest.json"


# --------------------------------------------------------------------------- #
# OSWorld: the operator's bench server; the bridge owns its round cap
# --------------------------------------------------------------------------- #

def test_osworld_holds_the_bench_server_to_its_settings_file(tmp_path):
    path, document = rendered("osworld", tmp_path)
    with stub_server(served(document)) as address:
        seen = osworld.served_profile(address, path)
    assert (seen["server"], seen["available"], seen["refuse"], seen["not_compared"]) == ("attached", True, [], [])
    assert {ROUNDS, "OUROBOROS_MAX_WORKERS", STARTERS, ROSTER} <= set(seen["compared"])
    assert "open_web_routes" not in seen, "the agent drives a VM: this is not a no-web profile"
    assert osworld.declared_model(path) == "anthropic/claude-sonnet-4.6"
    assert KEY not in json.dumps(seen)


def test_osworld_bridge_round_cap_is_the_launchers_own(tmp_path):
    path, document = rendered("osworld", tmp_path)
    with stub_server(served(document, **{ROUNDS: 37})) as address:
        step = osworld.served_profile(address, path)
        bridge = osworld.served_profile(address, path, launcher_owned=(ROUNDS,))
    assert step["refuse"] == [ROUNDS]
    assert (bridge["refuse"], bridge["not_compared"], bridge["settings"][ROUNDS]) == ([], [ROUNDS], 37)
    assert ROUNDS not in bridge["compared"]


@pytest.mark.parametrize("changes, refused", [
    ({"OUROBOROS_MAX_WORKERS": 10}, "OUROBOROS_MAX_WORKERS"),
    ({"OUROBOROS_TASK_REVIEW_MODE": "auto"}, "OUROBOROS_TASK_REVIEW_MODE"),
    ({STARTERS: ""}, STARTERS),
])
def test_osworld_refuses_another_scaffold(tmp_path, changes, refused):
    path, document = rendered("osworld", tmp_path)
    with stub_server(served(document, **changes)) as address:
        seen = osworld.served_profile(address, path, launcher_owned=(ROUNDS,))
    assert refused in seen["refuse"]


def test_osworld_refuses_a_missing_settings_file_without_querying_a_server(tmp_path):
    seen = osworld.served_profile("unused", tmp_path / "absent.json")
    assert (seen["available"], seen["compared"], seen["refuse"]) == (False, [], ["declared_settings_unreadable"])
    assert osworld.declared_model(tmp_path / "absent.json") == ""


# --------------------------------------------------------------------------- #
# PLE: one trial, its own server, the task MCP as the one declared route
# --------------------------------------------------------------------------- #

@pytest.fixture
def ple():
    pytest.importorskip("websockets")
    from devtools.benchmarks.ple import policy, runtime

    model = policy.Model("claude-opus-5-5", "http://organizer.invalid:4567/v1", KEY, "max")
    return policy, runtime, model


RELAY = [{"id": "container", "url": "http://127.0.0.1:9/relay-token-0001/mcp/"}]


def test_ple_trial_is_a_fresh_install_plus_reasoned_deviations(ple):
    policy, runtime, model = ple
    document, record = runtime.trial_profile(model, RELAY, time_left=100)
    view, fresh = rp.expected_view(document), rp.expected_view(rp.fresh_settings({})[0])

    assert all(row["reason"].strip() for row in record["deviations"].values())
    published = json.dumps(record)
    assert not [secret for secret in (KEY, "organizer.invalid", "relay-token-0001", model.name) if secret in published]
    # What the method names stays; everything else is a fresh install's, not an older default.
    assert (view["OUROBOROS_TASK_REVIEW_MODE"], view["OUROBOROS_MAX_WORKERS"], view[STARTERS]) == ("required", 2, "[]")
    assert (view["MCP_ENABLED"], view["MCP_SERVERS"], view["MCP_TOOL_TIMEOUT_SEC"]) == (True, RELAY, 620)
    assert [row.get("delivery") for row in review_seats(view)] == ["packet"]
    for key in ("OUROBOROS_RUNTIME_MODE", "OUROBOROS_CONTEXT_MODE", "OUROBOROS_SAFETY_MODE", ROUNDS,
                "OUROBOROS_TASK_ABS_CEILING_SEC"):
        assert view[key] == fresh[key] and key not in record["deviations"]
    assert runtime.settings_for(model, RELAY, time_left=100) == document


def test_ple_opens_the_task_mcp_and_no_other_route(ple):
    policy, runtime, model = ple
    view = rp.expected_view(runtime.settings_for(model, RELAY))
    assert set(rp.NO_WEB_TOOLS) <= set(policy.withheld_tools())
    assert rp.open_web_routes(view, policy.withheld_tools()) == ["mcp_servers"]
    assert runtime.DECLARED_DOORS == {"web:mcp_servers"}


@pytest.fixture
def trial(ple, tmp_path, monkeypatch):
    """A never started trial server whose address is a stub that serves ``changes`` over its document."""
    policy, runtime, model = ple
    monkeypatch.setattr("ouroboros.server_process.serves_data_root", lambda _url, _root: True)
    monkeypatch.setattr(runtime.time, "sleep", lambda _seconds: None)

    @contextlib.contextmanager
    def make(**changes):
        root = tmp_path / f"trial-{len(list(tmp_path.iterdir()))}"
        root.mkdir()
        server = runtime.TrialServer(tmp_path / "repo", root, tmp_path / "node", runtime.settings_for(model, RELAY))
        with stub_server(served(server.document, **changes)) as address:
            server.base_url = address
            yield server

    return runtime, make


def _reported(capsys) -> dict:
    [line] = [line for line in capsys.readouterr().err.splitlines() if line.startswith("PLE server_observation ")]
    assert not [secret for secret in (KEY, "organizer.invalid", "relay-token-0001") if secret in line]
    return json.loads(line.removeprefix("PLE server_observation "))


def test_ple_admits_the_server_that_serves_its_document(trial, capsys):
    runtime, make = trial
    with make() as server:
        server._hold_to_profile(threading.Event(), runtime.time.monotonic() + 5)
    seen = _reported(capsys)
    assert seen == server.observation
    assert (seen["available"], seen["refuse"], seen["declared_web_routes"]) == (True, [], ["web:mcp_servers"])
    assert seen["serves_expected_data_root"] is True


@pytest.mark.parametrize("changes, refused", [
    ({"OUROBOROS_MAX_WORKERS": 10}, "OUROBOROS_MAX_WORKERS"),
    ({"OUROBOROS_CONTEXT_MODE": "max"}, "OUROBOROS_CONTEXT_MODE"),
    ({STARTERS: ""}, "web:starter_skills"),
    ({"OUROBOROS_MAIN_WEB_SEARCH": "on"}, "web:provider_search"),
])
def test_ple_sends_no_task_to_a_server_that_differs(trial, capsys, changes, refused):
    runtime, make = trial
    with make(**changes) as server, pytest.raises(RuntimeError, match="does not serve the trial's settings"):
        server._hold_to_profile(threading.Event(), runtime.time.monotonic() + 5)
    assert refused in _reported(capsys)["refuse"]


def test_ple_counts_a_silent_server_as_not_observed_unless_the_trial_was_cancelled(trial, capsys):
    runtime, make = trial
    with make() as server:
        pass  # the stub is closed: nothing answers at the trial's address
    with pytest.raises(RuntimeError, match="does not serve the trial's settings"):
        server._hold_to_profile(threading.Event(), runtime.time.monotonic())
    assert _reported(capsys)["refuse"] == ["server_not_observed"]
    cancelled = threading.Event()
    cancelled.set()
    server._hold_to_profile(cancelled, runtime.time.monotonic())  # the evaluator's stop wins; nothing is raised


def test_editbench_gives_every_role_the_name_its_only_provider_takes(monkeypatch):
    """With one provider's own key a server respells Main and leaves the other fixed roles as typed."""
    from devtools.benchmarks.common import run_profile
    from devtools.benchmarks.editbench import run_editbench

    for key in run_profile.ALL_PROVIDER_CREDENTIAL_KEYS:
        monkeypatch.delenv(key, raising=False)
    source = {"OPENAI_API_KEY": "synthetic"}
    document, _record = run_editbench.run_settings("openai/model-1", source)
    assert document["OUROBOROS_MODEL"] == "openai::model-1" and "openai/model-1" not in json.dumps(document)
    proposed, _record = run_editbench.run_settings("", source)
    assert "openai::" in str(proposed["OUROBOROS_SUBAGENTS"]), "the roster records the model this connection really gets"

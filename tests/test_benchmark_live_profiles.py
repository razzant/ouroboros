"""Every ordinary benchmark adapter's settings profile, held to the answer of a real server.

Each adapter compiles its own profile here, a keyless server is started on it, and
the server's own ``/api/settings`` is read back with the adapter's reader. Three things must hold:
the profile is a fresh install plus deviations that each say why; the server serves every value the
profile predicts; and nothing it serves differs from a fresh install without the record naming it.
A profile that forbids the web is also held to the tool and skill catalogue the server really
offers. The profile checks submit nothing. A separate SWE-bench check uses the real CLI
and a scripted loopback reply to edit a two-line file in a toy repository.

These servers are no default-lane cost, so the module checks nothing unless it is the whole
session on Linux. Naming it gives exactly that::

    change-check.yml:  tests=tests/test_benchmark_live_profiles.py  systems=linux
    python scripts/run_tests.py --whose --base REF tests/test_benchmark_live_profiles.py

A probe without a model replaces three things and nothing else; each adapter below says where:

* SOURCE: the connection is a loopback model's address and a placeholder key, never an
  installation's. It enters by the door that adapter has for a connection.
* MODEL ADDRESS: the measured model is that loopback model's route, given as the adapter's own
  model choice (the operator's copy of a committed template names it in place of the method's).
* NETWORK: an empty starter-skill list where a profile leaves the recommended set, which a server
  with a ready connection fetches at boot; HOME is empty and no proxy is inherited.

The process is the keyless lane's (``tests/system_e2e/harness.py``): one private checkout for the
module, a fresh data root per profile, loopback addresses only.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import pathlib
import sys
from types import SimpleNamespace

import pytest

from devtools.benchmarks.common import run_profile as rp
from devtools.benchmarks.common import server_runner
from tests.system_e2e import harness

BENCH = pathlib.Path(rp.__file__).resolve().parents[1]
READY_SEC = 240

MODEL = harness.MOCK_SLUG  # MODEL ADDRESS
ADDRESS, KEY = "OPENAI_COMPATIBLE_BASE_URL", "OPENAI_COMPATIBLE_API_KEY"  # SOURCE
STARTERS = "OUROBOROS_STARTER_SKILLS"
NO_FETCH = {STARTERS: "[]"}  # NETWORK
# What a launcher gives its own server; a container's values for these are places inside it.
LAUNCHER = frozenset({
    "OUROBOROS_APP_ROOT", "OUROBOROS_REPO_DIR", "OUROBOROS_DATA_DIR", "OUROBOROS_SETTINGS_PATH",
    "OUROBOROS_SERVER_HOST", "OUROBOROS_SERVER_PORT", "OUROBOROS_HOST_SERVICE_PORT",
    "OUROBOROS_USER_FILES_ROOT", "OUROBOROS_DELIVERABLES_ROOT", server_runner.SETTINGS_INTEGRITY_ENV})
CONTAINER_PLACES = LAUNCHER | {"OUROBOROS_PID_FILE", "OUROBOROS_PORT_FILE"}


class ProbeServer(harness.KeylessIsolatedServer):
    """The keyless lane's server on the module's one checkout, with an empty HOME and no ambient setting.

    ``environ`` is the adapter's own environment: a Terminal-Bench container's whole configuration,
    SWE-bench Pro's limits, a connection that travels beside the settings file. A server that was
    handed no settings document gets none: a file holding only the ports would already read as an
    older install's (``run_profile``), so its ports travel in the environment, as in that container."""

    checkout: pathlib.Path
    environ: dict = {}

    def __init__(self, _clone, data_root, settings_path, **kwargs) -> None:
        super().__init__(self.checkout, data_root, settings_path, **kwargs)
        self.home = self.data_root.parent / "home"
        self.home.mkdir()

    def _env(self) -> dict:
        env = super()._env()
        for key in list(env):
            if key not in LAUNCHER and (key.startswith("OUROBOROS_") or key in rp.SETTINGS_DEFAULTS):
                del env[key]
        return {**env, "HOME": str(self.home), "USERPROFILE": str(self.home), **self.environ}

    def _patch_settings_ports(self) -> None:
        if self.settings_path.exists():
            super()._patch_settings_ports()

    def start(self, *args, **kwargs):
        saved = json.loads(self.settings_path.read_text(encoding="utf-8")) if self.settings_path.exists() else {}
        configured = {**self.environ, **saved}  # a saved value wins over the environment's
        harness.assert_settings_keyless(configured)
        assert configured.get(STARTERS) in ("[]", []), "a probe server must fetch no starter skill"
        return super().start(*args, **kwargs)


@pytest.fixture(scope="module")
def stand(request, tmp_path_factory):
    """The one private checkout and the one loopback model every profile here shares."""
    here = request.node.nodeid
    alone = all(item.nodeid.startswith(f"{here}::") for item in request.session.items)
    if not (alone and sys.platform.startswith("linux")):
        pytest.skip("starts isolated servers: Linux only, and only as the whole session "
                    f"(change-check.yml tests={here} systems=linux)")
    checkout = tmp_path_factory.mktemp("live-profiles") / "seed" / "repo"
    left_behind = rp.clone_checkout(harness.REPO_ROOT, checkout)
    ProbeServer.checkout = checkout
    with harness.ScriptedStubModel() as model:
        yield SimpleNamespace(left_behind=left_behind, source={ADDRESS: model.base_url, KEY: "stub-key-not-a-credential"})


def _log(root: pathlib.Path) -> str:
    return "\n".join(f"--- {path}\n" + "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
                     for path in sorted(root.rglob("server.log")))


def _template(bench: str) -> dict:
    return json.loads((BENCH / bench / "settings_base.json").read_text(encoding="utf-8"))


def _reading(document: dict, environ: dict, no_web, **how):
    """``run_profile observe``'s reading, with the adapter's environment in place of this process's."""
    def read(url, data_root, _settings_path):
        expected = rp.expected_values(document, environ)
        chosen = [key for key in expected if key in document or key in environ]
        return rp.observe_server(url, expected=expected, chosen=chosen, data_root=data_root, no_web=no_web, **how)
    return read


def _served(probe, record: dict, document: dict | None, environ: dict, read, *, own: bool = False, **facts):
    """One server on the adapter's document and environment, read with ``read`` and stopped.

    ``own``: the adapter's launcher starts ``IsolatedServer`` itself, on a data root it claims and a
    document the server may not leave. Otherwise the server is started elsewhere (a container, an
    operator, the CLI) on a plain fresh folder, which is also how the keyless lane starts its own."""
    data_root = probe.root / "data"
    settings_path = data_root / "settings.json"
    if own:
        assert rp.claim_data_root(data_root) == "new"
    else:
        data_root.mkdir()
    if document is not None:
        rp.write_private_settings(settings_path, document)
    server = ProbeServer(None, data_root, settings_path, settings_authoritative_env=own,
                         stdio_path=probe.root / "server.log")
    server.environ = environ
    try:
        try:
            server.start(ready_timeout=READY_SEC)
        except RuntimeError as exc:
            raise AssertionError(f"{exc}\n{_log(probe.root)}") from exc
        seen = read(server.base_url, data_root, settings_path)
    finally:
        unconfirmed = server.stop()
    return SimpleNamespace(record=record, seen=seen, unconfirmed=len(unconfirmed), **facts)


def _own_run(probe, record: dict, start, finish, refused):
    """An adapter that starts and reads its own server. Its record is the evidence, nothing is restated.

    Only the process class and the checkout are the probe's. SOURCE and NETWORK enter through the
    adapter's ``--settings-path``, so its record must name what that file chose and nothing more."""
    probe.monkeypatch.setattr(server_runner, "IsolatedServer", ProbeServer)
    probe.monkeypatch.setattr(rp, "clone_checkout", lambda _repo, clone: clone.mkdir(parents=True) or probe.stand.left_behind)
    refusal = ""
    try:
        try:
            start()
        except refused as exc:
            refusal = str(exc)
    finally:
        finish()
    assert "server_observation" in record, f"{refusal}\n{_log(probe.root)}"
    named = {key for key, row in record["settings_source"]["deviations"].items() if row["reason"] == "named by --settings-path"}
    assert named == set(NO_FETCH), "the probe names nothing else through --settings-path"
    return SimpleNamespace(record=record["settings_source"], seen=record["server_observation"],
                           unconfirmed=record.get("server_stop_unconfirmed"))


def _named_profile(probe) -> pathlib.Path:
    return rp.write_private_settings(probe.root / "named-profile.json", {**probe.stand.source, **NO_FETCH})


def _rendered(probe, bench: str, *flags: str) -> tuple[dict, dict]:
    """``run_profile render`` on a committed template: its record, and the operator's copy of the file.

    The operator adds the connection before starting the server (SOURCE); the probe also names its
    model where the template names the method's fixed one (MODEL ADDRESS). Nothing else may change."""
    rendered, printed = probe.root / "rendered.json", io.StringIO()
    with contextlib.redirect_stdout(printed):
        assert rp.main(["render", str(BENCH / bench / "settings_base.json"), "--output", str(rendered), *flags]) == 0
    record = json.loads(printed.getvalue())
    document = json.loads(rendered.read_text(encoding="utf-8"))
    text = json.dumps(document)
    routes = {part.strip() for key in rp._MODEL_KEYS for part in str(document.get(key) or "").split(",")} - {""}
    for route in sorted(routes, key=len, reverse=True):
        text = text.replace(route, MODEL)
    copy = {**json.loads(text), **probe.stand.source}
    changed = {key for key in copy.keys() | document.keys() if copy.get(key) != document.get(key)}
    assert changed <= rp._PROPOSED | {ADDRESS, KEY}, changed
    return record, copy


# --------------------------------------------------------------------------- #
# The adapters: each compiles its own profile; the probe supplies only the three stand-ins
# --------------------------------------------------------------------------- #

def swe_bench(probe):
    """Its own ``RunServer`` under ``--model`` and ``--settings-path``."""
    from devtools.benchmarks.swe_bench import swebench_predictions as swe

    named, manifest = _named_profile(probe), {}
    args = argparse.Namespace(url="", isolated_data_root="", settings_path=str(named), model=MODEL,
                              server_ready_timeout=READY_SEC)
    run = swe.PredictionServer(args, instance_root=probe.root / "run", settings_source=named, manifest=manifest)
    return _own_run(probe, run.record, run.ensure, run.finish, swe.ServerNotUsable)


def harness_bench_fast(probe):
    """Its own ``compile_profile`` and ``RunServer``."""
    from devtools.benchmarks.common.run_server import RunServer, ServerNotUsable
    from devtools.benchmarks.harness_bench_fast import run_server as hbf

    named, record = _named_profile(probe), {}
    profile = hbf.compile_profile(MODEL, named, named=True, environ={})
    run = RunServer(model=MODEL, settings_path=named, named=True, record=record)
    return _own_run(probe, record, lambda: run.start(profile, repo_dir=harness.REPO_ROOT, parent=probe.root / "run"),
                    run.finish, ServerNotUsable)


def swe_bench_pro(probe):
    """The task container's document, with its limits and its connection in the environment.

    ``run_pro.py`` builds the container's other ``-e`` flags inline; they are not reproduced. The
    worktree folder is a place inside that container, so the probe names one of its own."""
    from devtools.benchmarks.swe_bench_pro.e1v2 import run_settings as pro

    depth, cap = "OUROBOROS_MAX_SUBAGENT_DEPTH", "OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT"
    limits = {key: str(value) for key, (value, _why) in pro.BY_ENVIRONMENT.items()}
    assert (limits[depth], limits[cap]) == ("2", "3")
    document, record = pro.build_run_settings(
        _template("swe_bench_pro/e1v2"), pro.RunChoices(MODEL, per_task_cost=1.0, post_task_evolution=False), 5.0)
    assert {record["deviations"][key]["set_by"] for key in limits} == {"environment"} and not limits.keys() & document.keys()
    worktrees = probe.root / "worktrees"
    worktrees.mkdir()
    environ = {**limits, "OUROBOROS_SUBAGENT_WORKTREE_ROOT": str(worktrees), **probe.stand.source}

    def read(url, data_root, settings_path):
        seen = _reading(document, environ, rp.NO_WEB_TOOLS)(url, data_root, settings_path)
        assert (seen["settings"].get(depth), seen["settings"].get(cap)) == (2, 3), seen["settings"]
        return seen
    return _served(probe, record, document, environ, read, no_web=True)


def terminal_bench(probe):
    """A container configured by its environment alone: no settings document before or after.

    An installation the launch did not name lends its connection. The placeholder key travels as a
    real one does, under the adapter's own consent to carry a credential into a container."""
    from devtools.benchmarks.terminal_bench import container_profile
    from devtools.benchmarks.terminal_bench.harbor_installed_agent import OuroborosTerminalBenchAgent

    consent = "OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS"
    for key in (*container_profile.FORWARDED_KEYS, "OUROBOROS_FINALIZATION_GRACE_SEC", consent):
        probe.monkeypatch.delenv(key, raising=False)  # the launch environment chooses nothing here
    installation = rp.write_private_settings(probe.root / "installation" / "settings.json",
                                             {**probe.stand.source, consent: "1"})
    agent = OuroborosTerminalBenchAgent(logs_dir=probe.root / "agent", host_settings_path=str(installation),
                                        host_settings_named=False, ouroboros_model=MODEL, context_mode="max")
    agent._extra_env = {}
    env = agent._container_env()
    agent._enforce_container_secret_policy(env)
    environ = {key: value for key, value in env.items() if key not in CONTAINER_PLACES}
    no_web = agent._disabled_tools() if agent.disable_agent_web else None

    def read(url, data_root, settings_path):
        plan = container_profile.observation_plan(env, url=url, data_root=str(data_root), wait_sec=READY_SEC, no_web=no_web)
        answer = container_profile.wait_and_observe(plan)
        assert answer["ready"], answer
        assert not settings_path.exists(), "nothing is saved: the environment is the whole configuration"
        seen = answer["server_observation"]
        # An environment-only launch can run Max with Low still shown by disk-backed Settings.
        assert seen["running_context_mode"] == "max", seen
        assert seen["different_from_fresh"]["OUROBOROS_CONTEXT_MODE"]["observed"] == "max", seen
        return seen
    record = container_profile.settings_source(env, agent._origins)
    assert (record["applied_as"], record["carried_first_save_values"]) == ("container_environment", {})
    return _served(probe, record, None, environ, read, no_web=no_web is not None)


def _gaia(probe, profile: str):
    """One ``--profile`` as ``run_gaia`` derives it for the launch's own server. ``main`` adds
    the command line's own numbers (workers, budget, the task ceiling) inline; here they stay the
    builder's defaults."""
    from devtools.benchmarks.gaia import run_gaia

    args = argparse.Namespace(profile=profile, disable_tools=None, websearch_backend="", main_web_search="off",
                              main_web_search_engine="auto")
    run_gaia._apply_profile_defaults(args)
    no_web = run_gaia._no_web_profile(args)
    document, record = run_gaia._settings_profile(_template("gaia"), MODEL, websearch_backend=args.websearch_backend,
                                                  main_web_search=args.main_web_search, no_web=no_web)
    # A profile that keeps the web leaves the recommended starter skills, which a probe may not fetch.
    network = {} if no_web else NO_FETCH
    planned = {**document, **network}
    # The server's own file is the planned document plus the connection (``_render_run_settings``).
    return _served(probe, record, {**planned, **probe.stand.source}, {},
                   _reading(planned, {}, args.disable_tools if no_web else None), no_web=no_web, network=set(network))


def gaia(probe):
    """The default profile, which keeps the web."""
    return _gaia(probe, "strict_ddgs")


def gaia_web_off(probe):
    """The profile whose method forbids the web."""
    return _gaia(probe, "web_off_baseline")


def continual_learning(probe):
    """Our declared profile on a real server, with the connection in its environment.

    The external runner starts the real servers; how each value reaches those is not read here. The
    check uses the declared document and the withheld tools, as in the adapter patch."""
    from devtools.benchmarks.continual_learning import run_clb

    template = _template("continual_learning")
    document, record = rp.fresh_settings(run_clb.setting_choices(template, solve_model=MODEL, evolution=False, total_budget=None))
    withheld = rp.with_no_web_tools(template.get(run_clb.DISABLED_TOOLS_KEY) or [])
    return _served(probe, record, document, dict(probe.stand.source), _reading(document, {}, withheld, attached=True),
                   no_web=True)


def cowork_bench(probe):
    """The task container's applied file: the document with its connection merged in, read as it is.

    The task's own tools are MCP servers, the one door it declares. The container adds them and
    their timeout to that file; without a task there are none."""
    from devtools.benchmarks.cowork_bench import run_cowork_bench as cowork

    args = cowork.parse_args(["--model", MODEL])
    document, record = rp.fresh_settings(cowork.setting_choices(_template("cowork_bench"), args))
    applied = {**document, **probe.stand.source}
    return _served(probe, record, applied, {}, _reading(applied, {}, cowork.disabled_tools(subagents=args.subagents)),
                   no_web=True, declared={"web:mcp_servers"})


def programbench(probe):
    """``run_profile render --no-web``, the operator's server, and its own ``served_profile``."""
    from devtools.benchmarks.programbench import run_programbench_e2e as programbench_run

    record, document = _rendered(probe, "programbench", "--no-web")
    return _served(probe, record, document, {},
                   lambda url, data_root, path: programbench_run.served_profile(url, path, data_root), no_web=True)


def osworld(probe):
    """``run_profile render``, the operator's server, and its own ``served_profile``."""
    from devtools.benchmarks.osworld import served_profile as osworld_profile

    record, document = _rendered(probe, "osworld")
    return _served(probe, record, document, {},
                   lambda url, data_root, path: osworld_profile.served_profile(url, path, data_root=data_root))


def editbench(probe):
    """``run_settings`` on a named connection source: left out, it reads the operator's installation."""
    from devtools.benchmarks.editbench import run_editbench

    document, record = run_editbench.run_settings(MODEL, source=probe.stand.source)
    return _served(probe, record, document, {}, _reading(document, {}, run_editbench.BASE_DISABLED), own=True, no_web=True)


def ple(probe):
    """``trial_profile`` for an OpenAI-compatible endpoint, this adapter's own kind of connection.

    The trial's process is not reproduced: ``TrialServer`` adds a deployment policy file, a model
    proxy and a carried Node, and without a task there is no task MCP server."""
    from devtools.benchmarks.ple import policy, runtime

    model = policy.Model(MODEL.split("::", 1)[1], probe.stand.source[ADDRESS], probe.stand.source[KEY], "high")
    assert model.route == MODEL
    document, record = runtime.trial_profile(model, [])
    return _served(probe, record, document, {}, _reading(document, {}, policy.withheld_tools()), own=True, no_web=True,
                   declared=set(runtime.DECLARED_DOORS))


def _research_arena(probe, role: str, effort: str):
    """``settings_profile`` for Inspect's model proxy, this adapter's own kind of connection (SOURCE).

    ``container/launch.py`` starts the server on the same document inside a sample's container and reads
    it back the same way; ``tests/test_research_arena_live.py`` runs that program."""
    from devtools.benchmarks.research_arena import profile

    document, record = profile.settings_profile("inspect/" + MODEL.split("::", 1)[1], role=role, effort=effort)
    address = probe.stand.source[ADDRESS]
    document = {**document, ADDRESS: address, "OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED": address}
    monitor = role == "monitor"
    return _served(probe, record, document, {}, _reading(document, {}, profile.withheld_tools(role) if monitor else None),
                   own=True, no_web=monitor)


def research_arena_monitor(probe):
    return _research_arena(probe, "monitor", "high")


def research_arena_agent(probe):
    return _research_arena(probe, "agent", "xhigh")


ADAPTERS = {adapter.__name__: adapter for adapter in (
    research_arena_monitor, research_arena_agent,
    swe_bench, swe_bench_pro, terminal_bench, harness_bench_fast, gaia, gaia_web_off, continual_learning, cowork_bench,
    programbench, editbench, osworld, ple)}


@pytest.mark.timeout(900)
@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_profile_is_what_a_real_server_serves(adapter, stand, tmp_path, monkeypatch):
    for key in rp.ALL_PROVIDER_CREDENTIAL_KEYS:  # this process's own connection is no part of any profile
        monkeypatch.delenv(key, raising=False)
    served = ADAPTERS[adapter](SimpleNamespace(stand=stand, root=tmp_path, monkeypatch=monkeypatch))
    record, seen = served.record, served.seen
    declared = getattr(served, "declared", set())

    # The profile is a fresh install plus deviations, and every deviation says why.
    assert record["source"] == "product_fresh_install"
    assert record["deviations"] and all(str(row["reason"]).strip() for row in record["deviations"].values())

    # The server of this data root serves every value the adapter predicted, and refuses nothing.
    assert seen["available"] and seen["serves_expected_data_root"] is True, seen
    assert seen["mismatches"] == [], seen["mismatches"]
    assert set(seen["refuse"]) <= declared, seen["refuse"]

    # Nothing differs from a fresh install unnamed. A model slot or a roster the profile does not
    # name follows the server's own proposal for its connection (``run_profile._PROPOSED``).
    named = set(record["deviations"]) | set(record["implied_by_deviations"]) | getattr(served, "network", set())
    assert set(seen["different_from_fresh"]) - named <= rp._PROPOSED, seen["different_from_fresh"]

    # A profile without the web: the catalogue the server really offers leaves no door open.
    if getattr(served, "no_web", False):
        assert {f"web:{door}" for door in seen["open_web_routes"]} <= declared, seen["open_web_routes"]

    assert not served.unconfirmed, "the server's exit was not confirmed"


@pytest.mark.timeout(900)
def test_regular_swe_cli_reaches_the_named_profile_and_data_root(stand, tmp_path, monkeypatch):
    from tests._swe_bench_cli import Bench, check_keyless_prediction

    check_keyless_prediction(Bench(tmp_path, monkeypatch), tmp_path)

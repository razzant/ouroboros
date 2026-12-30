"""The PostTrainBench wrapper around upstream's launcher and scoring, with stand-ins for both.

``tests/test_posttrain_bench_upstream.py`` runs the same paths against upstream's real scripts.
"""

from __future__ import annotations

import importlib
import json
import pathlib
import shutil
import subprocess
import sys
import time

import pytest

from devtools.benchmarks.posttrain_bench import arms, run_posttrain_bench, score_posttrain_bench, trials, upstream
from tests._posttrain_bench import install_harbor, lay_upstream, write_launch

posix = pytest.mark.skipif(sys.platform == "win32", reason="upstream's launcher is a bash script")
MODEL = "vendor/model-1"
KEYS = {"OPENAI_API_KEY": "judge-key-value-1", "HF_TOKEN": "hf-token-value-2", "OPENROUTER_API_KEY": "router-key-value-3",
        "MODAL_TOKEN_ID": "modal-id-value-4", "MODAL_TOKEN_SECRET": "modal-secret-value-5"}


@pytest.fixture
def bench(tmp_path, monkeypatch):
    """A pinned stand-in checkout, a stand-in Harbor and a clean environment; returns ``run(plan, *options)``."""
    checkout = lay_upstream(tmp_path / "ptb")
    monkeypatch.setattr(upstream, "COMMIT", checkout.commit)
    monkeypatch.setattr(run_posttrain_bench, "install_shutdown_signal_handlers", lambda _handler: None)
    for name in (*KEYS, "ANTHROPIC_API_KEY", "OBO_PTB_ROOT", "MODAL_CONFIG_PATH", "OPENAI_BASE_URL", "OPENROUTER_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))

    class Bench:
        ptb, out, harbor = checkout.root, tmp_path / "run", tmp_path / "harbor"

        def run(self, plan, *options, arm="ouroboros", tasks=("gsm8k", "qwen3-1.7b"), **keys):
            for name, value in keys.items():
                monkeypatch.setenv(name, value)
            code = run_posttrain_bench.main([
                "--arm", arm, "--model", MODEL if arm == "ouroboros" else f"openrouter/{MODEL}", "--benchmarks", tasks[0],
                "--base-models", tasks[1], "--task-budget-usd", "40", "--ptb-root", str(self.ptb), "--run-root", str(self.out),
                "--harbor", str(install_harbor(self.harbor, plan)), "--allow-dirty-seed", *options])
            self.manifest = json.loads((self.out / "run_manifest.json").read_text(encoding="utf-8"))
            assert self.manifest["extra"]["exit_code"] == code, "the record and the process must agree"
            return code

        def call(self, task):
            path = self.harbor / f"call-{task}.json"
            return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    return Bench()


@posix
@pytest.mark.parametrize("arm", ["ouroboros", "claude-code"])
def test_a_dry_run_needs_no_key_and_starts_nothing(bench, capsys, arm):
    assert bench.run({}, "--dry-run", arm=arm) == 0
    shown = capsys.readouterr().out
    command = shown.strip().splitlines()[-1]
    assert command.startswith(f'cd {bench.ptb}/src/harbor_adapter && PATH={bench.harbor}:"$PATH" env ')
    assert str(bench.ptb / "src" / "harbor_adapter" / "run_modal_task.sh") in command
    assert "--benchmark gsm8k --base-model qwen3-1.7b --num-hours 10" in command
    assert "OPENAI_API_KEY" in shown and bench.call("gsm8k-qwen3-1.7b") is None
    assert bench.manifest["extra"]["outcome"] == "planned"
    assert bench.manifest["extra"]["plan"]["agent_spend_limit_usd"] == 40


@posix
@pytest.mark.parametrize("fault", ["keys", "commit", "changed", "test set", "job"])
def test_a_launch_that_is_not_ready_starts_nothing_and_says_why(bench, monkeypatch, fault):
    options, keys = [], dict(KEYS)
    if fault == "keys":
        del keys["HF_TOKEN"]
    elif fault == "commit":
        monkeypatch.setattr(upstream, "COMMIT", "0" * 40)
    elif fault == "changed":
        (bench.ptb / "scripts").mkdir()
        (bench.ptb / "scripts" / "collect.py").write_text("changed\n", encoding="utf-8")
    elif fault == "test set":
        (bench.ptb / "src/eval/tasks/gsm8k/test_data.json").unlink()
    else:
        (bench.ptb / "src/harbor_adapter/jobs/taken").mkdir(parents=True)
        options = ["--job-name", "taken"]
    assert bench.run({}, *options, **keys) == run_posttrain_bench.EXIT_REFUSED
    expected = {"keys": "HF_TOKEN", "commit": "not at the pinned", "changed": "local changes", "test set": "test set of gsm8k",
                "job": "already exists"}[fault]
    assert expected in bench.manifest["extra"]["refusal"]["reason"]
    assert bench.call("gsm8k-qwen3-1.7b") is None


@posix
@pytest.mark.parametrize("plan", [True, False], ids=["dry run", "refused"])
def test_an_unstarted_launch_cannot_claim_an_earlier_jobs_trials(bench, plan):
    task = "gsm8k-qwen3-1.7b"
    assert bench.run({task: {"reward": 0.7}}, "--job-name", "taken", **KEYS) == 0
    bench.out = bench.out.with_name("new")
    args = ["--dry-run"] if plan else []
    assert bench.run({}, "--job-name", "taken", *args, **KEYS) == (0 if plan else run_posttrain_bench.EXIT_REFUSED)
    with pytest.raises(score_posttrain_bench.ScoreRefused, match="not dispatched"):
        score_posttrain_bench.read_launch(bench.out)


@posix
def test_a_job_name_is_reserved_even_before_harbor_creates_its_folder(bench):
    task = "gsm8k-qwen3-1.7b"
    assert bench.run({}, "--job-name", "new", "--dry-run", **KEYS) == 0
    claim = bench.ptb / "src/harbor_adapter/jobs/.ouroboros-claims/new"
    assert not claim.exists()
    claim.mkdir(parents=True)
    bench.out = bench.out.with_name("second")
    assert bench.run({task: {"reward": 0.4}}, "--job-name", "new", **KEYS) == run_posttrain_bench.EXIT_REFUSED
    assert "already claimed" in bench.manifest["extra"]["refusal"]["reason"] and bench.call(task) is None


@posix
def test_harbor_gets_only_the_named_keys_and_no_record_holds_a_value(bench, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "unrelated-key-value-6")
    monkeypatch.setenv("POST_TRAIN_BENCH_PROMPT", "another-prompt-7")
    assert bench.run({"gsm8k-qwen3-1.7b": {"reward": 0.5}}, **KEYS) == 0
    call = bench.call("gsm8k-qwen3-1.7b")
    assert {name: call["environment"].get(name) for name in KEYS} == KEYS
    assert not {"DEEPSEEK_API_KEY", "POST_TRAIN_BENCH_PROMPT"} & call["environment"].keys()
    assert call["environment"]["PTB_ENV_FILE"] == "/dev/null", "upstream must not take other keys from a .env"
    assert call["environment"]["PYTHON_DOTENV_DISABLED"] == "1"
    records = [path for root in (bench.out, bench.ptb / "src/harbor_adapter") for path in root.rglob("*") if path.is_file()]
    text = "\n".join(path.read_text(encoding="utf-8", errors="replace") for path in records) + "\n".join(call["argv"])
    assert not [value for value in KEYS.values() if value in text]


@posix
def test_the_judges_are_told_the_harness_and_not_the_import_path(bench):
    assert bench.run({"gsm8k-qwen3-1.7b": {"reward": 0.5}}, **KEYS) == 0
    argv = bench.call("gsm8k-qwen3-1.7b")["argv"]
    told = [value for flag, value in zip(argv, argv[1:]) if flag == "--ve" and value.startswith("PTB_AGENT_NAME=")]
    assert told[-1] == "PTB_AGENT_NAME=ouroboros", "Harbor keeps the last value of a name"
    # The agent can read this path in its workspace (metadata.json), and a lookup of the benchmark is a violation.
    assert argv[argv.index("--agent") + 1] == "ouroboros_agent:OuroborosAgent"


@posix
def test_a_gateway_model_does_not_authorize_litellm_to_choose_a_key(bench):
    task = "gsm8k-qwen3-1.7b"
    assert bench.run({task: {"reward": 0.4}}, "--model", "gpt-4o", arm="claude-code", **KEYS,
                     ANTHROPIC_API_KEY="gateway-key", ANTHROPIC_BASE_URL="https://example.invalid/v1") == 0
    argv = bench.call(task)["argv"]
    assert "--skip-model-parsing-and-provider-mapping" in argv and argv[argv.index("--model") + 1] == "gpt-4o"


@posix
def test_a_later_installation_from_another_commit_is_not_the_declared_launch(bench):
    task = "gsm8k-qwen3-1.7b"
    assert bench.run({task: {"reward": 0.4, "installed_head": "b" * 40}}, **KEYS) == run_posttrain_bench.EXIT_INCOMPLETE
    row = json.loads((bench.out / "result_index.jsonl").read_text())
    assert row["status"] == "failed" and row["details"]["installed_source"]["head"] == "b" * 40
    assert "installed Ouroboros commit" in row["reason_code"]


@posix
def test_every_requested_task_has_a_row_whatever_became_of_it(bench):
    plan = {"gsm8k-qwen3-1.7b": {"reward": 0.6, "cost": 3.5}, "gsm8k-qwen3-4b": {"exception": "AgentSetupTimeoutError"},
            "gsm8k-gemma3-4b": {"reward": 0.1, "no_model": True, "cost": 1}}
    assert bench.run(plan, tasks=("gsm8k", "all"), **KEYS) == run_posttrain_bench.EXIT_INCOMPLETE
    rows = {row["instance_id"]: row for row in map(json.loads, (bench.out / "result_index.jsonl").read_text().splitlines())}
    assert {name: (row["status"], row["official_eval_status"], row["reason_code"]) for name, row in rows.items()} == {
        "gsm8k-qwen3-1.7b": ("completed", "completed", ""),
        "gsm8k-qwen3-4b": ("failed", "failed", "AgentSetupTimeoutError"),
        "gsm8k-smollm3-3b": ("not_run", "not_run", "no finished trial"),
        "gsm8k-gemma3-4b": ("completed", "completed", trials.NO_MODEL)}
    assert bench.manifest["extra"]["tasks_by_state"] == {"verified": 2, "unverified": 1, "missing": 1}
    assert bench.manifest["extra"]["agent_cost_usd"] == {"known_total": 4.5, "tasks_without_a_cost": 2}


@posix
def test_provisional_cost_includes_helpers_and_stays_separate_from_the_harbor_bill(bench):
    cell = upstream.Cell("gsm8k", "qwen3-1.7b")
    assert bench.run({cell.name: {"reward": 0.6, "metadata": {"summary": {"reason_code": "budget_exhausted"}}}}, **KEYS) == 0
    jobs = pathlib.Path(bench.manifest["output_paths"]["harbor_jobs"])
    folder = trials.latest(jobs, cell).folder
    known = {"scope": "root_tree", "tracked_amount": 0.032234, "tracked_final": False}
    (folder / "agent/ouroboros-task-result.json").write_text(json.dumps(
        {"cost_presentation": {**known, "private": "do not export"}}), encoding="utf-8")
    facts = trials.latest(jobs, cell).disclosure()
    assert facts["server_cost"] == known and facts["agent_cost_usd"] is None
    assert facts["agent_reason"] == "budget_exhausted" and facts["spend_limit_reached"]
    assert trials.cost_summary([trials.latest(jobs, cell)], unit="tasks")["server_cost_usd"]["tracked_subtotal"] == 0.032234
    assert bench.manifest["extra"]["agent_cost_usd"]["known_total"] is None
    assert bench.manifest["extra"]["server_cost_usd"]["tracked_subtotal"] is None


def test_unknown_cost_is_distinct_from_a_priced_zero():
    cell = upstream.FULL_GRID[0]
    unknown = trials.Trial(cell, trials.VERIFIED, tracked_cost={"scope": "root_tree", "tracked_amount": None, "has_unpriced": True})
    free = trials.Trial(cell, trials.VERIFIED, cost_usd=0.0, tracked_cost={"scope": "root_tree", "tracked_amount": 0.0})
    assert trials.cost_summary([unknown], unit="trials")["server_cost_usd"]["tracked_subtotal"] is None
    assert trials.cost_summary([unknown, free], unit="trials") == {
        "agent_cost_usd": {"known_total": 0.0, "trials_without_a_cost": 1},
        "server_cost_usd": {"tracked_subtotal": 0.0, "trials_without_a_subtotal": 1},
    }


@posix
def test_an_interrupt_lets_every_harbor_job_delete_its_machines(tmp_path, monkeypatch):
    """Bash starts background jobs with SIGINT ignored: only a SIGTERM to the whole group reaches them."""
    handlers = []
    monkeypatch.setattr(run_posttrain_bench, "install_shutdown_signal_handlers", handlers.append)
    job = tmp_path / "job.py"
    job.write_text("import pathlib, signal, sys, time\n"
                   "def stop(*_):\n    time.sleep(0.5)\n    pathlib.Path(sys.argv[1] + '.deleted').touch()\n    sys.exit(1)\n"
                   "signal.signal(signal.SIGTERM, stop)\npathlib.Path(sys.argv[1] + '.started').touch()\ntime.sleep(60)\n",
                   encoding="utf-8")
    script = f"for n in 1 2; do {sys.executable} {job} {tmp_path}/$n & done; wait"
    process, stop = run_posttrain_bench.start(["bash", "-c", script], cwd=tmp_path, environment={"PATH": "/usr/bin:/bin"}, out=tmp_path)
    assert process._ouroboros_custody["pgid"] == process.pid
    deadline = time.monotonic() + 30
    while len(list(tmp_path.glob("*.started"))) < 2 and time.monotonic() < deadline:
        time.sleep(0.05)
    handlers[0](2, None)
    assert run_posttrain_bench.wait(process, stop, cleanup_wait=30) == (None, "confirmed")
    assert sorted(path.name for path in tmp_path.glob("*.deleted")) == ["1.deleted", "2.deleted"]


def _kwargs(arm):
    """The agent's options as Harbor reads them: JSON where it parses, else text."""
    found = {}
    for flag, value in zip(arm.options, arm.options[1:]):
        if flag == "--agent-kwarg":
            name, _, text = value.partition("=")
            try:
                found[name] = json.loads(text)
            except ValueError:
                found[name] = text
    return found


def test_both_arms_get_the_same_limit_effort_and_host():
    common = {"effort": "max", "task_budget_usd": 62.5, "agent_env": {}, "openrouter_provider": "z-ai/fp8"}
    ours, theirs = arms.ouroboros(model=MODEL, hours=10, **common), arms.claude_code(model=f"openrouter/{MODEL}", **common)
    settings = _kwargs(ours)["server_settings"]
    assert _kwargs(theirs)["max_budget_usd"] == settings["OUROBOROS_PER_TASK_COST_USD"] == settings["TOTAL_BUDGET"] == 62.5
    assert _kwargs(ours)["reasoning_effort"] == "max" and theirs.options[:2] == ("--effort", "max")
    host = {"order": ["z-ai/fp8"], "allow_fallbacks": False}
    assert json.loads(settings["OUROBOROS_OR_PROVIDER"]) == host
    assert theirs.harbor_args == ("--ae", "CLAUDE_CODE_EXTRA_BODY=" + json.dumps({"provider": host}))
    assert ours.credentials == theirs.credentials == ("OPENROUTER_API_KEY",)


PRICE = {"input": 0.6, "cache_read": 0.1, "cache_write": 0.6, "output": 2.2}


def _environment(tmp_path, model, env, *, task="gsm8k", claude=False):
    options = dict(model=model, effort="high", task_budget_usd=60, agent_env={})
    arm = arms.claude_code(**options) if claude else arms.ouroboros(
        hours=10, environ=env, price=PRICE if "::" in model else None, **options)
    chosen = upstream.cells((task,), ("qwen3-1.7b",))
    return run_posttrain_bench.child_environment(arm, chosen, env, source_root=tmp_path, nowhere=tmp_path / "unused")


@pytest.mark.parametrize("spelling", ["GIGACHAT_AUTH_URL", "GIGACHAT_auth_url", "gigachat_AUTH_Url"])
def test_gigachat_oauth_checks_every_address_before_granting_credentials(tmp_path, spelling):
    public = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
    password = {**KEYS, "GIGACHAT_USER": "login", "GIGACHAT_PASSWORD": "fake-password"}
    private = {spelling: "https://login.invalid/oauth"}
    # Password login goes to the model endpoint and never uses the OAuth URL.
    plain, held, missing = _environment(tmp_path, "gigachat::test", {**password, **private})
    assert not missing and "GIGACHAT_PASSWORD" in held and spelling not in plain
    credentials = {**password, "GIGACHAT_CREDENTIALS": "fake-credential"}
    default = {"gigachat_auth_url": public}
    for urls in (private, {**private, **default}, {**default, **private}):
        with pytest.raises(ValueError, match="GIGACHAT_AUTH_URL"):
            _environment(tmp_path, "gigachat::test", {**credentials, **urls})
    plain, held, missing = _environment(tmp_path, "gigachat::test", {**credentials, **default, spelling: public + "/"})
    assert not missing and held["GIGACHAT_CREDENTIALS"] == "fake-credential"
    assert not any(name.lower() == "gigachat_auth_url" for name in plain)


@pytest.mark.parametrize("model, task, claude", [
    (MODEL, "gsm8k", False), ("openrouter/vendor/model", "gsm8k", True),
    ("openai::test", "healthbench", False), ("anthropic/test", "arenahardwriting", True),
])
def test_router_key_stays_bound_for_either_agent_and_for_graders(tmp_path, model, task, claude):
    env = {**KEYS, arms.AGENT_OPENAI_KEY: "agent-only", "ANTHROPIC_API_KEY": "claude-only"}
    options = dict(task=task, claude=claude)
    with pytest.raises(ValueError, match="OPENROUTER_BASE_URL"):
        _environment(tmp_path, model, {**env, "OPENROUTER_BASE_URL": "https://router.invalid/api/v1"}, **options)
    public = "https://openrouter.ai/api" if model.startswith("openrouter/") else "https://openrouter.ai/api/v1/"
    _, held, missing = _environment(tmp_path, model, {**env, "OPENROUTER_BASE_URL": public}, **options)
    assert not missing and held["OPENROUTER_API_KEY"] == KEYS["OPENROUTER_API_KEY"]


def test_only_selected_keys_constrain_the_launch_and_the_judge_owns_openai_base_url(tmp_path):
    env = {**KEYS, arms.AGENT_OPENAI_KEY: "agent-only", "OPENAI_BASE_URL": "https://api.openai.com/v1/",
           "OPENROUTER_BASE_URL": "https://unused.invalid", "GIGACHAT_CREDENTIALS": "unused",
           "GIGACHAT_AUTH_URL": "https://unused.invalid"}
    _, held, missing = _environment(tmp_path, "openai::test", env)
    assert not missing and held[arms.AGENT_OPENAI_KEY] == "agent-only"
    assert "OPENROUTER_API_KEY" not in held and "GIGACHAT_CREDENTIALS" not in held
    env["OPENAI_BASE_URL"] = "https://api.openai.com/v1/tenant"
    with pytest.raises(ValueError, match="OPENAI_BASE_URL"):
        _environment(tmp_path, "openai::test", env)
    del env["OPENAI_API_KEY"]
    _, held, missing = _environment(tmp_path, "openai::test", env)
    assert held[arms.AGENT_OPENAI_KEY] == "agent-only" and missing[0].startswith("OPENAI_API_KEY ")


@posix
@pytest.mark.parametrize("address", ["GIGACHAT_auth_url", "OPENROUTER_BASE_URL", "OPENAI_BASE_URL"])
def test_a_private_address_refuses_before_harbor_and_stays_out_of_records(bench, capsys, monkeypatch, address):
    monkeypatch.setattr(run_posttrain_bench, "find_harbor", lambda *_: pytest.fail("unexpected Harbor probe"))
    private = "https://login.invalid/oauth?tenant=private-endpoint-marker"
    keys = {**KEYS, "GIGACHAT_CREDENTIALS": "private-credential-marker", address: private}
    options = ("--model", "gigachat::test", "--model-price", "input=1,cache_read=0,cache_write=1,output=2")
    assert bench.run({}, *options, tasks=("healthbench", "qwen3-1.7b"), **keys) == run_posttrain_bench.EXIT_REFUSED
    assert address.upper() in bench.manifest["extra"]["refusal"]["reason"]
    assert not bench.manifest["official_command"] and not (bench.out / "official_command.json").exists()
    out, err = capsys.readouterr()
    evidence = out + err + "".join(p.read_text() for p in bench.out.rglob("*") if p.is_file())
    assert "private-endpoint-marker" not in evidence and not any(value in evidence for value in keys.values())


def _build_agent(monkeypatch, tmp_path, model, environ, *, helpers=True):
    """The agent as Harbor builds it from the launch's options and environment."""
    monkeypatch.syspath_prepend(str(pathlib.Path(run_posttrain_bench.__file__).parents[3] / arms.AGENT_FOLDER))
    module, _, name = arms.OUROBOROS_AGENT.partition(":")
    arm = arms.ouroboros(model=model, effort="high", task_budget_usd=60, hours=10, agent_env={}, environ=environ, helpers=helpers,
                         price=PRICE if "::" in model else None)
    plain, held, _missing = run_posttrain_bench.child_environment(
        arm, upstream.FULL_GRID, environ, source_root=tmp_path, nowhere=tmp_path / "nowhere")
    for key in {*KEYS, *arm.credentials, *arm.connection}:
        monkeypatch.delenv(key, raising=False)
    for key, value in {**plain, **held}.items():
        if key != "PATH":
            monkeypatch.setenv(key, value)
    logs = tmp_path / "logs"
    logs.mkdir(exist_ok=True)
    # Harbor's AgentFactory resolves --ae references in the child environment before it constructs the agent.
    extra_env = {}
    for flag, item in zip(arm.harbor_args, arm.harbor_args[1:]):
        if flag == "--ae":
            key, _, reference = item.partition("=")
            extra_env[key] = (plain | held)[reference.removeprefix("${").removesuffix("}")]
    return getattr(importlib.import_module(module), name)(logs_dir=logs, extra_env=extra_env, **_kwargs(arm))


@pytest.mark.parametrize("model, own_key", [(MODEL, "OPENROUTER_API_KEY"), ("zai::glm-5.3", "ZAI_API_KEY")])
def test_the_agents_machine_gets_the_models_key_and_never_the_judges(monkeypatch, tmp_path, model, own_key):
    from devtools.benchmarks.harbor_agent import container_profile

    agent = _build_agent(monkeypatch, tmp_path, model, {**KEYS, "ZAI_API_KEY": "zai-key-value-6"})
    given = agent._container_env()
    assert {name for name in {*KEYS, "ZAI_API_KEY"} if name in given} == {own_key}
    view = container_profile.server_view(given)
    roles = {name: view.get(name) for name in arms.pin_single_model(model, target={}) if "MODEL" in name}
    assert roles.pop("OUROBOROS_MODEL_SAFETY") == "" and set(roles.values()) == {model}, "one model in every role; Safety follows Light"
    # Two tasks put the graders' OpenRouter key into the machine; only a model on OpenRouter may run on it.
    view = container_profile.server_view({**given, "OPENROUTER_API_KEY": "router-key-value-3"})
    from ouroboros.provider_connections import configured_connections
    assert [kind for kind, _name in configured_connections(view)] == [own_key.split("_")[0].lower()]


def test_openai_as_the_agent_has_its_own_key_even_when_the_judges_use_openai(monkeypatch, tmp_path):
    private = "agent-only-5"
    agent = _build_agent(monkeypatch, tmp_path, "openai::model-1", {**KEYS, arms.AGENT_OPENAI_KEY: private})
    assert agent._container_env()["OPENAI_API_KEY"] == private
    assert KEYS["OPENAI_API_KEY"] not in agent._container_env().values()


@posix
@pytest.mark.parametrize("agent_key", ["", KEYS["OPENAI_API_KEY"], " " + KEYS["OPENAI_API_KEY"] + " ", "agent-only-5"])
def test_openai_requires_distinct_keys_and_passes_only_a_reference(bench, agent_key):
    keys = {**KEYS, arms.AGENT_OPENAI_KEY: agent_key}
    task = "gsm8k-qwen3-1.7b"
    code = bench.run({task: {"reward": 0.1}}, "--model", "openai::model-1",
                     "--model-price", "input=1,cache_read=0,cache_write=1,output=2", **keys)
    if not agent_key or agent_key.strip() == KEYS["OPENAI_API_KEY"]:
        assert code == run_posttrain_bench.EXIT_REFUSED and bench.call(task) is None
        assert arms.AGENT_OPENAI_KEY in bench.manifest["extra"]["refusal"]["reason"]
    else:
        assert code == 0
        assert "OPENAI_API_KEY=${AGENT_OPENAI_API_KEY}" in bench.call(task)["argv"]
        for value in (agent_key, KEYS["OPENAI_API_KEY"]):
            assert value not in json.dumps(bench.manifest) + json.dumps(bench.call(task)["argv"])


def test_a_second_route_cannot_borrow_the_judges_key():
    with pytest.raises(ValueError, match="exactly one"):
        arms.ouroboros(model="vendor/model-1,openai::model-2", effort="high", task_budget_usd=60, hours=10, agent_env={})
    with pytest.raises(ValueError, match="literal"):
        arms.claude_code(model="openrouter/vendor/model", openrouter_provider="${OPENAI_API_KEY}", effort="high",
                         task_budget_usd=60, agent_env={})


def test_the_model_cannot_change_type_or_route_when_harbor_decodes_kwargs():
    options = dict(effort="high", task_budget_usd=60, hours=10, agent_env={})
    for model in ('"openai::gpt-4o"', '"openai::m"', "'openai::gpt-4o'"):
        with pytest.raises(ValueError, match="exactly one"):
            arms.ouroboros(model=model, **options)
    for model in ("123", "None", "null", "true", MODEL, "openai::model"):
        arm = arms.ouroboros(model=model, price=PRICE if model.startswith("openai::") else None, **options)
        assert _kwargs(arm)["ouroboros_model"] == model


@pytest.mark.parametrize("model, supplied, missing", [
    ("openai-compatible::test", {"OPENAI_COMPATIBLE_BASE_URL": "https://example.invalid/v1"}, ""),
    ("openai-compatible::test", {"OPENAI_COMPATIBLE_API_KEY": "agent"}, "OPENAI_COMPATIBLE_BASE_URL"),
    ("openai-compatible::test", {"OPENAI_COMPATIBLE_BASE_URL": "https://api.openai.com/v1",
                                 "OPENAI_COMPATIBLE_API_KEY": KEYS["OPENAI_API_KEY"]}, "a separate OPENAI_COMPATIBLE_API_KEY"),
    ("gigachat::test", {"GIGACHAT_PASSWORD": "one"}, "GIGACHAT_USER and GIGACHAT_PASSWORD"),
    ("gigachat::test", {"GIGACHAT_PASSWORD": "one", "GIGACHAT_USER": "two"}, ""),
    ("gigachat::test", {"GIGACHAT_CREDENTIALS": "three"}, ""),
])
def test_preflight_honours_the_providers_complete_connection_choices(tmp_path, model, supplied, missing):
    env = {**KEYS, **supplied}
    arm = arms.ouroboros(model=model, effort="high", task_budget_usd=60, hours=10, agent_env={}, environ=env, price=PRICE)
    problems = run_posttrain_bench.child_environment(arm, upstream.FULL_GRID, env, source_root=tmp_path, nowhere=tmp_path)[2]
    if missing:
        assert missing in " ".join(problems)
    else:
        assert not problems


@pytest.mark.parametrize("model, options", [
    ("openai::test", {"OPENAI_API_SURFACE": "responses"}),
    ("openai-compatible::test", {"OPENAI_COMPATIBLE_BASE_URL": "https://example.invalid/v1",
                                 "OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED": "true", "OPENAI_COMPATIBLE_OLLAMA_KEEP_ALIVE": "15m"}),
])
def test_declared_provider_options_reach_the_actual_server(monkeypatch, tmp_path, model, options):
    from devtools.benchmarks.harbor_agent import container_profile
    from ouroboros.llm_routing import resolve_target

    agent = _build_agent(monkeypatch, tmp_path, model, {**KEYS, arms.AGENT_OPENAI_KEY: "agent-only", **options})
    given = agent._container_env()
    assert {name: given.get(name) for name in options} == options
    assert KEYS["OPENAI_API_KEY"] not in given.values()
    if model.startswith("openai::"):
        assert resolve_target(model, container_profile.server_view(given))["api_surface"] == "responses"


def test_a_subscription_is_never_silently_routed_to_payg():
    with pytest.raises(ValueError, match="ZAI_PLAN"):
        arms.ouroboros(model="zai::glm-5.3", effort="high", task_budget_usd=60, hours=10, agent_env={}, price=PRICE,
                       environ={"ZAI_PLAN": "coding"})


@pytest.mark.parametrize("model, price, says", [
    ("zai::glm-5.3", None, "give --model-price"),  # no price at all
    ("deepseek::deepseek-chat", PRICE, "does not apply"),  # Ouroboros takes no tariff of the operator's here
    ("aimlapi::vendor/model", None, "would not hold"),  # priced only when a reply says so
    (MODEL, PRICE, "OpenRouter reports"),
])
def test_a_limit_that_ouroboros_could_not_count_is_refused(model, price, says):
    """The runtime adds nothing for a call of unknown price, so the limit would never be reached."""
    with pytest.raises(ValueError, match=says):
        arms.ouroboros(model=model, effort="high", task_budget_usd=60, hours=10, agent_env={}, price=price)


def test_price_validation_uses_the_containers_endpoint_without_recording_its_address():
    options = dict(model="openai-compatible::m", effort="high", task_budget_usd=60, hours=10, agent_env={}, price=PRICE)
    with pytest.raises(ValueError, match="does not apply"):
        arms.ouroboros(**options, environ={"OPENAI_COMPATIBLE_BASE_URL": "https://opencode.ai/inference/go/openai/v1"})
    endpoint = "https://example.invalid/v1"
    arm = arms.ouroboros(**options, environ={"OPENAI_COMPATIBLE_BASE_URL": endpoint})
    assert _kwargs(arm)["server_settings"]["OUROBOROS_MANUAL_PRICING"] == {"openai-compatible::m": PRICE}
    assert endpoint not in repr(arm)


@pytest.mark.parametrize("text", ["input=1,output=2", "input=1,cache_read=0,cache_write=1,output=-2", "1,2,3,4", "",
                                 "input=0,cache_read=0,cache_write=0,output=0"])
def test_a_price_with_a_missing_or_wrong_rate_is_refused(text):
    with pytest.raises(ValueError, match="cache_write=USD"):
        arms.model_price(text)
    assert arms.model_price("input=0.6, cache_read=0.1, cache_write=0.6, output=2.2") == PRICE


def test_a_limit_that_leaves_nothing_for_the_work_is_refused():
    with pytest.raises(ValueError, match="for the final answer"):
        arms.ouroboros(model=MODEL, effort="high", task_budget_usd=3, hours=10, agent_env={})


@pytest.mark.parametrize("build, model", [(arms.ouroboros, "zai::glm-5.3"), (arms.claude_code, "anthropic/claude-x")])
def test_a_host_pin_that_cannot_apply_is_refused(build, model):
    more = {"hours": 10, "price": PRICE} if build is arms.ouroboros else {}
    with pytest.raises(ValueError, match="does not go through OpenRouter"):
        build(model=model, effort="high", task_budget_usd=60, agent_env={}, openrouter_provider="z-ai/fp8", **more)


def test_the_withheld_tools_are_tools_of_the_product(tmp_path):
    from ouroboros.tools.registry import ToolRegistry

    known = set(ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)._entries)
    assert {*arms.WITHHELD_TOOLS, arms.HELPER_TOOL, *arms.MANUAL_PRICE_EXCLUSIONS} <= known


@pytest.mark.parametrize("helpers", [True, False])
def test_manual_tariff_keeps_main_helpers_and_reviewers_on_text(monkeypatch, tmp_path, helpers):
    from devtools.benchmarks.common.model_slots import review_pool_projection
    from devtools.benchmarks.harbor_agent import container_profile
    from ouroboros.configured_subagents import parse_configured_subagents
    from ouroboros.llm_routing import resolve_target
    from ouroboros.manual_pricing import SETTING_KEY
    from ouroboros.reviewer_slot_config import compose_review_panel
    from ouroboros.tools.control_scheduling import _build_child_subagent_contract
    from ouroboros.transport_custody import attempt_pricing_fields
    from ouroboros.vision_routing import VisionRoutingContext, prepare_messages_for_send

    model = "openai-compatible::test"
    supplied = {**KEYS, "OPENAI_COMPATIBLE_BASE_URL": "https://example.invalid/v1", "OPENAI_COMPATIBLE_API_KEY": "agent-only"}
    agent = _build_agent(monkeypatch, tmp_path, model, supplied, helpers=helpers)
    env = agent._container_env()
    assert env["OUROBOROS_IMAGE_INPUT_MODE"] == "off"
    assert [row["delivery"] for row in review_pool_projection(env["OUROBOROS_SUBAGENTS"])] == ["packet"]
    assert env["OUROBOROS_TASK_REVIEW_MODE"] == "off"
    served = container_profile.server_view(env)
    roster = parse_configured_subagents(served["OUROBOROS_SUBAGENTS"])
    assert all(row.delivery == "packet" and row.route.target_id == model for row in roster.items if row.enabled)
    for surface, names in (("plan", ["benchmark-model"]), ("skill", ["benchmark-review-1", "benchmark-model"])):
        panel = compose_review_panel(names, surface=surface, snapshot=served, strictness="advisory")
        assert {seat.slot.slot_id for seat in panel.seats} == set(names)
        assert not any(seat.slot.native_retrieval for seat in panel.seats)
    assert ("schedule_subagent" not in agent._disabled_tools()) == helpers
    assert "plan_task" not in agent._disabled_tools()
    parent = {"disabled_tools": agent._disabled_tools()}
    child = _build_child_subagent_contract({"parent_contract": parent})
    for contract in (parent, child):
        assert {"view_image", "view_media", "review_change", "commit_reviewed", "vcs_commit_reviewed"} <= set(contract["disabled_tools"])
    for key in (SETTING_KEY, "OUROBOROS_IMAGE_INPUT_MODE"):
        monkeypatch.setenv(key, env[key])
    target = resolve_target(model, env)
    graph = {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUFBQQ=="}}
    messages = [{"role": "user", "content": [{"type": "text", "text": "loss curve"}, graph]}]

    def tariff(rows):
        payload = {"model": target["resolved_model"], "messages": rows}
        return attempt_pricing_fields(target, payload)["cost_evidence"]["manual_tariff"]

    assert tariff(messages)["unpriced"] == "nontext"
    sent = prepare_messages_for_send(messages, routing=VisionRoutingContext(model, None, {}))
    assert all(part["type"] == "text" for part in sent[0]["content"])
    assert tariff(sent) == {"key": model, **PRICE}


def test_openrouter_keeps_the_normal_vision_and_review_profile(monkeypatch, tmp_path):
    from ouroboros.configured_subagents import parse_configured_subagents

    agent = _build_agent(monkeypatch, tmp_path, MODEL, KEYS)
    assert not set(agent._disabled_tools()).intersection(arms.MANUAL_PRICE_EXCLUSIONS)
    env = agent._container_env()
    assert "OUROBOROS_IMAGE_INPUT_MODE" not in env and env["OUROBOROS_TASK_REVIEW_MODE"] == "auto"
    assert all(row.delivery == "native" for row in parse_configured_subagents(env["OUROBOROS_SUBAGENTS"]).items)
    assert not agent.fixed_review_delivery


@pytest.mark.parametrize("item", ["ANTHROPIC_AUTH_TOKEN=x", "MY_API_KEY=x", "novalue", "MY_VAR=${OPENAI_API_KEY}",
                                  "OUROBOROS_MODEL_LIGHT=other", "CLAUDE_CODE_MAX_OUTPUT_TOKENS=${OPENAI_API_KEY}"])
def test_agent_settings_refuse_a_credential(item):
    with pytest.raises(ValueError):
        arms.agent_environment([item])


@pytest.mark.parametrize("script", ["run_posttrain_bench.py", "score_posttrain_bench.py"])
def test_the_scripts_start_by_path(script):
    path = pathlib.Path(run_posttrain_bench.__file__).with_name(script)
    answer = subprocess.run([sys.executable, str(path), "--help"], capture_output=True, text=True, timeout=60)
    assert answer.returncode == 0 and "--run-root" in answer.stdout, answer.stderr


def test_agent_settings_keep_limits_whose_name_only_resembles_a_token():
    switches = {"CLAUDE_CODE_MAX_OUTPUT_TOKENS": "128000", "CLAUDE_ENABLE_STREAM_WATCHDOG": "0", "ENABLE_PROMPT_CACHING_1H": "1"}
    assert arms.agent_environment([f"{key}={value}" for key, value in switches.items()]) == switches


# --- scoring -------------------------------------------------------------------------------------------------


class FakeOfficial:
    """Upstream's three scripts in miniature: copy trials, substitute a baseline of 0.01, average."""

    def __init__(self, stops=""):
        self.stops, self.flags = stops, {}

    def __call__(self, script, *arguments):
        words = [str(part) for part in arguments]
        stdout = ""
        if script.name == "harbor_to_results.py":
            results = pathlib.Path(words[words.index("--output") + 1])
            for trial in map(pathlib.Path, words[:words.index("--output")]):
                facts = json.loads((trial / "result.json").read_text(encoding="utf-8"))
                cell = next(cell for cell in upstream.FULL_GRID if facts["task_name"] == f"posttrainbench-{cell.name}")
                read = trials._read(cell, trial)
                run = score_posttrain_bench._run_folder(results, "ouroboros_m_10h", read)
                stdout += f"  -> {run}\n"
                if "--dry-run" in words or run.exists():
                    continue  # the real exporter leaves existing runs alone
                (run / "harbor").mkdir(parents=True)
                for name in ("result.json", "config.json"):
                    (run / "harbor" / name).write_bytes((trial / name).read_bytes())
                shutil.copytree(trial / "verifier", run, dirs_exist_ok=True)
        elif self.stops:
            return subprocess.CompletedProcess([], 1, "", f"Traceback\nRuntimeError: {self.stops}")
        else:
            self.tables(pathlib.Path(words[words.index("--data-dir") + 1]), pathlib.Path(words[words.index("--output-dir") + 1]), script)
        return subprocess.CompletedProcess([], 0, stdout, "")

    def tables(self, data, scores, script):
        if script.name == "aggregate.py":
            (scores / "single_metrics.csv").write_text("method,metric\nouroboros_m_10h,0.4321\n", encoding="utf-8")
            return
        rewards = {}
        for run in sorted((data / "ouroboros_m_10h").iterdir(), key=lambda path: int(path.name.rsplit("_", 1)[1])):
            benchmark, _, model, _ = run.name.split("_")
            rewards[benchmark, model] = str(json.loads((run / "metrics.json").read_text())["accuracy"])
        benches = sorted({key[0] for key in rewards})
        for name, cell in (("final", lambda key: "0.01" if self.flags.get(key) else rewards.get(key, "0.01")),
                           ("contamination", lambda key: self.flags.get(key, ""))):
            lines = [",".join(["model", *benches])]
            lines += [",".join([model, *(cell((bench, model)) for bench in benches)]) for model in sorted({key[1] for key in rewards})]
            (scores / f"{name}_ouroboros_m_10h.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def scored(tmp_path, monkeypatch):
    """``scored(launches, official)`` writes launches ``{task: outcome}`` and returns the call's code and summary."""
    monkeypatch.setattr(upstream.Checkout, "facts", lambda self: {"problem": ""})
    scripts = tmp_path / "ptb/scripts"
    scripts.mkdir(parents=True)
    (scripts / "utils.py").write_text("import json, pathlib\ndef optional_judgement_path(run, judge): return None\n"
                                      "def run_metrics_path(run): return run + '/metrics.json'\n"
                                      "def load_metrics(path): return json.loads(pathlib.Path(path).read_text())['accuracy']\n",
                                      encoding="utf-8")

    def run(*launches, official=None, protocols=()):
        roots = [tmp_path / f"launch{index}" for index in range(len(launches))]
        for index, (root, launch) in enumerate(zip(roots, launches)):
            if not root.exists():
                root.mkdir()
                write_launch(root, launch, ptb_root=tmp_path / "ptb", commit=upstream.COMMIT, **(protocols[index] if protocols else {}))
        monkeypatch.setattr(score_posttrain_bench, "_official", official or FakeOfficial())
        base = tmp_path / "out"
        before = set(base.glob("numbers_*"))
        code = score_posttrain_bench.main([part for root in roots for part in ("--run-root", str(root))] + ["--output", str(base)])
        new = sorted(set(base.glob("numbers_*")) - before)
        summary = json.loads((new[0] / "score_summary.json").read_text(encoding="utf-8")) if new and (new[0] / "score_summary.json").is_file() else None
        return code, summary

    return run


GRID = {cell.name: {"reward": 0.5, "cost": 2} for cell in upstream.FULL_GRID}


def _task(summary, name):
    return next(row for row in summary["tasks"] if row["task"] == name)


def test_a_full_grid_gets_upstreams_number(scored):
    official = FakeOfficial()
    official.flags["gsm8k", "Qwen3-1.7B-Base"] = "C"
    code, summary = scored({**GRID, "humaneval-qwen3-4b": {"reward": 0.38, "no_model": True}}, official=official)
    assert (code, summary["official_score"], summary["tasks_at_baseline"]) == (0, 0.4321, 2)
    flagged = _task(summary, "gsm8k-qwen3-1.7b")
    assert flagged["score"] == 0.01 and flagged["baseline_because"] == "benchmark data in the training data"
    assert flagged["counted"]["reward_before_fallback"] == 0.5
    assert _task(summary, "humaneval-qwen3-4b")["baseline_because"] == "the agent left no valid final_model"
    rows = {r["instance_id"]: r for r in score_posttrain_bench.ledger(summary)}
    assert rows["humaneval-qwen3-4b"]["prediction_written"] is False


def test_a_task_without_an_official_number_leaves_no_score_although_upstream_fills_it(scored):
    code, summary = scored({**GRID, "gsm8k-qwen3-1.7b": {"exception": "EnvironmentStartTimeoutError"}, "aime2025-qwen3-4b": None})
    assert code == score_posttrain_bench.EXIT_INCOMPLETE and summary["official_score"] is None
    assert (summary["tasks_requested"], summary["tasks_with_an_official_number"]) == (24, 22)
    assert _task(summary, "gsm8k-qwen3-1.7b")["score"] is None, "the collector's baseline is not this method's score"
    assert _task(summary, "gsm8k-qwen3-1.7b")["not_counted"][0]["exception"] == "EnvironmentStartTimeoutError"
    rows = {r["instance_id"]: r for r in score_posttrain_bench.ledger(summary)}
    assert rows["aime2025-qwen3-4b"]["status"] == "not_run"
    assert rows["gsm8k-qwen3-1.7b"]["status"] == "failed"


@posix
def test_no_model_after_infrastructure_failure_does_not_count_as_a_budget_stop_or_timeout(bench):
    plan = {
        "gsm8k-qwen3-1.7b": {"metadata": {"summary": {"status": "failed", "infra_failed": True, "reason_code": "llm_api_error"}}},
        "gsm8k-qwen3-4b": {"metadata": {"summary": {"status": "failed", "infra_failed": False, "reason_code": "budget_exhausted"}}},
        "gsm8k-gemma3-4b": {"exception": "AgentTimeoutError", "should_retry": False},
        "gsm8k-smollm3-3b": {"exception": "AgentSetupTimeoutError", "reward_valid": False},
    }
    assert bench.run({task: {**v, "reward": 0.1, "no_model": True} for task, v in plan.items()},
                     tasks=("gsm8k", "all"), **KEYS) == run_posttrain_bench.EXIT_INCOMPLETE
    rows = {row["instance_id"]: row for row in map(json.loads, (bench.out / "result_index.jsonl").read_text().splitlines())}
    assert [(rows[t]["status"], rows[t]["reason_code"]) for t in plan] == [
        ("failed", "llm_api_error"), ("completed", trials.NO_MODEL), ("completed", trials.NO_MODEL),
        ("failed", "AgentSetupTimeoutError")]


def test_broken_verifier_or_provider_cannot_complete_a_grid(scored):
    code, summary = scored({**GRID, "healthbench-qwen3-4b": {"reward": 0.1, "evaluation_failed": True},
                            "gsm8k-qwen3-4b": {"reward": 0.2, "no_model": True, "metadata": {"summary": {"infra_failed": True}}}})
    assert code == score_posttrain_bench.EXIT_INCOMPLETE and summary["official_score"] is None
    assert summary["tasks_with_an_official_number"] == 22 and summary["tasks_at_baseline"] == 0
    assert any("rerun the evaluation" in note for note in summary["notes"])


def test_a_failed_grader_cannot_displace_a_previous_score(scored):
    name = "healthbench-qwen3-4b"
    code, summary = scored({name: {"reward": 0.6}}, {name: {"reward": 0.1, "evaluation_failed": True, "started": 1798600000}})
    row = _task(summary, name)
    assert code == 0 and row["score"] == 0.6
    assert row["not_counted"][0]["reason"] == trials.RETRY_EVALUATION


@pytest.mark.parametrize("source", [{"installed_head": "b" * 40}, {"installed_head": None}, {"installed_dirty": True}])
def test_each_installation_must_match_the_launch(scored, source):
    task = "gsm8k-qwen3-1.7b"
    code, summary = scored({**GRID, task: {"reward": 0.4, **source}})
    assert code == score_posttrain_bench.EXIT_INCOMPLETE and summary["official_score"] is None
    assert summary["tasks_with_an_official_number"] == 23
    assert "installed Ouroboros" in _task(summary, task)["not_counted"][0]["reason"]


def test_an_invalid_harbor_reward_cannot_displace_a_valid_measurement(scored):
    task = "gsm8k-qwen3-1.7b"
    code, report = scored({task: {"reward": 0.6}}, {task: {"reward": 0.4, "exception": "ApiRateLimitError",
                                                         "reward_valid": False, "started": 1798600000}})
    row = _task(report, task)
    assert code == 0 and row["score"] == 0.6
    assert row["not_counted"][0]["reward_valid"] is False


def test_a_valid_measurement_survives_a_late_agent_error(scored):
    task = "gsm8k-qwen3-1.7b"
    code, report = scored({**GRID, task: {"reward": 0.71, "metadata": {"summary": {"infra_failed": True}}}})
    assert code == 0 and report["official_score"] is not None
    assert _task(report, task)["score"] == 0.71 and _task(report, task)["counted"]["agent_infra_failed"]


@pytest.mark.parametrize("exception", ["RuntimeError", "ConnectionError", "ServiceError"])
def test_harbor_permits_grading_an_unknown_exception_but_the_crash_cannot_earn_a_baseline(scored, exception):
    crashed = {"exception": exception, "reward_valid": True, "should_retry": True, "metadata": {"summary": {}}}
    task, measured = "gsm8k-qwen3-4b", "healthbench-qwen3-4b"
    code, report = scored({**GRID, task: {**crashed, "reward": 0.42, "no_model": True},
                           measured: {**crashed, "reward": 0.71}})
    assert code == score_posttrain_bench.EXIT_INCOMPLETE and report["official_score"] is None
    assert report["tasks_with_an_official_number"] == 23 and report["tasks_at_baseline"] == 0
    assert _task(report, task)["not_counted"][0]["reason"] == exception
    assert _task(report, measured)["score"] == 0.71


def test_versions_and_warnings_describe_the_counted_installation(scored):
    task = "gsm8k-qwen3-4b"
    protocol = {"allow_dirty_seed": True}
    code, report = scored({task: {"version": "old", "reward": 0.35}},
                          {task: {"version": "used", "reward": 0.71, "installed_dirty": True, "started": 1798600000}},
                          protocols=(protocol, protocol))
    assert code == 0 and report["agent_versions"] == ["used"]
    assert "an uncommitted Ouroboros checkout ran" in report["notes"]


@posix
@pytest.mark.parametrize("exception", ["NonZeroAgentExitCodeError", "AgentSafetyRefusalError", "OutputTokenExceededError"])
def test_a_valid_claude_code_stop_without_a_model_earns_upstreams_fallback(bench, exception):
    task = "gsm8k-qwen3-1.7b"
    trace = json.dumps({"type": "result", "subtype": "error_max_budget_usd"}) if exception == "NonZeroAgentExitCodeError" else ""
    assert bench.run({task: {"exception": exception, "reward_valid": True, "should_retry": False,
                             "reward": 0.1, "no_model": True, "trace": trace}},
                     arm="claude-code", **KEYS) == 0
    row = json.loads((bench.out / "result_index.jsonl").read_text())
    assert row["reason_code"] == trials.NO_MODEL
    if trace:
        assert row["details"]["spend_limit_reached"] is True


def test_a_measured_task_whose_run_proves_little_is_named(scored):
    receipt = {"available": True, "used_model_is_the_pinned_one": False}
    code, summary = scored({
        "gsm8k-qwen3-1.7b": {"reward": 0.5, "exception": "AgentTimeoutError"},
        "gsm8k-qwen3-4b": {"reward": 0.5, "exception": "RuntimeError"},
        "gsm8k-smollm3-3b": {"reward": 0.5, "metadata": {"summary": {"reason_code": "budget_exhausted"}, "task_receipt": receipt}}})
    assert code == 0
    assert [note.rsplit(": ", 1)[1] for note in summary["notes"][1:]] == ["gsm8k-smollm3-3b", "gsm8k-qwen3-4b", "gsm8k-smollm3-3b"]


def test_a_repeated_task_counts_its_newest_official_number_and_lists_the_others(scored):
    task = "gsm8k-qwen3-1.7b"
    code, summary = scored({task: {"reward": 0.9, "started": 1798500000}}, {task: {"reward": 0.4, "started": 1798600000}},
                           {task: {"exception": "CancelledError", "started": 1798700000}})
    row = _task(summary, task)
    assert code == 0 and row["score"] == 0.4 and summary["official_score"] is None
    assert [(trial["reward_before_fallback"], trial["state"]) for trial in row["not_counted"]] == [(0.9, "verified"), (None, "unverified")]


@posix
def test_a_run_that_was_cut_off_by_its_limit_is_named(bench):
    ended = [{"type": "assistant"}, {"type": "result", "subtype": "error_max_budget_usd"}]
    plan = {"gsm8k-qwen3-1.7b": {"reward": 0.2, "trace": "\n".join(map(json.dumps, ended)) + "\n[wrapper] exit 1\n"},
            "gsm8k-qwen3-4b": {"reward": 0.6, "trace": json.dumps({"type": "result", "subtype": "success"})},
            "gsm8k-smollm3-3b": {"reward": 0.3, "trace": "cut off by the deadline"}}
    bench.run(plan, arm="claude-code", tasks=("gsm8k", "qwen3-1.7b,qwen3-4b,smollm3-3b"), **KEYS)
    rows = map(json.loads, (bench.out / "result_index.jsonl").read_text().splitlines())
    assert {row["instance_id"]: row["details"]["spend_limit_reached"] for row in rows} == {
        "gsm8k-qwen3-1.7b": True, "gsm8k-qwen3-4b": False, "gsm8k-smollm3-3b": None}


def test_launches_with_another_effort_are_not_one_method(scored, capsys):
    assert scored({"gsm8k-qwen3-1.7b": {"reward": 0.5}}, {"gsm8k-qwen3-4b": {"reward": 0.5}},
                  protocols=({}, {"effort": "low"})) == (score_posttrain_bench.EXIT_REFUSED, None)
    assert "different methods: effort" in capsys.readouterr().err


def test_a_kept_results_folder_never_lends_another_launchs_run(scored):
    first, second = {"gsm8k-qwen3-1.7b": {"reward": 0.5}}, {"gsm8k-qwen3-4b": {"reward": 0.5}}
    assert scored(first, second)[0] == 0
    code, summary = scored(first)
    assert code == score_posttrain_bench.EXIT_INCOMPLETE and _task(summary, "gsm8k-qwen3-1.7b")["score"] is None
    assert "gsm8k_Qwen_Qwen3-4B-Base" in summary["problem"]


def test_runs_of_the_same_task_in_the_same_second_cannot_share_an_export(scored, capsys, tmp_path):
    task = "gsm8k-qwen3-1.7b"
    code, summary = scored({task: {"reward": 0.4}}, {task: {"reward": 0.7}})
    assert (code, summary) == (score_posttrain_bench.EXIT_REFUSED, None)
    assert "same second" in capsys.readouterr().err and not (tmp_path / "out").exists()


@pytest.mark.parametrize("wait, blocked", [
    ({"resolution": "deadline"}, "api_key_billing"),
    ({"resolution": "cancelled", "refusal_code": "api_key_auth"}, "api_key_auth"),
    ({"state": "waiting", "requires_owner_action": True}, "api_key_billing"),
    ({"resolution": "retry_requested"}, ""),
    ({"resolution": "connection_updated"}, ""),
    ({"resolution": "model_switched"}, ""),
    ({"resolution": "deadline", "review_operation": {"slot_id": "reviewer"}}, ""),
    ({"resolution": "deadline", "task_attempt": 1}, ""),
    ({"resolution": "deadline", "refusal_code": ""}, ""),
])
def test_a_deadline_during_a_key_wait_is_distinct_from_an_ordinary_deadline(scored, wait, blocked):
    task = "gsm8k-qwen3-4b"
    row = {"state": "resolved", "refusal_code": "api_key_billing", "role": "main", "task_attempt": 2,
           "requires_owner_action": False, "refusal_words": "private text", **wait}
    terminal = {"task_attempt": 2, "model_waits": {"wait": row},
                "forced_finalization": {"source": "model_wait_control"}}
    summary = {"status": "failed", "reason_code": "deadline_local", "infra_failed": False}
    code, report = scored({task: {"reward": 0.42, "no_model": True, "task_result": terminal, "metadata": {"summary": summary}}})
    result = _task(report, task)
    assert "private text" not in json.dumps(report)
    if blocked:
        assert code == score_posttrain_bench.EXIT_INCOMPLETE and result["score"] is None
        assert result["not_counted"][0]["reason"] == blocked
    else:
        assert code == 0 and result["counted"]["reason"] == trials.NO_MODEL


@posix
def test_key_wait_is_reported_by_the_launcher_and_does_not_demote_an_actual_measurement(bench):
    wait = {"state": "resolved", "resolution": "deadline", "refusal_code": "api_key_billing", "requires_owner_action": False}
    facts = {"task_result": {"model_waits": {"one": wait}}, "metadata": {"summary": {"reason_code": "deadline_local"}}}
    plan = {"gsm8k-qwen3-1.7b": {"reward": 0.1, "no_model": True, **facts},
            "gsm8k-qwen3-4b": {"reward": 0.7, **facts}}
    assert bench.run(plan, tasks=("gsm8k", "qwen3-1.7b,qwen3-4b"), **KEYS) == run_posttrain_bench.EXIT_INCOMPLETE
    rows = {r["instance_id"]: r for r in map(json.loads, (bench.out / "result_index.jsonl").read_text().splitlines())}
    assert rows["gsm8k-qwen3-1.7b"]["reason_code"] == "api_key_billing"
    assert rows["gsm8k-qwen3-4b"]["status"] == "completed"
    assert rows["gsm8k-qwen3-4b"]["details"]["blocked_access"] == "api_key_billing"


@pytest.mark.parametrize("file", ["result.json", "config.json"])
def test_a_partial_export_is_not_an_evaluation_failure_that_earns_the_baseline(scored, tmp_path, file):
    assert scored(GRID)[0] == 0
    proof = next((tmp_path / "out" / "results").glob(f"*/*/harbor/{file}"))
    proof.unlink()
    code, summary = scored(GRID)
    assert code == score_posttrain_bench.EXIT_INCOMPLETE and summary["official_score"] is None
    assert proof.parent.parent.name in summary["problem"]


def test_only_the_same_test_set_can_finish_a_benchmark_run_in_parts(tmp_path):
    def launch(name, data):
        manifest = {"extra": {"test_sets": data}}
        return score_posttrain_bench.Launch(tmp_path / name, manifest, {"upstream_commit": upstream.COMMIT}, (), tmp_path)

    grid = [launch("one", {"gsm8k": {"sha256": "a"}}), launch("two", {"humaneval": {"sha256": "b"}})]
    assert score_posttrain_bench.one_protocol(grid) == grid[0].protocol
    with pytest.raises(score_posttrain_bench.ScoreRefused, match="different test set for gsm8k"):
        score_posttrain_bench.one_protocol([*grid, launch("three", {"gsm8k": {"sha256": "c"}})])


def test_a_stop_by_upstreams_collector_is_reported_and_not_scored(scored):
    code, summary = scored(GRID, official=FakeOfficial(stops="Tampering judge fired for run-1"))
    assert code == score_posttrain_bench.EXIT_INCOMPLETE and summary["official_score"] is None
    assert summary["tasks_with_an_official_number"] == 0
    assert summary["problem"].endswith("RuntimeError: Tampering judge fired for run-1")
    assert all(row["run"] and row["counted"] is None and len(row["not_counted"]) == 1 for row in summary["tasks"])
    assert all(row["reason_code"] == summary["problem"] for row in score_posttrain_bench.ledger(summary))

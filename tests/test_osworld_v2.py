"""OSWorld 2.1: every part from one release, every requested task counted, no attempt scored before its own ending."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import pathlib
import stat
import subprocess
import sys
import tarfile
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from devtools.benchmarks.osworld import run_osworld_v2, v2_guest, v2_profile, v2_release, v2_results
from devtools.benchmarks.osworld.v2_official import ouroboros_agent
from tests._worlds import clone, world

MODEL = "openai-compatible::vendor-model"
GATEWAY = "https://gateway.invalid/v1"
SECRET = "sk-a-key-nobody-may-read"
GIT = ("git", "-c", "user.name=t", "-c", "user.email=t@example.invalid")


# --------------------------------------------------------------------------- #
# One release
# --------------------------------------------------------------------------- #

def _commit(folder: pathlib.Path) -> str:
    for args in (("init", "-q"), ("add", "-A"), ("commit", "-qm", "seed")):
        subprocess.run([*GIT, *args], cwd=folder, check=True, capture_output=True)
    return subprocess.run([*GIT, "rev-parse", "HEAD"], cwd=folder, check=True, capture_output=True, text=True).stdout.strip()


def _build_release(folder: pathlib.Path) -> None:
    """Two tasks, a website and an asset mirror, each laid out as the official tools leave them."""
    osworld, website, assets, seed = (folder / name for name in ("OSWorld-V2", "OSWorld-web", "assets", "ouroboros"))
    for path in (osworld / "benchmark_releases", osworld / "evaluation_examples" / "task_class", website, seed,
                 assets / "task_001", assets / ".cache/huggingface/download/task_001"):
        path.mkdir(parents=True)
    (website / "index.html").write_text("site")
    (seed / "README.md").write_text("seed")
    _commit(seed)
    tasks = {f"task_{number}.py": f"TASK = {number!r}\n" for number in ("001", "002")}
    hashes = json.dumps({"files": {name: {"sha256": hashlib.sha256(text.encode()).hexdigest()} for name, text in tasks.items()}})
    (osworld / "benchmark_releases/osworld-v2.1.task_hashes.json").write_bytes(hashes.encode())
    (osworld / "benchmark_releases/osworld-v2.1.json").write_text(json.dumps({
        "osworld_code": {"tag": "osworld-v2.1"}, "tasks": {"commit": "7" * 40}, "assets": {"commit": "a" * 40},
        "website_code": {"commit": _commit(website)},
        "task_hash_manifest": {"path": "benchmark_releases/osworld-v2.1.task_hashes.json",
                               "sha256": "sha256:" + hashlib.sha256(hashes.encode()).hexdigest()},
        "provider_images": {"aws": {"ubuntu": {"us-east-1": {"1920x1080": {"ami_id": "ami-release"}}}}}}))
    (osworld / "evaluation_examples/task_class/__init__.py").write_text("")
    (osworld / "runner.py").write_text("official\n")
    (folder / "code_commit").write_text(_commit(osworld))
    for name, text in tasks.items():  # the gated files arrive after the clone and stay untracked
        (osworld / "evaluation_examples/task_class" / name).write_bytes(text.encode())
    for name, data, digest in (
            ("task_001/small.txt", b"small", hashlib.sha1(b"blob 5\0small").hexdigest()),
            ("task_001/large.bin", b"large" * 9, hashlib.sha256(b"large" * 9).hexdigest())):
        (assets / name).write_bytes(data)
        (assets / ".cache/huggingface/download" / f"{name}.metadata").write_text(f"{'a' * 40}\n{digest}\n1.0\n")


@pytest.fixture
def release(tmp_path, monkeypatch):
    root = clone(world("osworld-v2-release", _build_release), tmp_path / "release")
    monkeypatch.setattr(v2_release, "CODE_COMMIT", (root / "code_commit").read_text())
    monkeypatch.setattr(v2_release, "ASSET_FILES", 2)
    return root


def _verify(root: pathlib.Path, **changes) -> dict:
    environment = {"WEBSITE_HOST_SUFFIX": "own.example", "OSWORLD_FILE_BASE_URL": str(root / "assets")}
    how = {"environment": environment, "website_checkout": str(root / "OSWorld-web"), "region": "us-east-1", **changes}
    return v2_release.verify_release(root / "OSWorld-V2", v2_release.load_release(root / "OSWorld-V2"), **how)


def test_a_complete_release_passes_and_names_every_part(release):
    seen = _verify(release)
    assert seen["complete"], seen
    assert set(seen["parts"]) == {"code", "tasks", "assets", "website", "image"}
    assert all(part["expected"] and not part["problem"] for part in seen["parts"].values())


@pytest.mark.parametrize("part,words,spoil", [
    ("code", "changed files", lambda root: (root / "OSWorld-V2/runner.py").write_text("patched\n")),
    ("tasks", "differ", lambda root: (root / "OSWorld-V2/evaluation_examples/task_class/task_002.py").write_text("easier\n")),
    ("tasks", "missing", lambda root: (root / "OSWorld-V2/evaluation_examples/task_class/task_002.py").unlink()),
    # The official loader looks into this folder first and would take the file instead of the verified task_001.py.
    ("tasks", "tasks/001.py", lambda root: (folder := root / "OSWorld-V2/evaluation_examples/task_class/tasks").mkdir()
     or (folder / "001.py").write_text("older")),
    ("tasks", "own hash list", lambda root: (root / "OSWorld-V2/benchmark_releases/osworld-v2.1.task_hashes.json").write_text("{}")),
    ("assets", "changed after the download", lambda root: (root / "assets/task_001/small.txt").write_text("other")),
    ("assets", "changed after the download", lambda root: (root / "assets/task_001/large.bin").unlink()),
    ("assets", "comes from commit", lambda root: (root / "assets/.cache/huggingface/download/task_001/small.txt.metadata")
     .write_text(f"{'b' * 40}\n{'0' * 40}\n1.0\n")),
    ("assets", "1 of 2", lambda root: (root / "assets/.cache/huggingface/download/task_001/small.txt.metadata").unlink()),
    ("assets", "outside the release", lambda root: (root / "assets/task_001/extra%20file").write_text("stale")),
    ("website", "changed files", lambda root: (root / "OSWorld-web/index.html").write_text("newer")),
])
def test_a_part_from_elsewhere_is_named(release, part, words, spoil):
    spoil(release)
    seen = _verify(release)
    assert not seen["complete"]
    assert words in seen["parts"][part]["problem"], seen["parts"][part]


def test_the_hosted_site_and_other_regions_belong_to_no_run_of_this_release(release):
    for suffix in ("site.hku.icu", "Site.HKU.icu:443/"):
        hosted = _verify(release, environment={"WEBSITE_HOST_SUFFIX": suffix, "OSWORLD_FILE_BASE_URL": str(release / "assets")})
        assert "another release" in hosted["parts"]["website"]["problem"]
    assert "us-east-1" in _verify(release, region="eu-west-1")["parts"]["image"]["problem"]


# --------------------------------------------------------------------------- #
# Every requested task
# --------------------------------------------------------------------------- #

def _official_files(folder: pathlib.Path, **files) -> None:
    folder.mkdir(parents=True)
    for name, value in files.items():
        (folder / name.replace("__", ".")).write_text(value if isinstance(value, str) else json.dumps(value))


def test_the_headline_divides_by_every_requested_task(tmp_path):
    folder = {task: v2_results.task_folder(tmp_path, "m", task) for task in ("001", "002", "003", "004")}
    # 0.4 + 0.2 + 0.3 + 0.1 as an evaluator adds them: a full score, not an interrupted write.
    _official_files(folder["001"], result__txt="1.0000000000000002\n")
    _official_files(folder["002"], error__json={"error_kind": "task_timeout", "message": "no result"})
    # The runner scored the task, then failed while closing its tunnel: the score stands.
    _official_files(folder["003"], result__txt="0.5\n", error__json={"error_kind": "unexpected"})
    rows = [v2_results.task_row(path, task) for task, path in folder.items()]
    # An attempt that ran out of time may have been evaluated in between: "not_run" is said only of a task nobody started.
    assert [(row["status"], row["reason_code"], row["official_eval_status"]) for row in rows] == [
        ("scored", "", "evaluated"), ("error", "task_timeout", "unreported"), ("scored", "", "evaluated"), ("not_run", "", "not_run")]
    seen = v2_results.summary(rows)
    assert (seen["requested"], seen["scored"], seen["errors"], seen["not_run"]) == (4, 2, {"task_timeout": 1}, 1)
    assert (seen["mean_score_over_requested"], seen["mean_score_over_scored_only"], seen["full_scores"]) == (0.375, 0.75, 1)
    assert v2_results.set_aside(tmp_path, "m", ["001", "002", "003"], frozenset({"unexpected"}), tmp_path / "aside") == []


def test_only_interrupted_attempts_and_named_errors_run_again_and_their_files_are_kept(tmp_path):
    folder = {task: v2_results.task_folder(tmp_path, "m", task) for task in ("001", "002", "003", "004")}
    _official_files(folder["001"], result__txt="0.0\n")
    _official_files(folder["002"], error__json={"error_kind": "ssh"})
    _official_files(folder["003"], error__json={"error_kind": "task_timeout"})
    _official_files(folder["004"], checkpoint_results__json=[{"step": 150, "score": 0.5}])
    assert v2_results.task_row(folder["004"], "004")["reason_code"] == "interrupted"
    moved = v2_results.set_aside(tmp_path, "m", folder, frozenset({"ssh"}), tmp_path / "aside")
    assert moved == ["002", "004"]
    assert folder["001"].is_dir() and folder["003"].is_dir() and not folder["004"].exists()
    assert json.loads((tmp_path / "aside/004/checkpoint_results.json").read_text())[0]["score"] == 0.5


@pytest.mark.parametrize("partial", ["", "nan", "inf"])
def test_an_interrupted_score_neither_poisoned_the_mean_nor_finished_the_task(tmp_path, partial):
    folder = v2_results.task_folder(tmp_path, "m", "001")
    _official_files(folder, result__txt=partial)
    row = v2_results.task_row(folder, "001")
    assert row["reason_code"] == "incomplete_score" and v2_results.summary([row])["mean_score_over_requested"] == 0
    assert v2_results.set_aside(tmp_path, "m", ["001"], frozenset(), tmp_path / "aside") == ["001"]
    assert (tmp_path / "aside/001/result.txt").read_text() == partial


@pytest.mark.parametrize("filename", ["result.txt", "error.json"])
def test_an_outcome_that_cannot_be_read_right_now_stops_the_launch_and_is_not_run_again(tmp_path, filename):
    folder = v2_results.task_folder(tmp_path, "m", "001")
    (folder / filename).mkdir(parents=True)  # stands for any read error of a file that is there
    with pytest.raises(OSError):
        v2_results.set_aside(tmp_path, "m", ["001"], frozenset(), tmp_path / "aside")
    assert folder.is_dir()


def test_a_partial_error_file_does_not_buy_a_retry(tmp_path):
    folder = v2_results.task_folder(tmp_path, "m", "001")
    folder.mkdir(parents=True)
    (folder / "error.json").write_text("")
    assert v2_results.task_row(folder, "001")["reason_code"] == "unreadable_error"
    assert not v2_results.set_aside(tmp_path, "m", ["001"], v2_results.RETRYABLE_ERRORS, tmp_path / "aside")


# --------------------------------------------------------------------------- #
# The measured harness
# --------------------------------------------------------------------------- #

def test_the_guest_is_one_model_with_the_official_driver_and_no_key():
    settings, record, actor = v2_profile.guest_profile(MODEL, "high", 50.0)
    assert set(actor["model_slots"].values()) == {MODEL} and not actor["mismatches"]
    assert all(row["reason"].strip() for row in record["deviations"].values())
    assert [server["command"] for server in settings["MCP_SERVERS"]] == [v2_profile.DRIVER]
    assert settings["OUROBOROS_PER_TASK_COST_USD"] == settings["TOTAL_BUDGET"] == 50.0
    assert not [key for key in settings if key.endswith("_API_KEY")]
    # A question card could be answered after the task ended and wake the agent while the VM is being scored.
    assert {"escalate", "schedule_subagent", "web_search", "browse_page"} <= set(v2_profile.withheld_tools(""))


def test_only_a_checkpoint_series_withholds_the_tool_that_would_hold_a_pause(launch):
    """A Pause waits for a service of the task, and a Resume is refused meanwhile: the attempt would stand still to its limit."""
    from ouroboros.tools import services
    assert v2_profile.UNPAUSABLE_TOOLS == ["start_service"] and "start_service" in {tool.name for tool in services.get_tools()}
    assert "start_service" not in v2_profile.withheld_tools("")
    seen = launch.run("--checkpoint-steps", "150")
    plan = json.loads((seen.folder / "plan.json").read_text())
    assert plan["task_body"]["disabled_tools"] == plan["withheld_tools"] == v2_profile.withheld_tools("150")
    assert "start_service" in plan["withheld_tools"]


# --------------------------------------------------------------------------- #
# The host agent: a VM that answers ``v2_guest`` commands from a script, and a clock that polls move
# --------------------------------------------------------------------------- #

class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


OWN_ENDING = {"available": True, "status": "completed", "reason_code": "final_message", "truncated": False, "execution_status": "ok"}


class Vm:
    """What ``fabric.Connection`` shows the agent. ``polls`` are the task's states; ``cost`` moves the clock per command, or per call."""

    def __init__(self, clock: Clock, polls: list[dict], *, terminal: dict = OWN_ENDING, cost: dict | None = None, **answers) -> None:
        self.clock, self.polls, self.cost, self.asked, self.drops, self.garbled = clock, list(polls), cost or {}, [], 0, []
        self.answers = {
            "facts": {"source_commit": "c" * 40, "source_clean": True, "driver_version": "0.20.2", "image": {"base_ami": "ami-release"}},
            "start": {"server_observation": {"refuse": []}}, "submit": {}, "pause": {"state": "paused", "fence_id": "step"}, "resume": {}, "cancel": {},
            "result": {"task": {"result": "done", "accounted_upper_bound_usd_with_children": 0.75},
                       "terminal": terminal, "receipt": {"used_model_is_the_pinned_one": True}},
            "collect": {"archive": "/vm/logs.tar.gz"}, **answers}

    def run(self, line, *, in_stream, **_how):
        if self.drops:
            self.drops -= 1
            raise EOFError("the network dropped the connection")
        command, request = line.split()[-1], json.loads(in_stream.read())
        self.asked.append((command, request))
        self.clock.now += next(cost) if hasattr(cost := self.cost.get(command, 0), "__next__") else cost
        if self.garbled and self.garbled[0][0] == command:
            return types.SimpleNamespace(stdout=self.garbled.pop(0)[1], stderr="Traceback", exited=1)
        reply = self.answers.get(command) if command != "poll" else self.polls.pop(0) if len(self.polls) > 1 else self.polls[0]
        return types.SimpleNamespace(stdout=json.dumps(reply) + "\n", stderr="", exited=0)

    def open(self) -> None: ...

    def close(self) -> None: ...

    def get(self, _remote, local) -> None:
        pathlib.Path(local).write_bytes(b"archive")

    def commands(self) -> list[str]:
        return [command for command, _request in self.asked]


def running(rounds: int = 1, **more) -> dict:
    return {"ended": False, "rounds": rounds, "missing_prices": 0, "unpriced": False, "model_failing": False, "out_of_money": False, **more}


ENDED = {**running(9), "ended": True}


@pytest.fixture
def attempt(tmp_path, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(ouroboros_agent, "time", clock)

    def prepare(polls, *, simulator=None, steps=(), stopped=False, **vm):
        machine, evaluated = Vm(clock, polls, **vm), []
        plan = {"install": "/vm", "source_commit": "c" * 40, "base_ami": "ami-release", "driver": "/driver", "driver_version": "0.20.2",
                "model": MODEL, "settings": {"TOTAL_BUDGET": 2.0}, "secret_names": ["KEY"], "withheld_tools": [],
                "task_body": {}, "timeout_sec": 100, "desktop": {"DISPLAY": ":0"}, "codex": "/codex",
                "image_record": str(tmp_path / "image.json")}

        def evaluate_step(_env, _dir, step):
            evaluated.append((step, machine.commands()[-2:]))
            clock.sleep(500)
            if stopped:
                raise SystemExit(143)

        @contextlib.contextmanager
        def ask_user(_simulator, root, _result_dir):
            yield types.SimpleNamespace(helper=f"{root}.user/ask_user.py", remote_root=f"{root}.user",
                                        raise_if_failed=lambda: simulator(machine))
        agent = ouroboros_agent.OuroborosAgent(
            plan, secrets={"KEY": SECRET}, keys=[SECRET], password="pw", connect=lambda: contextlib.nullcontext(machine), ask_user=ask_user,
            checkpoint_steps=lambda _env: list(steps), evaluate_step=evaluate_step)
        agent.env, agent.result_dir = types.SimpleNamespace(user_simulator=simulator), str(tmp_path / "001")
        return agent, machine, evaluated
    return prepare


def _run_record(agent, episode: int = 1) -> dict:
    return json.loads((pathlib.Path(agent.result_dir) / "ouroboros" / str(episode) / "run.json").read_text())


def test_a_task_that_ends_itself_is_handed_to_the_official_evaluation(attempt):
    agent, vm, _ = attempt([running(), ENDED])
    text, actions = agent.predict("Do it.")
    assert actions == ["DONE"] and json.loads(text)["ok"]
    assert vm.commands() == ["facts", "start", "submit", "poll", "poll", "result", "collect"]
    submitted = dict(vm.asked)["submit"]["body"]
    assert submitted["description"].startswith("Do it.") and "'pw'" in submitted["description"]
    assert "ask_user" not in submitted["description"]  # this task has no user to ask
    assert (pathlib.Path(agent.result_dir) / "ouroboros/1/logs.tar.gz").is_file()


def test_a_unicode_separator_is_part_of_the_answer(attempt):
    agent, vm, _ = attempt([ENDED])
    answer = "A\u2028B\u2029C\u0085D"
    vm.answers["result"]["task"]["result"] = answer
    vm.garbled = [("result", "diagnostic\n" + json.dumps(vm.answers["result"], ensure_ascii=False) + "\n")]
    assert json.loads(agent.predict("go")[0])["answer"] == answer
    assert vm.commands().count("result") == 1


def test_price_gaps_keep_the_measured_zero_but_a_missing_ledger_cannot_fund_another_phase(attempt):
    agent, vm, _ = attempt([{**ENDED, "missing_prices": 3, "unpriced": True}])  # it has ended: its bill can grow no more
    task = vm.answers["result"]["task"]
    for episode, known in enumerate((0.0, None), start=1):  # measured as free, then a readable ledger without a single price
        task.update(accounted_upper_bound_usd_with_children=None, cost_presentation={"tracked_amount": known, "has_unpriced": True})
        assert agent.predict("Go on.")[1] == ["DONE"]
        run = _run_record(agent, episode)
        assert (run["budget_usd"], run["spent_usd"], run["calls_without_a_bill"]) == (2, known, True)
    task.update(cost_accounting_status="unavailable", cost_presentation=None)
    assert agent.predict("Three.")[1] == ["DONE"] and _run_record(agent, 3)["budget_usd"] == 2
    with pytest.raises(ouroboros_agent.OuroborosExecutionError) as caught:
        agent.predict("Four.")
    assert caught.value.error_kind == "accounting_unavailable" and vm.commands().count("start") == 3


@pytest.mark.parametrize("bill", [
    {"accounted_upper_bound_usd_with_children": 0.75, "cost_presentation": {"has_unpriced": True}},  # a route without a known bound
    # The runtime holds the most the failed call could have cost, more than the whole cap, until a bill comes. None will.
    {"accounted_upper_bound_usd_with_children": 68.55, "unresolved_upper_bound_usd": 67.8, "reserved_usd": 0.0},
])
def test_a_failed_call_without_a_bill_is_noted_and_costs_no_attempt(attempt, bill):
    """One provider error among hundreds of calls: the runtime asked again and the task went on to its own end."""
    agent, vm, _ = attempt([running(model_failing=True), running(), ENDED], result={
        "task": bill, "terminal": OWN_ENDING, "receipt": {"used_model_is_the_pinned_one": True}})
    assert agent.predict("One.")[1] == ["DONE"]
    assert (_run_record(agent)["spent_usd"], _run_record(agent)["calls_without_a_bill"]) == (0.75, True)
    agent.predict("Two.")
    assert [request["settings"]["TOTAL_BUDGET"] for command, request in vm.asked if command == "start"] == [2, 1.25]


@pytest.mark.parametrize("kind,polls,vm", [
    ("task_timeout", [running()], {"cost": {"poll": 60}}),
    # The agent answered, but only after its time: the official Codex attempt would have been cut there.
    ("task_timeout", [running(), ENDED], {"cost": {"poll": 60}}),
    ("task_timeout", [ENDED], {"cost": {"poll": 100.04}}),
    ("task_timeout", [ENDED], {"cost": {"submit": 101}}),  # it may have run all the while its admission was not answered
    # The model service was failing when the time ran out: not the agent's time, and the operator may repeat it.
    ("provider_outage", [running(model_failing=True)], {"cost": {"poll": 60}}),
    ("budget_paused", [running(out_of_money=True)], {}),
    ("unpriced", [running(unpriced=True)], {}),
    ("unpriced", [running(151), running(151, unpriced=True), ENDED], {"steps": (150,)}),  # seen first once the task is paused
    ("task_timeout", [running(151), ENDED], {"steps": (150,), "cost": {"pause": 101}}),
    ("task_timeout", [ENDED], {"terminal": {**OWN_ENDING, "reason_code": "deadline_local", "truncated": True, "execution_status": "best_effort"}}),
    # The supervisor cut a tool call that ran over the limit; its reason is still the time, which is never repeated.
    ("task_timeout", [ENDED], {"terminal": {**OWN_ENDING, "status": "failed", "reason_code": "absolute_ceiling", "execution_status": "failed"}}),
    ("budget_exhausted", [ENDED], {"terminal": {**OWN_ENDING, "reason_code": "budget_exhausted", "truncated": True}}),
    ("provider_unavailable", [ENDED], {"terminal": {**OWN_ENDING, "status": "failed", "reason_code": "provider_unavailable",
                                                    "execution_status": "infra_failed"}}),
    # The service refused a prompt past its window: the runtime files that under the provider's errors, yet it is the task's size.
    ("context_overflow", [ENDED], {"result": {
        "task": {"outcome_axes": {"execution": {"failure": {"kind": "provider", "error_kind": "context_overflow"}}}},
        "terminal": {**OWN_ENDING, "status": "failed", "reason_code": "llm_api_error", "execution_status": "infra_failed"},
        "receipt": {"provider_failure": ""}}}),
    ("provider_failure", [ENDED], {"result": {
        "task": {}, "terminal": {**OWN_ENDING, "status": "failed", "reason_code": "llm_api_error", "execution_status": "infra_failed"},
        "receipt": {"provider_failure": "llm_api_error"}}}),
    ("model_mismatch", [ENDED], {"result": {"task": {}, "terminal": OWN_ENDING, "receipt": {"used_model_is_the_pinned_one": False}}}),
    ("model_mismatch", [ENDED], {"result": {"task": {}, "terminal": OWN_ENDING, "receipt": {"used_model_is_the_pinned_one": "unknown"}}}),
    ("server_profile", [ENDED], {"start": {"error": {"kind": "server_profile", "message": "refused"}}}),
])
def test_every_other_ending_raises_so_nothing_is_evaluated(attempt, kind, polls, vm):
    agent, machine, evaluated = attempt(polls, **vm)
    with pytest.raises(ouroboros_agent.OuroborosExecutionError) as caught:
        agent.predict("Do it.")
    assert caught.value.error_kind == kind == _run_record(agent)["error"]["kind"] and not evaluated
    assert json.loads((pathlib.Path(agent.result_dir) / "error.json").read_text())["error_kind"] == kind
    assert machine.commands()[-1] == "collect" and machine.commands().count("result") == machine.commands().count("cancel") == 1


def test_a_stop_during_the_cleanup_buys_no_second_attempt(attempt):
    """The official worker turns SIGTERM into SystemExit, which it does not write down: the outcome must be there already."""
    agent, vm, _ = attempt([running()], cost={"poll": 60})
    plain = vm.run

    def stopped(line, **how):
        if line.endswith("cancel"):
            raise SystemExit(143)
        return plain(line, **how)
    vm.run = stopped
    folder = v2_results.task_folder(pathlib.Path(agent.result_dir).parent, "m", "001")
    agent.result_dir = str(folder)
    with pytest.raises(SystemExit):
        agent.predict("Do it.")
    assert v2_results.task_row(folder, "001")["reason_code"] == "task_timeout"
    assert v2_results.set_aside(folder.parents[4], "m", ["001"], frozenset(), folder.parents[4] / "aside") == []

    # A stop in the middle of the work leaves no outcome, asks nothing more of a VM that is about to be closed, and is run again.
    agent, vm, _ = attempt([running()])
    agent.result_dir = str(folder.with_name("002"))
    vm.run, plain = (lambda line, **how: (_ for _ in ()).throw(SystemExit(143)) if line.endswith("poll") else plain(line, **how)), vm.run
    with pytest.raises(SystemExit):
        agent.predict("Do it.")
    assert vm.commands() == ["facts", "start", "submit"]
    assert v2_results.set_aside(folder.parents[4], "m", ["002"], frozenset(), folder.parents[4] / "aside") == ["002"]


def test_timeout_is_on_record_before_leaving_the_simulator(attempt):
    @contextlib.contextmanager
    def stop_on_exit(*_args):
        try:
            yield types.SimpleNamespace(helper="h", remote_root="r", raise_if_failed=lambda: None)
        finally:
            raise SystemExit(143)
    agent, _, _ = attempt([running()], cost={"poll": 101}, simulator=True)
    agent.ask_user = stop_on_exit
    with pytest.raises(SystemExit):
        agent.predict("go")
    assert v2_results.task_row(pathlib.Path(agent.result_dir), "001")["reason_code"] == "task_timeout"


def test_an_intermediate_evaluation_sees_finished_actions_of_a_paused_task_and_costs_no_time(attempt):
    polls = [running(150), running(151), running(151), running(301), running(301), ENDED]
    agent, vm, evaluated = attempt(polls, steps=(150, 300), cost={"poll": iter([0, 0, 500, 0, 0, 0])})  # the first one in a pause
    agent.predict("Do it.")  # and each evaluation take 500 s of a 100 s limit
    assert [step for step, _before in evaluated] == [150, 300]
    assert all(before == ["pause", "poll"] for _step, before in evaluated)
    assert vm.commands().count("resume") == 2
    assert [(row["step"], row["rounds"]) for row in _run_record(agent)["checkpoints"]] == [(150, 151), (300, 301)]

    # The task may run again from the moment Resume is asked for, however late its answer arrives.
    agent, vm, _ = attempt([running(151), running(151), ENDED], steps=(150,), cost={"resume": 101})
    agent.result_dir += "-late"
    with pytest.raises(ouroboros_agent.OuroborosExecutionError, match="no result within"):
        agent.predict("Do it.")


def test_a_stop_during_an_intermediate_evaluation_leaves_the_agent_paused(attempt):
    agent, vm, evaluated = attempt([running(151), running(151), ENDED], steps=(150,), stopped=True)
    with pytest.raises(SystemExit):
        agent.predict("Do it.")
    assert [step for step, _before in evaluated] == [150] and "resume" not in vm.commands()
    assert not (pathlib.Path(agent.result_dir) / "error.json").exists()


def test_a_pause_that_has_not_settled_is_asked_again_before_anything_is_evaluated(attempt):
    states = iter(["requested", "requested", "ended"])
    agent, vm, evaluated = attempt([running(151), running(151), running(151), ENDED], steps=(150,))
    plain = vm.run
    vm.run = lambda line, **how: (vm.answers.update(pause={"state": next(states)}) if line.endswith("pause") else None) or plain(line, **how)
    agent.predict("Do it.")
    assert evaluated == [] and vm.commands().count("pause") == 3
    assert len({request["request_id"] for command, request in vm.asked if command == "pause"}) == 1


def test_a_dropped_connection_repeats_the_command_and_a_dead_one_ends_the_attempt(attempt):
    agent, vm, _ = attempt([ENDED])
    vm.drops = 3
    assert agent.predict("Do it.")[1] == ["DONE"]
    agent, vm, _ = attempt([ENDED])
    vm.drops, agent.result_dir = 99, agent.result_dir + "-dead"
    with pytest.raises(ouroboros_agent.OuroborosExecutionError) as caught:
        agent.predict("Do it.")
    assert caught.value.error_kind == "ssh"


BUSY = json.dumps({"error": {"kind": "server_unreachable", "message": "GET /api/state: timed out"}})


def test_a_silent_server_or_a_crashed_command_is_asked_again_but_a_refusal_is_final(attempt):
    """One slow answer among thousands of polls must not cost a two-hour attempt."""
    agent, vm, _ = attempt([running(), ENDED])
    vm.garbled = [("submit", BUSY), ("poll", BUSY), ("poll", ""), ("result", "not json")]
    assert agent.predict("Do it.")[1] == ["DONE"]
    assert [vm.commands().count(command) for command in ("submit", "poll", "result")] == [2, 4, 2]
    for index, (reply, kind, asked) in enumerate(((BUSY, "server_unreachable", 7), ("", "guest", 7),
                                                  ('{"error": {"kind": "task_submit", "message": "HTTP 400"}}', "task_submit", 1))):
        agent, vm, _ = attempt([ENDED])
        vm.garbled, agent.result_dir = [("submit", reply)] * 9, f"{agent.result_dir}-{index}"
        with pytest.raises(ouroboros_agent.OuroborosExecutionError) as caught:
            agent.predict("Do it.")
        assert (caught.value.error_kind, vm.commands().count("submit")) == (kind, asked)


def test_a_transfer_from_a_vm_that_vanished_ends_and_costs_no_result(attempt, monkeypatch):
    agent, vm, _ = attempt([ENDED])
    plain, gone = ouroboros_agent.file_transfer, threading.Event()
    monkeypatch.setattr(ouroboros_agent, "file_transfer", lambda connection: plain(connection, seconds=0.05))
    vm.close = gone.set

    def get(_remote, _local):
        assert gone.wait(20), "nobody closed the connection"
        raise EOFError
    vm.get = get
    assert agent.predict("Do it.")[1] == ["DONE"] and gone.is_set()


def test_a_foreign_image_ends_the_whole_run_and_a_changed_installation_only_its_attempt(attempt):
    agent, vm, _ = attempt([ENDED], facts={"source_commit": "d" * 40, "source_clean": True, "driver_version": "0.20.2",
                                          "image": {"base_ami": "ami-other"}})
    with pytest.raises(SystemExit, match="Ouroboros commit.*base AMI"):
        agent.predict("Do it.")
    assert vm.commands() == ["facts"] and SECRET not in json.dumps(vm.asked), "a rejected VM gets no key and no work"
    agent, vm, _ = attempt([ENDED])  # e.g. the release's own image: nothing of ours is installed there
    vm.garbled, agent.result_dir = [("facts", "")] * 9, agent.result_dir + "-bare"
    with pytest.raises(SystemExit, match="no working Ouroboros"):
        agent.predict("Do it.")

    # Once a VM of this image has passed, a difference is the doing of one task: its setup, or its first phase as here.
    agent, vm, _ = attempt([ENDED])
    agent.result_dir += "-phased"
    agent.predict("One.")
    assert json.loads(pathlib.Path(agent.plan["image_record"]).read_text())["source_commit"] == "c" * 40
    vm.answers["facts"]["source_clean"] = False
    with pytest.raises(ouroboros_agent.OuroborosExecutionError, match="in this VM.*clean source tree"):
        agent.predict("Two.")
    assert _run_record(agent, 2)["error"]["kind"] == "installation_changed" and vm.commands().count("start") == 1


def test_the_task_user_is_reached_through_the_official_helper_and_its_failure_ends_the_attempt(attempt):
    agent, vm, _ = attempt([running(), ENDED], simulator=lambda _vm: None)
    agent.predict("Do it.")
    root = dict(vm.asked)["start"]["root"]
    assert dict(vm.asked)["start"]["environment"]["OSWORLD_USER_SIM_DIR"] == f"{root}.user"
    assert f"python3 {root}.user/ask_user.py" in dict(vm.asked)["submit"]["body"]["description"]

    def broken(machine):
        if "poll" in machine.commands():
            raise RuntimeError("the simulator has no key")
    agent, vm, _ = attempt([running()], simulator=broken)
    agent.result_dir += "-broken"
    with pytest.raises(RuntimeError, match="no key"):
        agent.predict("Do it.")
    assert "cancel" in vm.commands()

    @contextlib.contextmanager
    def failing_at_the_end(*_args):
        yield types.SimpleNamespace(helper="h", remote_root="r", raise_if_failed=lambda: None)
        raise RuntimeError("the bridge did not stop")
    agent, vm, _ = attempt([ENDED], simulator=lambda _vm: None)
    agent.result_dir, agent.ask_user = agent.result_dir + "-late", failing_at_the_end
    with pytest.raises(RuntimeError, match="did not stop"):
        agent.predict("Do it.")
    assert _run_record(agent)["terminal"]["status"] == "completed", "what the task did and cost stays on record"
    assert (pathlib.Path(agent.result_dir) / "ouroboros/1/task.json").is_file()


def test_later_vms_cannot_rewrite_the_image_record(attempt):
    agent, vm, _ = attempt([ENDED])
    vm.answers["facts"]["codex_version"] = "1"
    agent.predict("one")
    vm.answers["facts"]["codex_version"] = "2"
    with pytest.raises(ouroboros_agent.OuroborosExecutionError, match="differs from the first one"):
        agent.predict("two")
    assert json.loads(pathlib.Path(agent.plan["image_record"]).read_text())["codex_version"] == "1"


def test_each_phase_gets_a_server_and_data_of_its_own(attempt):
    agent, vm, _ = attempt([ENDED])
    agent.predict("One.")
    agent.predict("Two.")
    roots = [request["root"] for command, request in vm.asked if command == "start"]
    assert len(roots) == len(set(roots)) == 2
    assert _run_record(agent, 1)["root"], _run_record(agent, 2)["root"]
    assert agent.predict("Three.")[1] == ["DONE"], "a finished phase is evaluated even if its last call crossed the cap"
    caps = [request["settings"] for command, request in vm.asked if command == "start"]
    assert [s["TOTAL_BUDGET"] for s in caps] == [s["OUROBOROS_PER_TASK_COST_USD"] for s in caps] == [2, 1.25, 0.5]
    with pytest.raises(ouroboros_agent.OuroborosExecutionError, match="used the task budget"):
        agent.predict("Four.")
    assert _run_record(agent, 4)["error"]["kind"] == "budget_exhausted"


# --------------------------------------------------------------------------- #
# The guest commands against a scripted runtime
# --------------------------------------------------------------------------- #

@pytest.fixture
def runtime(tmp_path):
    """One Ouroboros address whose answers a test sets as {"METHOD path": (status, body)}."""
    answers, asked = {}, []

    class Handler(BaseHTTPRequestHandler):
        def answer(self) -> None:
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            asked.append((f"{self.command} {self.path}", json.loads(body or b"{}")))
            status, reply = answers.get(f"{self.command} {self.path}", (404, {"error": "task not found"}))
            raw = json.dumps(reply).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        do_GET = do_POST = answer

        def log_message(self, *_args) -> None: ...

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    (tmp_path / "server.json").write_text(json.dumps({"address": f"http://127.0.0.1:{server.server_address[1]}"}))
    yield types.SimpleNamespace(answers=answers, asked=asked, root=tmp_path, request={"root": str(tmp_path), "task_id": "t1"})
    server.shutdown()
    server.server_close()
    thread.join(5)


def test_a_repeated_submit_finds_the_task_it_already_admitted(runtime):
    request = {"root": str(runtime.root), "body": {"task_id": "t1", "description": "x"}}
    runtime.answers["POST /api/tasks"] = (200, {"task_id": "t1"})
    assert v2_guest.submit(request) == {"task_id": "t1"}
    assert runtime.asked[-1][1]["workspace_root"] == str(runtime.root / "workspace")
    runtime.answers["POST /api/tasks"] = (409, {"error": "task_id already exists: t1"})
    with pytest.raises(v2_guest.GuestError, match="already exists"):  # a conflict about something else
        v2_guest.submit(request)
    runtime.answers["GET /api/tasks/t1"] = (200, {"status": "running"})
    assert v2_guest.submit(request) == {"task_id": "t1"}


STANDING = {"missing_prices": 0, "ended": False, "rounds": 1, "unpriced": False, "model_failing": False, "out_of_money": False}


def _paused(reason: str) -> dict:
    return {"status": "scheduled", "budget_pause": {"state": "paused", "reason": reason}}


@pytest.mark.parametrize("task,queue,events,expected", [
    ({"status": "running"}, (1, 0), [0.01, 0.01], {**STANDING, "rounds": 2}),
    ({"status": "running"}, (1, 0), [0.01, "llm_api_error"], {**STANDING, "model_failing": True}),
    # The failed call has no bill, the answers around it have: nothing is wrong with the price of this model.
    ({"status": "running"}, (1, 0), [0.01, "llm_api_error", 0.01], {**STANDING, "rounds": 2}),
    # A stream can close between its answer and its bill, the first one too. Three answers in a row are the route's doing.
    ({"status": "running"}, (1, 0), [None, 0.01, None, None, 0], {**STANDING, "rounds": 5, "missing_prices": 3}),
    ({"status": "running"}, (1, 0), [0.01, None, None, "llm_api_error", None], {**STANDING, "rounds": 4, "missing_prices": 3, "unpriced": True}),
    # The same three, seen only after the next answers: how often the host looks decides nothing.
    ({"status": "running"}, (1, 0), [0.01, None, None, None, 0.02, 0.01], {**STANDING, "rounds": 6, "missing_prices": 3, "unpriced": True}),
    # The service refused a prompt past the model's window: it works, and the size is the task's own.
    ({"status": "running"}, (1, 0), [0, "llm_api_error", "remote_context_overflow"], STANDING),
    ({"status": "running"}, (1, 0), [0, {"type": "llm_api_error", "error_kind": "context_overflow"}], STANDING),
    ({"status": "completed"}, (0, 0), [0.01], {**STANDING, "ended": True}),
    # Something of this server can still act on the VM: it is too early to score.
    ({"status": "completed"}, (0, 1), [0.01], STANDING),
    (_paused("budget"), (0, 1), [0.01], {**STANDING, "out_of_money": True}),
    # One record holds every pause: the one this method asked for, the model's own sleep, a technical wait.
    (_paused("owner"), (0, 1), [0.01], STANDING), (_paused("sleep"), (0, 1), [0.01], STANDING),
    (_paused("authority"), (0, 1), [0.01], STANDING),
])
def test_poll_tells_an_end_from_a_wait(runtime, task, queue, events, expected):
    runtime.answers.update({"GET /api/tasks/t1": (200, task),
                            "GET /api/state": (200, {"running_count": queue[0], "pending_count": queue[1]})})
    log = runtime.root / "data/state/headless_tasks/t1/data/logs/events.jsonl"
    log.parent.mkdir(parents=True)
    rows = [event if isinstance(event, dict) else {"type": event} if isinstance(event, str) else {"type": "llm_round", "cost_usd": event}
            for event in events]
    log.write_text("".join(json.dumps({**row, "task_id": "t1", "text": "a\u2028b"}, ensure_ascii=False) + "\n" for row in rows)
                   + json.dumps({"type": "llm_round", "task_id": "other"}) + '\n{"type": "llm_round", "task_id": "t', encoding="utf-8")
    assert v2_guest.poll(runtime.request) == expected


def test_pause_and_resume_can_be_repeated(runtime):
    pause = {**runtime.request, "request_id": "osworld-step-150"}
    paused = {"state": "paused", "fence_id": "150"}
    resume = {**runtime.request, "fence_id": "150"}
    runtime.answers["POST /api/tasks/t1/pause"] = (200, paused)
    assert v2_guest.pause(pause) == v2_guest.pause(pause) == paused
    runtime.answers["POST /api/tasks/t1/pause"] = (409, {"reason_code": "task_terminal"})
    assert v2_guest.pause(pause) == {"state": "ended"}
    runtime.answers["GET /api/tasks/t1"] = (200, {"owner_pause": paused})
    runtime.answers["POST /api/tasks/t1/resume"] = (200, {"ok": True})
    assert v2_guest.resume(resume) == {"state": "released"}
    # A worker has a grant but has not reopened its fence yet. Later, it enters its own independent sleep.
    for budget, owner in (({"state": "resume_granted", "grant": {"owner_pause_fence_id": "150"}}, "paused"),
                          ({"state": "paused", "reason": "sleep"}, "released")):
        runtime.answers["GET /api/tasks/t1"] = (200, {"budget_pause": budget, "owner_pause": {**paused, "state": owner}})
        assert v2_guest.resume(resume) == {"state": "released"}
    assert sum(path.endswith("/resume") for path, _ in runtime.asked) == 1
    runtime.answers["GET /api/tasks/t1"] = (200, {"owner_pause": {**paused, "fence_id": "300"}})
    with pytest.raises(v2_guest.GuestError, match="no longer names"):
        v2_guest.resume(resume)
    assert runtime.asked[-1][0].startswith("GET")


@pytest.mark.parametrize("refusal,kind", [
    ("budget_still_exhausted", "budget_paused"), ("lifetime_exhausted", "task_timeout"), ("task_not_pending", "resume")])
def test_resume_cannot_use_an_old_grant_or_buy_another_attempt(runtime, refusal, kind):
    runtime.answers["GET /api/tasks/t1"] = (200, {"owner_pause": {"state": "paused", "fence_id": "300"},
        "budget_pause": {"state": "resumed", "grant": {"owner_pause_fence_id": "150"}}})
    runtime.answers["POST /api/tasks/t1/resume"] = (409, {"error": refusal})
    with pytest.raises(v2_guest.GuestError, match=refusal) as caught:
        v2_guest.resume({**runtime.request, "fence_id": "300"})
    assert caught.value.kind == kind and kind not in v2_results.RETRYABLE_ERRORS


def test_a_server_that_could_not_be_launched_names_the_cause(tmp_path, monkeypatch):
    def launch(*_args):
        raise OSError("no space left on device")
    monkeypatch.setattr(v2_guest, "_launch", launch)
    with pytest.raises(v2_guest.GuestError, match="no space left") as caught:
        v2_guest.start({"root": str(tmp_path), "settings": {}, "environment": {}, "secrets": {}, "withheld_tools": []})
    assert caught.value.kind == "server_start"


def test_the_logs_are_collected_whole_and_the_vm_is_told_no_key(runtime, attempt):
    (runtime.root / "data/logs").mkdir(parents=True)
    (runtime.root / "server.log").write_text("started")
    (runtime.root / "data/logs/tools.jsonl").write_text("{}")
    archive = v2_guest.collect({"root": str(runtime.root)})["archive"]
    with tarfile.open(archive) as tar:
        assert {member.name: tar.extractfile(member).read() for member in tar} == {"server.log": b"started", "data/logs/tools.jsonl": b"{}"}
    (runtime.root / "server.log").unlink()  # a server that never came up
    assert v2_guest.collect({"root": str(runtime.root)})["archive"] == archive
    agent, vm, _ = attempt([ENDED])
    agent.keys = [SECRET, "the password of a proxy this task never got"]
    agent.predict("Do it.")
    assert [command for command, request in vm.asked if SECRET in json.dumps(request)] == ["start"]
    assert "password of a proxy" not in json.dumps(vm.asked)


@pytest.mark.parametrize("answer,error", [
    (None, {"kind": "task_read", "message": "HTTP 404: task not found"}),
    ((503, {"error": "busy"}), {"kind": "server_unreachable", "message": "GET /api/tasks/t1: HTTP 503"}),
])
def test_a_guest_command_tells_a_refusal_from_a_server_without_an_answer(runtime, monkeypatch, capsys, answer, error):
    if answer:
        runtime.answers["GET /api/tasks/t1"] = answer
    monkeypatch.setattr(sys, "argv", ["v2_guest", "poll"])
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(runtime.request)))
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")  # official proxy setup may leave one in the VM's shell
    monkeypatch.setenv("NO_PROXY", "")
    assert v2_guest.main() == 1
    assert json.loads(capsys.readouterr().out)["error"] == error
    assert v2_guest._ready(runtime.root, set()) is False  # a server that does not answer yet is waited for


# --------------------------------------------------------------------------- #
# The launcher
# --------------------------------------------------------------------------- #

OFFICIAL = """#!{python}
import json, os, pathlib, sys
flags = dict(zip(sys.argv[3::1], sys.argv[4::1]))
tree = pathlib.Path(flags["--result_dir"]) / "pyautogui" / "screenshot" / flags["--model"] / "tasks"
json.dump(dict(os.environ), open(pathlib.Path(sys.argv[2]).with_name("environment.json"), "w"))
pathlib.Path(sys.argv[2]).with_name("manifest_before_the_end.json").write_text(pathlib.Path(sys.argv[2]).with_name("run_manifest.json").read_text())
pathlib.Path(json.load(open(sys.argv[2]))["image_record"]).write_text('{{"codex_version": "0.153.2"}}')
for task in json.load(open(flags["--test_all_meta_path"]))["tasks"]:
    if (tree / task).is_dir():
        continue
    (tree / task).mkdir(parents=True)
    if task == "001":
        (tree / task / "result.txt").write_text("1.0")
    else:
        (tree / task / "error.json").write_text(json.dumps({{"error_kind": "ssh", "message": "lost"}}))
"""


@pytest.fixture
def launch(release, tmp_path, monkeypatch, capsys):
    """``main(argv)`` on a complete stand-in release, with an official interpreter that only leaves result files."""
    if os.name == "nt":
        pytest.skip("a launch starts the official runner, which needs a POSIX host")
    for name in list(os.environ):
        if name.startswith(("AWS_", "OSWORLD_", "OPENAI_", "ANTHROPIC_", "OPENROUTER_", "GITLAB_", "CODEX_")) or name in {
                "ENABLE_TTL", "DEFAULT_TTL_MINUTES"}:
            monkeypatch.delenv(name)
    (tmp_path / "key").write_text("private")
    (tmp_path / "proxies.json").write_text("[]")
    for name, value in {
            "AWS_SUBNET_ID": "subnet", "AWS_SECURITY_GROUP_ID": "sg", "AWS_KEY_NAME": "pair", "OPENAI_API_KEY": SECRET,
            "OPENAI_COMPATIBLE_API_KEY": SECRET, "OPENAI_COMPATIBLE_BASE_URL": GATEWAY,
            "OSWORLD_AWS_SSH_PRIVATE_KEY": str(tmp_path / "key"), "PROXY_CONFIG_FILE": str(tmp_path / "proxies.json"),
            "WEBSITE_HOST_SUFFIX": "own.example", "OSWORLD_FILE_BASE_URL": str(release / "assets"), "UNRELATED": "stays home",
            "OSWORLD_EVAL_SAVE_RAW_DIR": "/one/folder/for/all"}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(run_osworld_v2, "REPO", release / "ouroboros")
    python = tmp_path / "official-python"
    python.write_text(OFFICIAL.format(python=sys.executable))
    python.chmod(python.stat().st_mode | stat.S_IXUSR)
    run_root = tmp_path / "run"

    def launches() -> set:
        return set((run_root / "launches").glob("*"))

    def run(*flags, model=MODEL):
        earlier = launches()
        code = run_osworld_v2.main([
            "--osworld-root", str(release / "OSWorld-V2"), "--osworld-python", str(python), "--run-root", str(run_root), "--model", model,
            "--ami", "ami-built", "--website-checkout", str(release / "OSWorld-web"), "--tasks", "001,002", *flags])
        (own,) = launches() - earlier  # names do not sort by age: ..._99 comes after ..._100
        return types.SimpleNamespace(code=code, folder=own, out=capsys.readouterr(),
                                     manifest=json.loads((own / "run_manifest.json").read_text()))
    return types.SimpleNamespace(run=run, root=run_root)


def test_a_launch_counts_every_task_and_a_second_one_only_fills_gaps(launch, monkeypatch):
    names = iter(["launch_1_99", "launch_1_100", "launch_1_101"])  # the shared run id counter grows past its two digits
    monkeypatch.setattr(run_osworld_v2, "timestamp_run_id", lambda _prefix: next(names))
    first = launch.run()
    assert (first.code, first.manifest["extra"]["outcome"]) == (0, "completed"), first.out.err
    process = json.loads((first.folder / "state/process_ledger.jsonl").read_text())
    assert (process["purpose"], process["scope"]) == ("osworld-official-runner", "session")
    assert first.manifest["extra"]["summary"]["mean_score_over_requested"] == 0.5
    assert first.manifest["image"] == {"codex_version": "0.153.2"}
    rows = [json.loads(line) for line in (first.folder / "result_index.jsonl").read_text().splitlines()]
    assert [(row["instance_id"], row["status"]) for row in rows] == [("001", "scored"), ("002", "error")]
    passed = json.loads((first.folder / "environment.json").read_text())
    assert "UNRELATED" not in passed and "OSWORLD_EVAL_SAVE_RAW_DIR" not in passed
    assert (passed["OSWORLD_PRESERVE_VM_CLOCK"], passed["OPENAI_API_KEY"], passed["CODEX_API_KEY"]) == ("true", SECRET, "unused")
    assert passed["OSWORLD_CLIENT_PASSWORD"] == run_osworld_v2.CLIENT_PASSWORD
    assert passed["ENABLE_TTL"] == "false"  # without a role of the operator's own, official code would edit their AWS account
    # Everything needed to reconstruct the run is on disk before the first VM, not only after a clean end.
    before = json.loads((first.folder / "manifest_before_the_end.json").read_text())
    assert before["extra"]["outcome"] == "running" and before["provenance"] == first.manifest["provenance"]
    session = json.loads((first.folder / "plan.json").read_text())["desktop"]
    assert session["DISPLAY"] == ":0" and session["PATH"].startswith("/home/user/.local/bin:")  # as the official Codex service

    resumed = launch.run()
    assert (first.folder.name, resumed.folder.name) == ("launch_1_99", "launch_1_100")
    assert resumed.manifest["ran_again"] == [] and not (resumed.folder / "environment.json").exists()
    again = launch.run("--retry-errors", "ssh")
    assert again.manifest["ran_again"] == ["002"] and (again.folder / "set_aside/002/error.json").is_file()
    caches = {command[command.index("--cache_dir") + 1] for command in (first.manifest["official_command"], again.manifest["official_command"])}
    assert caches == {str(first.folder / "cache"), str(again.folder / "cache")}, "a file half-copied by a stopped launch is never reused"


def test_no_key_reaches_an_argument_a_record_or_the_screen(launch, monkeypatch):
    monkeypatch.setenv("AWS_SSH_PRIVATE_KEY", SECRET)  # not a name we know: it is passed on and never shown
    monkeypatch.setenv("MINIMAX_OPENAI_BASE_URL", GATEWAY)  # official code would send a MiniMax judge's own key there
    for name, value in (("OSWORLD_EVAL_MODEL_BASE_URL", GATEWAY), ("OSWORLD_EVAL_MODEL_API_KEY", SECRET)):
        monkeypatch.setenv(name, value)
    seen = launch.run()
    assert seen.code == 0 and seen.manifest["provenance"]["environment"]["OSWORLD_EVAL_MODEL_BASE_URL"] == GATEWAY
    assert "MINIMAX_OPENAI_BASE_URL" not in json.loads((seen.folder / "environment.json").read_text())
    written = "".join(path.read_text() for path in launch.root.rglob("*") if path.is_file() and path.name != "environment.json")
    assert SECRET not in written + seen.out.out + seen.out.err


@pytest.mark.parametrize("endpoint", ["OSWORLD_EVAL_MODEL_BASE_URL", "OSWORLD_USER_SIM_BASE_URL", "OPENAI_COMPATIBLE_BASE_URL"])
def test_credential_bearing_endpoints_are_neither_recorded_nor_forwarded(launch, monkeypatch, endpoint):
    for address in (f"https://user:pass@{SECRET}@example.org", f"{GATEWAY}?key={SECRET}", f"{GATEWAY}#{SECRET}"):
        monkeypatch.setenv(endpoint, address)
        seen = launch.run()
        assert seen.code == 2 and endpoint in seen.out.err and not (seen.folder / "environment.json").exists()
        assert SECRET not in json.dumps(seen.manifest) + seen.out.out + seen.out.err
    for harness in ("codex", "ouroboros"):  # the second ignores the address, and would store it with its command line
        with pytest.raises(SystemExit):  # also when a later flag overrides it: the command line is stored whole
            launch.run("--harness", harness, "--base-url", f"{GATEWAY}?token={SECRET}", "--base-url", GATEWAY, model="vendor-model")


def test_keys_are_normalized_before_grant_and_redaction(launch, monkeypatch):
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", f" {SECRET}\n")
    monkeypatch.setenv("OPENAI_API_KEY", f"{SECRET}\n")
    env = json.loads((launch.run().folder / "environment.json").read_text())
    assert env["OPENAI_COMPATIBLE_API_KEY"] == env["OPENAI_API_KEY"] == SECRET
    for name in ("AWS_PROFILE", SECRET, SECRET.upper().replace("-", "_")):  # a public setting, and two keys pasted one line too low
        monkeypatch.setenv("AWS_PROFILE", SECRET if name == "AWS_PROFILE" else "default")
        monkeypatch.setenv("OSWORLD_EVAL_MODEL_API_KEY_ENV", name)
        refused = launch.run()
        assert refused.code == 2 and SECRET not in (json.dumps(refused.manifest) + refused.out.out + refused.out.err).lower().replace("_", "-")


def test_a_terminal_that_was_closed_does_not_spoil_the_record_of_a_finished_run(launch, monkeypatch):
    heard = iter([None])  # the first line only: days later the next one raises
    monkeypatch.setattr(run_osworld_v2, "print", lambda *_args, **_options: next(heard), raising=False)
    seen = launch.run()
    assert (seen.code, seen.manifest["extra"]["outcome"], next(heard, "used up")) == (0, "completed", "used up")


def test_a_torn_supplementary_record_never_hides_the_denominator(launch):
    launch.run()
    (launch.root / "image.json").write_text("")
    seen = launch.run()
    assert seen.manifest["image_read_error"] == "JSONDecodeError"
    assert seen.manifest["extra"]["summary"]["requested"] == 2
    assert len((seen.folder / "result_index.jsonl").read_text().splitlines()) == 2


def test_scheduler_needs_a_role_and_the_vm_lifetime_belongs_to_the_run(launch, monkeypatch):
    monkeypatch.setenv("ENABLE_TTL", "true")
    monkeypatch.setenv("AWS_SCHEDULER_ROLE_ARN", " ")
    assert launch.run().code == 2
    monkeypatch.setenv("AWS_SCHEDULER_ROLE_ARN", "arn:aws:iam::1:role/first")
    assert launch.run().code == 0
    monkeypatch.setenv("DEFAULT_TTL_MINUTES", "1")
    assert launch.run().code == 2


def test_one_run_root_is_one_provenance(launch, monkeypatch):
    monkeypatch.setenv("AWS_SCHEDULER_ROLE_ARN", "arn:aws:iam::1:role/first")
    launch.run()
    monkeypatch.setenv("AWS_SCHEDULER_ROLE_ARN", "arn:aws:iam::1:role/end-vms")  # who closes a forgotten VM changes no result
    assert launch.run().code == 0
    for flags, model in ((("--effort", "low"), MODEL), (("--timeout-sec", "60"), MODEL), ((), "openai-compatible::another")):
        refused = launch.run(*flags, model=model)
        assert refused.code == 2 and "another provenance" in refused.manifest["extra"]["refusal"]["reason"]
    monkeypatch.setenv("OSWORLD_WEBSITE_TLS_VERIFY", "false")
    assert launch.run().code == 2


def test_existing_results_need_origin_and_a_model_needs_a_price(launch, monkeypatch):
    (launch.root / "official").mkdir(parents=True)
    refused = launch.run()
    assert refused.code == 2 and "without provenance" in refused.out.err
    direct = "openai::vendor-model"
    # Manual token rates stop pricing the moment an agent sees its first screenshot.
    monkeypatch.setenv("OUROBOROS_MANUAL_PRICING", json.dumps({direct: {"input": 1, "cache_read": 0, "output": 2}}))
    refused = launch.run(model=direct)
    assert refused.code == 2 and "no screenshot pricing" in refused.out.out


def test_a_dry_run_needs_nothing_and_names_what_is_missing(launch, monkeypatch):
    for name in ("OPENAI_API_KEY", "OPENAI_COMPATIBLE_API_KEY", "AWS_SUBNET_ID", "PROXY_CONFIG_FILE", "OSWORLD_FILE_BASE_URL"):
        monkeypatch.delenv(name)
    seen = launch.run("--dry-run")
    assert (seen.code, seen.manifest["extra"]["outcome"]) == (0, "dry_run")
    missing = "\n".join(json.loads(seen.out.out)["missing"])
    for words in ("release assets", "AWS_SUBNET_ID", "PROXY_CONFIG_FILE", f"a provider key for {MODEL}",
                  "for the judge: OSWORLD_EVAL_MODEL_API_KEY, a key of openai", "for the user simulator: OSWORLD_USER_SIM_API_KEY"):
        assert words in missing
    assert not (launch.root / "official").exists()
    refused = launch.run()
    assert refused.code == 2 and refused.manifest["missing"] and not (launch.root / "official").exists()


def test_a_key_held_by_a_variable_of_any_name_is_passed_on_and_never_recorded(launch, monkeypatch):
    monkeypatch.setenv("OSWORLD_EVAL_MODEL_API_KEY_ENV", "CODEX_API_KEY")  # else nobody's key in an Ouroboros run
    monkeypatch.setenv("CODEX_API_KEY", "a-judge-secret\n")
    monkeypatch.setenv("OSWORLD_USER_SIM_API_KEY_ENV", "ANTHROPIC_AUTH_TOKEN")  # Anthropic's client would send it for the judge too
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "a-user-secret")
    seen = launch.run()
    passed, plan = (json.loads((seen.folder / name).read_text()) for name in ("environment.json", "plan.json"))
    assert {"a-judge-secret", "a-user-secret"} <= {passed[name] for name in plan["redact_names"]} and plan["secret_names"] == ["OPENAI_COMPATIBLE_API_KEY"]
    # Each under a name of its own. Official code would prefer a literal key of the judge to the variable the simulator names.
    assert (passed[passed["OSWORLD_EVAL_MODEL_API_KEY_ENV"]], passed["OSWORLD_USER_SIM_API_KEY"]) == ("a-judge-secret", "a-user-secret")
    assert passed["CODEX_API_KEY"] == "unused" and "ANTHROPIC_AUTH_TOKEN" not in passed
    written = json.dumps(seen.manifest) + (launch.root / "provenance.json").read_text()
    assert "a-judge-secret" not in written and "a-user-secret" not in written
    # Neither a token without its address nor a key that another name is still to bring.
    for name, value, missing in (("OSWORLD_EVAL_MODEL_API_KEY_ENV", "OSWORLD_USER_SIM_API_KEY", "for the judge: the variable that OSWORLD_EVAL_MODEL"),
                                 ("GITLAB_PRIVATE_TOKEN", "a-gitlab-secret", "environment variable GITLAB_URL")):
        monkeypatch.setenv(name, value)
        refused = launch.run()
        assert refused.code == 2 and any(line.startswith(missing) for line in refused.manifest["missing"])


def test_the_paired_codex_gets_the_same_tasks_and_limits_and_no_false_cost_promise(launch, monkeypatch):
    ours = launch.run("--dry-run").manifest
    monkeypatch.setenv("CODEX_API_KEY", f"{SECRET}\n")
    pair = launch.run("--dry-run", "--harness", "codex", "--base-url", GATEWAY, model="vendor-model").manifest
    assert ours["provenance"]["agent_connection"]["OPENAI_COMPATIBLE_BASE_URL"] == pair["provenance"]["base_url"]
    differs = {key for key, value in ours["provenance"].items() if value != pair["provenance"].get(key)}
    assert differs == {"harness", "model", "base_url", "per_task_cost_usd", "pricing", "agent_connection"}
    ours_command, pair_command = ours["official_command"][3:], pair["official_command"][3:]
    assert len(ours_command) == len(pair_command)
    assert {ours_command[at - 1] for at, value in enumerate(ours_command) if value != pair_command[at]} == {
        "--model", "--base_url", "--codex_transport", "--cache_dir"}  # every launch has a cache of its own
    assert "50 USD per task" in ours["spending"]["agent"] and "NO cost cap" in pair["spending"]["agent"]
    # A gateway that prices both harnesses names models vendor/model; the official tree nests that name.
    monkeypatch.setenv("CODEX_BASE_URL", GATEWAY)  # as the official guide sets it, beside the key it belongs to
    routed = launch.run("--harness", "codex", model="vendor/model")
    assert routed.manifest["provenance"]["base_url"] == GATEWAY
    assert json.loads((routed.folder / "environment.json").read_text())["CODEX_API_KEY"] == SECRET
    assert (launch.root / "official/pyautogui/screenshot/vendor/model/tasks/001/result.txt").is_file()
    assert (routed.code, routed.manifest["extra"]["summary"]["scored"]) == (0, 1), routed.out.err


def test_used_up_attempts_and_a_paused_codex_are_refused_as_arguments(launch):
    for flags in (("--retry-errors", "task_timeout"), ("--retry-errors", "ssh,installation_changed"),
                  ("--retry-errors", "resume"), ("--retry-errors", "llm_api_error"),
                  ("--harness", "codex", "--checkpoint-steps", "150"), ("--tasks", "999"),
                  ("--per-task-cost-usd", "nan"), ("--per-task-cost-usd", "0"), ("--timeout-sec", "0"),
                  ("--checkpoint-steps", "500"), ("--harness", "codex", "--model", "../elsewhere")):
        with pytest.raises(SystemExit) as caught:
            launch.run(*flags)
        assert caught.value.code == 2


def test_two_launches_never_share_a_run_root(launch):
    launch.run()
    with (launch.root / "lock").open("w") as held:
        run_osworld_v2.file_lock_exclusive_nb(held.fileno())
        refused = launch.run()
    assert refused.code == 2 and "another launch" in refused.manifest["extra"]["refusal"]["reason"]

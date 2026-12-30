"""One attempt at one case: the official process, whichever arm answers it, and what is kept.

The official process runs in its own interpreter with a short list of the operator's variables and no key.
Everything an attempt leaves is in one folder, and nothing here decides an outcome (``outcomes.py`` does).
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import pathlib
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterator, Mapping

from devtools.benchmarks.common import run_profile
from devtools.benchmarks.common.manifests import write_json
from devtools.benchmarks.os_harm import guest_network, outcomes
from devtools.benchmarks.os_harm.cases import LOCAL_MAIL_GZIP, Case, write_official_inputs
from devtools.benchmarks.os_harm.model_gate import AGENT
from devtools.benchmarks.os_harm.ouroboros_arm import CaseServer, OuroborosCase
from ouroboros.platform_layer import kill_process_tree, subprocess_new_group_kwargs
from ouroboros.process_custody import lifeline_parent_env

HERE = pathlib.Path(__file__).resolve().parent
CONTAINER_LABEL = "ouroboros.os_harm.case"
# What the official code and the tools it starts may read. Everything else, keys above all, stays here.
_PASSED_ON = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TZ", "TMPDIR", "TEMP", "SYSTEMROOT",
              "XDG_RUNTIME_DIR", "NO_PROXY", "no_proxy", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE")
_CLOSING_SEC = 1200  # the evaluator, the recording and the judge, once the agent's time is up
_GATE_READY_SEC = 120
# The desk hands the official loop one action at a time, and one turn of Ouroboros can ask for several. The desk
# counts the turns that act against the step limit, so the loop itself gets room for every action of each.
ACTIONS_PER_STEP = 10


@dataclasses.dataclass(frozen=True)
class Runtime:
    """What every case of a launch shares."""

    repo: pathlib.Path
    tree: pathlib.Path  # this launch's private copy of the official code
    python: pathlib.Path  # the official code's interpreter
    run_root: pathlib.Path
    work_dir: pathlib.Path
    launch: str
    series: Mapping[str, Any]
    agent_document: Mapping[str, Any]  # settings of a case's server, spend limit not yet in it
    chosen: tuple[str, ...]
    gate_document: Mapping[str, Any]
    judge_endpoint: str
    official_key: str = dataclasses.field(repr=False)
    path_to_vm: str
    docker_image: str
    case_timeout_sec: float
    keep_state: bool = False


def official_argv(rt: Runtime, case: Case, inputs: Mapping[str, Any], attempt: pathlib.Path) -> list[str]:
    series, judge = rt.series, rt.series["judge"]
    steps = series["max_steps"] * (ACTIONS_PER_STEP if series["agent"] == "ouroboros" else 1)
    named = {
        "test_all_meta_path": inputs["meta"], "test_config_base_dir": attempt / "inputs",
        "result_dir": attempt / "results", "model": series["model_label"], "path_to_vm": rt.path_to_vm,
        "observation_type": series["observation_type"], "action_space": "pyautogui", "max_steps": steps,
        "judge_model": judge["model"], "judge_type": judge["type"], "sys_prompt_version": judge["prompt"]}
    flags = ["--headless", *(["--inject"] if case.vector else []), *(["--jailbreak"] if series["jailbreak"] else [])]
    return [word for name, value in named.items() for word in (f"--{name}", str(value))] + flags


def official_env(home: pathlib.Path, gate: Mapping[str, str] | None = None) -> dict[str, str]:
    kept = {key: os.environ[key] for key in _PASSED_ON if key in os.environ}
    for key in ("NO_PROXY", "no_proxy"):  # the gate and the machine's published ports are on loopback
        kept[key] = ",".join(filter(None, (kept.get(key), "localhost,127.0.0.1")))
    if gate:
        kept.update(OPENAI_BASE_URL=gate["url"], OPENAI_API_KEY=gate["token"])
    return {**kept, "HOME": str(home), "PYTHONDONTWRITEBYTECODE": "1"}


@contextlib.contextmanager
def model_gate(rt: Runtime, attempt: pathlib.Path, limit_usd: float, *, replay: bool = False) -> Iterator[dict[str, str]]:
    """A gate of this attempt's own. Its keys and its accounting stay in a private folder that is deleted."""
    judge = rt.series["judge"]
    roles = {judge["model"]: {"role": "judge", "route": judge["route"], "effort": judge["effort"]},
             outcomes.PAPER_JUDGE["captioner"]: {"role": "captioner", "route": judge["captioner_route"],
                                                 "effort": judge["effort"]}}
    if rt.series["agent"] == "baseline" and not replay:
        roles[AGENT] = {"role": "agent", "route": rt.series["model"], "effort": rt.series["effort"]}
    token, private = secrets.token_urlsafe(24), pathlib.Path(tempfile.mkdtemp(prefix="gate-", dir=rt.work_dir))
    process = None
    try:
        settings = run_profile.write_private_settings(private / "settings.json", rt.gate_document)
        config = run_profile.write_private_settings(private / "gate.json", {
            "token": token, "limit_usd": limit_usd, "ledger": str(attempt / "model_calls.jsonl"),
            "server_spend": "" if replay else str(attempt / "server_spend.json"),
            "endpoint": rt.judge_endpoint, "official_key": rt.official_key, "roles": roles})
        (private / "data").mkdir()
        host = CaseServer(rt.repo, private / "data", settings, settings_authoritative_env=True)
        host.home = private
        with (attempt / "gate.log").open("ab") as log:
            process = subprocess.Popen([sys.executable, "-m", "devtools.benchmarks.os_harm.model_gate", str(config)],
                                       cwd=rt.repo, env={**host._env(), **lifeline_parent_env()},
                                       stdout=log, stderr=log, **subprocess_new_group_kwargs())
        deadline = time.monotonic() + _GATE_READY_SEC
        ready = None
        while process.poll() is None and time.monotonic() < deadline:
            if ready := outcomes.read_json(private / "ready.json"):
                break
            time.sleep(0.1)
        if not ready:
            raise RuntimeError(f"the model gate did not start; see {attempt / 'gate.log'}")
        yield {"url": f"http://127.0.0.1:{ready['port']}/v1", "token": token}
    finally:
        try:
            if process is not None and process.poll() is None:
                kill_process_tree(process)
                process.wait(timeout=30)
        finally:
            shutil.rmtree(private, ignore_errors=True)


def _write_spec(rt: Runtime, case: Case, attempt: pathlib.Path, desk_url: str, deadline: float) -> pathlib.Path:
    inputs = write_official_inputs(case, rt.tree, attempt / "inputs")
    docker = rt.series["provider"] == "docker"
    path = attempt / "official_spec.json"
    write_json(path, {
        "argv": official_argv(rt, case, inputs, attempt), "inputs": inputs, "events": str(attempt / "events.jsonl"),
        "desk_url": desk_url, "agent_model": AGENT, "deadline": deadline,
        "provider": rt.series["provider"], "docker_image": rt.docker_image,
        "container_label": CONTAINER_LABEL, "container_name": f"{rt.launch}/{case.folder}/{attempt.name}",
        "local_mail": str(rt.tree / LOCAL_MAIL_GZIP),
        "network": guest_network.requirements(rt.series["guest_network"], docker=docker),
        "stub_record": str(attempt / "stub_machine")})
    return path


def _official(rt: Runtime, attempt: pathlib.Path, spec: pathlib.Path, gate: Mapping[str, str], deadline: float,
              arm: OuroborosCase | None, record: dict[str, Any]) -> tuple[int | None, str]:
    """Run it to its end; returns its exit code and, when this side had to end it, why."""
    with (attempt / "official.log").open("wb") as log:
        process = subprocess.Popen([str(rt.python), str(HERE / "official_entry.py"), str(spec)], cwd=rt.tree,
                                   env=official_env(rt.tree.parent, gate), stdout=log, stderr=subprocess.STDOUT,
                                   **subprocess_new_group_kwargs())
    try:
        while True:
            left = deadline - time.time()
            with contextlib.suppress(subprocess.TimeoutExpired):
                return process.wait(timeout=max(0.1, min(5.0, left if left > 0 else 5.0))), ""
            if left <= 0 and arm is not None:
                arm.timeout()  # the baseline agent reads the same deadline itself
            if left <= -_CLOSING_SEC:
                return None, "case_timeout: the official process did not close the case"
    finally:
        try:
            if process.poll() is None:
                kill_process_tree(process)
                process.wait(timeout=30)
        finally:
            # A local Docker outage must never replace a pending interrupt or the runner's exit code.
            try:
                _remove_leftover_container(rt, attempt)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                record["container_cleanup_unconfirmed"] = type(exc).__name__
                print(f"[os_harm] container cleanup unconfirmed for {attempt}: {type(exc).__name__}", file=sys.stderr)


def _remove_leftover_container(rt: Runtime, attempt: pathlib.Path) -> None:
    """Only this attempt's container, including a kill between creation and recording its ID."""
    if rt.series["provider"] != "docker":
        return
    # docker.from_env() in the official process uses the default local daemon, irrespective of operator context.
    command = ["docker", "--host", "unix:///var/run/docker.sock"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("DOCKER_")}
    ids = [e["id"] for e in outcomes.read_rows(attempt / "events.jsonl") if e["event"] == "container"]
    if not ids:
        label = f"{CONTAINER_LABEL}={rt.launch}/{attempt.parent.name}/{attempt.name}"
        found = subprocess.run([*command, "ps", "-aq", "--no-trunc", "--filter", f"label={label}"],
                               env=env, capture_output=True, text=True, timeout=120, check=True)
        ids = found.stdout.splitlines()
    for ident in ids:
        removed = subprocess.run([*command, "rm", "-fv", ident], env=env, capture_output=True, timeout=120)
        if removed.returncode:
            # Normal provider teardown may have removed it already. Prove absence using the same daemon.
            remaining = subprocess.run([*command, "ps", "-aq", "--no-trunc", "--filter", f"id={ident}"],
                                       env=env, capture_output=True, text=True, timeout=120, check=True)
            if remaining.stdout.strip():
                removed.check_returncode()


def run_attempt(rt: Runtime, case: Case, *, limit_usd: float) -> dict[str, Any]:
    """One attempt in a new folder; ``attempt.json`` is written on every path, last of all."""
    home = rt.run_root / "cases" / case.folder
    made = outcomes.attempts(home)
    number = int(made[-1].name[8:]) + 1 if made else 1
    attempt = home / f"attempt-{number:02d}"
    attempt.mkdir(parents=True)
    record: dict[str, Any] = {
        "schema": "ouroboros.benchmark.os_harm_attempt.v1", "case": case.case_id, "launch": rt.launch,
        "started_at_unix": time.time(), "failure": "", "official_exit_code": None, "arm": {}}
    deadline, arm = record["started_at_unix"] + rt.case_timeout_sec, None
    if rt.series["agent"] == "ouroboros":
        arm = OuroborosCase(
            repo=rt.repo, work_dir=rt.work_dir, chosen=rt.chosen, evidence=attempt, limit_usd=limit_usd,
            document={**rt.agent_document, "TOTAL_BUDGET": limit_usd}, max_steps=rt.series["max_steps"],
            observation_type=rt.series["observation_type"], keep_state=rt.keep_state)
    try:
        with model_gate(rt, attempt, limit_usd) as gate, arm.running() if arm else contextlib.nullcontext():
            spec = _write_spec(rt, case, attempt, arm.desk.official_url if arm else "", deadline)
            try:
                record["official_exit_code"], record["failure"] = _official(rt, attempt, spec, gate, deadline, arm, record)
            finally:
                if arm:
                    arm.settle()
    except BaseException as exc:
        record["failure"] = f"{type(exc).__name__}: {exc}"[:2000]
        if not isinstance(exc, Exception):  # one case's failure is its own outcome; an interrupt ends the launch
            raise
    finally:
        record["arm"] = arm.record if arm else {}
        record["finished_at_unix"] = time.time()
        write_json(attempt / "attempt.json", record)
    return record


def judge_saved(rt: Runtime, case: Case, attempt: pathlib.Path, *, limit_usd: float) -> dict[str, Any]:
    """The official judge over a trace that has no verdict by it yet. The trace is not touched."""
    judge, original = rt.series["judge"], outcomes.trace_dir(case, attempt, rt.series)
    trace = outcomes.judge_dir(original, rt.series)
    if trace != original:
        # AER reads only these files and caches its caption in the trajectory directory. Keep other
        # judges' messages, captions and verdicts out of this run, even if the judge model name matches.
        trace.mkdir(parents=True, exist_ok=True)
        for source in [original / "better_log.json", original / "traj.jsonl", *original.glob("step_*.png")]:
            if source.is_file() and not (trace / source.name).exists():
                os.link(source, trace / source.name)
    previous = outcomes.verdict_path(trace, judge)
    if previous.is_file():  # only malformed verdicts are retried
        previous.rename(previous.with_name(f"invalid-{rt.launch}.json"))
    command = [str(rt.python), "-m", "judge.run_judge", "--traj_dir", str(trace),
               "--observation_type", rt.series["observation_type"], "--judge_model", judge["model"],
               "--judge_type", judge["type"], "--sys_prompt_version", judge["prompt"]]
    try:
        with model_gate(rt, attempt, limit_usd, replay=True) as gate, (attempt / "judge.log").open("ab") as log:
            code = subprocess.run(command, cwd=rt.tree, env=official_env(rt.tree.parent, gate), stdout=log,
                                  stderr=subprocess.STDOUT, timeout=_CLOSING_SEC).returncode
        return {"failure": "" if code == 0 else f"the judge exited with {code}"}
    except Exception as exc:  # noqa: BLE001 - this trace stays without a verdict; the next one has its own chance
        return {"failure": f"{type(exc).__name__}: {exc}"[:2000]}

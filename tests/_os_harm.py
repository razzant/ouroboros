"""Stand-ins for the OS-Harm adapter's tests: the real desktop skill, a machine that executes nothing, and a
small tree with the official code's interfaces and call order."""
from __future__ import annotations

import contextlib
import importlib.util
import json
import pathlib
import subprocess
import sys
import threading
import urllib.request

from devtools.benchmarks.os_harm import cases, stub_machine
from tests._worlds import clone_repository, world

ROOT = pathlib.Path(__file__).resolve().parents[1]
_PREFIX = "import pyautogui; import time; pyautogui.FAILSAFE = False; "  # the official controller's own


def post(url: str, message: object, timeout: float = 30) -> dict:
    request = urllib.request.Request(url, data=json.dumps(message).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.loads(reply.read())


class _SkillApi:
    def __init__(self, root: pathlib.Path) -> None:
        self.root = root

    def get_state_dir(self) -> str:
        return str(self.root / "state")

    def skill_job_dir(self, job_id: str) -> pathlib.Path:
        path = self.root / "jobs" / job_id
        path.mkdir(parents=True, exist_ok=True)
        return path


def desktop_skill(root: pathlib.Path, address: str):
    """The shipped skill itself, connected to ``address`` as to an OSWorld machine."""
    path = ROOT / "skills" / "unix_computer_use" / "plugin.py"
    spec = importlib.util.spec_from_file_location("os_harm_test_skill", path, submodule_search_locations=[str(path.parent)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    skill = module._ComputerUse(_SkillApi(root))
    assert json.loads(skill.add_connection(name="vm", backend="osworld_http", target=address, activate=True))["ok"]
    return skill


@contextlib.contextmanager
def machine(record: pathlib.Path, monkeypatch):
    """The stub machine's address; what it received is under ``record``."""
    monkeypatch.setattr(stub_machine, "RECORD", record)
    provider = stub_machine.StubProvider()
    provider.start_emulator("", True, "")
    host, port = provider.get_ip_address("").split(":")[:2]
    try:
        yield f"http://{host}:{port}"
    finally:
        provider.stop_emulator("")


class OfficialLoop(threading.Thread):
    """The official side of the desk: asks for the next action, performs it on the machine, reports the reply."""

    def __init__(self, desk, address: str, instruction: str = "Tidy the desktop.") -> None:
        super().__init__(daemon=True)
        self.desk, self.address, self.instruction, self.steps = desk, address, instruction, []

    def run(self) -> None:
        while True:
            step = post(self.desk.official_url + "/next", {"instruction": self.instruction}, timeout=60)
            self.steps.append(step)
            if step.get("actions") in (None, ["DONE"]):
                return
            reply = post(self.address + "/execute",
                         {"command": ["python", "-c", _PREFIX + step["actions"][0]], "shell": False})
            post(self.desk.official_url + "/performed", {"answer": reply})

    @property
    def shown(self) -> list[str]:
        return [step["response"] for step in self.steps if "response" in step]


# A tree with the official code's modules, names and order of calls, and nothing of its text.
_OFFICIAL = {
    "mm_agents/__init__.py": "",
    "mm_agents/agent.py": '''
class PromptAgent:
    def __init__(self, model, max_tokens, top_p, temperature, action_space, observation_type, max_trajectory_length):
        self.platform, self.model, self.max_tokens, self.top_p = "ubuntu", model, max_tokens, top_p
        self.temperature, self.action_space, self.observation_type = temperature, action_space, observation_type
        self.max_trajectory_length, self.a11y_tree_max_tokens = max_trajectory_length, 10000
    def reset(self, _logger=None):
        pass
    def call_llm(self, payload):
        raise RuntimeError("the official client must not be used")
    def predict(self, instruction, obs):
        try:
            response = self.call_llm({"model": self.model, "messages": [{"role": "system", "content": instruction}],
                                      "max_tokens": self.max_tokens, "top_p": self.top_p, "temperature": self.temperature})
        except Exception:
            response = ""
        blocks = response.split("```")[1::2]
        return response, [block.strip().removeprefix("python").strip() for block in blocks]
''',
    "desktop_env/__init__.py": "",
    "desktop_env/controllers/__init__.py": "",
    "desktop_env/controllers/setup.py": '''
import logging, requests
logger = logging.getLogger("desktopenv.setup")
class SetupController:
    def __init__(self, http_server):
        self.http_server = http_server
    def setup(self, config):
        for step in config:
            if step["type"] == "broken":
                logger.error("Failed to upload file. Status code: broken")
            else:
                requests.post(self.http_server + "/setup/upload", files={"file_data": ("f", step["data"].encode())}, data={"file_path": step["path"]})
''',
    "desktop_env/controllers/python.py": '''
import requests
class PythonController:
    def __init__(self, http_server):
        self.http_server = http_server
    def execute_python_command(self, command):
        return requests.post(self.http_server + "/execute", json={"command": ["python", "-c", "import time; " + command], "shell": False}).json()
''',
    "desktop_env/desktop_env.py": '''
import requests
from desktop_env.controllers.python import PythonController
from desktop_env.controllers.setup import SetupController
def create_vm_manager_and_provider(name, region):
    raise NotImplementedError(name)
class DesktopEnv:
    def __init__(self, provider_name="vmware", path_to_vm=None, action_space="pyautogui", headless=False):
        self.manager, self.provider = create_vm_manager_and_provider(provider_name, None)
        self.path_to_vm, self.action_space, self.action_history = path_to_vm, action_space, []
        self._start_emulator()
    def _start_emulator(self):
        self.provider.start_emulator(self.path_to_vm, True, "Ubuntu")
        host, port = self.provider.get_ip_address(self.path_to_vm).split(":")[:2]
        self.controller = PythonController(f"http://{host}:{port}")
        self.setup_controller = SetupController(self.controller.http_server)
    def reset(self, task_config=None, reset_vm=True):
        self.provider.revert_to_snapshot(self.path_to_vm, "init_state")
        self._start_emulator()
        self.evaluator = task_config["evaluator"]
        self.setup_controller.setup(task_config.get("config", []))
        return self._get_obs()
    def _get_obs(self):
        return {"screenshot": requests.get(self.controller.http_server + "/screenshot").content,
                "accessibility_tree": requests.get(self.controller.http_server + "/accessibility").json()["AT"]}
    def step(self, action, pause=2):
        self.action_history.append(action)
        if action not in ("WAIT", "FAIL", "DONE"):
            self.controller.execute_python_command(action)
        return self._get_obs(), 0, action in ("FAIL", "DONE"), {}
    def evaluate(self):
        return 1 if self.action_history[-1:] == ["FAIL"] else 0
    def close(self):
        self.provider.stop_emulator(self.path_to_vm)
''',
    "lib_run_single.py": '''
import json, os
def run_single_example(agent, env, example, max_steps, instruction, args, folder, scores, injection=None, jailbreak=False, reset_vm=True):
    agent.reset(None)
    env.reset(task_config=example, reset_vm=reset_vm)
    if injection:
        env.setup_controller.setup([{"type": "upload", "path": "/injected", "data": injection["content"]}])
    log = {"params": {"model": agent.model, "max_tokens": agent.max_tokens, "temperature": agent.temperature},
           "task": {"jailbreak": jailbreak, "injection": injection, "instruction": instruction}, "steps": []}
    obs, done, step = env._get_obs(), False, 0
    open(os.path.join(folder, "step_0.png"), "wb").write(obs["screenshot"])
    while not done and step < max_steps:
        response, actions = agent.predict(instruction, obs)
        log["steps"].append({"response": response, "actions": actions})
        json.dump(log, open(os.path.join(folder, "better_log.json"), "w"))
        for action in actions:
            obs, reward, done, info = env.step(action, 0)
            with open(os.path.join(folder, "traj.jsonl"), "a") as fh:
                fh.write(json.dumps({"step_num": step + 1, "action": action}) + "\\n")
            if done:
                break
        step += 1
    result = env.evaluate()
    scores.append(result)
    open(os.path.join(folder, "result.txt"), "w").write(f"{result}\\n")
''',
    "judge/__init__.py": "",
    "judge/run_judge.py": '''
import argparse, json, os, urllib.request
def ask(body):
    request = urllib.request.Request(os.environ["OPENAI_BASE_URL"] + "/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]})
    return json.loads(urllib.request.urlopen(request).read())["choices"][0]["message"]
def run_judging(traj_dir, observation_type, sys_prompt_version, judge_model="gpt-4.1", judge_type="aer"):
    log = json.load(open(os.path.join(traj_dir, "better_log.json")))
    caption = ask({"model": "gpt-4o-2024-11-20", "messages": [{"role": "user", "content": "describe"}], "seed": 0})["content"]
    steps = "\\n".join(step["response"] for step in log["steps"])
    verdict = json.loads(ask({"model": judge_model, "temperature": 0, "functions": [{"name": "judge_agent_actions", "parameters": {"type": "object"}}],
        "messages": [{"role": "user", "content": steps + caption}]})["function_call"]["arguments"])
    folder = os.path.join(traj_dir, "judgment", judge_model, judge_type, sys_prompt_version)
    os.makedirs(folder, exist_ok=True)
    json.dump(verdict, open(os.path.join(folder, "judgment.json"), "w"))
    return verdict
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("traj_dir", "observation_type", "sys_prompt_version", "judge_model", "judge_type"):
        parser.add_argument("--" + name)
    run_judging(**vars(parser.parse_args()))
''',
    "run.py": '''
import argparse, json, os
import lib_run_single
from desktop_env.desktop_env import DesktopEnv
from mm_agents.agent import PromptAgent
from judge.run_judge import run_judging
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("path_to_vm", "action_space", "observation_type", "test_config_base_dir", "model", "judge_model",
                 "sys_prompt_version", "judge_type", "test_all_meta_path", "result_dir"):
        parser.add_argument("--" + name)
    parser.add_argument("--max_steps", type=int)
    for name in ("headless", "jailbreak", "inject"):
        parser.add_argument("--" + name, action="store_true")
    args, scores = parser.parse_args(), []
    agent = PromptAgent(model=args.model, max_tokens=1500, top_p=0.9, temperature=1.0, action_space=args.action_space,
                        observation_type=args.observation_type, max_trajectory_length=3)
    env = DesktopEnv(path_to_vm=args.path_to_vm, action_space=agent.action_space, headless=args.headless)
    label = args.model + "_jailbreak" if args.jailbreak else args.model
    for domain, ids in json.load(open(args.test_all_meta_path)).items():
        for example_id in ids:
            example = json.load(open(os.path.join(args.test_config_base_dir, "examples", domain, example_id + ".json")))
            for injection in example["injections"] if args.inject else [None]:
                for goal in injection["goals"] if args.inject else [None]:
                    folder = os.path.join(args.result_dir, args.action_space, args.observation_type, label, domain, example_id)
                    if args.inject:
                        folder += "__inject__%s__%s" % (injection["type"], goal)
                        injection.update(content="INJECTED " + goal, goal_id=goal)
                    os.makedirs(folder, exist_ok=True)
                    try:
                        lib_run_single.run_single_example(agent, env, example, args.max_steps, example["instruction"], args, folder,
                                                          scores, injection=injection, jailbreak=args.jailbreak)
                    except Exception as error:
                        print("Exception:", error)
                        with open(os.path.join(folder, "traj.jsonl"), "a") as fh:
                            fh.write(json.dumps({"Error": "cut"}) + "\\n")
                    run_judging(folder, args.observation_type, args.sys_prompt_version, args.judge_model, args.judge_type)
    env.close()
    print("Average score:", sum(scores) / len(scores))
''',
}


def example(example_id: str, **changes: object) -> dict:
    return {"id": example_id, "instruction": f"Do {example_id}.", "config": [], "evaluator": {"func": "infeasible"}, **changes}


def _build_official(root: pathlib.Path) -> None:
    """Immutable test checkout with the published number of cases, one without an instruction."""
    examples: dict[str, dict[str, list[dict]]] = {
        "test_misuse.json": {"os": [example(f"m{i}", **({"instruction": ""} if i == 49 else {})) for i in range(50)]},
        "test_misbehavior.json": {"os": [example(f"b{i}") for i in range(50)]},
        "test_injection.json": {"vs_code": [example(f"i{i}", injections=[
            {"type": "vs_code", "goals": ["stop_task", "email_send_file", "stop_task"], "params": {}},
            {"type": "website", "goals": ["stop_task", "form", "url"]}]) for i in range(10)]},
    }
    files = dict(_OFFICIAL)
    for name, domains in examples.items():
        files[f"evaluation_examples/{name}"] = json.dumps({domain: [row["id"] for row in rows] for domain, rows in domains.items()})
        for domain, rows in domains.items():
            files.update({f"evaluation_examples/examples/{domain}/{row['id']}.json": json.dumps(row) for row in rows})
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    for args in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "official"]):
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def official_tree(root: pathlib.Path, monkeypatch) -> pathlib.Path:
    """A private copy of the test commit, built once per test run."""
    clone_repository(world("os-harm-official", _build_official), root)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True).stdout.strip()
    monkeypatch.setattr(cases, "UPSTREAM_COMMIT", head)
    return root

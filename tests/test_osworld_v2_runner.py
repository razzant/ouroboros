"""OSWorld 2.1 host integration with the official Codex runner and its two hybrid agents."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import logging
import os
import pathlib
import queue
import signal
import sys
import tarfile
import threading
import time
import traceback
import types

import pytest

from devtools.benchmarks.osworld import run_osworld_v2, v2_profile, v2_results
from devtools.benchmarks.osworld.v2_official import ouroboros_agent

SECRET = "sk-a-key-nobody-may-read"


@pytest.fixture
def runner(monkeypatch):
    ran = []

    class DesktopEnv:
        def __init__(self, *, cache_dir):
            self._revert_to_snapshot()

        def close(self):
            boto3.client("ec2", region_name="x").terminate_instances(InstanceIds=[self.path_to_vm])

        def _revert_to_snapshot(self):  # as the official AWS manager and provider order one
            self.path_to_vm = boto3.client("ec2", region_name="x").run_instances(ImageId="ami")["Instances"][0]["InstanceId"]

        def evaluate(self):
            return self.check()

        def _set_task_info(self, task):
            self.cache_dir = pathlib.Path(self.cache_dir_base) / task["id"]
            self.cache_dir.mkdir(parents=True)

    modules = {name: types.ModuleType(name) for name in (
        "dotenv", "lib_run_single", "desktop_env", "desktop_env.evaluators", "desktop_env.evaluators.model_client",
        "desktop_env.user_simulator", "desktop_env.providers", "desktop_env.providers.aws",
        "desktop_env.providers.aws.proxy_pool", "hybrid_agents", "hybrid_agents.muse_code", "hybrid_agents.muse_code.transport",
        "hybrid_agents.muse_code.user_simulator", "scripts", "scripts.python", "scripts.python.run_multienv_codex", "boto3")}
    boto3 = modules["boto3"]
    boto3.client = lambda service, **_options: types.SimpleNamespace(
        run_instances=lambda **_order: ran.append("VM") or {"Instances": [{"InstanceId": f"i-{ran.count('VM')}"}]},
        terminate_instances=lambda *, InstanceIds: ran.append(("ended", *InstanceIds)))
    proxies = types.SimpleNamespace(test_all_proxies=lambda: 1, proxies=[
        types.SimpleNamespace(username="user", password=password) for password in ("proxy-password", None)])
    modules["dotenv"].load_dotenv = lambda: ran.append("read .env")
    modules["lib_run_single"]._get_task_phases = lambda task: task.get("phases")
    modules["lib_run_single"]._task_allows_intermediate_eval = lambda task: task.get("intermediate_eval_safe", True)
    modules["lib_run_single"]._parse_checkpoint_steps = lambda args, max_steps: [
        int(step) for step in args.checkpoint_steps.split(",") if args.checkpoint_eval_mode == "inline" and int(step) < max_steps]
    modules["desktop_env.providers.aws.proxy_pool"].get_global_proxy_pool = lambda: proxies
    answers = {"judge": "YES", "user simulator": "I am here."}
    model_client = modules["desktop_env.evaluators"].model_client = modules["desktop_env.evaluators.model_client"]
    model_client.generate_text = lambda _prompt: answers["judge"]
    model_client.create_backend = lambda config: types.SimpleNamespace(
        generate=lambda prompt, images, *, system=None: ran.append((prompt, images, system)) or "YES", chat=lambda messages: ran.append(messages) or "ok",
        _client=config or types.SimpleNamespace(_client=types.SimpleNamespace(follow_redirects=True)))
    modules["desktop_env.user_simulator"].create_user_simulator = lambda config: types.SimpleNamespace(
        respond=lambda _question: answers["user simulator"] if config == {"type": "llm"} else "")
    modules["hybrid_agents"].muse_code = modules["hybrid_agents.muse_code"]
    modules["hybrid_agents.muse_code.transport"].SshConfig = types.SimpleNamespace
    modules["hybrid_agents.muse_code.transport"].ssh_connection = lambda _ssh: contextlib.nullcontext()
    modules["hybrid_agents.muse_code.user_simulator"].UserSimulatorBridge = object
    official = modules["scripts.python.run_multienv_codex"]
    official.DesktopEnv = DesktopEnv
    official._write_error = lambda folder, _domain, _task, error: (pathlib.Path(folder) / "error.json").write_text(json.dumps({
        "error_kind": "unexpected", "message": str(error), "detail": getattr(error, "detail", None),
        "traceback": "".join(traceback.format_exception(error)), "score": 1.0000000000000002}))
    official.log_task_error = lambda _example, message, *_where: ran.append(message)

    def shutdown(signum, _frame):
        raise SystemExit(128 + signum)
    official._shutdown = shutdown
    official.run_env_tasks = lambda work: work()
    official.processes = []
    official.lib_run_single_oneshot = types.SimpleNamespace(_get_task_phases=lambda task: task["phases"])
    modules["scripts.python"].run_multienv_codex = official
    official.config = lambda flags: types.SimpleNamespace(enable_proxy="--enable_proxy" in flags)
    official._codex_endpoint = lambda env, args: contextlib.nullcontext("http://127.0.0.1:1")
    official._new_agent = lambda args, address: types.SimpleNamespace(
        predict=lambda instruction, obs=None: (address, instruction), result_dir="")
    official.main = lambda flags: ran.append(flags)
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(sys.modules, "ouroboros_agent", ouroboros_agent)
    monkeypatch.setattr(sys, "path", list(sys.path))
    path = run_osworld_v2.RUNNER
    spec = importlib.util.spec_from_file_location("run_multienv_ouroboros", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.multiprocessing, "set_start_method", lambda *_a, **_k: None)
    return types.SimpleNamespace(module=module, official=official, ran=ran, proxies=proxies, dotenv=modules["dotenv"], answers=answers,
                                 boto3=boto3)


def test_both_harnesses_run_the_official_main_and_hear_the_same_task_date(runner, tmp_path, monkeypatch):
    (tmp_path / "plan.json").write_text(json.dumps({"harness": "codex", "install": "/vm", "secret_names": ["CODEX_API_KEY"], "redact_names": ["CODEX_API_KEY"]}))
    monkeypatch.setenv("CODEX_API_KEY", SECRET)
    monkeypatch.setattr(runner.module, "verified_image", lambda guest, plan: runner.ran.append("image"))
    monkeypatch.setattr(sys, "argv", ["runner", str(tmp_path / "plan.json"), "--no-enable_proxy"])
    runner.module.main()
    assert runner.ran == [["--no-enable_proxy"]] and runner.dotenv.load_dotenv() is False
    args = types.SimpleNamespace(ssh_user="user", ssh_private_key="k", ssh_connect_timeout=1)
    # As in the official worker: the endpoint is open while the agent works and while its task is evaluated.
    judged = tmp_path / "001/model_eval_file_log/check.json"
    with runner.official._codex_endpoint(types.SimpleNamespace(vm_ip="10.0.0.9"), args) as reached:
        agent = runner.official._new_agent(args, reached)
        agent.result_dir = str(tmp_path / "001")
        assert runner.ran[-1] == "image" and reached.ssh.host == "10.0.0.9"
        assert agent.predict("Book it.", obs=None) == ("http://127.0.0.1:1", "Book it.")
        agent.task_current_date = "2026-03-01"
        assert agent.predict("Book it.")[1].startswith("The task's simulated current date is 2026-03-01.")
        assert agent.predict("Book it.")[1].endswith("Book it.")
        judged.parent.mkdir(parents=True)
        judged.write_text(json.dumps({"prompt": f"The delivered .env holds {SECRET}"}))
    assert json.loads(judged.read_text())["prompt"] == "The delivered .env holds ***REDACTED***"


def test_the_runner_starts_no_vm_behind_a_dead_proxy_or_without_a_judge(runner, tmp_path, monkeypatch):
    """Both would cost points without an error: a page that did not load, a check that could not be judged."""
    (tmp_path / "plan.json").write_text(json.dumps({"harness": "codex", "secret_names": [], "redact_names": []}))
    monkeypatch.setattr(sys, "argv", ["runner", str(tmp_path / "plan.json"), "--enable_proxy"])
    with pytest.raises(SystemExit, match="not every proxy"):  # official setup would hand the dead one to some task
        runner.module.main()
    runner.proxies.test_all_proxies = lambda: 2
    for role in ("judge", "user simulator"):
        answer, runner.answers[role] = runner.answers[role], " "
        with pytest.raises(SystemExit, match=f"the {role} gives an empty answer"):
            runner.module.main()
        del runner.answers[role]
        with pytest.raises(SystemExit, match=f"the {role} does not answer"):
            runner.module.main()
        runner.answers[role] = answer
    assert runner.ran == []
    runner.module.main()
    assert runner.ran == [["--enable_proxy"]]


@pytest.mark.parametrize("password", ["proxy-password", "493817205561", 493817205561, "user", "assistant", "server_unreachable"])
def test_the_proxy_password_stays_out_of_every_text_and_no_word_like_it_changes(runner, tmp_path, monkeypatch, capfd, password):
    """It can be any word, and official code writes it in one form."""
    runner.proxies.proxies = [types.SimpleNamespace(username=name, password=password) for name in ("user", "other", None)]
    log = logging.Logger("desktopenv.setup")
    (tmp_path / "plan.json").write_text(json.dumps({"harness": "codex", "install": "/vm", "secret_names": [], "redact_names": []}))
    monkeypatch.setattr(sys, "argv", ["runner", str(tmp_path / "plan.json"), "--enable_proxy"])
    monkeypatch.setattr(runner.module, "verified_image", lambda guest, plan: None)
    runner.proxies.test_all_proxies = lambda: 3
    args = types.SimpleNamespace(ssh_user="user", ssh_private_key="k", ssh_connect_timeout=1)

    def record(login):
        return {"role": "assistant", "kind": "server_unreachable", "content": f"The user of the assistant has http_proxy=http://{login}host:1"}

    def task(_flags):
        sys.modules["desktop_env.evaluators.model_client"].create_backend(None).chat([record(f"user:{password}@")])
        with runner.official._codex_endpoint(types.SimpleNamespace(vm_ip="10.0.0.9"), args) as reached:
            runner.official._new_agent(args, reached).result_dir = str(tmp_path)
            for name in ("conversation.jsonl", "run.json"):
                (tmp_path / name).write_text(json.dumps(record(f"user:{password}@")))
    runner.official.main = task
    runner.module.main()
    assert [runner.ran[-1][0], *(json.loads((tmp_path / name).read_text()) for name in ("conversation.jsonl", "run.json"))] == [
        record("***REDACTED***")] * 3

    def setup(_flags):  # as desktop_env/controllers/setup.py writes a command that worked and one that did not
        log.addHandler(logging.StreamHandler(sys.stdout))
        log.info("two accounts with one password, and none: %s", " ".join(f"{name}:{password}@host" for name in ("other", None)))
        log.info("Command executed successfully: %s -> %s", f"echo 'Upstream http user:{password}@host:1'", "{}")
        log.error("Failed to launch application. Status code: %s", f"Command 'echo user:{password}@host' timed out")
        raise OSError(f"lost http://user:{password}@host")  # and an error nobody expected
    runner.official.main = setup
    with pytest.raises(SystemExit) as ended:
        runner.module.main()
    out, err = capfd.readouterr()
    assert ended.value.code == 1 and out.count("***REDACTED***host") == 4 and "OSError: lost http://***REDACTED***host" in err
    assert f":{password}@" not in out + err


@pytest.fixture
def wired(runner, tmp_path, monkeypatch):
    """The official module as ``main`` leaves it for the workers, with the measured model's key and the judge's to be kept out."""
    (tmp_path / "plan.json").write_text(json.dumps({"harness": "codex", "install": "/vm", "secret_names": ["CODEX_API_KEY"],
                                                    "redact_names": ["CODEX_API_KEY", "JUDGE"]}))
    monkeypatch.setenv("CODEX_API_KEY", SECRET)
    monkeypatch.setenv("JUDGE", "warehouse")  # a placeholder that a local gateway accepts; no VM ever holds it
    monkeypatch.setattr(sys, "argv", ["runner", str(tmp_path / "plan.json"), "--no-enable_proxy"])
    runner.module.main()
    runner.ran.clear()
    return runner


def test_every_door_out_of_the_worker_takes_the_keys_out_and_leaves_the_numbers(wired, tmp_path):
    """An agent can print the key its commands inherit; official code writes that down as a trace, an error, a line of its
    summary and a judge's prompt."""
    class Failure(RuntimeError):
        detail = {"stream": [f"env shows {SECRET}"]}

    def predict(instruction, obs=None):
        if instruction == "answer":
            return f"the key is {SECRET}", ["DONE"]
        try:
            raise ValueError(SECRET)
        except ValueError as cause:
            raise Failure(f"refused {SECRET}") from cause
    task = tmp_path / "001"
    (task / "ouroboros/1").mkdir(parents=True)
    agent = wired.module.attempt_of(types.SimpleNamespace(predict=predict, result_dir=str(task)), [SECRET])
    assert agent.predict("answer") == ("the key is ***REDACTED***", ["DONE"])
    with pytest.raises(Failure) as caught:
        agent.predict("fail")
    wired.official._write_error(str(task), "tasks", "001", caught.value)
    wired.official.log_task_error({"id": "001"}, str(caught.value), str(task), None)
    judge = sys.modules["desktop_env.evaluators.model_client"].create_backend(None)
    assert judge.generate(f"The warehouse file holds {SECRET}", ["1.png"], system="You judge.") == "YES"
    assert judge.chat([{"role": "user", "content": f"Is it {SECRET}?"}]) == "ok"
    assert wired.ran == ["refused ***REDACTED***", ("The warehouse file holds ***REDACTED***", ["1.png"], "You judge."),
                         [{"role": "user", "content": "Is it ***REDACTED***?"}]]
    report = json.loads((task / "error.json").read_text())
    assert report["score"] == 1.0000000000000002 and report["message"] == "refused ***REDACTED***"

    (task / "codex_trace.jsonl").write_text(f'{{"output": "{SECRET}", "at": 1.0000000000000002}}\n{{"cut off": "{SECRET}')
    (task / "result.json").write_text(json.dumps({"score": 0.30000000000000004, "answer": SECRET}))
    (task / "result.txt").write_text("1.0000000000000002\n")
    (task / "eval.log").write_text(f"it said {SECRET}")
    (task / "ouroboros/error.json").write_text(json.dumps({"stderr": SECRET}))  # only the task's own is cleaned by its writer
    with tarfile.open(task / "ouroboros/1/logs.tar.gz", "w:gz") as packed:
        for name, text in (("server.log", f"env: {SECRET}"), ("data/logs/tools.jsonl", json.dumps({"cost": 0.30000000000000004, "result": SECRET}))):
            member = tarfile.TarInfo(name)
            member.size = len(text)
            packed.addfile(member, io.BytesIO(text.encode()))
    (task / "ouroboros/2").mkdir()
    (task / "ouroboros/2/logs.tar.gz").write_bytes((task / "ouroboros/1/logs.tar.gz").read_bytes()[:40])  # a transfer that was cut
    wired.module.scrub(str(task), [SECRET, "000000"])
    assert SECRET not in "".join(path.read_text() for path in task.rglob("*.*") if path.suffix != ".gz")
    assert (task / "result.txt").read_text() == "1.0000000000000002\n"
    with tarfile.open(task / "ouroboros/1/logs.tar.gz") as cleaned:
        lines = {member.name: cleaned.extractfile(member).read().decode() for member in cleaned}
    assert lines["server.log"] == "env: ***REDACTED***" and json.loads(lines["data/logs/tools.jsonl"])["cost"] == 0.30000000000000004
    assert SECRET not in str(lines) and not (task / "ouroboros/2/logs.tar.gz").exists(), "an archive nobody can read is not kept"
    assert json.loads((task / "result.json").read_text()) == {"score": 0.30000000000000004, "answer": "***REDACTED***"}
    assert json.loads((task / "codex_trace.jsonl").read_text().splitlines()[0])["at"] == 1.0000000000000002


def test_a_redirect_carries_no_key_to_another_host(wired):
    """The clients of the pinned release keep their HTTPX client in two places: OpenAI's and Anthropic's, and Google's."""
    for shape in (lambda web: types.SimpleNamespace(_client=web), lambda web: types.SimpleNamespace(_api_client=types.SimpleNamespace(_httpx_client=web))):
        web = types.SimpleNamespace(follow_redirects=True)
        sys.modules["desktop_env.evaluators.model_client"].create_backend(shape(web))
        assert web.follow_redirects is False


def test_a_short_placeholder_is_no_secret():
    assert ouroboros_agent.secret_values(["1", "EMPTY", "123456", f"{SECRET}\n", SECRET + "-longer", ""]) == [SECRET + "-longer", SECRET]
    assert ouroboros_agent.secret_values(["guest"], ["guest:guest@"]) == ["guest:guest@"], "a login is one as it is written"


def test_a_secret_that_is_a_word_of_the_protocol_too_changes_no_decision(wired, tmp_path):
    """The role of a message is no text that somebody wrote, and the kind of an error decides whether a task may run again."""
    asked, words = [], ["system", "provider_failure"]
    backend = wired.module.clean_requests(lambda _config: types.SimpleNamespace(generate=None, chat=asked.append), words)(None)
    backend.chat([{"role": "system", "content": "the system prompt"}])
    assert asked == [[{"role": "system", "content": "the ***REDACTED*** prompt"}]]
    folder = v2_results.task_folder(tmp_path, "m", "001")
    folder.mkdir(parents=True)
    ouroboros_agent.record_failure(str(folder), "provider_failure")
    wired.module.scrub(str(folder), words)
    assert v2_results.set_aside(tmp_path, "m", ["001"], frozenset({"provider_failure"}), tmp_path / "aside") == ["001"]


def stop_run(wired) -> None:
    with pytest.raises(SystemExit):
        wired.official._shutdown(15, None)


def test_after_a_stop_that_official_code_swallowed_nothing_that_costs_or_counts_begins(wired, tmp_path):
    """``desktop_env/controllers/setup.py`` waits for a VM and opens its pages in loops that catch everything."""
    agent = wired.module.attempt_of(types.SimpleNamespace(
        predict=lambda *_args: wired.ran.append("agent") or ("done", ["DONE"]), result_dir=str(tmp_path)), [])
    vm = wired.module.TaskVM(cache_dir=tmp_path)
    vm.check = lambda: wired.ran.append("check") or 1.0
    phase, = wired.official.lib_run_single_oneshot._get_task_phases({"phases": [{"name": "one", "evaluate": lambda env: env.check()}]})
    steps = (vm._revert_to_snapshot, lambda: vm._set_task_info({"id": "001"}), lambda: agent.predict("go"), vm.evaluate,
             lambda: phase["evaluate"](vm))
    assert [step() for step in steps][2:] == [("done", ["DONE"]), 1.0, 1.0] and phase["name"] == "one"
    assert [step for step in wired.ran if isinstance(step, str)] == ["VM", "VM", "agent", "check", "check"]
    wired.ran.clear()
    stop_run(wired)
    for step in (*steps, lambda: wired.module.TaskVM(cache_dir=tmp_path), wired.official._codex_endpoint(None, None).__enter__):
        with pytest.raises(SystemExit):
            step()
    assert wired.ran == ["check", "check"], "a check that was running may end, its result goes nowhere"
    assert not (tmp_path / "error.json").exists(), "an interruption, so the task runs again"


@pytest.mark.parametrize("stop,status", [("never", "scored"), ("swallowed by a check", "not_run"), ("after the score", "scored"),
                                         ("then something broke", "not_run"), ("after the time was up", "error")])
def test_what_official_code_concludes_after_a_stop_does_not_count(wired, tmp_path, stop, status):
    """Over thirty official checks catch everything and answer 0: one that a stop interrupts would lower a final score."""
    folder = v2_results.task_folder(tmp_path, "m", "001")
    folder.mkdir(parents=True)

    def check():
        if stop == "after the time was up":
            ouroboros_agent.record_failure(str(folder), "task_timeout")
        if stop not in ("never", "after the score"):
            stop_run(wired)
        if stop in ("then something broke", "after the time was up"):
            raise RuntimeError("the browser is gone")
        return 0.0 if stop == "swallowed by a check" else 0.75

    def worker():  # the order of ``run_env_tasks``
        vm = wired.module.TaskVM(cache_dir=tmp_path)
        vm.check = check
        try:
            (folder / "result.txt").write_text(f"{vm.evaluate()}\n")
            if stop == "after the score":
                stop_run(wired)
                raise SystemExit(143)
        except Exception as error:
            wired.official._write_error(str(folder), "tasks", "001", error)
    with contextlib.nullcontext() if stop == "never" else pytest.raises(SystemExit):
        worker()
    assert v2_results.task_row(folder, "001")["status"] == status
    again = v2_results.set_aside(tmp_path, "m", ["001"], frozenset(), tmp_path / "aside")
    assert again == (["001"] if status == "not_run" else [])


def leave(signum, _frame):  # the handler of the official worker
    raise SystemExit(128 + signum)


@pytest.fixture
def handlers():
    before = {name: signal.signal(name, leave) for name in (signal.SIGINT, signal.SIGTERM)}
    yield
    for name, handler in before.items():
        signal.signal(name, handler)


def test_a_stop_waits_until_the_records_of_a_task_are_clean(wired, tmp_path, monkeypatch, handlers):
    """A scored task never runs again, so nobody would clean later what a stop had left."""
    plain = wired.module.redact

    def interrupted(value, keys):
        wired.module.STOPPED.set()
        signal.raise_signal(signal.SIGTERM)
        return plain(value, keys)
    (tmp_path / "trace.jsonl").write_text(json.dumps({"output": SECRET}))
    ssh = types.SimpleNamespace(ssh_user="user", ssh_private_key="k", ssh_connect_timeout=1)
    with pytest.raises(SystemExit), wired.official._codex_endpoint(types.SimpleNamespace(vm_ip="10.0.0.9"), ssh) as reached:
        reached.agent = types.SimpleNamespace(result_dir=str(tmp_path))
        monkeypatch.setattr(wired.module, "redact", interrupted)
    assert json.loads((tmp_path / "trace.jsonl").read_text()) == {"output": "***REDACTED***"}
    assert signal.getsignal(signal.SIGTERM) is leave, "the next stop is heard again"


def test_a_check_that_breaks_after_a_stop_is_an_interruption(wired):
    def check():
        wired.module.STOPPED.set()
        raise RuntimeError("the browser is gone")  # official intermediate evaluation would write this down and go on
    with pytest.raises(SystemExit):
        wired.module.heeding(check)()


@pytest.mark.skipif(os.name == "nt", reason="the official runner needs a POSIX host")
@pytest.mark.parametrize("moment,output", [("before the child is on record", BrokenPipeError), ("while it works", BrokenPipeError),
                                           ("while it works", ValueError("I/O operation on closed file"))])
def test_a_stop_reaches_the_official_runner_whatever_breaks_beside_it(tmp_path, monkeypatch, handlers, moment, output):
    """After Ctrl+C the reader of the launcher's own output, such as tee, is gone too."""
    class Gone(io.StringIO):
        def write(self, _text):
            raise output
    spawn, children = run_osworld_v2.spawn_supervised, []

    def spawned(*args, **options):
        children.append(spawn(*args, **options))
        if moment == "while it works":
            threading.Timer(0.2, os.kill, (os.getpid(), signal.SIGINT)).start()
        else:
            signal.raise_signal(signal.SIGINT)
        return children[0]
    class Patient(queue.SimpleQueue):
        waits = iter([30])  # the first wait would last that long if the stop did not end it

        def get(self, timeout):
            return super().get(timeout=next(self.waits, timeout))
    monkeypatch.setattr(run_osworld_v2, "spawn_supervised", spawned)
    monkeypatch.setattr(run_osworld_v2.queue, "SimpleQueue", Patient)
    monkeypatch.setattr(sys, "stderr", Gone())
    began = time.monotonic()
    try:
        with (tmp_path / "lock").open("w") as lock:
            code = run_osworld_v2.run_official([sys.executable, "-c", "import time; time.sleep(60)"], cwd=tmp_path, env=dict(os.environ),
                                               log=tmp_path / "official.log", lock=lock.fileno())
        assert code == -signal.SIGTERM and signal.getsignal(signal.SIGINT) is leave and time.monotonic() - began < 25
    finally:
        children[0].kill()


def test_intermediate_steps_follow_the_official_rules(runner):
    steps = lambda task, text: runner.module.checkpoint_steps(types.SimpleNamespace(task_config=task), types.SimpleNamespace(), text)  # noqa: E731
    assert steps({}, "150,300") == [150, 300] and steps({}, "") == []
    assert steps({"phases": ["one", "two"]}, "150,300") == steps({"intermediate_eval_safe": False}, "150,300") == []


def test_a_stop_is_repeated_until_every_worker_has_gone(wired, monkeypatch):
    """The official wait for a VM catches the first one inside its request. The next one meets the five seconds of sleep after it."""
    clock = types.SimpleNamespace(now=0.0, monotonic=lambda: clock.now)
    monkeypatch.setattr(wired.module, "time", clock)
    class Worker:
        def __init__(self, swallows):
            self.left, self.heard = swallows, 0

        def is_alive(self):
            return self.heard <= self.left

        def terminate(self):
            assert wired.module.STOPPED.is_set(), "a worker that hears the stop must find it on record"
            self.heard += 1
            self.when = clock.now

        def join(self, timeout):
            clock.now += timeout if self.is_alive() else 0
    wired.official.processes = [Worker(0), *(Worker(3) for _ in range(20))]
    stop_run(wired)
    assert [worker.heard for worker in wired.official.processes] == [1] + [4] * 20
    assert clock.now == 9 and {worker.when for worker in wired.official.processes[1:]} == {9}, "one pause for all, however many are stuck"


@pytest.mark.parametrize("trouble,calls,pauses", [
    ("none", "order 1, end 1, order 2, end 2", []),
    ("a stop at order 1", "order 1, end 1", [0]), ("a stop at order 2", "order 1, end 1, order 2, end 2", [0]),
    ("a stop at end 1", "order 1, end 1, end 1", [0]),
    ("no answer at end 1", "order 1, end 1, end 1, order 2, end 2", [0]),  # the next order ends it first
    ("never an answer at end 1", "order 1, " + ", ".join(["end 1"] * 9), [0, 3, 10, 30] * 2),  # and no order 2
    ("never an answer at end 2", "order 1, end 1, order 2, " + ", ".join(["end 2"] * 5), [0, 3, 10, 30])])
def test_no_vm_outlives_its_worker(runner, tmp_path, monkeypatch, handlers, trouble, calls, pauses):
    """Official code learns the name of a VM only from AWS's answer to its order, and its ending can be interrupted or refused.
    A real signal comes in the middle of a call here, through the handler of the official worker."""
    seen, slept = [], []

    def call(what, vm):
        seen.append(f"{what} {vm}")
        if trouble == f"never an answer at {seen[-1]}" or trouble == f"no answer at {seen[-1]}" and seen.count(seen[-1]) == 1:
            raise OSError("AWS does not answer")
        if trouble == f"a stop at {seen[-1]}" and seen.count(seen[-1]) == 1:
            runner.module.STOPPED.set()
            signal.raise_signal(signal.SIGTERM)
        return {"Instances": [{"InstanceId": vm}]}
    numbers = iter("123")
    monkeypatch.setattr(runner.boto3, "client", lambda *_service, **_options: types.SimpleNamespace(
        run_instances=lambda **_order: call("order", next(numbers)), terminate_instances=lambda *, InstanceIds: call("end", *InstanceIds)))
    monkeypatch.setattr(runner.module, "check_host_models", lambda: None)
    monkeypatch.setattr(sys, "argv", ["runner", "plan.json"])
    monkeypatch.setattr(runner.module, "time", types.SimpleNamespace(sleep=slept.append))

    def work():  # as the official worker does
        for _task in range(2):
            vm = runner.official.DesktopEnv(cache_dir=tmp_path)
            with contextlib.suppress(OSError):
                vm.close()
    runner.module.run({"harness": "codex", "install": "/vm"}, [], [])
    expected = {"a stop": "143", "never": f"did not agree to end {trouble[-1]}: end it by hand"}
    ends_with = next((text for start, text in expected.items() if trouble.startswith(start)), None)
    with pytest.raises(SystemExit, match=ends_with) if ends_with else contextlib.nullcontext():
        runner.official.run_env_tasks(work)
    assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN, "nothing may interrupt the last ending"
    assert ", ".join(seen) == calls and slept == pauses
    assert list(runner.module.CUSTODY) == ([trouble[-1]] if "never" in trouble else [])


def test_only_the_client_that_starts_vms_is_wrapped(runner):
    plain = types.SimpleNamespace(run_instances=None, terminate_instances=None)
    client = runner.module.keeping_custody(lambda *_service, **_options: plain)
    assert client("s3", region_name="x").run_instances is client(service_name="sts").run_instances is None
    assert client(service_name="ec2").run_instances is not None


def test_reset_retries_cannot_find_a_partial_download(runner, tmp_path):
    vm = runner.module.TaskVM(cache_dir=tmp_path)
    vm._set_task_info({"id": "001"})
    (vm.cache_dir / "file").write_bytes(b"012")
    vm._set_task_info({"id": "001"})
    assert not (vm.cache_dir / "file").exists()


def test_nothing_the_process_logs_or_prints_holds_a_key_and_a_clumsy_call_breaks_nothing(runner, tmp_path, capfd):
    before = logging.Formatter.format, sys.stdout, sys.stderr
    log = logging.Logger("official")
    with runner.module.clean_output([SECRET]):
        log.addHandler(logging.StreamHandler(sys.stdout))
        log.addHandler(logging.FileHandler(tmp_path / "task.log"))
        try:
            raise RuntimeError(SECRET)
        except RuntimeError:
            log.exception("question %s", SECRET)
            traceback.print_exc()
        log.warning("[ERROR]: Failed to download the file from Google Drive", ValueError(SECRET))  # an official getter's own call
        print(f"Error in verify_text_in_frame: {SECRET}")  # and an official check's
        log.handlers[1].close()
    assert (logging.Formatter.format, sys.stdout, sys.stderr) == before
    out, err = capfd.readouterr()
    assert "Error in verify_text_in_frame: ***REDACTED***" in out and "Logging error" in err  # as plain logging reports it
    written = out + err + (tmp_path / "task.log").read_text()
    assert SECRET not in written and written.count("question ***REDACTED***") >= 2


def test_a_broken_user_simulator_stays_the_official_outcome_of_codex(runner, tmp_path):
    """Its bridge cancels the session, so Codex reports an outcome of its own before the official agent names the cause."""
    class BridgeFailed(RuntimeError):
        error_kind = "user_simulator"

    def predict(_question, _obs):
        assert agent._remote_call("codex_ask")["outcome"] == "missing_terminal_event"
        raise BridgeFailed("User-simulator bridge failed")

    agent = types.SimpleNamespace(result_dir=tmp_path, predict=predict,
                                  _remote_call=lambda kind: {"ok": False, "outcome": "missing_terminal_event"})
    with pytest.raises(BridgeFailed):
        runner.module.attempt_of(agent, []).predict("go")
    assert json.loads((tmp_path / "error.json").read_text())["error_kind"] == "user_simulator"
    assert "user_simulator" in v2_results.RETRYABLE_ERRORS


def test_codex_timeout_survives_bridge_cleanup_and_a_torn_official_report(runner, tmp_path):
    def predict(_question, _obs):
        agent._remote_call("codex_ask")
        raise SystemExit(143)  # while leaving its user bridge

    agent = types.SimpleNamespace(result_dir=tmp_path, predict=predict,
                                  _remote_call=lambda kind: {"ok": False, "outcome": "task_timeout"})
    with pytest.raises(SystemExit):
        runner.module.attempt_of(agent, []).predict("go")
    error = tmp_path / "error.json"
    assert json.loads(error.read_text())["error_kind"] == "task_timeout"

    def partial(folder, *_args):
        (pathlib.Path(folder) / "error.json").write_text("")
        raise SystemExit(143)

    with pytest.raises(SystemExit):
        runner.module.atomic_errors(partial, [])(tmp_path, "tasks", "001", RuntimeError())
    assert json.loads(error.read_text())["error_kind"] == "task_timeout"

    def report(folder, *_args):
        (pathlib.Path(folder) / "error.json").write_text(json.dumps({"error_kind": "unexpected", "message": SECRET}))

    runner.module.atomic_errors(report, [SECRET])(tmp_path, "tasks", "001", RuntimeError())
    assert json.loads(error.read_text()) == {"error_kind": "task_timeout", "message": "***REDACTED***"}


GATEWAY = "https://gateway.example/v1"
JUDGE, USER = "OSWORLD_EVAL_MODEL_", "OSWORLD_USER_SIM_"


@pytest.mark.parametrize("env,judge,user", [
    ({}, JUDGE + "API_KEY", USER + "API_KEY"),
    ({"OPENAI_API_KEY": "k", "OPENAI_BASE_URL": GATEWAY}, "", ""),
    ({JUDGE + "API_KEY": "k", JUDGE + "BASE_URL": GATEWAY}, "", ""),  # the simulator takes both from the judge
    ({USER + "API_KEY": "k"}, JUDGE + "API_KEY", ""),
    ({JUDGE + "API_KEY": "k", USER + "API_KEY_ENV": "SIM"}, "", "the variable that " + USER),  # its own choice, not the judge's key
    *(({JUDGE + "PROVIDER": "anthropic", JUDGE + "API_KEY_ENV": "ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY": "k", **itself}, "", "")
      for itself in ({}, {"ANTHROPIC_BASE_URL": "https://api.anthropic.com/"})),
    # An official client takes an address by itself. It is not passed on, so the key would go to the provider, whatever it is called.
    *(({JUDGE + "PROVIDER": "anthropic", **key, "ANTHROPIC_BASE_URL": GATEWAY}, JUDGE + "BASE_URL: ANTHROPIC_BASE_URL holds", USER + "BASE_URL: ANTHROPIC_BASE_URL holds")
      for key in ({JUDGE + "API_KEY": "k"}, {JUDGE + "API_KEY_ENV": "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_AUTH_TOKEN": "k"})),
    ({JUDGE + "PROVIDER": "anthropic", JUDGE + "API_KEY": "k", JUDGE + "BASE_URL": GATEWAY, "ANTHROPIC_BASE_URL": "https://other"}, "", ""),
    ({JUDGE + "PROVIDER": "minimax", JUDGE + "API_KEY": "k", "MINIMAX_OPENAI_BASE_URL": GATEWAY}, JUDGE + "BASE_URL: MINIMAX_", USER + "BASE_URL: MINIMAX_"),
    ({JUDGE + "PROVIDER": "gemini", JUDGE + "API_KEY": "k", "GOOGLE_GEMINI_BASE_URL": GATEWAY}, "no GOOGLE_GEMINI_BASE_URL", "no GOOGLE_GEMINI_BASE_URL"),
    # The same with an address that carries the name of the key's variable, for the simulator's own variable too.
    ({JUDGE + "API_KEY": " ", JUDGE + "API_KEY_ENV": "OPENAI_COMPATIBLE_API_KEY", "OPENAI_COMPATIBLE_API_KEY": "k", "OPENAI_COMPATIBLE_BASE_URL": GATEWAY}, JUDGE + "BASE_URL: OPENAI_COMPATIBLE_BASE_URL", ""),
    ({JUDGE + "API_KEY": "k", USER + "API_KEY_ENV": "MINIMAX_API_KEY", "MINIMAX_API_KEY": "k", "MINIMAX_OPENAI_BASE_URL": GATEWAY}, "", USER + "BASE_URL: MINIMAX_OPENAI_BASE_URL"),
    ({JUDGE + "PROVIDER": "gemini", JUDGE + "API_KEY_ENV": "OPENAI_API_KEY", "OPENAI_API_KEY": "k", "OPENAI_BASE_URL": GATEWAY}, "no OPENAI_BASE_URL", ""),
    ({JUDGE + "API_KEY_ENV": "ACME_TOKEN", "ACME_TOKEN": "k", "ACME_BASE_URL": GATEWAY}, JUDGE + "BASE_URL: ACME_BASE_URL", ""),
    ({JUDGE + "API_KEY_ENV": "GITLAB_PRIVATE_TOKEN", "GITLAB_PRIVATE_TOKEN": "k", "GITLAB_URL": GATEWAY}, JUDGE + "BASE_URL: GITLAB_URL", ""),
    ({JUDGE + "API_KEY_ENV": "GITLAB_PRIVATE_TOKEN", "GITLAB_PRIVATE_TOKEN": "k", "GITLAB_URL": GATEWAY, JUDGE + "BASE_URL": GATEWAY}, "", ""),
    # A provider has two names in official code, and its address can stand under either.
    *(({JUDGE + "PROVIDER": "claude", JUDGE + "API_KEY": "k", name: GATEWAY}, JUDGE + "BASE_URL: " + name, USER + "BASE_URL: " + name)
      for name in ("CLAUDE_BASE_URL", "ANTHROPIC_BASE_URL")),
    ({JUDGE + "PROVIDER": "google", JUDGE + "API_KEY": "k", "GOOGLE_BASE_URL": GATEWAY}, "no GOOGLE_BASE_URL", "no GOOGLE_BASE_URL"),
    ({JUDGE + "API_KEY_ENV": "OSWORLD_API_KEY", "OSWORLD_API_KEY": "k", "OSWORLD_FILE_BASE_URL": "/assets"}, "", ""),  # every run has these assets
    ({JUDGE + "API_KEY_ENV": "OPENAI_API_KEY", "OPENAI_API_KEY": "k", "ANTHROPIC_BASE_URL": GATEWAY, "OPENAI_COMPATIBLE_BASE_URL": GATEWAY}, "", ""),  # neither is about it
    ({JUDGE + "PROVIDER": "bedrock", USER + "PROVIDER": "openai"}, "", USER + "API_KEY"),
    # Official code gives an Anthropic judge OPENAI_API_KEY, and an OpenAI simulator the key of an Anthropic judge.
    ({JUDGE + "PROVIDER": "anthropic", "ANTHROPIC_API_KEY": "k", "OPENAI_API_KEY": "k"}, JUDGE + "API_KEY", USER + "API_KEY"),
    ({JUDGE + "PROVIDER": "claude", JUDGE + "API_KEY": "k", USER + "PROVIDER": "openai", "OPENAI_API_KEY": "k"}, "", USER + "API_KEY"),
    # A key given alone would go to whatever address stands elsewhere, and the judge's key to the simulator's address.
    ({JUDGE + "API_KEY": "k", "OPENAI_BASE_URL": GATEWAY}, JUDGE + "BASE_URL", USER + "BASE_URL"),
    ({JUDGE + "API_KEY": "k", JUDGE + "BASE_URL": GATEWAY, USER + "API_KEY": "k"}, "", USER + "BASE_URL"),
    ({JUDGE + "API_KEY": "k", USER + "BASE_URL": GATEWAY}, "", USER + "API_KEY"),
    ({JUDGE + "PROVIDER": "openai_compatible", JUDGE + "API_KEY": "k"}, JUDGE + "BASE_URL, the address", USER + "BASE_URL, the address"),
    ({JUDGE + "PROVIDER": "gemini", JUDGE + "API_KEY": "k", JUDGE + "BASE_URL": GATEWAY, USER + "PROVIDER": "google"}, "no " + JUDGE + "BASE_URL", "no " + USER + "BASE_URL"),
    ({JUDGE + "PROVIDER": "bedrock", JUDGE + "BASE_URL": GATEWAY}, "no " + JUDGE + "BASE_URL", ""),
])
def test_a_host_side_model_gets_its_own_key_and_no_key_goes_to_a_strange_address(tmp_path, env, judge, user):
    settled = run_osworld_v2.official_environment(types.SimpleNamespace(harness="codex", run_root=tmp_path, timeout_sec=1), env)
    for role, wanted in (("judge", judge), ("user simulator", user)):
        gap = run_osworld_v2.host_model_gap(settled, role, env)
        assert gap.startswith(wanted) and bool(gap) == bool(wanted), (role, gap)


@pytest.mark.parametrize("env,given", [
    ({"OPENAI_API_KEY": "k", "OPENAI_BASE_URL": GATEWAY}, ("openai", "k", GATEWAY)),
    ({JUDGE + "PROVIDER": "bedrock", USER + "PROVIDER": "openai", "OPENAI_API_KEY": "k"}, ("openai", "k", None)),
    ({JUDGE + "PROVIDER": "anthropic", JUDGE + "API_KEY_ENV": "LOGIN", "LOGIN": "k", JUDGE + "BASE_URL": GATEWAY, "OPENAI_API_KEY": "other"}, ("anthropic", "k", GATEWAY)),
    ({JUDGE + "API_KEY": "judge", USER + "API_KEY_ENV": "LOGIN", "LOGIN": "k"}, ("openai", "k", None)),
    ({JUDGE + "PROVIDER": "bedrock"}, ("bedrock", None, None)),
])
def test_a_task_finds_neither_a_provider_nor_a_key_of_its_user_left_to_name(tmp_path, env, given):
    """Its config can name both, and official code would send the operator's key to that provider. The judge's settings stay as they are."""
    args = types.SimpleNamespace(harness="codex", run_root=tmp_path, timeout_sec=1)
    passed = run_osworld_v2.official_environment(args, env)
    assert tuple(passed.get(USER + part) for part in ("PROVIDER", "API_KEY", "BASE_URL")) == given
    named = {JUDGE + "API_KEY_ENV": JUDGE + "NAMED_KEY", JUDGE + "NAMED_KEY": "k"} if JUDGE + "API_KEY_ENV" in env else {}
    assert {name: value for name, value in passed.items() if name.startswith(JUDGE)} == {
        **{name: value for name, value in env.items() if name.startswith(JUDGE)}, **named}
    assert not run_osworld_v2.host_model_gap(passed, "user simulator", env)


def told_about_models(tmp_path, monkeypatch, env, harness, address):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    args = types.SimpleNamespace(harness=harness, base_url=address, run_root=tmp_path, timeout_sec=1, tasks="001", ami="ami",
                                 osworld_python=pathlib.Path(sys.executable), no_proxy=True, model="m")
    missing = run_osworld_v2.missing_requirements(args, run_osworld_v2.official_environment(args, env), {"any": "route"}, {"parts": {}})
    return [line for line in missing if line.startswith("for the ")]


@pytest.mark.parametrize("harness,address,provider,refusal", [
    ("codex", run_osworld_v2.OPENAI_API, "openai", ""),  # one key, one address
    ("codex", run_osworld_v2.OPENAI_API, "gemini", "no CODEX_BASE_URL"),
    ("codex", GATEWAY, "openai", JUDGE + "BASE_URL: CODEX_BASE_URL"),
    ("ouroboros", GATEWAY, "openai", JUDGE + "BASE_URL: CODEX_BASE_URL"),  # this run sends it nowhere, but the flag says whose it is
    ("ouroboros", "", "openai", ""),
])
def test_a_judge_with_the_key_of_codex_is_held_to_its_address(tmp_path, monkeypatch, harness, address, provider, refusal):
    env = {JUDGE + "PROVIDER": provider, JUDGE + "API_KEY_ENV": "CODEX_API_KEY", "CODEX_API_KEY": "k"}
    told = told_about_models(tmp_path, monkeypatch, env, harness, address)
    assert len(told) == bool(refusal) and all(line.startswith("for the judge: " + refusal) for line in told)


@pytest.mark.parametrize("harness", ["codex", "ouroboros"])
def test_the_address_that_the_launcher_adds_is_no_key_of_the_simulated_user(tmp_path, monkeypatch, harness):
    """A simulator whose variable is empty would get the judge's key from official code, at an address of its own."""
    env = {JUDGE + "API_KEY": "k", JUDGE + "BASE_URL": GATEWAY, USER + "API_KEY_ENV": "CODEX_BASE_URL", USER + "BASE_URL": "https://other.example/v1"}
    told = told_about_models(tmp_path, monkeypatch, env, harness, GATEWAY)
    assert told == ["for the user simulator: the variable that " + USER + "API_KEY_ENV names: it is not set"]


def test_only_the_agent_route_gets_into_the_guest():
    model = "openai-compatible::gpt-6-luna"
    settings, *_ = v2_profile.guest_profile(model, "low", 1)
    auth = {"OPENAI_COMPATIBLE_API_KEY": SECRET, "OPENAI_COMPATIBLE_BASE_URL": GATEWAY}
    env = {**auth, "OPENAI_API_KEY": "judge", "ANTHROPIC_API_KEY": "simulator"}
    assert v2_profile.guest_connection(model, settings, env) == auth
    assert not v2_profile.guest_connection(model, settings, {**env, "OPENAI_COMPATIBLE_BASE_URL": ""})
    assert not v2_profile.guest_connection(model, settings, {"OPENROUTER_API_KEY": "judge"})
    for provider, address in (("openai", "OPENAI_BASE_URL"), ("anthropic", "ANTHROPIC_BASE_URL"), ("openrouter", "OPENROUTER_BASE_URL"),
                              ("minimax", "MINIMAX_OPENAI_BASE_URL")):  # the runtime would send each key to the provider itself
        settings, *_ = v2_profile.guest_profile(f"{provider}::m", "low", 1)
        direct = {f"{provider.upper()}_API_KEY": SECRET}
        assert v2_profile.guest_connection(f"{provider}::m", settings, direct).items() >= direct.items()
        assert not v2_profile.guest_connection(f"{provider}::m", settings, {**direct, address: GATEWAY})

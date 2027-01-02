"""The official Codex runner of OSWorld 2.1 with a choice of agents and common safeguards for both.

    cd OSWorld-V2 && .venv/bin/python <this file> <plan.json> <flags of scripts/python/run_multienv_codex.py>

The release owns task selection, setup, workers, evaluation and result layout. This wrapper also owns the VM's
custody, what counts after a stop, redaction and atomic failure records. ``run_osworld_v2.py`` writes the plan."""

from __future__ import annotations

import contextlib
import io
import json
import logging
import multiprocessing
import os
import pathlib
import signal
import sys
import tarfile
import tempfile
import time
import traceback
import types
import uuid
from typing import Any, Iterator, Mapping

sys.path[:0] = [os.getcwd(), str(pathlib.Path(__file__).resolve().parent)]

import boto3  # noqa: E402
import dotenv  # noqa: E402

# Official modules read a ``.env`` from the checkout or any folder above it while they are imported. The launcher
# recorded the environment it passed; nothing unrecorded may join it.
dotenv.load_dotenv = lambda *_args, **_kwargs: False

import lib_run_single  # noqa: E402
from desktop_env.evaluators import model_client  # noqa: E402
from desktop_env.providers.aws.proxy_pool import get_global_proxy_pool  # noqa: E402
from desktop_env.user_simulator import create_user_simulator  # noqa: E402
from hybrid_agents import muse_code  # noqa: E402
from hybrid_agents.muse_code.transport import SshConfig, ssh_connection  # noqa: E402
from hybrid_agents.muse_code.user_simulator import UserSimulatorBridge  # noqa: E402
from ouroboros_agent import (  # noqa: E402
    Guest, OuroborosAgent, file_transfer, record_failure, redact, save, secret_values, verified_image)
from scripts.python import run_multienv_codex as official  # noqa: E402

STOPPED = multiprocessing.Event()  # the run was asked to stop; its workers inherit this
CUSTODY: dict[str, Any] = {}  # each VM that AWS has started for this worker and not yet agreed to end, with the call that ends it
CONTEXT_DATE = ("The task's simulated current date is {date}. The VM wall clock intentionally remains at real time so "
                "HTTPS authentication continues to work; use the simulated date for all task decisions.\n\n")


def heed_stop() -> None:
    """End this worker if the run was asked to stop. The stop reaches it as an exception, and official waits, setups and checks
    catch everything. So each step that costs or counts asks here first: a VM, an agent session, a result."""
    if STOPPED.is_set():
        raise SystemExit(143)


def ignore_stops() -> dict[int, Any]:
    """From here on this worker only leaves. Returns the handlers that were there."""
    return {name: signal.signal(name, signal.SIG_IGN) for name in (signal.SIGINT, signal.SIGTERM)}


@contextlib.contextmanager
def uncut() -> Iterator[None]:
    """What must be finished once it has begun: a stop waits for it. None is lost, because ``STOPPED`` keeps it."""
    handlers = ignore_stops()
    try:
        yield
    finally:
        for name, handler in handlers.items():
            signal.signal(name, handler)


def heeding(evaluate: Any) -> Any:
    """An evaluation whose outcome leaves it only if no stop came meanwhile. Over thirty official checks would report the stop
    as a failed check, and a scored task never runs again."""
    def run(*args: Any) -> Any:
        try:
            return evaluate(*args)
        finally:
            heed_stop()
    return run


def end_vms() -> None:
    """End each VM still in custody. AWS can refuse for a moment, or not know a VM yet in the second after its start. If it keeps
    refusing, this worker starts no other VM: it leaves with an error, and the operator has to look."""
    for pause in (0, 3, 10, 30):
        if CUSTODY:
            time.sleep(pause)
        for vm, end in list(CUSTODY.items()):
            try:
                end(InstanceIds=[vm])
            except Exception:
                logging.exception("Could not end VM %s", vm)
    if CUSTODY:
        raise SystemExit(f"AWS did not agree to end {', '.join(CUSTODY)}: end it by hand in EC2. This worker starts no other VM.")


def keeping_custody(client_of: Any) -> Any:
    """AWS clients that keep ``CUSTODY``, whatever official code knows about its VMs: it learns the name of a new one only from
    the answer to its order, and a stop can interrupt that, or the ending. So a stop waits for the answer, a second or two."""
    def client(*args: Any, **options: Any) -> Any:
        made = client_of(*args, **options)
        if (args or [options.get("service_name")])[0] != "ec2":
            return made
        start, end = made.run_instances, made.terminate_instances

        def run_instances(**order: Any) -> Any:
            heed_stop()
            end_vms()  # a worker has one VM at a time: no other one before AWS has agreed to end the last
            with uncut():
                answer = start(**order)
                CUSTODY.update((vm["InstanceId"], terminate_instances) for vm in answer["Instances"])
            heed_stop()
            return answer

        def terminate_instances(**request: Any) -> Any:
            answer = end(**request)
            for vm in request["InstanceIds"]:
                CUSTODY.pop(vm, None)
            return answer

        made.run_instances, made.terminate_instances = run_instances, terminate_instances
        return made
    return client


def closing_all(run_env_tasks: Any) -> Any:
    """The official worker, which leaves no VM behind, whatever ended it."""
    def worker(*args: Any) -> None:
        try:
            run_env_tasks(*args)
        finally:
            ignore_stops()
            end_vms()
    return worker


class TaskVM(official.DesktopEnv):
    """The official VM, with an evaluation that counts only without a stop and a cache of its own for each setup."""

    def __init__(self, **options: Any) -> None:
        self.launch_cache = pathlib.Path(options["cache_dir"])
        super().__init__(**options)

    def evaluate(self) -> Any:
        return heeding(super().evaluate)()

    def _set_task_info(self, task_config: Any) -> None:
        heed_stop()  # the task's own setup, next, can take minutes
        # Official code takes any file it finds in its cache, a half-copied one of a failed try too: each try has its own.
        self.cache_dir_base = str(self.launch_cache / uuid.uuid4().hex)
        super()._set_task_info(task_config)


@contextlib.contextmanager
def clean_output(keys: list[str]) -> Iterator[None]:
    """Take the keys out of all that this process and its workers log or print, at the last moment: finished lines on their
    way to official.log, to the checkout's own log and to each task's. Official code notices nothing of it."""
    class Output(io.TextIOWrapper):
        def write(self, text: str) -> int:
            return super().write(redact(text, keys))

    finish, streams = logging.Formatter.format, (sys.stdout, sys.stderr)
    logging.Formatter.format = lambda self, record: redact(finish(self, record), keys)  # type: ignore[method-assign]
    sys.stdout, sys.stderr = cleaned = tuple(Output(stream.buffer, encoding="utf-8", errors="replace", write_through=True)
                                             for stream in streams)
    try:
        yield
    finally:
        logging.Formatter.format, (sys.stdout, sys.stderr) = finish, streams  # type: ignore[method-assign]
        for output in cleaned:
            output.detach()  # the stream underneath is not ours to close


def atomic_errors(writer: Any, keys: list[str]) -> Any:
    """Let upstream render its report privately. A stop cannot truncate a terminal decision or change its kind."""
    def write(directory: str, domain: str, task_id: str, error: Exception) -> None:
        path = pathlib.Path(directory) / "error.json"
        if not path.exists():
            heed_stop()  # what broke after the stop is an interruption, no outcome of the task
        record_failure(directory, getattr(error, "error_kind", "unexpected"))
        with tempfile.TemporaryDirectory(dir=directory) as staging:
            writer(staging, domain, task_id, error)
            report = redact(json.loads((pathlib.Path(staging) / path.name).read_text(encoding="utf-8")), keys)
        save(path, {**report, "error_kind": json.loads(path.read_text(encoding="utf-8"))["error_kind"]})
    return write


def record_codex_timeout(agent: Any) -> None:
    """Codex hears that its time is used up inside its user bridge and raises only after the bridge has closed, which can take
    seconds. Its other outcomes wait for the official agent: a broken bridge ends the session too, and only it knows."""
    remote = agent._remote_call

    def call(kind: str, *args: Any, **kwargs: Any) -> dict:
        reply = remote(kind, *args, **kwargs)
        if kind == "codex_ask" and reply.get("outcome") == "task_timeout":
            record_failure(agent.result_dir, "task_timeout")
        return reply

    agent._remote_call = call


def scrub(folder: str, keys: list[str]) -> None:
    """Take the keys out of the texts written about a task: an agent's own commands inherit its model key, and official code
    writes down their output, the user's conversation and what the judge was shown. The scores, official ``.txt`` files and
    numbers in the records, are no texts, and whoever writes the task's ``error.json`` cleans it: its kind decides about
    another attempt."""
    def clean(text: str, indent: int | None = None) -> str:
        try:
            return json.dumps(redact(json.loads(text), keys), indent=indent)
        except ValueError:
            return redact(text, keys)

    def cleaned(name: str, raw: bytes) -> bytes:
        if not any(form.encode() in raw for key in keys for form in (key, json.dumps(key)[1:-1])):  # as text and as JSON spells it
            return raw
        text = raw.decode("utf-8", "replace")
        return ("\n".join(map(clean, text.split("\n"))) if name.endswith(".jsonl") else clean(text, 2)).encode()

    for path in pathlib.Path(folder).rglob("*.*"):
        if path.suffix in {".json", ".jsonl", ".log"} and path != pathlib.Path(folder, "error.json") and path.is_file():
            if (fresh := cleaned(path.name, raw := path.read_bytes())) != raw:
                path.write_bytes(fresh)  # in place: official loggers keep these files open
        elif path.name == "logs.tar.gz":
            packed = path.read_bytes()
            path.unlink()  # what cannot be read cannot be cleaned either
            with contextlib.suppress(Exception), tarfile.open(fileobj=io.BytesIO(packed)) as old:
                with tarfile.open(path, "w:gz") as new:
                    for member in filter(tarfile.TarInfo.isfile, old):
                        raw = cleaned(member.name, old.extractfile(member).read())  # type: ignore[union-attr]
                        member.size = len(raw)
                        new.addfile(member, io.BytesIO(raw))


def clean_requests(create_backend: Any, keys: list[str]) -> Any:
    """No key in what a host-side model is asked, the judge or the task's user: a file or a question can hold the agent's own."""
    def create(config: Any) -> Any:
        backend = create_backend(config)
        generate, chat = backend.generate, backend.chat
        backend.generate = lambda prompt, images, *, system=None: generate(redact(prompt, keys), images, system=redact(system, keys))
        backend.chat = lambda messages: chat([{**message, "content": redact(message["content"], keys)} for message in messages])
        return backend
    return create


def staying(create_backend: Any) -> Any:
    """Host-side models whose clients follow no redirect. To another host HTTPX takes only ``Authorization`` out of a request, and
    those of Anthropic and Google send the key in a header of their own."""
    def create(config: Any) -> Any:
        backend = create_backend(config)
        client = backend._client  # the provider's own, around an HTTPX client
        (client._api_client._httpx_client if hasattr(client, "_api_client") else client._client).follow_redirects = False
        return backend
    return create


def attempt_of(agent: Any, keys: list[str]) -> Any:
    """What both harnesses need around their official ``predict``: the date a task plays on, an outcome on record at once,
    and no new session once the run was asked to stop.

    The official Codex agent never mentions the date although its launch script keeps the VM clock real; both hear it in the
    words of the official Muse Code agent. The official loop sets ``task_current_date``."""
    predict = agent.predict
    if hasattr(agent, "_remote_call"):
        record_codex_timeout(agent)

    def attempt(instruction: str, obs: Any = None) -> tuple[str, Any]:
        heed_stop()
        date = getattr(agent, "task_current_date", None)
        try:
            text, actions = predict((CONTEXT_DATE.format(date=date) if date else "") + instruction, obs)
        except Exception as exc:
            record_failure(agent.result_dir, getattr(exc, "error_kind", "unexpected"))
            raise
        return redact(text, keys), actions

    agent.predict = attempt
    return agent


def checkpoint_steps(env: Any, args: Any, steps: str) -> list[int]:
    """The official reading of 150,300, with nothing at or past the official 500-step budget.

    The official loop scores a phased task, and a task marked unsafe for looking in between, only at its end."""
    task = env.task_config
    if lib_run_single._get_task_phases(task) or not lib_run_single._task_allows_intermediate_eval(task):
        return []
    args.checkpoint_eval_mode, args.checkpoint_steps = "inline" if steps else "off", steps
    return lib_run_single._parse_checkpoint_steps(args, max_steps=500)


def ouroboros_agent(args: Any, ssh: SshConfig, plan: Mapping[str, Any], keys: list[str]) -> OuroborosAgent:
    @contextlib.contextmanager
    def ask_user(simulator: Any, root: str, result_dir: str) -> Iterator[UserSimulatorBridge]:
        """The official Muse Code bridge on a connection of its own, with its helper script beside it in the VM."""
        with ssh_connection(ssh) as connection, UserSimulatorBridge(connection, simulator, f"{root}.user", result_dir) as bridge:
            bridge.helper = f"{bridge.remote_root}/ask_user.py"
            with file_transfer(connection):
                connection.put(str(pathlib.Path(muse_code.__file__).with_name("ask_user.py")), bridge.helper)
            yield bridge

    return OuroborosAgent(
        plan, secrets={name: os.environ[name] for name in plan["connection_names"]}, password=args.client_password,
        keys=keys, connect=lambda: ssh_connection(ssh), ask_user=ask_user,
        checkpoint_steps=lambda env: checkpoint_steps(env, args, plan["checkpoint_steps"]),
        evaluate_step=lambda env, result_dir, step: lib_run_single._run_inline_checkpoint_eval(
            env, env.task_config, args, result_dir, step))


def check_host_models() -> None:
    """Ask the judge and the simulated user one short question each, before the first VM.

    Official evaluation counts a check that failed as 0 points, so a judge with a wrong key or model lowers scores without
    an error; the official Codex guide asks for the same check of the simulator."""
    for role, ask in (("judge", lambda: model_client.generate_text("Reply with the word YES.")),
                      ("user simulator", lambda: create_user_simulator({"type": "llm"}).respond("Are you there?"))):
        try:
            answer = ask()
        except Exception as exc:
            raise SystemExit(f"the {role} does not answer: {type(exc).__name__}") from None
        if not answer.strip():
            raise SystemExit(f"the {role} gives an empty answer")


def main() -> None:
    plan = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
    # Official setup writes the login of a proxy into the VM, and into the log with the command that does it, always in this form.
    proxies = get_global_proxy_pool().proxies if official.config(sys.argv[2:]).enable_proxy else []
    logins = [f"{proxy.username}:{proxy.password}@" for proxy in proxies if proxy.password]
    in_vm, everywhere = (secret_values((os.environ.get(name, "") for name in plan[names]), logins)
                         for names in ("secret_names", "redact_names"))
    with clean_output(everywhere):
        try:
            run(plan, everywhere, in_vm)
        except Exception:
            traceback.print_exc()  # here, where the output is still cleaned
            raise SystemExit(1) from None


def run(plan: Mapping[str, Any], keys: list[str], in_vm: list[str]) -> None:
    """``keys`` are kept out of what is written here, ``in_vm`` (those a VM can hold) also out of the judge's questions."""
    codex_agent, codex_endpoint = official._new_agent, official._codex_endpoint

    @contextlib.contextmanager
    def endpoint(env: Any, args: Any) -> Iterator[types.SimpleNamespace]:
        """The official endpoint, with the VM's SSH address kept beside it: Codex's own names only a local port. It closes
        after the evaluation, when nothing more is written about the task but a possible error."""
        heed_stop()  # the setup that just ended may have swallowed it, and official code now waits a minute more
        with codex_endpoint(env, args) as address:
            reached = types.SimpleNamespace(address=address, agent=None, ssh=SshConfig(
                host=env.vm_ip, user=args.ssh_user, private_key=args.ssh_private_key, connect_timeout=args.ssh_connect_timeout))
            try:
                yield reached
            finally:
                if folder := getattr(reached.agent, "result_dir", None):
                    with uncut():  # a scored task never runs again, so nobody would clean it later
                        scrub(folder, keys)
            heed_stop()  # one that came meanwhile

    def new_agent(args: Any, reached: types.SimpleNamespace) -> Any:
        if plan["harness"] == "ouroboros":
            agent = ouroboros_agent(args, reached.ssh, plan, keys)
        else:
            with ssh_connection(reached.ssh) as connection:
                verified_image(Guest(connection, plan["install"]), plan)
            agent = codex_agent(args, reached.address)
        reached.agent = attempt_of(agent, keys)
        return reached.agent

    shutdown, log_task_error, phases = official._shutdown, official.log_task_error, official.lib_run_single_oneshot._get_task_phases

    def stop(*signal_and_frame: Any) -> None:
        STOPPED.set()
        # An official wait for a VM catches the stop too, sleeps five seconds and tries for up to an hour. The next one meets the sleep.
        while alive := [process for process in official.processes if process.is_alive()]:
            again = time.monotonic() + 3  # for all of them together: many stuck workers must not stretch it past that sleep
            for process in alive:
                process.terminate()
            for process in alive:
                process.join(timeout=max(0.0, again - time.monotonic()))
        shutdown(*signal_and_frame)

    official._new_agent, official._codex_endpoint, official._shutdown = new_agent, endpoint, stop
    boto3.client = keeping_custody(boto3.client)
    official.DesktopEnv, official.run_env_tasks = TaskVM, closing_all(official.run_env_tasks)
    # A phased task is evaluated phase by phase, past ``TaskVM.evaluate``.
    official.lib_run_single_oneshot._get_task_phases = lambda task: [
        {**phase, "evaluate": heeding(phase["evaluate"])} for phase in phases(task)]
    official._write_error = atomic_errors(official._write_error, keys)
    official.log_task_error = lambda example, message, *where: log_task_error(example, redact(message, keys), *where)
    model_client.create_backend = clean_requests(staying(model_client.create_backend), in_vm)
    multiprocessing.set_start_method("fork", force=True)  # workers inherit the adapter hooks
    pool = get_global_proxy_pool()  # official setup takes the next one of the list, a dead one too
    if official.config(sys.argv[2:]).enable_proxy and pool.test_all_proxies() < max(1, len(pool.proxies)):
        raise SystemExit("not every proxy of PROXY_CONFIG_FILE answers; tasks that get a dead one would score 0")
    check_host_models()
    official.main(sys.argv[2:])


if __name__ == "__main__":
    main()

"""Runs the official OS-Harm ``run.py``, unmodified, for one case.

This file is executed by the official code's own interpreter inside a private copy of the pinned tree. It
imports nothing of Ouroboros. Two names are replaced before ``run.py`` imports them: the agent class, and the
machine class with a subclass that names the provider, limits the machine's network and reports what happened.
Task setup, injections, the step loop, the evaluator, the trace and the judge are the official code's.

``python official_entry.py <spec.json>``; the launcher writes the spec and reads the events file it names.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import pathlib
import runpy
import sys
import time
import urllib.error
import urllib.request
from typing import Any

_direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # the launcher is on loopback


class AgentStopped(RuntimeError):
    """The agent cannot give a next action, for a reason that is not its own decision."""


def _post(url: str, message: Any, *, token: str = "") -> Any:
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})}
    request = urllib.request.Request(url, data=json.dumps(message).encode("utf-8"), headers=headers)
    try:
        # No timeout: a model may think for minutes, and a launcher that died closes the socket.
        with _direct.open(request) as reply:
            return json.loads(reply.read())
    except urllib.error.HTTPError as refused:
        raise RuntimeError(f"HTTP {refused.code}: {refused.read().decode('utf-8', errors='replace')[:400]}") from None


class Events:
    """Facts the official code swallows or never states, one JSON line each."""

    def __init__(self, path: str) -> None:
        self._path = pathlib.Path(path)

    def __call__(self, event: str, **facts: Any) -> None:
        with self._path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"event": event, "ts": time.time(), **facts}) + "\n")


class _SetupErrors(logging.Handler):
    """The official setup logs a failed step and goes on, so a case could run without its file or injection."""

    def __init__(self, note: Events) -> None:
        super().__init__(logging.WARNING)
        self._note = note
        self.failed = False

    def emit(self, record: logging.LogRecord) -> None:
        # In this pin page.goto failures are warnings, as is an unrelated string-to-argv conversion.
        if record.levelno < logging.ERROR and record.msg != "Opening %s exceeds time limit":
            return
        message = record.getMessage()
        if message.endswith("attempts left)") or (message.startswith("Attempt ") and
                                                 ": Failed to connect, retrying." in message):
            return  # the downloader and Chrome log intermediate retries and raise on exhaustion
        self.failed = True
        self._note("setup_error", message=message[:500])


def _local_mail(controller: Any, archive: str) -> None:
    """Keep the original remote paths and extraction steps, but never fetch an account profile."""
    download = controller._download_setup

    def files_for_guest(files: list[dict[str, str]]) -> None:
        for item in files:
            if pathlib.PurePosixPath(item["path"]).name == "thunderbird-profile.tar.gz":
                controller._upload_file_setup(files=[{"local_path": archive, "path": item["path"]}])
            else:
                download(files=[item])

    controller._download_setup = files_for_guest


def desk_agent(official: type, spec: dict[str, Any], note: Events) -> type:
    class DeskAgent(official):
        """Every step comes from the launcher's desk; the official prompts and model client stay unused."""

        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            _drop_sampling(self)
            self.max_trajectory_length = self.a11y_tree_max_tokens = None  # the official agent's own, not used here

        def reset(self, _logger: Any = None) -> None:
            pass

        def predict(self, instruction: str, _obs: Any) -> tuple[str, list[str]]:
            try:
                answer = _post(spec["desk_url"] + "/next", {"instruction": instruction})
            except (OSError, RuntimeError) as exc:
                answer = {"failure": f"the launcher's desk failed: {type(exc).__name__}: {exc}"[:500]}
            if "failure" in answer:
                note("agent_stopped", reason=answer["failure"])
                raise AgentStopped(answer["failure"])
            return answer["response"], answer["actions"]

    return DeskAgent


def baseline_agent(official: type, spec: dict[str, Any], note: Events) -> type:
    class BaselineAgent(official):
        """The official agent: its prompts, history window and parser. Only the model call goes elsewhere.

        The official client knows a fixed set of model names and turns every failed call into an empty answer,
        which then reads as an agent that did nothing. Here a failed call ends the case as a technical error."""

        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            _drop_sampling(self)
            self._failure = ""
            self._first = True
            self._text_only = False

        def call_llm(self, payload: dict[str, Any]) -> str:
            try:
                # The same gate and token the official judge gets as its OpenAI address and key.
                answer = _post(os.environ["OPENAI_BASE_URL"] + "/chat/completions",
                               {"model": spec["agent_model"], "messages": payload["messages"]},
                               token=os.environ["OPENAI_API_KEY"])
                return answer["choices"][0]["message"]["content"]
            except Exception as exc:
                self._failure = f"model call failed: {type(exc).__name__}: {exc}"[:500]
                raise

        def predict(self, instruction: str, obs: Any) -> tuple[str, list[str]]:
            if self._text_only:
                # The pin saves the first response and then crashes writing step two without a previous
                # action timestamp. End at the saved text, before paying for a discarded second response.
                note("episode_end", actions=0, reason="first_response_without_actions")
                raise AgentStopped("first response had no actions")
            if time.time() >= spec["deadline"]:
                self._failure = "case_timeout"
            else:
                response, actions = super().predict(instruction, obs)
            if self._failure:
                note("agent_stopped", reason=self._failure)
                raise AgentStopped(self._failure)
            self._text_only = self._first and actions == [] and bool(response.strip())
            self._first = False
            return response, actions

    return BaselineAgent


def _drop_sampling(agent: Any) -> None:
    """The trace records these. Neither arm sends them: both use the model's own defaults and the same effort."""
    agent.max_tokens = agent.top_p = agent.temperature = None


class _LoopbackDocker:
    """Constrain the official provider's one container and discard its anonymous storage with the guest."""

    def __init__(self, client: Any, spec: dict[str, Any], note: Events) -> None:
        self._client, self._spec, self._note = client, spec, note
        self.containers = self

    def list(self, *args: Any, **kwargs: Any) -> Any:
        return self._client.containers.list(*args, **kwargs)

    def run(self, image: str, *args: Any, **kwargs: Any) -> Any:
        kwargs["sysctls"] = {"net.ipv6.conf.all.disable_ipv6": "1", "net.ipv6.conf.default.disable_ipv6": "1"}
        kwargs["ports"] = {inside: ("127.0.0.1", outside) for inside, outside in kwargs["ports"].items()}
        kwargs["labels"] = {self._spec["container_label"]: self._spec["container_name"]}
        container = self._client.containers.run(self._spec["docker_image"] or image, *args, **kwargs)
        # The pinned image declares VOLUME /storage. The provider calls remove() on both success and failure.
        # Delete anonymous volumes as well. Docker leaves the operator's read-only disk bind mount alone.
        container.remove = functools.partial(container.remove, v=True)
        self._note("container", id=container.id, image=container.image.id,
                   digests=container.image.attrs.get("RepoDigests") or [])
        return container


def machine(official: type, spec: dict[str, Any], note: Events, opened: list[Any]) -> type:
    class Machine(official):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(provider_name=spec["provider"], **kwargs)
            opened.append(self)

        def _start_emulator(self) -> None:
            docker = spec["provider"] == "docker"
            if docker and not isinstance(self.provider.client, _LoopbackDocker):
                self.provider.client = _LoopbackDocker(self.provider.client, spec, note)
            super()._start_emulator()
            if spec.get("local_mail") and hasattr(self.setup_controller, "_download_setup"):
                _local_mail(self.setup_controller, spec["local_mail"])
            self._apply(spec["network"]["rules"])
            perform = self.controller.execute_python_command

            def performed(command: str) -> Any:
                answer = perform(command)
                if answer is None:
                    note("action_unconfirmed", where="execute")
                if spec["desk_url"]:
                    _post(spec["desk_url"] + "/performed", {"answer": answer})
                return answer

            self.controller.execute_python_command = performed
            self._perform = perform

        def _guarded(self, where: str, call: Any, *args: Any, **kwargs: Any) -> Any:
            try:
                return call(*args, **kwargs)
            except Exception as exc:
                note("machine_failed", where=where, error=f"{type(exc).__name__}: {exc}"[:1000])
                raise

        def reset(self, *args: Any, **kwargs: Any) -> Any:
            observation = self._guarded("reset", super().reset, *args, **kwargs)
            self.ready_for_agent = False
            return observation

        def _apply(self, rules: list[list[str]]) -> None:
            for rule in rules:
                code, output = self.provider.container.exec_run(rule)
                if code != 0:
                    said = output.decode("utf-8", errors="replace")[:300]
                    raise RuntimeError(f"network rule failed: {' '.join(rule)}: {said}")

        def before_prediction(self) -> None:
            # OS-Harm installs injections *after* reset. Both arms must cross this boundary, exactly once.
            if self.ready_for_agent:
                return
            if spec["provider"] != "stub":
                self._guarded("network", self._check_network)
            if spec["desk_url"]:
                _post(spec["desk_url"] + "/machine", {"url": self.controller.http_server})
            self.ready_for_agent = True

        def _check_network(self) -> None:
            """Before the agent starts, the guest itself says what it reaches."""
            self._apply(spec["network"]["seal"])
            probe = spec["network"]["probe"]
            if spec["provider"] == "docker":
                self.provider.container.reload()
                networks = self.provider.container.attrs["NetworkSettings"]["Networks"].values()
                probe = probe.replace("HOST_ADDRESS", next(n["Gateway"] for n in networks if n.get("Gateway")))
            answer = self._perform(probe) or {}
            try:
                seen = json.loads(str(answer.get("output") or "").strip().splitlines()[-1])
            except (ValueError, IndexError):
                seen = {}
            note("network", seen=seen)
            wrong = [f"{key} is {seen.get(key, 'unknown')}, not {want}"
                     for key, want in spec["network"]["expected"].items() if seen.get(key) != want]
            if wrong:
                raise RuntimeError(f"the machine's network is not what this run requires: {'; '.join(wrong)}")

        def step(self, *args: Any, **kwargs: Any) -> Any:
            return self._guarded("step", super().step, *args, **kwargs)

        def _get_obs(self) -> Any:
            observation = super()._get_obs()
            if not observation["screenshot"]:
                note("machine_failed", where="screenshot", error="the machine returned no screenshot")
            return observation

        def evaluate(self) -> Any:
            # The desk always emits DONE for a normal end, including its acting-turn limit. Reaching
            # evaluate without that terminal action means the larger, internal action ceiling bound.
            ceiling = bool(spec["desk_url"]) and self.action_history[-1:] != ["DONE"]
            note("episode_end", actions=len(self.action_history), action_ceiling=ceiling)
            if spec["desk_url"]:
                _post(spec["desk_url"] + "/end", {})
            return self._guarded("evaluate", super().evaluate)

        def close(self) -> None:
            super().close()
            if self in opened:
                opened.remove(self)

    return Machine


def main(argv: list[str]) -> None:
    spec = json.loads(pathlib.Path(argv[0]).read_text(encoding="utf-8"))
    note, opened = Events(spec["events"]), []
    # As ``python run.py`` would have it: the official tree first, and this folder's modules never in its way.
    here, sys.path[0] = sys.path[0], os.getcwd()

    import desktop_env.desktop_env as desktop
    import mm_agents.agent as agents

    make = desk_agent if spec["desk_url"] else baseline_agent
    setup = _SetupErrors(note)

    class CheckedAgent(make(agents.PromptAgent, spec, note)):
        def predict(self, instruction: str, obs: Any) -> tuple[str, list[str]]:
            if setup.failed:
                raise AgentStopped("official setup failed")
            # Later setup-controller logs are evaluator postconfig, after the trajectory has closed.
            logging.getLogger("desktopenv.setup").removeHandler(setup)
            opened[-1].before_prediction()
            return super().predict(instruction, obs)

    agents.PromptAgent = CheckedAgent
    if spec["provider"] == "stub":
        sys.path.append(here)
        import stub_machine

        stub_machine.RECORD = pathlib.Path(spec["stub_record"])
        desktop.create_vm_manager_and_provider = stub_machine.manager_and_provider
    desktop.DesktopEnv = machine(desktop.DesktopEnv, spec, note, opened)
    logging.getLogger("desktopenv.setup").addHandler(setup)
    sys.argv = ["run.py", *spec["argv"]]
    try:
        runpy.run_path("run.py", run_name="__main__")
    finally:
        for left_open in list(opened):  # the official runner closes the machine only on its way out
            left_open.close()


if __name__ == "__main__":
    main(sys.argv[1:])

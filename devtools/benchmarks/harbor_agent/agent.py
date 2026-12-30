"""Harbor agent that runs the whole Ouroboros inside a task container.

It does not translate Ouroboros's decisions into shell commands. Harbor starts the task's container; this class
installs Ouroboros there, starts the ordinary server, submits the task's instruction as an external-workspace task,
waits for it, keeps the evidence and stops the server. A benchmark subclasses it (``README.md``): ``name``,
``DEFAULT_KWARGS`` and, if it needs them, ``instruction_note``, ``before_task`` and ``after_task``.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import shlex
import tempfile
import textwrap
import time
from collections.abc import Coroutine, Mapping
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import Any, ClassVar

from devtools.benchmarks.common.manifests import write_json
from devtools.benchmarks.common.model_slots import pin_single_model, review_pool_projection
from devtools.benchmarks.common.result_index import RUNTIME_TRUNCATION_REASON_CODES
from devtools.benchmarks.common.run_profile import task_receipt
from devtools.benchmarks.harbor_agent import container_profile
from devtools.benchmarks.harbor_agent.agent_kwargs import AgentKwargs
from devtools.benchmarks.harbor_agent.container_env import ContainerEnvironment, default_host_settings_path
from devtools.benchmarks.harbor_agent.network import ModelEndpoint, main_credential, model_endpoints
from devtools.benchmarks.harbor_agent.source_copy import (
    CONTAINER_HELPERS, CONTAINER_SRC, INSTALLER, copy_helpers, copy_product, repo_root, source_copy_provenance, tree_digest,
)
from devtools.benchmarks.harbor_agent.trial_deadline import TrialDeadline, json_load

try:  # Harbor is an optional benchmark dependency.
    from harbor.agents.installed.base import BaseInstalledAgent
    from harbor.environments.base import BaseEnvironment, HealthcheckError
    from harbor.models.agent.context import AgentContext
except Exception:  # pragma: no cover - exercised when Harbor is absent.
    BaseInstalledAgent = object  # type: ignore[assignment,misc]
    BaseEnvironment = Any  # type: ignore[assignment,misc]
    AgentContext = Any  # type: ignore[assignment,misc]
    HealthcheckError = RuntimeError  # type: ignore[assignment,misc]
try:
    from harbor.trial.errors import AgentTimeoutError as _AgentTimeoutError
except Exception:  # pragma: no cover
    _AgentTimeoutError = asyncio.TimeoutError  # type: ignore[assignment,misc]

try:
    from harbor.agents.agent_auth_resolution import ResolvedModelConnection
except Exception:  # Harbor before it opened a restricted phase for the model by itself
    ResolvedModelConnection = None  # type: ignore[assignment,misc]

CONTAINER_VENV = "/opt/ouroboros-venv"
CONTAINER_PYTHON = f"{CONTAINER_VENV}/bin/python"
# Optional host folder of wheels (mount it with Harbor's --mounts): it makes the per-trial install fast and
# independent of a mirror. Wheels are keyed by name, version, Python and platform and written by atomic rename, so
# one folder serves different images and concurrent trials. Without a mount it is an ordinary folder of the container.
CONTAINER_PIP_CACHE = "/opt/ouro-pip-cache"
#: The home of a task user who has none of their own that they can write to.
CONTAINER_HOME = "/opt/ouroboros-home"
_LOGS = "/logs/agent"
# Our own processes ignore the image's PYTHON* variables (-I or -E, which spawned workers inherit). The agent's commands
# keep them: they are the task's, and may lead into its repository.
_RUNNER = f"{CONTAINER_PYTHON} -I {_LOGS}/container_task_runner.py"
_OBSERVER = (f"{CONTAINER_PYTHON} -I -c \"import sys; sys.path[:0] = ['{CONTAINER_HELPERS}', '{CONTAINER_SRC}']; "
             "from devtools.benchmarks.harbor_agent.container_profile import main; sys.exit(main())\"")
_SERVER_URL = "http://127.0.0.1:8765"
# Git reads a repository of another owner only when it is named safe. Said by environment, so no file of the image changes.
_GIT_TRUST = {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "safe.directory", "GIT_CONFIG_VALUE_0": "*"}
# Ouroboros lists only skills of its own, so the task's text says where Harbor put the ones that come with the task.
_SKILLS_NOTE = "\n\nSkills for this task are in {}: each folder there has a SKILL.md that says when and how to use it."
log = logging.getLogger(__name__)


def _declared_capabilities() -> Any:
    """What Harbor may ask of this agent, in the fields the installed version knows: it refuses any other. Without
    ``reasoning_effort`` Harbor 0.32 rejects that kwarg before the first trial (#3664). ``None`` for Harbor 0.18."""
    try:
        from harbor.agents.capabilities import AgentCapabilities
    except Exception:
        return None
    declared = dict.fromkeys(("atif", "reasoning_effort", "native_web_tools", "mcp_servers", "skills"), True)
    return AgentCapabilities(**{name: value for name, value in declared.items() if name in AgentCapabilities.model_fields})


_CAPABILITIES = _declared_capabilities()


class OuroborosHarborAgent(TrialDeadline, ContainerEnvironment, BaseInstalledAgent):
    """Install and run the full Ouroboros inside one Harbor task container."""

    if _CAPABILITIES is None:
        SUPPORTS_ATIF = True
    else:
        capabilities = _CAPABILITIES
    #: Constructor kwargs this benchmark starts from (``agent_kwargs.AgentKwargs``); a kwarg of the run wins. Harbor
    #: saves only the run's own, so a published benchmark's defaults stay as they are; each trial records them all.
    DEFAULT_KWARGS: ClassVar[Mapping[str, Any]] = {}
    #: Kwargs that saved jobs of this benchmark may still name and nothing reads any more.
    RETIRED_KWARGS: ClassVar[frozenset[str]] = frozenset()
    #: What ``after_task`` may take before it is given up.
    AFTER_TASK_TIMEOUT_SEC: ClassVar[float] = 100.0
    #: Harbor's own limit for ``setup()``. Its default of 360 s is less than an install takes on a busy host.
    DEFAULT_SETUP_TIMEOUT_SEC: ClassVar[float] = 1800.0

    # The runner's exec and its poll wait this long past Harbor's own kill, so Harbor's agent timeout, which still
    # grades the trial, always lands first.
    _PAST_HARBOR_KILL_SEC = 60
    # What the whole cleanup of an interrupted trial may take: 30 s to read the task, 40 s to stop, then ``after_task``
    # and, with what is left, the trajectory.
    _SETTLE_AFTER_CANCEL_SEC = 180
    # Settings that can differ between runs of one commit, recorded per trial so a comparison can be checked.
    _RECORDED_FORWARDS = ("OUROBOROS_EFFORT_TASK", "OUROBOROS_EFFORT_MIN", "OUROBOROS_EFFORT_MAX")

    def __init__(self, logs_dir: Path, model_name: str = "ouroboros-inside", *args: Any, **kwargs: Any) -> None:
        self._refuse_unknown(kwargs)
        given = {name: kwargs.pop(name) for name in AgentKwargs.names() & kwargs.keys()}
        for name in self.RETIRED_KWARGS & kwargs.keys():
            del kwargs[name]
        chosen = AgentKwargs.of(self.DEFAULT_KWARGS, given)
        if BaseInstalledAgent is object:
            self.logs_dir, self.model_name = Path(logs_dir), model_name
            self._extra_env = dict(kwargs.get("extra_env") or {})
        else:
            super().__init__(*args, logs_dir=logs_dir, model_name=model_name, **kwargs)
        vars(self).update(vars(chosen))
        self._kwargs_record = {key: value for key, value in asdict(chosen).items() if key != "host_settings_path"}
        self._run_web_off = self.disable_agent_web
        self.workspace_dirs: list[str] = chosen.workspace_dir
        self.workspace_dir: str = self.workspace_dirs[0]
        self.host_settings_path = Path(chosen.host_settings_path or default_host_settings_path()).expanduser()
        self._roster_sha256 = chosen.container_roster_sha256
        self._fixed_slots = pin_single_model(
            chosen.ouroboros_model, target={}, light_model=chosen.ouroboros_light_model,
            review_delivery=chosen.fixed_review_delivery, review_slots=chosen.fixed_review_slots,
            review_effort=chosen.fixed_review_effort,
        ) if chosen.fixed_review_delivery else {}
        if second := sorted(key for key, value in self.server_settings.items() if self._fixed_slots.get(key, value) != value):
            raise ValueError(f"server_settings may not change {', '.join(second)}: every role has the measured model")
        self._run_summary: dict[str, Any] = {}
        self._origins: dict[str, str] = {}
        self._withheld_credentials: list[str] = []
        self._unused_credentials: set[str] = set()
        self._workspace: dict[str, Any] = {}
        self._installation: dict[str, Any] = {}
        self._own_files: dict[str, bytes] = {}
        self._server_user: dict[str, Any] = {}
        self._server_observation: dict[str, Any] = {"available": False, "reason": "server_not_started"}
        self._server_stop: dict[str, Any] = {}
        self._task_begun = False
        self._hook_errors: dict[str, str] = {}
        self._run_started_monotonic: float | None = None
        self._task_timeout_source = "kwarg" if self.task_timeout_sec is not None else ""
        self._task_timeout_manifest_sec: float | None = None

    # What a benchmark overrides. Its hooks may read ``workspace_dir``, ``data_dir`` and ``logs_dir`` and run
    # ``CONTAINER_PYTHON``, which has the product's packages.

    @staticmethod
    def name() -> str:
        """Harbor's name for this agent, in results and in the file names derived from them."""
        return "ouroboros"

    def instruction_note(self) -> str:
        """A paragraph after the task's text for a run that names no ``instruction_suffix``."""
        return ""

    async def before_task(self, environment: BaseEnvironment) -> None:
        """The server is up on the checked settings and has no task yet. An exception fails the trial."""

    async def after_task(self, environment: BaseEnvironment, *, interrupted: bool, server_stopped: bool) -> None:
        """The other half of ``before_task``: called once, inside ``run()``, if that one was reached.

        The task's evidence is kept and the server was told to stop; ``server_stopped`` is true only when nothing it
        ran is left, but for what the run keeps (``service_teardown``). ``interrupted``: Harbor's deadline, or a failure
        on the way, came before the task's own end. The agent phase's network still holds. The hook has
        ``AFTER_TASK_TIMEOUT_SEC``; its failure is recorded in the trial's metadata and changes nothing else."""

    def model_endpoints(self) -> tuple[ModelEndpoint, ...]:
        """The API addresses of this configuration (``network.model_endpoints``), for a launcher's allowlist too."""
        return model_endpoints(self._container_env(), web=self._can_search())

    # Harbor's interface

    @classmethod
    def _refuse_unknown(cls, kwargs: Mapping[str, Any]) -> None:
        """A mistyped kwarg would otherwise be dropped, and the run would not be the one that was asked for."""
        harbors = {name for base in cls.__mro__ if base.__module__.split(".")[0] == "harbor" and "__init__" in vars(base)
                   for name in inspect.signature(base.__init__).parameters}
        known = AgentKwargs.names() | cls.RETIRED_KWARGS | harbors | {"override_setup_timeout_sec", "extra_env"}
        if unknown := sorted(kwargs.keys() - known):
            raise ValueError(f"Unknown agent kwarg: {', '.join(unknown)}. Known: {', '.join(sorted(AgentKwargs.names()))}")

    @classmethod
    def preflight(cls, kwargs: dict[str, Any] | None = None, env: Mapping[str, str] | None = None) -> None:
        """Harbor asks once per job, before any trial starts (0.24 and later). A launcher may ask without Harbor."""
        if harbors := getattr(super(), "preflight", None):
            harbors(kwargs, env)
        cls._refuse_unknown(kwargs or {})
        AgentKwargs.of(cls.DEFAULT_KWARGS, {name: value for name, value in (kwargs or {}).items() if name in AgentKwargs.names()})

    @property
    def extra_env(self) -> dict[str, str]:
        """``--agent-env`` as Harbor lays it over every command, setup included. Harbor's layer wins over a command's
        own environment, so it holds only what this configuration accepted: a refused key never enters the container.
        Harbor reads it before it says that a phase is restricted, so a key that only the agent's own web search needs
        is left to the server's environment, which is made after that."""
        given = getattr(self, "_extra_env", None) or {}
        try:
            env = self._container_env(report=False)
        except Exception:  # run() raises the same error; Harbor also asks while it cleans up
            env = {}
        for_web = container_profile.unused_secrets(env, web=False)
        return {key: value for key, value in given.items() if env.get(key) == str(value) and key not in for_web}

    @property
    def model_connection(self) -> Any:
        """The measured model's address and key as Harbor sees them. It opens that one host in a restricted phase unless
        the run names its own (``--allow-agent-host``: then name every ``model_endpoints`` host), and masks the key."""
        if ResolvedModelConnection is None:
            return super().model_connection
        try:
            endpoint, key = main_credential(self._container_env(report=False))
        except Exception:
            return ResolvedModelConnection()
        return ResolvedModelConnection(provider=endpoint.provider, api_key=key or None, inferred_base_url=endpoint.base_url)

    async def set_web_tools_disabled(self, disabled: bool, environment: BaseEnvironment) -> None:
        """Harbor's word for a phase without open network. A provider's own search would still answer there."""
        self.disable_agent_web = self._run_web_off or disabled

    def version(self) -> str | None:
        try:
            version = (repo_root() / "VERSION").read_text(encoding="utf-8").strip()
        except OSError:
            return None
        return version or None

    # Setup

    async def install(self, environment: BaseEnvironment) -> None:
        """All that needs root, and the only place that takes it: from here on every command runs as the task's own
        user, whom an image may keep away from files that the agent must not read."""
        started = time.monotonic()
        manifest = self._task_beside(environment)
        if manifest and self._task_manifest(manifest).get("steps"):  # run() once a step, in one container
            raise HealthcheckError("this agent works on tasks of a single step, and this one has [[steps]]")
        await self._upload_source(environment)
        result = await self.exec_as_root(
            environment,
            command=f"set -o pipefail; mkdir -p {_LOGS}; bash {CONTAINER_HELPERS}/{INSTALLER} {CONTAINER_SRC} {CONTAINER_VENV} "
                    f"{CONTAINER_PIP_CACHE} 2>&1 | tee -a {_LOGS}/ouroboros-install.log",
            timeout_sec=self.install_timeout_sec,
        )
        self._installation = container_profile.read_answer(getattr(result, "stdout", "") or "")
        await self._give_to_task_user(environment)
        self._installation["seconds"] = round(time.monotonic() - started, 1)

    async def _upload_source(self, environment: BaseEnvironment) -> None:
        source = repo_root()
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="ouroboros-src-") as tmp:
            clean, helpers = Path(tmp) / "repo", Path(tmp) / "helpers"
            copy_product(source, clean)
            copy_helpers(source, helpers)
            self._own_files = {path.name: path.read_bytes() for path in helpers.rglob("*.py")}
            write_json(self.logs_dir / "source-provenance.json",
                       {**source_copy_provenance(source, clean), "agent_files": tree_digest(helpers)})
            folders = f"{CONTAINER_SRC} {CONTAINER_HELPERS}"
            await self.exec_as_root(environment, command=f"rm -rf {folders} && mkdir -p {folders}")
            await environment.upload_dir(clean, CONTAINER_SRC)
            await environment.upload_dir(helpers, CONTAINER_HELPERS)

    async def _give_to_task_user(self, environment: BaseEnvironment) -> None:
        """The product writes into its data root, a home and the log folder, which not every backend opens to all. The
        helpers go with it, because that user deletes them before the task. The installed product stays root's."""
        asked = await environment.exec(
            command='id -u; id -g; if [ -d "$HOME" ] && [ -w "$HOME" ]; then echo own; else echo none; fi', timeout_sec=60)
        try:
            uid, gid, home = (asked.stdout or "").split()
            owner = f"{int(uid)}:{int(gid)}"
        except ValueError:
            raise RuntimeError(f"the task's user is unknown: {asked.stdout or asked.stderr}") from None
        folders = [CONTAINER_HELPERS, self.data_dir]
        if home == "none":
            folders.append(CONTAINER_HOME)
            self._installation["home"] = CONTAINER_HOME
        command = f"mkdir -p {self.data_dir}/logs {self.data_dir}/state {' '.join(folders)}"
        if int(uid):
            command += f" && chown -R {owner} {' '.join(folders)} && chmod a+rwx {_LOGS}"
        await self.exec_as_root(environment, command=command)

    # The run

    @staticmethod
    async def _put(environment: BaseEnvironment, name: str, data: bytes) -> str:
        """Upload one file beside the logs, readable by the task's user: Harbor copies it as root, with its mode here."""
        with tempfile.TemporaryDirectory(prefix="ouroboros-put-") as folder:
            copy = Path(folder) / name
            copy.write_bytes(data)
            copy.chmod(0o644)
            await environment.upload_file(copy, f"{_LOGS}/{name}")
        return f"{_LOGS}/{name}"

    async def _put_own(self, environment: BaseEnvironment, name: str) -> str:
        """One of our scripts, as it was when this trial's source was copied and recorded: the checkout may have moved on."""
        return await self._put(environment, name, self._own_files.get(name) or Path(__file__).with_name(name).read_bytes())

    async def _upload_runner(self, environment: BaseEnvironment) -> None:
        await self._put_own(environment, "container_task_runner.py")

    async def _resolve_workspace_dir(self, environment: BaseEnvironment) -> None:
        """Settle which folder the task works in; only ``workspace_git=init`` writes anything there."""
        await self._upload_runner(environment)
        folders = " ".join(shlex.quote(folder) for folder in self.workspace_dirs)
        result = await environment.exec(command=f"{_RUNNER} workspace --git {self.workspace_git} -- {folders}", timeout_sec=60)
        answer = container_profile.read_answer(result.stdout or "")
        if result.return_code != 0 or answer.get("error") or not answer.get("dir"):
            raise RuntimeError(f"the task has no usable workspace: {answer.get('error') or result.stderr or 'no answer'}")
        self.workspace_dir, self._workspace = str(answer["dir"]), answer

    async def _start_server(self, environment: BaseEnvironment, env: dict[str, str]) -> None:
        await self._upload_runner(environment)
        seed_win = int(env.get("OUROBOROS_BENCH_SEED_WINDOW_TOKENS") or 0)
        seed_out = int(env.get("OUROBOROS_BENCH_SEED_MAX_OUTPUT_TOKENS") or 0)
        seed_model = env.get("OUROBOROS_MODEL") or self.ouroboros_model
        seed_cmd = (
            f"{CONTAINER_VENV}/bin/python -I /logs/agent/container_task_runner.py seed-capabilities "
            f"--data-dir {self.data_dir} --src-dir {CONTAINER_SRC} --model {shlex.quote(seed_model)} "
            f"--window {seed_win} --max-output {seed_out}\n"
            if (seed_win > 0 or seed_out > 0) and seed_model else ""
        )
        start_cmd = textwrap.dedent(
            f"""
            set -euo pipefail
            mkdir -p {self.data_dir}/logs {self.data_dir}/state /logs/agent
            rm -f /logs/agent/ouroboros.pid
            {seed_cmd}cd {CONTAINER_SRC}
            nohup {CONTAINER_PYTHON} -E -u server.py --host 127.0.0.1 --port 8765 \
              > /logs/agent/ouroboros-server.stdout.log \
              2> /logs/agent/ouroboros-server.stderr.log &
            echo "$!" > /logs/agent/ouroboros.pid
            """
        ).strip()
        result = await environment.exec(command=start_cmd, env=env, timeout_sec=30)
        if result.return_code != 0:
            raise RuntimeError(f"failed to start Ouroboros server: {result.stdout}\n{result.stderr}")

        await self._observe_server(environment, env)

    async def _observe_server(self, environment: BaseEnvironment, env: dict[str, str]) -> None:
        """Wait for readiness, then hold the server to this trial's settings before any task is sent.

        One process does both, so its imports run while the server boots instead of on the task's clock."""
        plan = container_profile.observation_plan(
            env, url=_SERVER_URL, data_root=self.data_dir, wait_sec=self.server_start_timeout_sec,
            no_web=self._disabled_tools() if self.disable_agent_web else None, pid_file=f"{_LOGS}/ouroboros.pid",
            task_mcp=bool(self._task_mcp_names(env)),
        )
        result = await environment.exec(  # the last use of our code there, so it is gone before the task comes
            command=f"{_OBSERVER}; rm -rf {CONTAINER_HELPERS}/*",
            env={container_profile.PLAN_ENV: json.dumps(plan),
                 **{key: env[key] for key in ("OUROBOROS_REPO_DIR", "OUROBOROS_DATA_DIR", "OUROBOROS_SETTINGS_PATH")}},
            timeout_sec=self.server_start_timeout_sec + 60,
        )
        answer = container_profile.read_answer(result.stdout or "")
        self._server_user = answer.get("server_user") or {}
        self._server_observation = answer.get("server_observation") or {
            "available": False, "reason": "server_not_ready" if answer else "reading_failed"}
        if not answer.get("ready"):
            raise RuntimeError(f"Ouroboros server did not become ready: {answer.get('error') or result.stderr}")
        refuse = self._server_observation.get("refuse")
        if refuse or not self._server_observation.get("available"):
            raise RuntimeError("the container's server does not run this trial's settings; no task was sent: "
                               + (", ".join(refuse or []) or "server_not_observed"))

    async def _network_preflight(self, environment: BaseEnvironment, env: dict[str, str]) -> None:
        """Ask every model address of this run for an answer, from inside the container and before any spending. A model that
        no key of the run serves ends the trial here: its task could only fail, and Harbor would grade that as a zero. So does
        a role or reviewer on OpenAI's own connection whose key an ``OPENAI_BASE_URL`` makes another endpoint's."""
        record = self.logs_dir / "network-preflight.txt"
        taken = env.get("OPENAI_BASE_URL") and "OPENAI_API_KEY" in {*env, *self._unused_credentials}
        gateway = " beside OPENAI_BASE_URL, which makes the OpenAI key that endpoint's" if taken else ""
        if gateway and (named := [route.model for route in container_profile.run_routes(env) if route.kind == "openai"]):
            raise RuntimeError(f"this run names openai::{named[0]}{gateway}")
        if model := env.get("OUROBOROS_MODEL"):
            try:
                main_credential(env)
            except LookupError:
                raise RuntimeError(f"this run has no key for its model {model}{gateway if model.startswith('openai/') else ''}") from None
        endpoints = model_endpoints(env, web=self._can_search())
        if not endpoints:
            record.write_text(
                "provider preflight skipped: no model of this run has a credential; "
                "Ouroboros runtime will surface provider configuration errors.\n",
                encoding="utf-8",
            )
            return
        answers: list[str] = []
        for endpoint in endpoints:
            answers.append(await self._probe(environment, endpoint))
            record.write_text("\n".join(answers), encoding="utf-8")
            if not answers[-1].endswith("return_code=0\n"):
                raise RuntimeError(f"container cannot reach configured provider endpoint ({endpoint.provider.replace('-', '_')})")

    @staticmethod
    async def _probe(environment: BaseEnvironment, endpoint: ModelEndpoint) -> str:
        """One unauthenticated request; any answer below 500 proves the way there."""
        provider_name = endpoint.provider.replace("-", "_")
        provider_url = endpoint.base_url.rstrip("/") + "/models"
        command = textwrap.dedent(
            f"""
            {CONTAINER_VENV}/bin/python3 -I - <<'PY'
            import sys
            import urllib.error
            import urllib.request
            req = urllib.request.Request({provider_url!r}, method="GET")
            try:
                with urllib.request.urlopen(req, timeout=10) as resp:
                    print({provider_name!r} + "_preflight_status", resp.status)
                    sys.exit(0 if 200 <= resp.status < 500 else 1)
            except urllib.error.HTTPError as exc:
                print({provider_name!r} + "_preflight_status", exc.code)
                sys.exit(0 if 200 <= exc.code < 500 else 1)
            except Exception as exc:
                print({provider_name!r} + "_preflight_error", type(exc).__name__)
                sys.exit(1)
            PY
            """
        ).strip()
        result = await environment.exec(command=command, timeout_sec=20)
        return f"stdout:\n{result.stdout or ''}\nstderr:\n{result.stderr or ''}\nreturn_code={result.return_code}\n"

    def _task_mcp_names(self, env: Mapping[str, str]) -> list[str]:
        """The task's MCP servers that ``env`` gives the server: none if the run set that setting itself."""
        rows = self._task_mcp_servers()
        return [row["name"] for row in rows] if env.get("MCP_SERVERS") == json.dumps(rows) else []

    async def _run_ouroboros_task(self, environment: BaseEnvironment, env: dict[str, str]) -> dict[str, Any]:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        await self._upload_runner(environment)
        starter_raw = str(env.get("OUROBOROS_STARTER_SKILLS") or "").strip()
        wait_starter = 20.0 if starter_raw and starter_raw != "[]" else 0.0
        harbor_left = self._harbor_phase_left_sec()
        runner_cfg = {
            "workspace_dir": self.workspace_dir,
            "data_dir": self.data_dir,
            "disable_agent_web": self.disable_agent_web,
            "disabled_tools": self._disabled_tools(),
            "mcp_servers": self._task_mcp_names(env),
            "task_fields": self.task_fields,
            "task_timeout": int(self._effective_task_timeout_sec()),
            "harbor_left": round(harbor_left, 3),
            "harbor_phase_end_epoch": round(time.time() + harbor_left, 3) if harbor_left > 0 else 0.0,
            "deadline_safety_sec": self.deadline_safety_sec,
            "poll_grace_sec": float(self._PAST_HARBOR_KILL_SEC),
            "truncation_reason_codes": sorted(RUNTIME_TRUNCATION_REASON_CODES),
            "wait_starter_skills_sec": wait_starter,
            "expected_starter_skills": ["keenable"] if "keenable" in starter_raw else [],
        }
        cfg_file = self.logs_dir / "runner-config.json"
        cfg_file.write_text(json.dumps(runner_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        await self._put(environment, cfg_file.name, cfg_file.read_bytes())
        result = await environment.exec(
            command=f"{_RUNNER} run",
            env=env,
            cwd=self.workspace_dir,
            timeout_sec=(self.task_timeout_sec + self._PAST_HARBOR_KILL_SEC if self.task_timeout_sec is not None else None),
        )
        parsed: dict[str, Any] | None = None
        try:
            candidate = json.loads((result.stdout or "").strip().splitlines()[-1])
            if isinstance(candidate, dict):
                parsed = candidate
        except Exception:
            parsed = None
        if parsed is not None and str(parsed.get("status") or "") in ("completed", "failed"):
            return parsed
        if parsed is not None and parsed.get("status") == "create_failed":
            raise HealthcheckError(f"the server took no task: {parsed.get('error') or 'no task id'}")
        if parsed is not None and parsed.get("status") == "poll_failed" and parsed.get("reason_code") == "deadline_passed":
            raise _AgentTimeoutError(f"Ouroboros task reached the trial deadline: {parsed.get('error') or ''}".strip())
        if result.return_code != 0:
            raise RuntimeError(f"Ouroboros task runner failed: {result.stdout}\n{result.stderr}")
        return parsed if parsed is not None else {"raw_stdout": result.stdout or "", "raw_stderr": result.stderr or ""}

    # Evidence and the end

    async def _capture_current_task_summary(self, environment: BaseEnvironment, interrupted: bool = True) -> None:
        """Persist best-effort task state via ``container_task_runner.py capture``."""
        await self._upload_runner(environment)
        flag = " --interrupted" if interrupted else ""
        await environment.exec(command=f"{_RUNNER} capture{flag}", timeout_sec=30)

    async def _stop_server(self, environment: BaseEnvironment) -> dict[str, Any]:
        """End the server and what it runs; ``stopped`` only when nothing of it is left. What the agent started stays if
        the run keeps the task's services, as after any other agent that exits: the task's grading may still use it."""
        kept = self.leave_server_running_for_verifier or self.task_fields.get("service_teardown") == "keep"
        keep = " --keep-services" if kept else ""
        result = await environment.exec(command=f"{_RUNNER} stop --timeout 20 --data-dir {self.data_dir}{keep}", timeout_sec=40)
        return container_profile.read_answer(getattr(result, "stdout", "") or "") or {"stopped": False, "reason": "no answer"}

    async def _emit_trajectory(self, environment: BaseEnvironment, env: dict[str, str]) -> dict[str, Any]:
        """Build ``trajectory.json`` in the container from the trial's own logs (``atif.py``, stdlib-only)."""
        builder = await self._put_own(environment, "atif.py")
        result = await environment.exec(
            command=f"{CONTAINER_PYTHON} -I {builder} {_LOGS} --data-dir {self.data_dir} --source-dir {CONTAINER_SRC} "
                    f"--model {shlex.quote(env.get('OUROBOROS_MODEL') or self.ouroboros_model)}",
            env=env,
            timeout_sec=120,
        )
        if result.return_code != 0:
            raise RuntimeError(f"trajectory builder exited {result.return_code}: {result.stderr}")
        metrics = container_profile.read_answer(result.stdout or "").get("physical_metrics")
        return metrics if isinstance(metrics, dict) else {}

    async def _attempt(self, what: str, step: Coroutine[Any, Any, Any]) -> tuple[Any, str]:
        """``(result, error)`` of one cleanup step. A step that fails is logged and never stops the next one."""
        try:
            return await step, ""
        except Exception as exc:
            (getattr(self, "logger", None) or log).warning("Failed to %s: %s", what, exc)
            return None, f"{type(exc).__name__}: {exc}"[:300]

    def _server_stays(self, reached_terminal_result: bool) -> bool:
        """``leave_server_running_for_verifier`` holds for a completed task. One that ended early may still be parked in the
        server, with helpers at work while the verifier grades; what the agent left running stays in any case."""
        return self.leave_server_running_for_verifier and reached_terminal_result and self._run_summary.get("status") == "completed"

    async def _settle_trial(self, environment: BaseEnvironment, env: dict[str, str], reached_terminal_result: bool) -> None:
        await self._attempt("capture the task summary", self._capture_current_task_summary(
            environment, interrupted=not reached_terminal_result))
        record = self.logs_dir / "ouroboros-task-result.json"
        if not record.is_file() and hasattr(environment, "download_file"):  # Harbor 0.32 mounts no log folder
            await self._attempt("fetch the task result", environment.download_file(f"{_LOGS}/{record.name}", record))
        if not self._server_stays(reached_terminal_result):
            stop, error = await self._attempt("stop the server", self._stop_server(environment))
            self._server_stop = stop or {"stopped": False, "reason": error}
        else:
            self._server_stop = {"stopped": False, "reason": "left_running_for_verifier"}
        if self._task_begun:
            self._task_begun = False
            _, error = await self._attempt("run after_task", asyncio.wait_for(self.after_task(
                environment, interrupted=not reached_terminal_result, server_stopped=self._server_stop.get("stopped") is True),
                timeout=self.AFTER_TASK_TIMEOUT_SEC))
            if error:
                self._hook_errors["after_task"] = error
        metrics, _ = await self._attempt("build the trajectory", self._emit_trajectory(environment, env))
        self._run_summary.update(metrics or {})

    async def _prepare_task(self, environment: BaseEnvironment, env: dict[str, str], audit: dict[str, Any]) -> None:
        """Everything before the task is submitted: configuration, credentials, network, workspace, server, first hook.

        A failure here says nothing about the agent, and Harbor 0.32 would grade the untouched task and count a valid
        zero. ``HealthcheckError`` is its own name for a trial that never began, and every version has it."""
        try:
            env.update(self._container_env())
            audit["forwarded_settings"] = {key: env.get(key, "") for key in self._RECORDED_FORWARDS}
            # Forwarded seats, not evidence that review ran or retrieved a file.
            audit["review_pool"] = review_pool_projection(env.get("OUROBOROS_SUBAGENTS"))
            audit["settings_source"] = container_profile.settings_source(env, self._origins)
            audit["withheld_credentials"] = self._withheld_credentials
            self._enforce_container_secret_policy(env)
            self._openrouter_credit_preflight(env)
            await self._network_preflight(environment, env)
            await self._resolve_workspace_dir(environment)
            audit["workspace"] = self._workspace
            if self._workspace.get("trust"):
                env.update(_GIT_TRUST)
            if home := self._installation.get("home"):
                env["HOME"] = home
            await self._start_server(environment, env)
            self._task_begun = True
            await self.before_task(environment)
        except Exception as exc:
            raise HealthcheckError(str(exc) or type(exc).__name__) from exc

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self._run_started_monotonic = time.monotonic()
        if self.task_timeout_sec is None:
            probed = self._context_task_timeout_sec(context)
            if probed:
                self.task_timeout_sec = probed
                self._task_timeout_source = "agent_context"
        if self.task_timeout_sec is None:
            self.task_timeout_sec = self._resolve_task_timeout_from_dataset(context, environment)
        note = self.instruction_note() if self.instruction_suffix is None else (
            f"\n\n{self.instruction_suffix}" if self.instruction_suffix else "")
        skills = getattr(self, "skills_dir", None)
        parts = {"instruction_note" if self.instruction_suffix is None else "instruction_suffix": note,
                 "skills_note": _SKILLS_NOTE.format(skills) if skills else ""}
        added = "".join(parts.values())
        audit: dict[str, Any] = {
            "task_timeout_sec": self.task_timeout_sec,
            "task_timeout_source": self._task_timeout_source if self.task_timeout_sec else "",
            "task_timeout_manifest_sec": self._task_timeout_manifest_sec,
            "instruction": {
                "added": "+".join(name for name, text in parts.items() if text) or "nothing",
                **({"sha256": sha256(added.encode("utf-8")).hexdigest(), "chars": len(added)} if added else {}),
                **({"skills_dir": skills} if skills else {}),
            },
            "agent_kwargs": self._kwargs_record,
            "installation": self._installation,
            **container_profile.review_cycles_provenance(self._host_settings(), getattr(self, "_extra_env", None), self.server_settings),
        }

        def publish() -> None:
            context.metadata = {**(getattr(context, "metadata", None) or {}), **audit}

        publish()
        (self.logs_dir / "instruction.txt").write_text(instruction + added, encoding="utf-8")
        await self._put(environment, "instruction.txt", (instruction + added).encode("utf-8"))

        env: dict[str, str] = {}
        reached_terminal_result = False
        try:
            await self._prepare_task(environment, env, audit)
            self._run_summary = await self._run_ouroboros_task(environment, env)
            reached_terminal_result = True
        finally:
            audit.update(server_observation=self._server_observation, server_user=self._server_user)
            publish()
            settle = asyncio.create_task(self._settle_trial(environment, env, reached_terminal_result))
            budget = self._SETTLE_AFTER_CANCEL_SEC
            cleanup_started = time.monotonic()
            try:
                if reached_terminal_result:
                    await asyncio.shield(settle)
                else:
                    await asyncio.wait_for(asyncio.shield(settle), timeout=budget)
            except asyncio.TimeoutError:
                (getattr(self, "logger", None) or log).warning("Ouroboros interrupted cleanup timed out")
            except asyncio.CancelledError:
                left = budget if reached_terminal_result else max(0.0, budget - (time.monotonic() - cleanup_started))
                await asyncio.wait({settle}, timeout=left)
                raise
            except Exception as exc:
                (getattr(self, "logger", None) or log).warning("Failed to settle Ouroboros trial: %s", exc)
            finally:
                if not settle.done():
                    settle.cancel()
                    if not self._server_stays(reached_terminal_result):
                        stop, _ = await self._attempt("stop the server", asyncio.wait_for(self._stop_server(environment), timeout=50))
                        self._server_stop = stop or {"stopped": False, "reason": "cleanup budget spent"}
                    if self._task_begun:
                        self._hook_errors["after_task"] = "not run: cleanup budget spent"
                audit["server_stop"] = self._server_stop
                if self._hook_errors:
                    audit["hook_errors"] = self._hook_errors
                audit["task_receipt"] = task_receipt(
                    json_load(self.logs_dir / "ouroboros-task-result.json"),
                    model=env.get("OUROBOROS_MODEL") or self.ouroboros_model, withheld_tools=self._disabled_tools(),
                    no_web=self.disable_agent_web,
                )
                audit.update(adapter_mode="installed_ouroboros", workspace_dir=self.workspace_dir,
                             runtime_mode=self.runtime_mode, summary=self._run_summary)
                publish()
                # A trial that ran out of time spent its tokens too, so its totals count like any other's.
                for field, key, kind in (("cost_usd", "cost_usd", float), ("n_input_tokens", "prompt_tokens", int),
                                         ("n_output_tokens", "completion_tokens", int), ("n_cache_tokens", "cached_tokens", int)):
                    value = self._run_summary.get(key)
                    setattr(context, field, None if value is None else kind(value))


__all__ = ["OuroborosHarborAgent"]

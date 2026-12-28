"""Settings and lifecycle for the real Ouroboros server inside one PLE trial."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import secrets
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

from devtools.benchmarks.common import model_slots, run_profile, server_runner
from ouroboros.deployment_policy import POLICY_ENV
from ouroboros.node_runtime import CARRIED_NODE_ENV
from ouroboros.process_containment import process_group_has_live_members
from ouroboros.settings_defaults import FINALIZATION_GRACE_DEFAULT_SEC

from . import policy
from .vendor.taskbridge import time_share

LOCAL_NO_PROXY = "127.0.0.1,localhost"
INITIAL_FREE_BYTES = 64 * 1024 * 1024
FINAL_RESERVE_SEC = 30  # kept after the task's last possible second to collect its result and usage
SETTLE_SEC = 60  # host-only skills off and task MCP discovery complete
ADMISSION_CHECK_SEC = 30  # how long an admission whose reply was lost is looked up by its id
GROUP_SETTLE_SEC = 5.0  # read-only: how long the stopped server's own original group is re-read while it winds down
GROUP_POLL_SEC = 0.05  # read-only: pause between those reads
MIN_WORK_SEC = 20  # a native deadline leaving less tool time than this only forces a tool-less first turn
GRACE_KEY = "OUROBOROS_FINALIZATION_GRACE_SEC"


class StartupCancelled(RuntimeError):
    """The evaluator stopped the trial while the server was still starting."""


def git_environment(repo: Path) -> dict[str, str]:
    return {
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "safe.directory",
        "GIT_CONFIG_VALUE_0": str(repo),
    }


_ENDPOINT = "the organizer's one sponsored endpoint and key serve every call of the trial"
_EFFORT = "the kit declares one reasoning effort for the entry's model; no call may use another"
_NO_WEB = "the task is reached only through its own MCP servers; nothing first-party may bring the web in"
_TASK_MCP = "the kit's task servers are the task's files, commands and applications (the standard task MCP)"
_ONE_ACTOR = "one organizer model in every role; its one reviewer gets a packet, since no local tool may read the trial"
# Doors ``observe_server`` reports for a no-web profile that this method opens on purpose.
DECLARED_DOORS = frozenset({"web:mcp_servers"})


def trial_profile(model: policy.Model, servers: list[dict], *, time_left: float | None = None) -> tuple[dict, dict]:
    """The settings document of one trial and its ``settings_source`` record.

    A fresh install plus the trial's deviations, each with its reason; no installation is read."""
    choices: dict = {
        "OPENAI_COMPATIBLE_BASE_URL": (model.base_url, _ENDPOINT),
        "OPENAI_COMPATIBLE_API_KEY": (model.key, _ENDPOINT),
        "OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED": (
            model.base_url, "consent to the organizer's unnamed compatible server, by its exact base URL"),
        "OUROBOROS_EFFORT_MIN": (model.effort, _EFFORT),
        "OUROBOROS_EFFORT_TASK": (model.effort, _EFFORT),
        "OUROBOROS_EFFORT_MAX": (model.effort, _EFFORT),
        "OUROBOROS_TASK_REVIEW_MODE": ("required", "every trial answer passes the required result review"),
        "OUROBOROS_MAX_WORKERS": (2, "one trial in a shared evaluation container: the task and one helper at a time"),
        "OUROBOROS_POST_TASK_EVOLUTION": (
            "false", "the trial's usage is this server's whole ledger; nothing may run after the answer"),
        **{key: value for key, value in run_profile.no_web_deviations(_NO_WEB).items() if key != "MCP_ENABLED"},
        "TOTAL_BUDGET": (0.0, "no local dollar limit: the organizer controls spending on its endpoint"),
        "OUROBOROS_PER_TASK_COST_USD": (0.0, "no local dollar limit: the organizer controls spending on its endpoint"),
        "MCP_ENABLED": (True, _TASK_MCP),
        "MCP_SERVERS": (servers, _TASK_MCP),
        "MCP_TOOL_TIMEOUT_SEC": (620, "above the kit's 600-second command limit, so the task server times out first"),
    }
    if time_left is not None:
        # On short tasks the native 120-second grace would trigger finalization
        # at the first round, before the agent can use the task's tools.
        left = max(0.0, time_left)
        choices[GRACE_KEY] = (
            int(left - time_share(left, FINALIZATION_GRACE_DEFAULT_SEC)),
            "a short trial keeps a tool window before the finalization grace")
    pinned: dict = {}
    model_slots.fixed_model_actor_snapshot(
        model.route, review_slots=1, review_effort=model.effort,
        review_delivery=model_slots.CLEANROOM_REVIEW_DELIVERY, target=pinned,
    )
    choices.update({key: (value, _ONE_ACTOR) for key, value in pinned.items()})
    document, record = run_profile.fresh_settings(choices)
    actor = model_slots.runtime_actor_snapshot(
        document, expected_model=model.route, review_delivery=model_slots.CLEANROOM_REVIEW_DELIVERY,
    )
    grants = server_runner.isolated_credential_grants(document, include_claude_sdk_defaults=False)
    compatible = {
        "OPENAI_COMPATIBLE_BASE_URL", "OPENAI_COMPATIBLE_API_KEY", "OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED",
    }
    if actor["mismatches"] or set(grants["granted"]) - compatible:
        raise RuntimeError("PLE model pin or credential boundary failed")
    return document, record


def settings_for(model: policy.Model, servers: list[dict], *, time_left: float | None = None) -> dict:
    """The trial's settings document alone (``trial_profile`` also returns its record)."""
    return trial_profile(model, servers, time_left=time_left)[0]


def report(kind: str, record: dict) -> None:
    """One line of the trial's record on the entry's stderr, the only place that outlives a trial.

    ``record`` is a ``run_profile`` record: typed public values and fixed words, never a served
    response, a path, a key or task material."""
    print(f"PLE {kind} {json.dumps(record, sort_keys=True, separators=(',', ':'))}", file=sys.stderr, flush=True)


def task_budget(settings: dict, left: float | None) -> int | None:
    """Execution seconds for the task, from the evaluator time left at dispatch.

    The runtime starts finalizing ``grace`` seconds before this budget ends and stops the task ``grace``
    seconds after it, so the budget plus that grace must end before the adapter's reserve. It also forces one
    answer without tools once ``grace`` seconds or less remain on that deadline, checked at the top of every
    round, so only ``budget - grace`` seconds can call the task's tools at all. ``0``: no time is left for
    work. ``None`` leaves the evaluator in charge: either its trial is untimed, or what is left would not hold
    a usable tool window (``MIN_WORK_SEC``) after that grace.
    """
    if left is None:
        return None
    grace = int(settings.get(GRACE_KEY, FINALIZATION_GRACE_DEFAULT_SEC))
    room = int(time_share(left, FINAL_RESERVE_SEC))
    if room < 1:
        return 0
    budget = room - grace
    return budget if budget - grace >= MIN_WORK_SEC else None


class TrialServer(server_runner.IsolatedServer):
    """A read-only source snapshot with all mutable state in a trial directory."""

    _cancelled = None  # the trial's cancel event while it prepares; None outside that
    observation = None  # what the started server said it serves, once ``prepare`` has read it back
    released = False  # a stop that began with a live server tree confirmed its exit

    def __init__(self, repo: Path, root: Path, node: Path, settings: dict):
        self.trial_root = root
        self.node = node
        self.document = settings
        data = root / "data"
        data.mkdir()
        server_runner.seed_owner_state(data)
        path = data / "settings.json"
        raw = server_runner._settings_json_bytes(settings)
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as output:
            output.write(raw)
        super().__init__(
            repo, data, path, settings_authoritative_env=True,
            expected_settings_sha256=hashlib.sha256(raw).hexdigest(),
            stdio_path=root / "server.log",
        )

    def _env(self) -> dict:
        env = super()._env()
        # Forward the fresh settings snapshot and only the platform/egress inputs
        # required to start it. The organizer aliases and operator SDK state stop here.
        keep = {
            "PATH", "TMPDIR", "TMP", "TEMP", "LANG", "LC_ALL", "USER", "LOGNAME",
            "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy",
            "SSL_CERT_FILE", "SSL_CERT_DIR",
            "OUROBOROS_APP_ROOT", "OUROBOROS_REPO_DIR", "OUROBOROS_DATA_DIR",
            "OUROBOROS_SETTINGS_PATH", "OUROBOROS_SETTINGS_SHA256",
            "OUROBOROS_SERVER_HOST", "OUROBOROS_SERVER_PORT", "OUROBOROS_HOST_SERVICE_PORT",
            "OUROBOROS_USER_FILES_ROOT", "OUROBOROS_DELIVERABLES_ROOT",
        }
        env = {key: value for key, value in env.items() if key in keep}
        home = self.trial_root / "home"
        home.mkdir(exist_ok=True)
        env.update({
            "HOME": str(home),
            "NO_PROXY": LOCAL_NO_PROXY,
            "no_proxy": LOCAL_NO_PROXY,
            "PYTHONDONTWRITEBYTECODE": "1",
            **git_environment(self.clone),
            "OUROBOROS_SUBAGENT_WORKTREE_ROOT": str(self.trial_root / "worktrees"),
            "OUROBOROS_SUBAGENT_PROJECTS_ROOT": str(self.trial_root / "projects"),
            POLICY_ENV: str(self.clone.parent / "deployment.json"),
            CARRIED_NODE_ENV: str(self.node),
        })
        return env

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _state(self, timeout: float = 5) -> dict:
        """``IsolatedServer``'s readiness probe, stopped when the evaluator cancels the trial: a stalled boot
        then tears down at once instead of holding the teardown until the readiness timeout."""
        if self._cancelled is not None and self._cancelled.is_set():
            raise StartupCancelled("the evaluator stopped the trial while Ouroboros was starting")
        return super()._state(timeout)

    def stop(self) -> list[str]:
        """``IsolatedServer``'s stop, with what it cannot prove about the original process group.

        The shared runner stops a live leader and its restart successors. In the kit's Linux container the
        leader starts a fresh process group. Even when the runner reaps it, another group member can remain.
        Allow those children a brief read-only exit grace. A zombie cannot execute; an unreadable group
        is still unconfirmed. A leader already gone before stop remains unconfirmed because the runner
        skipped its tree. No extra signal is sent to a group whose leader is gone.
        """
        was_alive = self.alive()
        unconfirmed = super().stop()
        if not unconfirmed and not self.released and self.proc is not None:
            if not was_alive:
                unconfirmed.append("the server had already exited before its stop was requested")
            elif not self._original_group_gone():
                unconfirmed.append("the original server process group is not confirmed empty")
        self.stop_unconfirmed = unconfirmed
        self.released = not unconfirmed
        return unconfirmed

    def _original_group_gone(self) -> bool:
        """Whether the original server process group has no member that can still execute.

        A read-only, bounded wait on the group's own children; an unreadable census answers live, so an
        unknown group stays unconfirmed rather than becoming an empty one.
        """
        pgid, deadline = self.proc.pid, time.monotonic() + GROUP_SETTLE_SEC
        while process_group_has_live_members(pgid):
            if time.monotonic() >= deadline:
                return False
            time.sleep(GROUP_POLL_SEC)
        return True

    def _call(self, method: str, path: str, payload: dict | None = None, *, timeout: float = 5) -> dict:
        """One local request: ``{"status", "body"}``, with status 0 when nothing answered (a torn reply too)."""
        try:
            return server_runner._api_status(self.base_url, method, path, payload, timeout=timeout)
        except (OSError, http.client.HTTPException):  # includes a torn reply (IncompleteRead)
            return {"status": 0, "body": {}}

    def read(self, path: str) -> dict | None:
        """One idempotent local GET: its body, or None when it did not answer this time (nothing answered,
        a timeout, or a 5xx such as the task store still importing). A 4xx will not change by asking
        again and raises."""
        reply = self._call("GET", path)
        if reply["status"] == 0 or reply["status"] >= 500:
            return None
        if reply["status"] >= 400:
            raise RuntimeError(f"Ouroboros answered {reply['status']}")
        return reply["body"]

    def prepare(self, servers: list[dict], cancelled) -> None:
        """Start the real server, turn off the host-only skills and let task MCP discovery settle before
        submitting. A request that does not answer is asked again until the settle deadline, and a cancelled
        trial stops waiting for a stalled boot. A server is ready only when its tools are complete AND
        published: a listing kept in memory after a failed catalog publication is not loaded by a fresh
        worker, so the trial would start without its task tools."""
        self._cancelled = cancelled
        try:
            self.start(ready_timeout=100)
        finally:
            self._cancelled = None
        skills, expected = list(policy.HOST_SKILLS), {row["id"] for row in servers}
        deadline = time.monotonic() + SETTLE_SEC
        while not cancelled.is_set():
            skills = [name for name in skills if not self._skill_off(name)]
            status = self.read("/api/mcp/status") or {}
            ready = {row["id"] for row in status.get("servers", [])
                     if row.get("complete") and not row.get("publication_error")}
            if not skills and expected <= ready:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("PLE task tools did not settle")
            time.sleep(0.5)
        else:
            return
        self._hold_to_profile(cancelled, deadline)

    def _hold_to_profile(self, cancelled, deadline: float) -> None:
        """Read back what the settled server serves, directly at its own address, before the task is sent.

        A trial is not spent on a server that serves other settings than its document, another data
        root, or a web route the method did not open (``DECLARED_DOORS``). A read that does not
        answer is asked again until the settle deadline, then counts as not observed."""
        chosen = [key for key in self.document if not key.startswith("_")]
        while True:
            seen = run_profile.observe_server(
                self.base_url, expected=run_profile.expected_values(self.document), chosen=chosen,
                data_root=self.data_root, no_web=policy.withheld_tools(), timeout=10)
            if seen["available"] or cancelled.is_set() or time.monotonic() >= deadline:
                break
            time.sleep(0.5)
        seen["declared_web_routes"] = sorted(set(seen["refuse"]) & DECLARED_DOORS)
        seen["refuse"] = sorted(set(seen["refuse"]) - DECLARED_DOORS)
        self.observation = seen
        report("server_observation", seen)
        if seen["refuse"] and not cancelled.is_set():
            raise RuntimeError("the trial server does not serve the trial's settings")

    def _skill_off(self, name: str) -> bool:
        """True once the skill is off or absent; False when the request did not answer."""
        reply = self._call("POST", f"/api/skills/{name}/toggle", {"enabled": False}, timeout=10)
        if reply["status"] == 404 or (reply["status"] == 200 and reply["body"].get("enabled") is False):
            return True
        if reply["status"] == 0 or reply["status"] >= 500:
            return False
        raise RuntimeError("could not disable a host-only skill")

    def submit(self, description: str, effort: str, budget: int | None, cancelled) -> str:
        """Admit the trial's task exactly once. Its id is chosen here, so an admission whose reply was lost is
        looked up instead of being sent again. ``budget`` None sets no deadline."""
        scratch = self.trial_root / "scratch"
        scratch.mkdir()
        task_id = secrets.token_hex(8)
        body = {
            "task_id": task_id,
            "description": description,
            "workspace_root": str(scratch),
            "workspace_mode": "external",
            "memory_mode": "empty",
            "reasoning_effort": effort,
            "actor_id": "ple",
            "source": "ple",
            "allowed_resources": {"web": False},
            "disabled_tools": list(policy.withheld_tools()),
            # The graded work is written through the task's MCP servers, so the host observes no local file or
            # effect: without this the required result review would find nothing to review on every trial.
            "review_answer": True,
        }
        if budget is not None:
            body.update(execution_timeout_sec=budget, timeout_sec=budget)
        status = self._call("POST", "/api/tasks", body, timeout=15)["status"]
        if 200 <= status < 300:
            return task_id
        if 400 <= status < 500:
            raise RuntimeError(f"Ouroboros refused the PLE task ({status})")
        deadline = time.monotonic() + ADMISSION_CHECK_SEC  # lost reply or unconfirmed admission
        while not cancelled.is_set() and time.monotonic() < deadline:
            if self._call("GET", self.task_path(task_id))["status"] == 200:
                return task_id
            time.sleep(1)
        raise RuntimeError("PLE task admission is unconfirmed")

    @staticmethod
    def task_path(task_id: str) -> str:
        return "/api/tasks/" + urllib.parse.quote(task_id, safe="")

    def result(self, task_id: str) -> dict | None:
        return self.read(self.task_path(task_id))

    def usage(self) -> dict | None:
        """Tokens measured so far for the whole isolated trial: the physical-attempt ledger of this server, so
        the task, its helpers, reviews and Safety, with cached input inside the prompt total. None while
        accounting is unavailable: unknown spend is never reported as zero."""
        reply = self._call("GET", "/api/cost-breakdown")
        body = reply["body"]
        if reply["status"] != 200 or not (body.get("accounting") or {}).get("available"):
            return None
        return {
            "input_tokens": int(body.get("total_prompt_tokens") or 0),
            "output_tokens": int(body.get("total_completion_tokens") or 0),
            "cache_read_tokens": int(body.get("total_cached_tokens") or 0),
        }


def source_provenance(repo: Path) -> tuple[str, str]:
    """Submitted source commit and the source-only Git commit the runtime can read."""
    submitted = (repo.parent / "submitted-source-sha").read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[0-9a-f]{40}", submitted):
        raise ValueError("invalid submitted source SHA in the installation")
    runtime = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], env=os.environ | git_environment(repo),
        text=True, timeout=5,
    ).strip()
    return submitted, runtime

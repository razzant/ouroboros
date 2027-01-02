"""The Ouroboros hybrid agent of OSWorld 2.1: one task handed to the Ouroboros that lives in the task's VM.

It stands beside the official ``hybrid_agents/codex`` and is called the same way: ``predict`` once per task (once per
phase of a phased task), official evaluation only after it returns ``["DONE"]``. Every other ending raises, and the
official runner records it in ``error.json`` without an evaluation."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import pathlib
import threading
import time
import uuid
from typing import Any, Callable, ContextManager, Iterable, Iterator, Mapping

logger = logging.getLogger("desktopenv.agent.ouroboros")

# The official Codex agent's own words around a task, so both harnesses read the same text.
CLOSING = ("\n\nComplete the task through the available computer-use tools. Do not merely describe the steps. "
           "If sudo is required, the computer password is {password!r}.")
ASK_USER = ("\n\nA task user is available for clarification through this native shell command:\n"
            "python3 {helper} 'your question'\n"
            "Use it when information or files are missing or you need the user's decision. Wait for its answer, then "
            "continue the task in this session. Do not merely put a question in your final answer or invent missing user facts. "
            "This asks the task's user; it does not provide computer-control capabilities.")
SILENCES = {"ssh", "guest", "server_unreachable"}  # nobody answered; any other error is the guest's own refusal
REPEAT_PAUSES_SEC = (2, 5, 15, 30, 60, 120)  # a silence of a few minutes does not cost a two-hour attempt
OWN_ENDINGS = {"ok", "degraded"}  # execution states of a task that ended by its own decision
TIME_STOPS = {"deadline_local", "finalization_grace", "absolute_ceiling"}  # the loop's own deadline and the supervisor's


class OuroborosExecutionError(RuntimeError):
    """The attempt ended without a completed task; the official runner stores ``error_kind`` and ``detail``."""

    def __init__(self, message: str, *, error_kind: str, detail: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.error_kind = error_kind
        self.detail = dict(detail or {})


class Request:
    """One SSH stdin message. Invoke asks a non-terminal for one byte every 10 ms, which would take minutes
    for a task with a long instruction. Give it one complete JSON object, then EOF."""

    def __init__(self, request: Mapping[str, Any]) -> None:
        self.payload = json.dumps(request)

    def read(self, _size: int = -1) -> str:
        message, self.payload = self.payload, ""
        return message


class Guest:
    """``v2_guest`` commands over one SSH connection. Each is safe to repeat, so one that got no answer (a dropped
    connection, a command that crashed, a server too busy to reply) is asked again before it ends an attempt."""

    def __init__(self, connection: Any, install: str) -> None:
        self.connection, self.install = connection, install

    def call(self, command: str, *, timeout: float = 180.0, patient: bool = True, **request: Any) -> dict[str, Any]:
        pauses = iter(REPEAT_PAUSES_SEC if patient else ())
        while True:
            try:
                return self._ask(command, timeout, request)
            except OuroborosExecutionError as silence:
                pause = next(pauses, None)
                if pause is None or silence.error_kind not in SILENCES:
                    raise
                logger.warning("no answer to %s (%s); again in %s s", command, silence.error_kind, pause)
                time.sleep(pause)
                if silence.error_kind == "ssh":
                    with contextlib.suppress(Exception):
                        self.connection.close()
                        self.connection.open()

    def _ask(self, command: str, timeout: float, request: Mapping[str, Any]) -> dict[str, Any]:
        line = f"cd {self.install}/src && {self.install}/venv/bin/python -m devtools.benchmarks.osworld.v2_guest {command}"
        try:
            done = self.connection.run(line, in_stream=Request(request), hide=True, warn=True, timeout=timeout)
        except Exception as exc:  # fabric reports a lost transport as any of a dozen types
            raise OuroborosExecutionError(f"SSH command {command} failed: {type(exc).__name__}", error_kind="ssh") from None
        try:
            reply = json.loads((done.stdout or "").rstrip("\r\n").rsplit("\n", 1)[-1])
        except (IndexError, ValueError):
            raise OuroborosExecutionError(f"{command} left no answer (exit {done.exited})", error_kind="guest",
                                          detail={"stderr": (done.stderr or "")[-1500:]}) from None
        if "error" in reply:
            raise OuroborosExecutionError(f"{command}: {reply['error']['message']}", error_kind=reply["error"]["kind"])
        return reply


@contextlib.contextmanager
def file_transfer(connection: Any, seconds: float = 300.0) -> Iterator[None]:
    """SFTP has no time limit of its own. With a VM that has vanished it would wait for ever, and hold its worker and the bill."""
    limit = threading.Timer(seconds, connection.close)
    limit.daemon = True
    limit.start()
    try:
        yield
    finally:
        limit.cancel()
        limit.join(30)  # official code closes the connection next, and two closings at once can raise


def secret_values(keys: Iterable[str], logins: Iterable[str] = ()) -> list[str]:
    """What to take out of texts, the longest first because one key can begin with another. A word shorter than six letters
    or a number (EMPTY, 123456) is the placeholder of a local gateway: it is no secret, and replacing it would spoil every
    record. The login of a proxy is a secret whatever it looks like, but only as it is written, ``user:password@``: its
    password alone can be any word, the role of a message or the kind of an error too."""
    real = {key for key in map(str.strip, keys) if len(key) >= 6 and not key.isdecimal()}
    return sorted(real.union(logins), key=len, reverse=True)


def redact(value: Any, keys: list[str]) -> Any:
    """``value`` without the keys, wherever a text stands in it. Numbers and field names stay as they are."""
    if isinstance(value, str):
        for key in keys:
            value = value.replace(key, "***REDACTED***")
    elif isinstance(value, dict):
        return {name: redact(item, keys) for name, item in value.items()}
    elif isinstance(value, list):
        return [redact(item, keys) for item in value]
    return value


def save(path: pathlib.Path, document: Any, *, keys: list[str] | None = None) -> None:
    """Write a record whole or not at all: other workers read some of them, and a stop can come at any moment."""
    part = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    try:
        part.write_text(json.dumps(redact(document, keys or []), indent=2, default=str), encoding="utf-8")
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def record_failure(directory: str | None, kind: str) -> None:
    """Put the outcome of an attempt on record the moment it is known, before any cleanup: a stop in between must not buy
    the task another attempt. The first word stands. The official runner's full report joins it later."""
    if directory and not (path := pathlib.Path(directory) / "error.json").exists():
        save(path, {"status": "error", "error_kind": kind})


def verified_image(guest: Guest, plan: Mapping[str, Any]) -> dict[str, Any]:
    """The VM must hold exactly what the launcher admitted. Every later task boots the same image, so a mismatch ends
    the run: the official worker lets ``SystemExit`` through after closing the VM. Once a VM of this image has passed
    (``image_record``), the image is right: then the task's setup or an earlier phase made the difference, and only
    that attempt ends."""
    record = pathlib.Path(plan["image_record"])
    try:
        seen = guest.call("facts", driver=plan["driver"], codex=plan["codex"])
    except OuroborosExecutionError as exc:
        if exc.error_kind == "guest" and not record.exists():
            raise SystemExit(f"the VM image has no working Ouroboros of this run: {exc} {exc.detail}") from None
        raise
    wrong = [f"{name}: expected {want}, found {have}" for name, want, have in (
        ("Ouroboros commit", plan["source_commit"], seen["source_commit"]), ("clean source tree", True, seen["source_clean"]),
        ("desktop driver", plan["driver_version"], seen["driver_version"]),
        ("base AMI", plan["base_ami"], seen["image"].get("base_ami"))) if want != have]
    if wrong and not record.exists():
        raise SystemExit("the VM image does not belong to this run: " + "; ".join(wrong))
    if wrong:
        raise OuroborosExecutionError("the installation was changed in this VM: " + "; ".join(wrong),
                                      error_kind="installation_changed")
    if not record.exists():
        save(record, seen)
    if json.loads(record.read_text(encoding="utf-8")) != seen:
        raise OuroborosExecutionError("the VM differs from the first one of this image", error_kind="installation_changed")
    return seen


class OuroborosAgent:
    """Official agent interface: ``reset``, ``predict``; the official loop sets ``env`` and ``result_dir``."""

    def __init__(self, plan: Mapping[str, Any], *, secrets: Mapping[str, str], keys: list[str], password: str,
                 connect: Callable[[], ContextManager[Any]], ask_user: Callable[[Any, str, str], ContextManager[Any]],
                 checkpoint_steps: Callable[[Any], list[int]], evaluate_step: Callable[[Any, str, int], Any],
                 poll_sec: float = 3.0) -> None:
        self.plan, self.secrets, self.password = plan, dict(secrets), password
        self.keys = keys  # for the records on this host; nothing of it goes to the VM
        self.connect, self.ask_user = connect, ask_user
        self.checkpoint_steps, self.evaluate_step, self.poll_sec = checkpoint_steps, evaluate_step, poll_sec
        self.env: Any = None
        self.result_dir: str | None = None
        self.episode = 0
        self.remaining: float | None = float(plan["settings"]["TOTAL_BUDGET"])

    def reset(self, *_args: Any, **_kwargs: Any) -> None:
        return None  # each ``predict`` starts a server of its own

    def predict(self, instruction: str, obs: Any = None, *_args: Any, **_kwargs: Any) -> tuple[str, list[str]]:
        del obs
        self.episode += 1
        folder = pathlib.Path(str(self.result_dir)) / "ouroboros" / str(self.episode)
        folder.mkdir(parents=True)
        root, task_id = f"{self.plan['install']}/runs/{uuid.uuid4().hex[:12]}", uuid.uuid4().hex[:16]
        run: dict[str, Any] = {"root": root, "task_id": task_id, "server_started": False, "checkpoints": []}
        with self.connect() as connection:
            guest = Guest(connection, self.plan["install"])
            try:
                run["image"] = verified_image(guest, self.plan)
                task = self._run_task(guest, root, task_id, instruction, run)
            except BaseException as exc:
                run["error"] = {"type": type(exc).__name__, "kind": getattr(exc, "error_kind", "unexpected"), "message": str(exc)}
                save(folder / "run.json", run, keys=self.keys)
                if isinstance(exc, Exception) and run["server_started"]:  # on a process stop the worker just closes the VM
                    with contextlib.suppress(Exception):
                        guest.call("cancel", patient=False, root=root, task_id=task_id)
                        if "terminal" not in run:
                            self._record(guest, root, task_id, run, patient=False)
                            save(folder / "run.json", run, keys=self.keys)
                    self._collect(guest, root, folder)
                raise
            save(folder / "run.json", run, keys=self.keys)
            self._collect(guest, root, folder)
        return json.dumps({"ok": True, "episode": self.episode, "elapsed_sec": run["elapsed_sec"], "rounds": run["rounds"],
                           "answer": str(task.get("result") or "")[:2000]}), ["DONE"]

    @contextlib.contextmanager
    def _record_before_cleanup(self) -> Iterator[None]:
        try:
            yield
        except Exception as exc:
            record_failure(self.result_dir, getattr(exc, "error_kind", "unexpected"))
            raise

    def _run_task(self, guest: Guest, root: str, task_id: str, instruction: str, run: dict[str, Any]) -> dict[str, Any]:
        if self.remaining is None:
            raise OuroborosExecutionError("cannot read the preceding phase's costs", error_kind="accounting_unavailable")
        if self.remaining <= 0:
            raise OuroborosExecutionError("previous phases used the task budget", error_kind="budget_exhausted")
        simulator = getattr(self.env, "user_simulator", None)
        user = self.ask_user(simulator, root, str(self.result_dir)) if simulator is not None else contextlib.nullcontext()
        with user as bridge, self._record_before_cleanup():
            question = instruction + CLOSING.format(password=self.password)
            environment = dict(self.plan["desktop"])
            if bridge is not None:
                question += ASK_USER.format(helper=bridge.helper)
                environment["OSWORLD_USER_SIM_DIR"] = bridge.remote_root
            run["budget_usd"] = self.remaining
            settings = {**self.plan["settings"], "TOTAL_BUDGET": self.remaining, "OUROBOROS_PER_TASK_COST_USD": self.remaining}
            run["server_started"] = True  # from here on the VM may hold our server, its logs and the model's key
            run.update(guest.call("start", timeout=900, root=root, settings=settings, secrets=self.secrets,
                                  environment=environment, withheld_tools=self.plan["withheld_tools"]))
            began = time.monotonic()  # before the task is asked for: it may already run while its reply gets lost
            guest.call("submit", root=root, body={**self.plan["task_body"], "task_id": task_id, "description": question})
            self._follow(guest, root, task_id, bridge, run, began)
            return self._completed_task(self._record(guest, root, task_id, run))

    @staticmethod
    def _completed_task(final: dict[str, Any]) -> dict[str, Any]:
        ended = final["terminal"]
        if ended["status"] != "completed" or ended["truncated"] or ended["execution_status"] not in OWN_ENDINGS:
            reason = ended["reason_code"] or ended["status"]
            if reason == "llm_api_error":
                # The shared receipt excludes a prompt the service refused for its size.
                provider = final["receipt"].get("provider_failure")
                if provider == "":
                    reason = "context_overflow"
                elif provider == "llm_api_error":
                    reason = "provider_failure"
            raise OuroborosExecutionError(
                f"the task did not finish by its own decision: {reason}", detail=ended,
                error_kind="task_timeout" if reason in TIME_STOPS else reason)
        if final["receipt"].get("used_model_is_the_pinned_one") is not True:
            raise OuroborosExecutionError("the task's record does not name the measured model", error_kind="model_mismatch",
                                          detail=final["receipt"])
        return final["task"]

    def _record(self, guest: Guest, root: str, task_id: str, run: dict[str, Any], *, patient: bool = True) -> dict[str, Any]:
        """Keep the task's own record beside the official files, however the attempt ended, and what it leaves of the budget.

        The bill is read as the runtime reads it for its own cap: known costs count. What it merely holds for a call that
        failed or that a pause cut (its upper bound, or nothing at all) is noted and does not count. So a finished task is
        evaluated whatever its last call cost, and an empty budget stops the next phase."""
        final = guest.call("result", patient=patient, root=root, task_id=task_id, model=self.plan["model"],
                           withheld_tools=self.plan["withheld_tools"])
        run["terminal"], run["receipt"], task = final["terminal"], final["receipt"], final["task"]
        save(pathlib.Path(str(self.result_dir)) / "ouroboros" / str(self.episode) / "task.json", task, keys=self.keys)
        presentation = task.get("cost_presentation") or {}
        # The root presentation retains a priced zero alongside an unpriced call. The legacy scalar loses that zero.
        accounted = presentation.get("tracked_amount", task.get("accounted_upper_bound_usd_with_children"))
        held = (task.get("reserved_usd") or 0.0) + (task.get("unresolved_upper_bound_usd") or 0.0)
        run["calls_without_a_bill"] = bool(held or presentation.get("has_unpriced") or run.get("missing_prices"))
        if task.get("cost_accounting_status") == "unavailable" or task.get("ledger_integrity_degraded"):
            run["spent_usd"] = self.remaining = None  # nobody can say what the next phase may spend
        else:  # a ledger without a single known price is readable: none of the budget is known to be gone
            run["spent_usd"] = None if accounted is None else max(0.0, round(accounted - held, 12))
            self.remaining = round(run["budget_usd"] - (run["spent_usd"] or 0.0), 12)
        return final

    def _collect(self, guest: Guest, root: str, folder: pathlib.Path) -> None:
        with contextlib.suppress(Exception):  # traces explain an attempt, they do not decide it
            packed = guest.call("collect", patient=False, root=root)
            with file_transfer(guest.connection):
                guest.connection.get(packed["archive"], str(folder / "logs.tar.gz"))

    def _follow(self, guest: Guest, root: str, task_id: str, bridge: Any, run: dict[str, Any], began: float) -> None:
        """Wait for the task's own end within the wall-clock limit. Only an evaluation pause of ours stops this clock:
        the runtime's own limit also stands still while a model sleeps or a quota is awaited."""
        held, due = 0.0, self.checkpoint_steps(self.env)
        while True:
            if bridge is not None:
                bridge.raise_if_failed()
            state = guest.call("poll", root=root, task_id=task_id)
            self._judge(state, time.monotonic() - began - held, run)
            if state["ended"]:
                return
            if due and state["rounds"] > due[0]:  # round N+1 was asked for, so the actions of round N are done
                asked = guest.call("pause", root=root, task_id=task_id, request_id=f"osworld-step-{due[0]}")
                if asked["state"] == "paused":
                    held += self._evaluate_paused(guest, root, task_id, due.pop(0), asked["fence_id"], began + held, run)
            time.sleep(self.poll_sec)

    def _judge(self, state: Mapping[str, Any], elapsed: float, run: dict[str, Any]) -> None:
        """Whichever poll shows that a running attempt is over, one during a pause too, ends it here."""
        run["elapsed_sec"], run["rounds"] = round(elapsed, 1), state["rounds"]
        run["missing_prices"] = state["missing_prices"]
        if elapsed > self.plan["timeout_sec"]:
            outage = state["model_failing"] and not state["ended"] and not state["out_of_money"]
            raise OuroborosExecutionError(f"no result within {self.plan['timeout_sec']} s",
                                          error_kind="provider_outage" if outage else "task_timeout")
        if state["unpriced"] and not state["ended"]:
            raise OuroborosExecutionError("the model service names no prices any more, so no spending cap can hold",
                                          error_kind="unpriced")
        if state["out_of_money"] and not state["ended"]:
            raise OuroborosExecutionError("the task used up its budget and waits for more", error_kind="budget_paused")

    def _evaluate_paused(self, guest: Guest, root: str, task_id: str, step: int, fence_id: str, since: float,
                         run: dict[str, Any]) -> float:
        """One official intermediate evaluation while the whole task stands still; returns the seconds it surely stood."""
        began = time.monotonic()  # the clock of the attempt stands from here on, however long this poll takes
        state = guest.call("poll", root=root, task_id=task_id)
        self._judge(state, began - since, run)
        run["checkpoints"].append({"step": step, "rounds": state["rounds"]})
        self.evaluate_step(self.env, str(self.result_dir), step)
        held = time.monotonic() - began  # from here the task may run again, whenever the answer to Resume arrives
        run["checkpoints"][-1]["held_sec"] = round(held, 1)
        guest.call("resume", root=root, task_id=task_id, fence_id=fence_id)
        return held

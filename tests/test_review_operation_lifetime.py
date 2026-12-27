"""An already-paid review operation owns its wait, controls and lifetime past its author.

Real consumers only: the substrate runner and custody seam dispatch the panel,
the real ``model_waitable`` wrapper parks a reviewer on a quota refusal inside
the operation's own ``TaskModelWait``, and the gateway/supervisor seams decide
and publish exactly as the Web/Host ingress would.
"""

from __future__ import annotations

import dataclasses
import json
import os
import queue
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from ouroboros import config, model_wait, review_operation
from ouroboros.model_wait import model_waitable
from ouroboros.review_substrate import ReviewRequest, ReviewSlot, run_review_request
from ouroboros.task_results import load_task_result, write_task_result

MODEL = "claudexor::codex=exact-model"
OTHER_MODEL = "claudexor::codex=replacement-model"
TASK = "author-root"


def until(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.01)
    raise AssertionError("expected operation state did not arrive")


def _quota_error(role):
    from ouroboros.llm_claudexor import ClaudexorModelError

    error = ClaudexorModelError({"code": "subscription_window_exhausted", "message": "quota window", "context": {}},
                                model_role=role)
    error.physical_attempt_capture = SimpleNamespace(state="released", attempt_id="", provider_status_code=None)
    return error


class QuotaModel:
    """One quota refusal per panel, then a PASS; catalog availability gated by ``ready``."""

    def __init__(self):
        self.ready = threading.Event()
        self.calls = []
        self._refused = set()
        self._lock = threading.Lock()

    @model_waitable
    def chat(self, messages, model, model_role="", **kwargs):
        subject = json.dumps(messages)
        with self._lock:
            self.calls.append({"model": model, "role": model_role, "subject": subject})
            first = subject not in self._refused
            self._refused.add(subject)
        if first:
            raise _quota_error(model_role)
        return ({"content": json.dumps({"verdict": "PASS", "findings": [], "summary": f"{model} passes"})},
                {"prompt_tokens": 3, "completion_tokens": 2})

    def claudexor_model_sources(self):
        return {"sources": [{"id": "codex", "credentialHarness": "fixture-harness"}]}

    def claudexor_model_catalog(self, source, account=None, *, requested_model=None):
        models = [{"id": requested_model}] if self.ready.is_set() else []
        return {"source": source, "credentialProfileId": account or "account-a", "models": models}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0.005)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0.005)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_MAX_SEC", 0.01)
    root = tmp_path / "data"
    root.mkdir()
    write_task_result(root, TASK, "running", chat_id=7)
    ctx = SimpleNamespace(task_id=TASK, task_attempt=1, drive_root=root, budget_drive_root=root,
                          task_metadata={}, pending_events=[], event_queue=None)
    model = QuotaModel()
    yield SimpleNamespace(root=root, ctx=ctx, model=model, events=queue.Queue())
    model.ready.set()
    until(lambda: not [op for op in review_operation._LIVE.values() if op.task_id == TASK], timeout=15)


def _request(subject="complete answer", retry_key="acceptance-op-one", *, drain=True):
    return ReviewRequest(surface="task_acceptance", task_id=TASK, goal="goal", subject=subject, messages=[subject],
                         evidence={"requirement": "exact"}, retry_key=retry_key,
                         drain_deadline=time.monotonic() if drain else None)


def _slot(slot_id="one"):
    return ReviewSlot(slot_id=slot_id, model=MODEL, effort="high", timeout_sec=30)


def _rows(root, state="waiting"):
    waits = (load_task_result(root, TASK) or {}).get("model_waits") or {}
    return [row for row in waits.values() if row.get("state") == state and row.get("review_operation")]


def _settled_rows(root):
    """Waiting rows past their last waiting publication.

    A parked reviewer publishes its row, then republishes it at the next revision
    once its credential-harness lookup lands; a copy taken earlier is a stale
    event its live operation has already superseded.
    """
    return [row for row in _rows(root) if row.get("credential_harness")]


def _collect(run, f):
    """Collect the run's one recorded seat through the per-seat collector every surface shares,
    from its recorded request, roster row and frozen actor row (no new send)."""
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.triad_review import parse_review_findings

    payload = json.loads(json.dumps(dataclasses.asdict(run)))
    roster = payload["slot_roster"][0]
    slot = ReviewSlot(**{**roster, "route": ReviewRouteKind(roster["route"])})
    actor, fact = review_operation._collect_pending_row(
        f.root, ReviewRequest(**payload["request"]), slot, payload["actors"][0], f.ctx, None)
    return parse_review_findings(actor.raw_text)[2], fact


def _parent(f, **task):
    return model_wait.task_model_wait_scope(task={"id": TASK, "chat_id": 7, "_attempt": 1, **task},
                                            drive_root=f.root, event_queue=f.events, worker_slot_held=False)


def test_reviewer_wait_outlives_the_author_scope_and_closes_only_after_settlement(env):
    f = env
    with _parent(f) as parent:
        first = run_review_request(_request(), slots=[_slot()], drive_root=f.root, usage_ctx=f.ctx, llm=f.model)
        row = until(lambda: _rows(f.root))[0]
    assert parent.closed, "the author's own scope ended normally"
    block = row["review_operation"]
    assert block["owner_id"] != parent.owner_id and row["model_wait_owner_id"] == block["owner_id"]
    assert block["controller"]["pid"] == os.getpid() and block["slot_id"] == "one" and block["chat_id"] == 7
    operation = review_operation._LIVE[block["owner_id"]]
    time.sleep(0.15)
    assert _rows(f.root) and not operation.closed, "the author's close is not the panel's"
    # The pointer named the operation BEFORE the first send. (Task acceptance also retained a checkpoint
    # source with operation ids minted ahead of dispatch; that checkpoint left with the acceptance machine.)
    entry = load_task_result(f.root, TASK)["review_operations"][block["owner_id"]]
    assert entry["state"] == "dispatched" and entry["retained_at" if "retained_at" in entry else "recorded_at"]
    assert entry["controller"] == block["controller"] and block["controller"]["birth"]
    f.model.ready.set()
    until(lambda: operation.closed)
    resolved = [r for r in (load_task_result(f.root, TASK)["model_waits"] or {}).values()
                if r["wait_id"] == row["wait_id"]][0]
    assert resolved["state"] == "resolved" and resolved["resolution"] == "resource_available"
    # Every surface's pointer goes when its operation closes; the answer is then collected free.
    until(lambda: block["owner_id"] not in (load_task_result(f.root, TASK).get("review_operations") or {}))
    assert _collect(first, f) == ("PASS", review_operation.COLLECTED)
    assert len(f.model.calls) == 2, "one refused attempt and one answer; collection bought nothing"


def test_author_execution_scope_is_stripped_while_operation_clocks_bound_the_drain(env, monkeypatch):
    f = env
    timer = threading.Timer(0.4, f.model.ready.set)
    timer_started = False
    catalog = f.model.claudexor_model_catalog

    def observe_wait(*args, **kwargs):
        nonlocal timer_started
        response = catalog(*args, **kwargs)
        if not timer_started:
            # Start the recovery window after quota_enter, not during panel setup.
            assert response["models"] == []
            timer.start()
            timer_started = True
        return response

    monkeypatch.setattr(f.model, "claudexor_model_catalog", observe_wait)
    try:
        with _parent(f) as parent:
            # An author tool-call execution deadline far shorter than the reviewer's quota wait.
            with model_wait.execution_deadline_scope(model_wait.monotonic_now() + 0.05):
                result = run_review_request(_request(drain=False), slots=[_slot()], drive_root=f.root,
                                            usage_ctx=f.ctx, llm=f.model)
            assert parent.paused_seconds() == 0.0, "the reviewer's quota wait is the operation's clock"
    finally:
        timer.cancel()
        if timer_started:
            timer.join()
    actor = result.actors[0]
    assert actor["status"] == "ok" and actor["parsed"]["verdict"] == "PASS", actor
    events = [f.events.get_nowait() for _ in range(f.events.qsize())]
    resolved = [e for e in events if e.get("state") == "resolved" and e.get("review_operation")]
    assert resolved and resolved[-1]["resolution"] == "resource_available"
    assert resolved[-1]["quota_clock"]["elapsed_sec"] >= 0.2, "the union clock is the operation's own"


def test_explicit_calendar_deadline_still_bounds_the_reviewer_wait(env, monkeypatch):
    from ouroboros import deadline_utils

    f = env
    minted, real_now = datetime.now(timezone.utc), deadline_utils.utc_now
    deadline = (minted + timedelta(seconds=0.4)).isoformat()
    setup = []
    catalog = f.model.claudexor_model_catalog

    def observe_wait(*args, **kwargs):
        if not setup:
            # Open the calendar window after the refused send parked, not during panel setup.
            assert len(f.model.calls) == 1
            setup.append(real_now() - minted)
        return catalog(*args, **kwargs)

    monkeypatch.setattr(f.model, "claudexor_model_catalog", observe_wait)
    # The operation snapshots this deadline before setup; its calendar stands still until the wait.
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: real_now() - setup[0] if setup else minted)
    with _parent(f, deadline_at=deadline):
        result = run_review_request(_request(drain=False), slots=[_slot()], drive_root=f.root,
                                    usage_ctx=f.ctx, llm=f.model)
    assert result.actors[0]["status"] == "error"
    waits = load_task_result(f.root, TASK)["model_waits"].values()
    assert [row["resolution"] for row in waits] == ["deadline"]
    assert len(f.model.calls) == 1, "an interrupted wait never re-sends"


@pytest.mark.parametrize("stop", ["cancel", "settled_cancel", "owner_restart"])
def test_stop_restart_and_settled_cancellation_bind_the_operation(env, stop, monkeypatch):
    f = env
    with _parent(f) as parent:
        run_review_request(_request(), slots=[_slot()], drive_root=f.root, usage_ctx=f.ctx, llm=f.model)
        row = until(lambda: _rows(f.root))[0]
    operation = review_operation._LIVE[row["review_operation"]["owner_id"]]
    assert parent.closed and operation.control() is None
    if stop == "cancel":
        from ouroboros.cancel_intents import request_cancel

        request_cancel(f.root, TASK, reason="owner stop", source="test")
    elif stop == "settled_cancel":
        write_task_result(f.root, TASK, "cancelled")
    else:
        from ouroboros import server_restart
        import threading
        monkeypatch.setattr(server_restart, "DATA_DIR", f.root)
        monkeypatch.setattr(server_restart, "_OWNER_STOP_BEGAN", threading.Event())
        server_restart._OWNER_STOP_BEGAN.set()
    until(lambda: operation.closed)
    expected = "owner_restart" if stop == "owner_restart" else "cancelled"
    assert operation.control() == expected
    resolved = [r for r in load_task_result(f.root, TASK)["model_waits"].values() if r["wait_id"] == row["wait_id"]]
    assert resolved[0]["resolution"] == expected and len(f.model.calls) == 1
    if stop == "settled_cancel":
        # Latched: a later read still refuses even if the settled status were rewritten.
        write_task_result(f.root, TASK, "completed")
        assert operation.control() == "cancelled"


def _decision(row, request_id, **action):
    body = {"request_id": request_id, "decision_id": f"model_wait:{TASK}:{row['wait_id']}",
            "revision": row["revision"], "action": "retry"}
    body.update(action)
    return body


def _supervisor_ctx(root, forwarded):
    from ouroboros.utils import append_jsonl

    return SimpleNamespace(RUNNING={}, DRIVE_ROOT=root, append_jsonl=append_jsonl,
                           bridge=SimpleNamespace(push_log=forwarded.append))


def test_an_addressed_quiet_review_wait_can_be_verified_without_an_attention_offer(env):
    from ouroboros.gateway.main_decisions import owner_actions
    from ouroboros.gateway.tasks import _task_get_response

    f = env
    with _parent(f, chat_id=1):
        run_review_request(_request(), slots=[_slot()], drive_root=f.root, usage_ctx=f.ctx, llm=f.model)
        row = until(lambda: _settled_rows(f.root))[0]
    write_task_result(f.root, TASK, "completed", chat_id=1, result="answer")
    wait_id = row["wait_id"]
    assert row["requires_owner_action"] is False and row["auto_continue"] is True
    assert owner_actions({"task_attempt": 1, "model_waits": {wait_id: row}})[0] == {}

    request = SimpleNamespace(path_params={"task_id": TASK}, query_params={"review_wait": wait_id},
                              app=SimpleNamespace(state=SimpleNamespace(drive_root=f.root)))
    response = _task_get_response(request)
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    assert json.loads(response.body) == {
        "review_wait": {"task_id": TASK, "chat_id": 1, "project_id": "", "wait": row},
    }
    operation = review_operation._LIVE[row["model_wait_owner_id"]]
    f.model.ready.set()
    until(lambda: operation.closed)
    assert json.loads(_task_get_response(request).body) == {"review_wait": None}


def test_owner_controls_reach_the_exact_live_operation_after_author_end(env, monkeypatch):
    from ouroboros.gateway import task_model_wait as gateway
    from supervisor import queue as task_queue
    from supervisor.task_model_wait import handle_task_model_wait

    f = env
    monkeypatch.setattr(task_queue, "RUNNING", {})
    with _parent(f) as parent:
        run_review_request(_request("answer A", "wave-a"), slots=[_slot()], drive_root=f.root,
                           usage_ctx=f.ctx, llm=f.model)
        run_review_request(_request("answer B", "wave-b"), slots=[_slot()], drive_root=f.root,
                           usage_ctx=f.ctx, llm=f.model)
        until(lambda: len(_settled_rows(f.root)) == 2)
    write_task_result(f.root, TASK, "completed", result="answer B")
    rows = {row["review_operation"]["retry_key"]: row for row in _settled_rows(f.root)}
    op_a = review_operation._LIVE[rows["wave-a"]["review_operation"]["owner_id"]]
    op_b = review_operation._LIVE[rows["wave-b"]["review_operation"]["owner_id"]]
    # The supervisor publishes a live operation's waiting row although the author ended.
    forwarded = []
    sup = _supervisor_ctx(f.root, forwarded)
    event = {"type": "task_model_wait", "task_id": TASK, **rows["wave-a"]}
    handle_task_model_wait(event, sup)
    assert len(forwarded) == 1 and forwarded[0]["chat_id"] == 7
    # A stale revision is refused; the exact one is accepted by the live operation only.
    stale = gateway._decide(f.root, {**_decision(rows["wave-a"], "stale"), "revision": rows["wave-a"]["revision"] + 5})
    assert stale.status_code == 409 and json.loads(stale.body)["reason_code"] == "stale_model_wait"
    switch = _decision(rows["wave-a"], "switch-a", action="switch", model=OTHER_MODEL,
                       credential_profile_id="", use_local=False, persist_role=False)
    assert gateway._decide(f.root, switch).status_code == 202
    until(lambda: op_a.closed)
    assert op_a.wait.overrides["reviewer:one"]["model"] == OTHER_MODEL
    assert "reviewer:one" not in op_b.wait.overrides and "reviewer:one" not in parent.overrides, \
        "a decision for one panel never re-routes a sibling panel or the author"
    assert [c["model"] for c in f.model.calls if "answer A" in c["subject"]] == [MODEL, OTHER_MODEL]
    # A decision after the controller closed is never a false 202.
    after = gateway._decide(f.root, _decision(rows["wave-a"], "late", action="retry"))
    assert after.status_code == 409
    handle_task_model_wait(event, sup)
    assert len(forwarded) == 1, "a closed operation's waiting row cannot be revived"
    f.model.ready.set()
    until(lambda: op_b.closed)
    assert [c["model"] for c in f.model.calls if "answer B" in c["subject"]] == [MODEL, MODEL]


def test_a_waiting_row_superseded_by_its_live_operation_is_not_forwarded(env):
    """The first visible waiting row is not the settled one, and its copy stays refused."""
    from supervisor.task_model_wait import handle_task_model_wait

    f = env
    parked, gate = threading.Event(), threading.Event()
    lookup = f.model.claudexor_model_sources

    def held_lookup():
        parked.set()
        gate.wait(10)
        return lookup()

    f.model.claudexor_model_sources = held_lookup
    try:
        with _parent(f):
            run_review_request(_request(), slots=[_slot()], drive_root=f.root, usage_ctx=f.ctx, llm=f.model)
            assert parked.wait(10), "the reviewer published its first waiting row, then looked up its harness"
        early = _rows(f.root)[0]
    finally:
        gate.set()
    assert not early["credential_harness"]
    settled = until(lambda: _settled_rows(f.root))[0]
    assert settled["wait_id"] == early["wait_id"] and settled["revision"] > early["revision"]
    write_task_result(f.root, TASK, "completed")
    forwarded = []
    sup = _supervisor_ctx(f.root, forwarded)
    handle_task_model_wait({"type": "task_model_wait", "task_id": TASK, **early}, sup)
    assert forwarded == [], "a revision the live operation already republished is never forwarded"
    handle_task_model_wait({"type": "task_model_wait", "task_id": TASK, **settled}, sup)
    assert len(forwarded) == 1 and forwarded[0]["revision"] == settled["revision"] and forwarded[0]["chat_id"] == 7


# A REAL review operation in another process: the author scope ends, the reviewer
# parks on a quota refusal inside its operation, and the process stays alive after
# the operation closes until the test closes its stdin. Its first line names the
# process actually executing it (on Windows a venv ``python.exe`` is a launcher
# whose CHILD is the interpreter, so ``Popen.pid`` is not that process).
_REMOTE_OPERATION = r"""
import json, os, sys, threading, time
from types import SimpleNamespace
# A real worker's multiprocessing parent is its supervisor, even when the
# Windows venv launcher adds an intermediate OS parent.
import multiprocessing
multiprocessing.parent_process = lambda: SimpleNamespace(pid=int(sys.argv[5]))
root, session, task, surface = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
main_auth = len(sys.argv) > 6 and sys.argv[6] == "main-auth"
from ouroboros import config, model_wait, process_custody, review_operation
from ouroboros.llm_claudexor import ClaudexorModelError
from ouroboros.model_wait import model_waitable
from ouroboros.review_substrate import ReviewRequest, ReviewSlot, run_review_request
process_custody.adopt_session_id(session)
config.CLAUDEXOR_MODEL_POLL_INTERVAL_SEC = 0.01
config.NETWORK_WAIT_BACKOFF_START_SEC = 0.01
config.NETWORK_WAIT_BACKOFF_MAX_SEC = 0.02

class Model:
    def __init__(self):
        self.calls, self.refused = [], set()

    @model_waitable
    def chat(self, messages, model, model_role="", **kwargs):
        self.calls.append(model)
        subject = json.dumps(messages)
        if subject not in self.refused:
            self.refused.add(subject)
            error = ClaudexorModelError({"code": "auth_required" if main_auth else "subscription_window_exhausted", "message": "refusal",
                                         "context": {}}, model_role=model_role)
            error.physical_attempt_capture = SimpleNamespace(state="released", attempt_id="",
                                                             provider_status_code=None)
            raise error
        return {"content": json.dumps({"verdict": "PASS", "findings": [], "summary": "passes"})}, {}

    def claudexor_model_sources(self):
        return {"sources": [{"id": "codex", "credentialHarness": "fixture"}]}

    def claudexor_model_catalog(self, source, account=None, *, requested_model=None):
        return {"source": source, "credentialProfileId": account or "a", "models": []}

model = Model()
ctx = SimpleNamespace(task_id=task, task_attempt=1, drive_root=root, budget_drive_root=root, task_metadata={},
                      pending_events=[], event_queue=None)
with model_wait.task_model_wait_scope(task={"id": task, "chat_id": 1 if main_auth else 7, "_attempt": 1}, drive_root=root,
                                      event_queue=None, worker_slot_held=False):
    run_review_request(ReviewRequest(surface=surface, task_id=task, goal="goal", subject="answer",
                                     evidence={"requirement": "exact"}, retry_key="remote-wave",
                                     drain_deadline=time.monotonic()),
                       slots=[ReviewSlot(slot_id="one", model="claudexor::codex=exact-model", timeout_sec=60)],
                       drive_root=root, usage_ctx=ctx, llm=model)
print(json.dumps({"author_scope": "closed", "pid": os.getpid(), "ppid": os.getppid(), "executable": sys.executable,
                  "base_executable": getattr(sys, "_base_executable", "")}), flush=True)
while any(op.task_id == task for op in list(review_operation._LIVE.values())):
    time.sleep(0.01)
print(json.dumps({"operation": "closed", "calls": model.calls}), flush=True)
sys.stdin.read()
"""


def _lines(stream):
    lines = queue.Queue()
    reader = threading.Thread(target=lambda: [lines.put(line) for line in stream], daemon=True)
    reader.start()
    return lines, reader


def _exited(pid, birth, within):
    """Whether the process ``pid`` born at ``birth`` is gone (or was never known) within ``within`` seconds."""
    from ouroboros.platform_layer import pid_is_alive, process_start_time

    deadline = time.monotonic() + within
    while pid and birth and pid_is_alive(pid):
        observed_birth = process_start_time(pid)
        if observed_birth and observed_birth != birth:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)
    return True


@pytest.mark.parametrize("alive,observed_birth,expected", [
    (True, "", False),
    (True, "original", False),
    (True, "replacement", True),
    (False, "", True),
])
def test_remote_exit_observation_does_not_turn_unknown_birth_into_death(monkeypatch, alive, observed_birth, expected):
    from ouroboros import platform_layer

    monkeypatch.setattr(platform_layer, "pid_is_alive", lambda _pid: alive)
    monkeypatch.setattr(platform_layer, "process_start_time", lambda _pid: observed_birth)
    assert _exited(123, "original", 0) is expected


def _stop_remote(child, reader, executing):
    """EOF on stdin ends the operation's interpreter (also behind a launcher); reap both, then the reader.

    A stuck child is killed as its own PID tree, never ``killpg``: it shares the
    test runner's process group. The interpreter is awaited by its own pid and
    birth, since a launcher's exit alone does not prove it gone.
    """
    from ouroboros.platform_layer import force_kill_pid, kill_pid_tree, process_start_time

    child.stdin.close()
    try:
        child.wait(timeout=30)
    except subprocess.TimeoutExpired:
        kill_pid_tree(child.pid)
        child.kill()
        child.wait()
    pid, birth = executing.get("pid"), executing.get("birth")
    exited = _exited(pid, birth, 10)
    if not exited and pid and birth and process_start_time(pid) == birth:
        force_kill_pid(pid)
        _exited(pid, birth, 10)
    reader.join(10)
    return {"launcher_returncode": child.returncode, "interpreter_exited": exited, "reader_running": reader.is_alive()}


@pytest.mark.parametrize("observed_birth,should_kill", [("", False), ("replacement", False), ("original", True)])
def test_remote_cleanup_requires_positive_birth_match(monkeypatch, observed_birth, should_kill):
    from types import SimpleNamespace
    from ouroboros import platform_layer

    killed = []
    joined = []
    child = SimpleNamespace(stdin=SimpleNamespace(close=lambda: None), wait=lambda timeout: None, returncode=0)
    reader = SimpleNamespace(join=joined.append, is_alive=lambda: False)
    monkeypatch.setitem(globals(), "_exited", lambda *_args: False)
    monkeypatch.setattr(platform_layer, "process_start_time", lambda _pid: observed_birth)
    monkeypatch.setattr(platform_layer, "force_kill_pid", killed.append)
    result = _stop_remote(child, reader, {"pid": 123, "birth": "original"})
    assert killed == ([123] if should_kill else [])
    assert joined == [10]
    assert result["interpreter_exited"] is False  # Emergency cleanup never launders a failed teardown.


def _forge(root, wait_id, row, pointer=None, *, remove=False):
    """Write (or ``remove``) one forged wait row and, when given, its own open pointer, in one store write."""
    from ouroboros.task_store import patch_document

    owner_id = row["review_operation"]["owner_id"]

    def change(current):
        waits = {key: value for key, value in current["model_waits"].items() if key != wait_id}
        pointers = {key: value for key, value in current["review_operations"].items()
                    if pointer is None or key != owner_id}
        if not remove:
            waits[wait_id] = row
            pointers.update({owner_id: pointer} if pointer is not None else {})
        return {**current, "model_waits": waits, "review_operations": pointers}

    patch_document(root, TASK, change)


@pytest.mark.parametrize("surface,main_auth", [("result", False), ("plan_review", False), ("result", True)])
def test_a_real_remote_operation_consumes_its_exact_decision_and_a_closed_one_is_never_told_202(
        env, monkeypatch, record_property, capsys, surface, main_auth):
    from ouroboros.gateway import task_model_wait as gateway
    from ouroboros.gateway.tasks import _task_get_response
    from ouroboros.owner_mailbox import KIND_MODEL_WAIT, drain_owner_entries
    from ouroboros.platform_layer import collect_descendant_pids, process_start_time
    from ouroboros.process_custody import current_custody_session_id
    from ouroboros.process_identity import birth_identity, process_kernel_birth
    from supervisor import queue as task_queue
    from supervisor.task_model_wait import handle_task_model_wait

    f = env
    monkeypatch.setattr(task_queue, "RUNNING", {})
    room = 1 if main_auth else 7

    def get_wait(wait_id):
        response = _task_get_response(SimpleNamespace(path_params={"task_id": TASK}, query_params={"review_wait": wait_id},
            app=SimpleNamespace(state=SimpleNamespace(drive_root=f.root))))
        assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
        assert set(payload := json.loads(response.body)) == {"review_wait"}, "no task detail or history in this read"
        return payload["review_wait"]

    argv = [sys.executable, "-c", _REMOTE_OPERATION, str(f.root), current_custody_session_id(), TASK, surface,
            str(os.getpid())]
    if main_auth:
        argv.append("main-auth")
    child = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=os.getcwd())
    out, reader = _lines(child.stdout)
    executing = {}
    topology = {"launched": {"pid": child.pid, "birth": process_start_time(child.pid), "argv0": sys.executable},
                "executing": executing}
    try:
        banner = json.loads(out.get(timeout=60))
        assert banner.pop("author_scope") == "closed"
        executing.update(banner, birth=process_start_time(banner["pid"]))
        # The controller is the process executing the operation: the one we launched or its
        # descendant, with the birth measured here and this server generation's custody session.
        assert executing["pid"] == child.pid or executing["pid"] in collect_descendant_pids(child.pid), topology
        assert executing["birth"], topology
        # The live row once the operation published its credential harness (its last
        # revision while it waits for the owner).
        row = until(lambda: [r for r in _rows(f.root) if r.get("credential_harness")], timeout=30)[0]
        if main_auth:
            assert row["reason"] == "auth" and row["requires_owner_action"] is True
        write_task_result(f.root, TASK, "completed", result="answer", chat_id=room)  # the author ended
        block = row["review_operation"]
        assert block["controller"] == {"pid": executing["pid"], "birth": executing["birth"],
                                       "kernel_birth": process_kernel_birth(executing["pid"]) or "",
                                       "session": current_custody_session_id()}, topology
        # Its open pointer is part of the proof; no surface retains a checkpoint source beside it now.
        pointer = load_task_result(f.root, TASK)["review_operations"][block["owner_id"]]
        assert pointer["state"] == "dispatched" and pointer["controller"] == block["controller"]
        assert "source_ref" not in pointer
        # The supervisor publishes the live operation's waiting row although the author ended.
        forwarded = []
        handle_task_model_wait({"type": "task_model_wait", "task_id": TASK, **row}, _supervisor_ctx(f.root, forwarded))
        assert len(forwarded) == 1 and forwarded[0]["chat_id"] == room
        if main_auth:
            assert get_wait(row["wait_id"]) == {"task_id": TASK, "chat_id": 1, "project_id": "", "wait": row}
            assert get_wait("other-wait") is None
        stale = gateway._decide(f.root, {**_decision(row, "stale"), "revision": row["revision"] + 5})
        assert stale.status_code == 409 and json.loads(stale.body)["reason_code"] == "stale_model_wait"
        # Rows naming the same process but another birth (a reused pid: another spelling and
        # kernel birth of the same kind) or another server generation are refused, and a
        # refused claim leaves no pending action behind. A row alone disagrees with its
        # operation's pointer; a forged row with its own matching pointer passes that check
        # and meets the birth and session checks.
        kind = (birth_identity(block["controller"]["kernel_birth"]) or ("",))[0]
        reused = {"darwin": "darwin-start:1.000001", "windows": "win-filetime:1",
                  "linux_boot": "1." + "0" * 32, "ticks": "1."}.get(kind, "")
        before = load_task_result(f.root, TASK)
        for wait_id, controller, state in (
                ("reused-pid", {**block["controller"], "birth": "another process", "kernel_birth": reused}, "dead"),
                ("other-generation", {**block["controller"], "session": "previous-server"}, "alive")):
            assert review_operation.controller_state(controller) == state
            for owner_id in (block["owner_id"], f"forged-{wait_id}"):
                forged = {**row, "wait_id": wait_id, "model_wait_owner_id": owner_id,
                          "review_operation": {**block, "owner_id": owner_id, "controller": controller}}
                own_pointer = None if owner_id == block["owner_id"] else {**pointer, "controller": controller}
                _forge(f.root, wait_id, forged, own_pointer)
                try:
                    stored = load_task_result(f.root, TASK)
                    opened = review_operation._open_pointer(stored, stored["model_waits"][wait_id])
                    assert (opened is not None) is (own_pointer is not None)
                    refused = gateway._decide(f.root, _decision(forged, f"forged-{wait_id}"))
                    assert refused.status_code == 409 and json.loads(refused.body)["reason_code"] == "task_not_live"
                    if main_auth:
                        assert get_wait(wait_id) is None, "a stale birth or session cannot vouch for the editor either"
                    assert "pending_action" not in load_task_result(f.root, TASK)["model_waits"][wait_id]
                finally:
                    _forge(f.root, wait_id, forged, own_pointer, remove=True)
        restored = load_task_result(f.root, TASK)
        assert restored["model_waits"].keys() == before["model_waits"].keys()
        assert restored["review_operations"] == before["review_operations"]
        switch = _decision(row, "switch-remote", action="switch", model=OTHER_MODEL,
                           credential_profile_id="", use_local=False, persist_role=False)
        response = gateway._decide(f.root, switch)
        assert response.status_code == 202, response.body
        closed = json.loads(out.get(timeout=60))
        assert closed == {"operation": "closed", "calls": [MODEL, OTHER_MODEL]}, "the remote operation applied it"
        assert drain_owner_entries(f.root, TASK, set(), kinds={KIND_MODEL_WAIT}) == [], \
            "the decision reached the operation through its canonical row, not the author's mailbox"
        resolved = load_task_result(f.root, TASK)["model_waits"][row["wait_id"]]
        assert resolved["state"] == "resolved" and resolved["applied_request_id"] == "switch-remote"
        # Physical close removes the liveness-only pointer (every surface's pointer now).
        until(lambda: (load_task_result(f.root, TASK)["review_operations"].get(block["owner_id"]) or {}).get(
            "state", "removed") == "removed")
        # The worker process is still alive; its operation is gone. A waiting row naming
        # that exact live controller is never answered 202, nor published as live.
        assert child.poll() is None
        lingering = {**row, "wait_id": "after-close"}
        model_wait.mutate_wait(f.root, TASK, "after-close", lambda _previous: lingering)
        if main_auth:
            assert get_wait(lingering["wait_id"]) is None, "the retained row is not a live wait"
        late = gateway._decide(f.root, _decision(lingering, "after-close"))
        assert late.status_code == 409 and json.loads(late.body)["reason_code"] == "task_not_live"
        forwarded.clear()
        handle_task_model_wait({"type": "task_model_wait", "task_id": TASK, **lingering},
                               _supervisor_ctx(f.root, forwarded))
        assert forwarded == []
        # Nor does a live author turn adopt it: the author's mailbox is not the operation's.
        task_queue.RUNNING[TASK] = {"task": {"id": TASK, "chat_id": 7, "_attempt": 1}, "attempt": 1}
        adopted = gateway._decide(f.root, _decision(lingering, "author-live"))
        assert adopted.status_code == 409 and json.loads(adopted.body)["reason_code"] == "task_not_live"
        assert drain_owner_entries(f.root, TASK, set(), kinds={KIND_MODEL_WAIT}) == []
    finally:
        topology["teardown"] = _stop_remote(child, reader, executing)
        # The actual process topology, readable in the CI log even when the test passes.
        record_property("remote_controller_topology", json.dumps(topology))
        with capsys.disabled():
            print(f"\nREMOTE_CONTROLLER_TOPOLOGY {surface} {json.dumps(topology)}", flush=True)
    assert topology["teardown"]["interpreter_exited"] and not topology["teardown"]["reader_running"], topology
    # A dead controller is refused as well.
    dead = gateway._decide(f.root, _decision({**row, "wait_id": "after-close"}, "after-death"))
    assert dead.status_code == 409


@pytest.mark.parametrize("off_at", ["source", "catalog"])
def test_a_sibling_disabling_auto_continue_keeps_the_reviewer_waiting(env, monkeypatch, off_at):
    """Another seat can drain this reviewer's command before or during an availability read."""
    from concurrent.futures import ThreadPoolExecutor

    wait = review_operation._OperationWait(task={"id": TASK, "model_wait_owner_id": "panel"},
        drive_root=env.root, event_queue=env.events, worker_slot_held=False)
    role = "reviewer:one"
    requests = []
    put, catalog = env.events.put, env.model.claudexor_model_catalog
    env.model.ready.set()

    def turn_off():
        [wait_id] = wait.waits
        action = {"action": "auto_continue", "auto_continue": False, "request_id": "off"}
        wait.mutate_row(wait_id, lambda row: {**row, "pending_action": action})
        sibling.submit(wait._drain_controls).result(timeout=10)
        assert wait.read_rows()[wait_id]["applied_request_id"] == "off"

    def report(event):
        put(event)
        if off_at == "source" and event.get("credential_harness") and event.get("state") == "waiting" and event["auto_continue"]:
            turn_off()

    def observe(*args, **kwargs):
        requests.append(args)
        if off_at == "catalog":
            turn_off()
        return catalog(*args, **kwargs)

    idle = []  # reaching the idle wait means no retry was dispatched
    monkeypatch.setattr(model_wait, "time", SimpleNamespace(**{**vars(time), "sleep": lambda _sec: idle.append(True)}))
    monkeypatch.setattr(env.events, "put", report)
    monkeypatch.setattr(env.model, "claudexor_model_catalog", observe)
    with ThreadPoolExecutor(max_workers=1) as sibling, pytest.raises(model_wait.ModelWaitInterrupted) as stopped:
        wait.wait(env.model, _quota_error(role), {"model": MODEL, "model_role": role,
                                                  "model_poll_control": lambda: "cancelled" if idle else None})
    assert stopped.value.control_reason == "cancelled" and idle == [True]
    assert len(requests) == (1 if off_at == "catalog" else 0)
    [stored] = wait.read_rows().values()
    assert stored["resolution"] == "cancelled" and stored["auto_continue"] is False
    assert stored["applied_request_id"] == "off"


@pytest.mark.parametrize("initial", [False, True])
@pytest.mark.parametrize("withdrawn", [False, True])
def test_a_review_toggle_takes_effect_only_with_its_own_receipt(env, monkeypatch, initial, withdrawn):
    """The controller can hold an earlier copy when the gateway retires the claim."""
    wait = review_operation._OperationWait(task={"id": TASK, "model_wait_owner_id": "panel"},
        drive_root=env.root, event_queue=env.events, worker_slot_held=False)
    role = "reviewer:one"
    row = {"wait_id": "toggle", "revision": 1, "state": "waiting", "task_attempt": 1, "role": role,
           "model_wait_owner_id": wait.owner_id, "auto_continue": initial, "source": "codex"}
    action = {"action": "auto_continue", "auto_continue": not initial, "request_id": "change"}
    wait.waits["toggle"] = row
    wait.auto_continue[role] = initial
    wait.mutate_row("toggle", lambda _: {**row, "pending_action": action})
    read = wait.read_rows

    def interleaved():
        snapshot = read()
        if withdrawn:
            wait.mutate_row("toggle", lambda _: {**row, "revision": 2})
        return snapshot

    monkeypatch.setattr(wait, "read_rows", interleaved)
    wait._drain_controls()
    stored = read()["toggle"]
    expected = initial if withdrawn else not initial
    assert row["auto_continue"] is wait.auto_continue[role] is stored["auto_continue"] is expected
    assert stored.get("applied_request_id") == (None if withdrawn else "change")
    assert env.events.qsize() == (0 if withdrawn else 1)
    if withdrawn:
        assert "_check_now" not in row
    else:
        assert row["_check_now"] is expected
        assert stored["requires_owner_action"] is not expected


@pytest.mark.parametrize("surface", ["task_acceptance", "plan_review"])
def test_a_decision_the_remote_operation_applies_between_the_gateway_reads_is_its_own_receipt(
        env, monkeypatch, surface):
    """The gateway reads the claimed row, then asks whether the remote controller is
    closed. A controller that consumes that exact claim in between closes BECAUSE it
    applied it: its durable ``applied_request_id`` is the answer, never a refusal and
    never a second application. A closure for any other reason still refuses."""
    from ouroboros.gateway import task_model_wait as gateway
    from ouroboros.owner_mailbox import KIND_MODEL_WAIT, drain_owner_entries
    from ouroboros.platform_layer import process_start_time
    from ouroboros.process_custody import current_custody_session_id
    from ouroboros.task_store import patch_document
    from supervisor import queue as task_queue

    f = env
    monkeypatch.setattr(task_queue, "RUNNING", {})
    canonical = lambda wait_id: (load_task_result(f.root, TASK).get("model_waits") or {}).get(wait_id) or {}  # noqa: E731
    between_reads = {}
    closed = review_operation._RemoteOperationController.closed
    from supervisor import message_bus
    forwarded = []
    monkeypatch.setattr(message_bus, "try_get_bridge", lambda: SimpleNamespace(push_log=forwarded.append))

    def racing(controller):
        # Only the post-claim read meets a pending action; the earlier liveness read has none.
        request_id = (canonical(controller.wait_id).get("pending_action") or {}).get("request_id")
        if request_id in between_reads:
            between_reads.pop(request_id)(controller.wait_id)
            if request_id == "probe-gap":
                with monkeypatch.context() as gap:
                    gap.setattr(review_operation, "operation_stop_state", lambda *_: "unknown")
                    return closed.fget(controller)
        return closed.fget(controller)

    monkeypatch.setattr(review_operation._RemoteOperationController, "closed", property(racing))
    child = subprocess.Popen([sys.executable, "-c", _REMOTE_OPERATION, str(f.root), current_custody_session_id(), TASK,
                              surface, str(os.getpid())],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=os.getcwd())
    out, reader = _lines(child.stdout)
    executing = {}
    try:
        banner = json.loads(out.get(timeout=60))
        executing.update(banner, birth=process_start_time(banner["pid"]))
        row = until(lambda: [r for r in _rows(f.root) if r.get("credential_harness")], timeout=30)[0]
        write_task_result(f.root, TASK, "completed", result="answer")
        block = row["review_operation"]
        pointer = load_task_result(f.root, TASK)["review_operations"][block["owner_id"]]

        def end_without_applying(wait_id):
            owner_id = canonical(wait_id)["model_wait_owner_id"]
            patch_document(f.root, TASK, lambda current: {**current, "review_operations": {
                key: value for key, value in current["review_operations"].items() if key != owner_id}})

        def apply_another(wait_id):
            model_wait.mutate_wait(f.root, TASK, wait_id, lambda previous: {
                **{key: value for key, value in previous.items() if key != "pending_action"},
                "state": "resolved", "applied_request_id": "another-request"})

        # Rows of the same LIVE controller under their own open pointers: a closure
        # between the reads that did not apply this claim is still task_not_live.
        for wait_id, close in (("ended-between", end_without_applying), ("applied-another", apply_another),
                               ("probe-gap", lambda _: None)):
            owner_id = f"forged-{wait_id}"
            forged = {**row, "wait_id": wait_id, "model_wait_owner_id": owner_id,
                      "review_operation": {**block, "owner_id": owner_id}}
            _forge(f.root, wait_id, forged, dict(pointer))
            try:
                between_reads[wait_id] = close
                refused = gateway._decide(f.root, _decision(forged, wait_id))
                answer = json.loads(refused.body)
                assert refused.status_code == 409 and answer["reason_code"] == "task_not_live"
                assert wait_id not in between_reads, "the closure happened between the gateway's reads"
                assert answer["applied"] is False and "pending_action" not in answer["wait"]
                current = canonical(wait_id)
                assert "pending_action" not in current and current.get("applied_request_id") != wait_id
                if wait_id in ("ended-between", "probe-gap"):
                    assert answer["wait"]["revision"] == current["revision"] == forged["revision"] + 1
                    [event] = [event for event in forwarded if event.get("wait_id") == wait_id]
                    for final in (event, answer["wait"], current):
                        assert "pending_action" not in final
                        if wait_id == "probe-gap":
                            assert final["state"] == "waiting"
                        else:
                            assert final["state"] == "resolved" and final["resolution"] == "task_ended"
                            assert final["requires_owner_action"] is False
                else:
                    assert answer["wait"]["applied_request_id"] == current["applied_request_id"] == "another-request"
            finally:
                _forge(f.root, wait_id, forged, dict(pointer), remove=True)
        # The real operation consumes the exact claim between the reads.
        between_reads["switch-remote"] = lambda wait_id: until(
            lambda: canonical(wait_id).get("applied_request_id") == "switch-remote", timeout=30)
        switch = _decision(row, "switch-remote", action="switch", model=OTHER_MODEL,
                           credential_profile_id="", use_local=False, persist_role=False)
        response = gateway._decide(f.root, switch)
        assert "switch-remote" not in between_reads, "the controller applied the claim between the gateway's reads"
        assert response.status_code == 202, response.body
        answer = json.loads(response.body)
        assert (answer["applied"], answer["duplicate"], answer["state"]) == (True, False, "resolved")
        assert answer["wait"]["applied_request_id"] == "switch-remote"
        assert json.loads(out.get(timeout=60)) == {"operation": "closed", "calls": [MODEL, OTHER_MODEL]}, \
            "one application by the operation itself, never a repeated action"
        assert drain_owner_entries(f.root, TASK, set(), kinds={KIND_MODEL_WAIT}) == []
        # The same request after the operation closed stays refused: the receipt above
        # was this request's own observation, not a licence for a later 202.
        late = gateway._decide(f.root, switch)
        assert late.status_code == 409 and json.loads(late.body)["reason_code"] == "task_not_live"
    finally:
        teardown = _stop_remote(child, reader, executing)
    assert teardown["interpreter_exited"] and not teardown["reader_running"], teardown


def test_rejoining_a_live_panel_binds_its_operation_and_retains_no_phantom_checkpoint(env):
    f = env
    with _parent(f):
        run_review_request(_request(), slots=[_slot()], drive_root=f.root, usage_ctx=f.ctx, llm=f.model)
        row = until(lambda: _rows(f.root))[0]
        operation = review_operation._LIVE[row["review_operation"]["owner_id"]]
        seen = []
        timer = threading.Timer(0.3, f.model.ready.set)
        timer.start()
        # The same panel again while its worker is still parked: a pure relay.
        original = review_operation.review_operation_scope

        def spy(**kwargs):
            scope = original(**kwargs)
            binding = scope.__enter__()
            seen.append(binding.operation)
            return _Entered(scope, binding)

        review_operation.review_operation_scope, restore = spy, original
        try:
            import ouroboros.review_custody as custody
            custody.review_operation_scope = spy
            again = run_review_request(_request(drain=False), slots=[_slot()], drive_root=f.root,
                                       usage_ctx=f.ctx, llm=f.model)
        finally:
            review_operation.review_operation_scope = restore
            custody.review_operation_scope = restore
    assert seen == [operation], "the rejoining caller binds the live operation, not a new one"
    assert again.actors[0]["parsed"]["verdict"] == "PASS" and len(f.model.calls) == 2
    until(lambda: operation.closed)
    # The rejoin wrote no pointer of its own, and the operation's own pointer went when it closed.
    until(lambda: not (load_task_result(f.root, TASK).get("review_operations") or {}))


class _Entered:
    def __init__(self, scope, binding):
        self.scope, self.binding = scope, binding

    def __enter__(self):
        return self.binding

    def __exit__(self, *exc):
        return self.scope.__exit__(*exc)


class _WeakrefableTranscript(list):
    """Plain list subclass so weakref.ref can observe when a turn transcript is collected."""


def test_outliving_review_releases_turn_context_and_transcript_while_keeping_wall_origin(env, tmp_path, monkeypatch):
    """When a review outlives its turn, TaskModelWait.close(), ReviewUsageProxy and ReviewPaidStamp
    drop ToolContext/agent/messages while preserving task_started_at on started_wall so
    execution_window_bounds survives machine sleep without mocking the remainder."""
    import gc
    import weakref
    from ouroboros import deadline_utils
    from ouroboros.tools.review_change_custody import install_paid_stamp
    from ouroboros.tools.tool_context import ToolContext

    f = env
    started_wall = 1_700_000_000.0

    class _TempAgent:
        """Models a temporary Presence agent whose emit_progress_fn closes over self -> tools -> ctx."""

        def __init__(self, ctx):
            self.tools = SimpleNamespace(_ctx=ctx)
            self.seen = []

        def emit_progress(self, text, **_kw):
            self.seen.append((text, self.tools._ctx.task_id))

    def _run_turn():
        transcript = _WeakrefableTranscript([{"role": "user", "content": "x" * 4096}])
        ctx = ToolContext(
            repo_dir=tmp_path,
            drive_root=f.root,
            task_id=TASK,
            event_queue=f.events,
            messages=transcript,
        )
        ctx.task_attempt = 1
        ctx.budget_drive_root = f.root
        ctx.task_started_at = started_wall
        agent = _TempAgent(ctx)
        ctx.emit_progress_fn = agent.emit_progress

        # Install a real review_change/result ReviewPaidStamp closing over the wave's context.
        wave = SimpleNamespace(
            root=tmp_path,
            request=SimpleNamespace(surface="result"),
            rejoin=None,
            retry_key="outlive-transcript-free",
            reuse_key="reuse-outlive",
            record_id="rec-outlive-1",
            label="result review",
            root_task_id=TASK,
            rebuttal_sha="",
            contract_fp="fp-1",
            frozen=SimpleNamespace(diff_sha="sha-outlive"),
            panel=SimpleNamespace(facts={}),
        )
        install_paid_stamp(ctx, wave)
        stamp = ctx._review_paid_stamp
        assert callable(stamp.reserve)
        req = ReviewRequest(
            surface="multi_model_review",
            task_id=TASK,
            goal="goal",
            subject="complete answer",
            messages=["complete answer"],
            retry_key="outlive-transcript-free",
            drain_deadline=time.monotonic(),
        )
        with _parent(f, execution_timeout_sec=600) as parent:
            parent.tool_context = ctx
            parent.reply_wait.emit_progress = agent.emit_progress
            run = run_review_request(req, slots=[_slot()], drive_root=f.root, usage_ctx=ctx, llm=f.model)
            row = until(lambda: _rows(f.root))[0]
        return (
            row["review_operation"]["owner_id"],
            row["wait_id"],
            run,
            stamp,
            weakref.ref(ctx),
            weakref.ref(agent),
            weakref.ref(transcript),
        )

    owner_id, wait_id, run, stamp, ctx_ref, agent_ref, transcript_ref = _run_turn()
    operation = review_operation._LIVE[owner_id]
    assert not operation.closed, "review must still be running when the turn exits"
    assert callable(stamp.reserve), "prepaid-start contract still sees a callable reserve"

    gc.collect()
    assert ctx_ref() is None, "outliving review must not pin the finished turn's ToolContext"
    assert agent_ref() is None, "outliving review must not pin a temporary agent via emit_progress_fn"
    assert transcript_ref() is None, "outliving review must not pin the finished turn's transcript"

    author = operation.wait.author_frame
    assert author.tool_context is None
    assert author.started_wall == started_wall
    assert deadline_utils.task_wall_origin(author) == started_wall

    # Simulate a 1-hour machine sleep with module-local fake clocks (never mutating global time.monotonic)
    # and verify the real execution_window_remaining() and execution_window_bounds().
    clock = SimpleNamespace(wall=started_wall + 3600.0, mono=author.started_monotonic + 10.0)
    with monkeypatch.context() as mp:
        mp.setattr(model_wait, "time", SimpleNamespace(time=lambda: clock.wall, monotonic=lambda: clock.mono))
        mp.setattr(deadline_utils, "time", SimpleNamespace(monotonic=lambda: clock.mono))
        mp.setattr(deadline_utils, "utc_now", lambda: datetime.fromtimestamp(clock.wall, tz=timezone.utc))
        mp.setattr(config, "get_task_abs_ceiling_sec", lambda: None)
        left, end = deadline_utils.execution_window_bounds(author, opened=clock.wall)
        assert left == pytest.approx(590.0)
        assert end == pytest.approx(started_wall + 10.0 + 590.0)

    # The outliving review still finishes, resolves its wait row, and collects cleanly after GC.
    f.model.ready.set()
    until(lambda: operation.closed)
    resolved = [r for r in (load_task_result(f.root, TASK)["model_waits"] or {}).values() if r["wait_id"] == wait_id][0]
    assert resolved["state"] == "resolved" and resolved["resolution"] == "resource_available"
    assert _collect(run, f) == ("PASS", review_operation.COLLECTED)
    assert len(f.model.calls) == 2


def test_plan_review_usage_ctx_releases_transcript_after_early_release(env, tmp_path):
    """plan_review waves (plan_ask.py) pass ToolContext as usage_ctx; early release must not pin transcript."""
    import gc
    import weakref
    from ouroboros.tools.tool_context import ToolContext

    f = env

    def _run_plan_turn():
        transcript = _WeakrefableTranscript([{"role": "assistant", "content": "plan draft " * 256}])
        ctx = ToolContext(
            repo_dir=tmp_path,
            drive_root=f.root,
            task_id=TASK,
            event_queue=f.events,
            messages=transcript,
        )
        ctx.task_attempt = 1
        ctx.budget_drive_root = f.root
        req = ReviewRequest(
            surface="plan_review",
            task_id=TASK,
            goal="plan",
            subject="plan body",
            messages=["plan body"],
            retry_key="plan-outlive-free",
            drain_deadline=time.monotonic(),
            reconciliation_identity={"plan_ask_id": "ask-1", "plan_record_id": "rec-1"},
        )
        with _parent(f) as parent:
            parent.tool_context = ctx
            run = run_review_request(req, slots=[_slot()], drive_root=f.root, usage_ctx=ctx, llm=f.model)
            row = until(lambda: _rows(f.root))[0]
        return row["review_operation"]["owner_id"], row["wait_id"], run, weakref.ref(ctx), weakref.ref(transcript)

    owner_id, wait_id, run, ctx_ref, transcript_ref = _run_plan_turn()
    operation = review_operation._LIVE[owner_id]
    assert not operation.closed

    gc.collect()
    assert ctx_ref() is None
    assert transcript_ref() is None

    f.model.ready.set()
    until(lambda: operation.closed)
    resolved = [r for r in (load_task_result(f.root, TASK)["model_waits"] or {}).values() if r["wait_id"] == wait_id][0]
    assert resolved["state"] == "resolved" and resolved["resolution"] == "resource_available"
    assert _collect(run, f) == ("PASS", review_operation.COLLECTED)
    assert len(f.model.calls) == 2


def test_review_usage_proxy_preserves_snapshot_updates_across_release_and_gc(tmp_path):
    """Writes to snapshotted review state survive release_live_context() and ToolContext GC."""
    import gc
    import weakref
    from ouroboros.review_dispatch import ReviewUsageProxy
    from ouroboros.tools.tool_context import ToolContext

    def _make():
        ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=TASK, messages=[{"role": "user", "content": "z"}])
        proxy = ReviewUsageProxy(ctx)
        proxy._last_review_slot_executions = {"slot-a": {"ok": True}}
        proxy.release_live_context()
        # Same-turn writes after release still mirror into the detached snapshot.
        proxy._last_review_slot_executions = {"slot-a": {"ok": True}, "slot-b": {"ok": False}}
        proxy._review_settled_attempts = [{"attempt": 1}]
        return proxy, weakref.ref(ctx)

    proxy, ctx_ref = _make()
    gc.collect()
    assert ctx_ref() is None
    assert proxy._last_review_slot_executions == {"slot-a": {"ok": True}, "slot-b": {"ok": False}}
    assert proxy._review_settled_attempts == [{"attempt": 1}]
    assert proxy.emit_progress_fn("late") is None


def test_review_paid_stamp_release_does_not_block_on_in_flight_write(tmp_path):
    """ReviewPaidStamp.release_live_context() must not wait on an in-flight _write holding _lock."""
    import gc
    import weakref
    from ouroboros.review_dispatch import ReviewPaidStamp, ReviewUsageProxy
    from ouroboros.tools.tool_context import ToolContext

    entered = threading.Event()
    proceed = threading.Event()
    observed: list[str] = []

    def _start_blocked_stamp():
        transcript = _WeakrefableTranscript([{"role": "user", "content": "large turn " * 256}])
        ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=TASK, messages=transcript)
        stamp_ctx = ReviewUsageProxy(ctx)

        def _slow_write():
            entered.set()
            assert proceed.wait(timeout=5.0)
            observed.append(str(stamp_ctx.task_id))

        stamp = ReviewPaidStamp(_slow_write, fail_closed=True, on_release=stamp_ctx.release_live_context)
        worker = threading.Thread(target=stamp, daemon=True)
        worker.start()
        assert entered.wait(timeout=5.0)
        t0 = time.monotonic()
        stamp.release_live_context()
        elapsed = time.monotonic() - t0
        assert elapsed < 1.0, f"release_live_context blocked on in-flight write ({elapsed:.2f}s)"
        return stamp, worker, weakref.ref(ctx), weakref.ref(transcript)

    stamp, worker, ctx_ref, transcript_ref = _start_blocked_stamp()
    try:
        gc.collect()
        assert ctx_ref() is None
        assert transcript_ref() is None
        assert worker.is_alive()
    finally:
        proceed.set()
        worker.join(timeout=5.0)
    assert not worker.is_alive()
    assert observed == [TASK]
    assert stamp.fired is True
    assert stamp._write is None


def test_interrupted_review_call_detach_releases_transcript_and_agent_before_seat_returns(tmp_path):
    """detach_review_call drops transcript and production agent links immediately so an interrupted review does not pin the turn."""
    import concurrent.futures
    import copy
    import gc
    import weakref
    from ouroboros.model_wait import TaskModelWait
    from ouroboros.review_dispatch import ReviewPaidStamp, ReviewUsageProxy
    from ouroboros.review_wave import ReviewCallView, detach_review_call
    from ouroboros.tools.tool_context import ToolContext

    class _FakeRegistry:
        def __init__(self):
            self._ctx = None

        def set_context(self, ctx):
            self._ctx = ctx

    class _ProductionShapedAgent:
        def __init__(self):
            self.tools = _FakeRegistry()

        def emit_progress(self, _text: str, **_kwargs):
            return None

        def _begin_acceptance_fence(self, *_args, **_kwargs):
            return None

        def _inspect_acceptance_fence(self, *_args, **_kwargs):
            return None

        def _end_acceptance_fence(self, *_args, **_kwargs):
            return None

        def owner_wait_callback(self, *_args, **_kwargs):
            return None

        def review_wait_callback(self, *_args, **_kwargs):
            return None

    started = threading.Event()
    release_seat = threading.Event()
    stamped: list[str] = []

    def _start_and_interrupt():
        transcript = _WeakrefableTranscript([{"role": "assistant", "content": "turn body " * 256}])
        agent = _ProductionShapedAgent()
        ctx = ToolContext(
            repo_dir=tmp_path,
            drive_root=tmp_path,
            task_id=TASK,
            messages=transcript,
            emit_progress_fn=agent.emit_progress,
        )
        # Mirror agent.py:804-833 + context.py:1470-1473 production ToolContext wiring
        # (including Agent -> registry._ctx -> ctx and ctx._schema_reference_registry -> registry cycles).
        ctx.owner_message_admission_lock = threading.Lock()
        ctx.owner_message_admission_agent = agent
        ctx.begin_acceptance_fence = agent._begin_acceptance_fence
        ctx.inspect_acceptance_fence = agent._inspect_acceptance_fence
        ctx.end_acceptance_fence = agent._end_acceptance_fence
        ctx.owner_wait_callback = agent.owner_wait_callback
        ctx.review_wait_callback = agent.review_wait_callback
        ctx._schema_reference_registry = agent.tools
        ctx.context_fit_plan = {"sections": ["large fit plan"]}
        ctx._review_continuation_first_send_only = True
        ctx._pending_review_attempt = SimpleNamespace(task_id=TASK, review_retry_key="rk", review_record_id="rec-42")
        waiter = TaskModelWait(task={"id": TASK, "_attempt": 1}, drive_root=tmp_path, event_queue=None, worker_slot_held=False)
        waiter.tool_context = ctx
        waiter.reply_wait.emit_progress = agent.emit_progress
        ctx.model_wait_context = waiter
        agent.tools.set_context(ctx)

        stamp_ctx = ReviewUsageProxy(ctx)
        ctx._review_paid_stamp = ReviewPaidStamp(
            lambda: stamped.append(str(stamp_ctx.task_id)),
            fail_closed=True,
            on_release=stamp_ctx.release_live_context,
        )
        view = ReviewCallView(ctx)
        seat_proxy = ReviewUsageProxy(view)
        collector_copy = copy.copy(ctx)
        collector_proxy = ReviewUsageProxy(collector_copy)
        collector_proxy.release_live_context()

        def _held_seat():
            started.set()
            assert release_seat.wait(timeout=5.0)
            seat_proxy._review_paid_stamp()
            seat_proxy.emit_progress_fn("late line")
            return {
                "task_id": seat_proxy.task_id,
                "messages": getattr(seat_proxy, "messages", None),
                "agent": getattr(seat_proxy, "owner_message_admission_agent", None),
                "fence": getattr(seat_proxy, "begin_acceptance_fence", None),
                "registry": getattr(seat_proxy, "_schema_reference_registry", None),
                "fit_plan": getattr(seat_proxy, "context_fit_plan", None),
                "first_send_only": getattr(seat_proxy, "_review_continuation_first_send_only", False),
                "record_id": getattr(getattr(seat_proxy, "_pending_review_attempt", None), "review_record_id", ""),
            }

        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        fut = pool.submit(_held_seat)
        assert started.wait(timeout=5.0)
        detach_review_call(view, TASK, "", fut)
        waiter.close()
        return (fut, pool, collector_proxy, weakref.ref(ctx), weakref.ref(collector_copy),
                weakref.ref(transcript), weakref.ref(agent))

    fut, pool, collector_proxy, ctx_ref, collector_ref, transcript_ref, agent_ref = _start_and_interrupt()
    try:
        assert not fut.done()
        gc.collect()
        assert ctx_ref() is None
        assert collector_ref() is None
        assert transcript_ref() is None
        assert agent_ref() is None
        assert collector_proxy._review_continuation_first_send_only is True
        assert collector_proxy._pending_review_attempt.review_record_id == "rec-42"
        assert getattr(collector_proxy, "_schema_reference_registry", None) is None
        assert collector_proxy.emit_progress_fn("late line") is None
    finally:
        release_seat.set()
        result = fut.result(timeout=5.0)
        pool.shutdown(wait=True)
    assert stamped == [TASK]
    assert result == {
        "task_id": TASK,
        "messages": None,
        "agent": None,
        "fence": None,
        "registry": None,
        "fit_plan": None,
        "first_send_only": True,
        "record_id": "rec-42",
    }


def test_ordinary_review_call_return_preserves_same_turn_progress_and_settled_attempts_until_turn_ends(tmp_path):
    """After an ordinary return with a late seat (ReviewCallView / collector copy freed while ctx stays alive),
    same-turn progress and first-created _review_settled_attempts reach ctx; once the turn drops ctx, both
    ctx and transcript are freed."""
    import copy
    import gc
    import weakref
    from ouroboros.review_dispatch import ReviewUsageProxy
    from ouroboros.review_wave import ReviewCallView
    from ouroboros.tools.tool_context import ToolContext

    progress_lines: list[str] = []
    transcript = _WeakrefableTranscript([{"role": "user", "content": "same turn " * 128}])
    ctx = ToolContext(
        repo_dir=tmp_path,
        drive_root=tmp_path,
        task_id=TASK,
        messages=transcript,
        emit_progress_fn=lambda text, **_kw: progress_lines.append(text),
    )

    def _ordinary_wave_return():
        view = ReviewCallView(ctx)
        proxy = ReviewUsageProxy(view)
        proxy.release_live_context()
        collector = copy.copy(view)
        collector._live_progress_ctx_ref = weakref.ref(view._live_weak_target())
        collector_proxy = ReviewUsageProxy(collector)
        collector_proxy.release_live_context()
        return proxy, collector_proxy, weakref.ref(view), weakref.ref(collector)

    proxy, collector_proxy, view_ref, collector_ref = _ordinary_wave_return()
    gc.collect()
    # Both temporary wrappers are gone while the turn's ToolContext is still alive.
    assert view_ref() is None
    assert collector_ref() is None

    # Same-turn late seat progress and newly created _review_settled_attempts still reach ctx.
    proxy.emit_progress_fn("seat answered")
    collector_proxy.emit_progress_fn("collector answered")
    proxy._review_settled_attempts = {("multi_model_review", "slot-1", "rk"): {"status": "ok"}}
    assert progress_lines == ["seat answered", "collector answered"]
    assert ctx._review_settled_attempts == {("multi_model_review", "slot-1", "rk"): {"status": "ok"}}

    # Once the turn ends and drops ctx, neither proxy pins ctx or its transcript.
    ctx_ref = weakref.ref(ctx)
    transcript_ref = weakref.ref(transcript)
    del ctx, transcript
    gc.collect()
    assert ctx_ref() is None
    assert transcript_ref() is None
    assert proxy.emit_progress_fn("after turn") is None
    assert collector_proxy.emit_progress_fn("after turn") is None
    assert progress_lines == ["seat answered", "collector answered"]
    assert proxy._review_settled_attempts == {("multi_model_review", "slot-1", "rk"): {"status": "ok"}}


def test_tool_bound_outliving_review_releases_context_and_transcript_across_contextvars(env, tmp_path):
    """An outliving review dispatched under tool_handoff + _TOOL_RESULT_STATE + run_review_coroutine
    + run_in_executor must not pin ToolContext, transcript, or Agent via copied contextvars on
    either the seat thread or an interrupted coroutine/executor thread."""
    import asyncio
    import contextvars
    import gc
    import weakref
    from ouroboros.owner_pause import tool_handoff
    from ouroboros.review_wave import ReviewCallView, copy_review_context, detach_review_call, run_review_coroutine
    from ouroboros.tools.tool_context import ToolContext
    from ouroboros.tools.tool_result import _install_tool_result_sidecar, _restore_tool_result_sidecar

    f = env

    class _DummyAgent:
        pass

    # 1. Ordinary return with a live seat thread started inside tool_handoff + _TOOL_RESULT_STATE.
    def _run_tool_bound_turn():
        agent = _DummyAgent()
        transcript = _WeakrefableTranscript([{"role": "user", "content": "tool-bound " * 256}])
        ctx = ToolContext(
            repo_dir=tmp_path,
            drive_root=f.root,
            task_id=TASK,
            event_queue=f.events,
            messages=transcript,
            emit_progress_fn=lambda text, _a=agent, **_kw: None,
        )
        ctx.task_attempt = 1
        ctx.budget_drive_root = f.root
        ctx.task_lifecycle_bound = False
        req = ReviewRequest(
            surface="multi_model_review",
            task_id=TASK,
            goal="check",
            subject="diff body",
            messages=["diff body"],
            retry_key="tool-bound-outlive-free",
            drain_deadline=time.monotonic(),
        )
        with _parent(f) as parent:
            parent.tool_context = ctx
            with tool_handoff(ctx, "review_change"):
                tok = _install_tool_result_sidecar(ctx, object())
                try:
                    call = ReviewCallView(ctx)

                    async def _dispatch():
                        loop = asyncio.get_running_loop()
                        return await loop.run_in_executor(
                            None,
                            contextvars.copy_context().run,
                            lambda: run_review_request(
                                req, slots=[_slot()], drive_root=f.root, usage_ctx=call, llm=f.model
                            ),
                        )

                    run = run_review_coroutine(_dispatch(), context=copy_review_context())
                    row = until(lambda: _rows(f.root))[0]
                finally:
                    _restore_tool_result_sidecar(tok)
        return (
            row["review_operation"]["owner_id"],
            row["wait_id"],
            run,
            weakref.ref(ctx),
            weakref.ref(transcript),
            weakref.ref(agent),
        )

    owner_id, wait_id, run, ctx_ref, transcript_ref, agent_ref = _run_tool_bound_turn()
    operation = review_operation._LIVE[owner_id]
    assert not operation.closed

    gc.collect()
    assert ctx_ref() is None
    assert transcript_ref() is None
    assert agent_ref() is None

    f.model.ready.set()
    until(lambda: operation.closed)
    resolved = [r for r in (load_task_result(f.root, TASK)["model_waits"] or {}).values() if r["wait_id"] == wait_id][0]
    assert resolved["state"] == "resolved" and resolved["resolution"] == "resource_available"
    assert _collect(run, f) == ("PASS", review_operation.COLLECTED)

    # 2. Interrupted run_review_coroutine: asyncio.run + executor threads stay blocked after unwind.
    entered_exec = threading.Event()
    release_exec = threading.Event()
    captured_run = []

    def _run_interrupted_tool_call():
        agent = _DummyAgent()
        transcript = _WeakrefableTranscript([{"role": "user", "content": "interrupted tool " * 256}])
        ctx = ToolContext(
            repo_dir=tmp_path,
            drive_root=f.root,
            task_id=TASK,
            messages=transcript,
            emit_progress_fn=lambda text, _a=agent, **_kw: None,
        )
        ctx.task_lifecycle_bound = False
        with tool_handoff(ctx, "review_change"):
            tok = _install_tool_result_sidecar(ctx, object())
            try:
                call = ReviewCallView(ctx)

                async def _blocked_coro():
                    loop = asyncio.get_running_loop()

                    def _in_exec():
                        entered_exec.set()
                        release_exec.wait(5.0)
                        return call.task_id

                    return await loop.run_in_executor(None, contextvars.copy_context().run, _in_exec)

                from ouroboros.review_wave import start_observed
                import concurrent.futures

                fut = concurrent.futures.Future()
                start_observed(asyncio.run, _blocked_coro(), done=fut, context=copy_review_context())
                assert entered_exec.wait(5.0)
                detach_review_call(call, TASK, "", fut)
                captured_run.append(fut)
            finally:
                _restore_tool_result_sidecar(tok)
        return weakref.ref(ctx), weakref.ref(transcript), weakref.ref(agent)

    ctx_ref2, transcript_ref2, agent_ref2 = _run_interrupted_tool_call()
    try:
        assert not captured_run[0].done()
        gc.collect()
        assert ctx_ref2() is None
        assert transcript_ref2() is None
        assert agent_ref2() is None
    finally:
        release_exec.set()
        assert captured_run[0].result(timeout=5.0) == TASK


def test_nested_collect_wave_collector_preserves_same_turn_progress_and_releases_on_turn_end(tmp_path):
    """collect_wave -> collect_recorded_commit_actor double-copies ctx; same-turn late progress
    must still reach the live ToolContext after both temporary copies are freed, and an outliving
    collect_seat thread (holding hold_invocation()) must not pin ctx/transcript once the turn ends."""
    import copy
    import gc
    import weakref
    from ouroboros.owner_pause import tool_handoff
    from ouroboros.review_dispatch import ReviewUsageProxy, live_progress_ctx_ref
    from ouroboros.review_wave import copy_review_context, start_observed
    from ouroboros.tool_custody import hold_invocation
    from ouroboros.tools.tool_context import ToolContext
    from ouroboros.tools.tool_result import _install_tool_result_sidecar, _restore_tool_result_sidecar

    class _DummyAgent:
        pass

    progress_lines: list[str] = []
    entered = threading.Event()
    release_seat = threading.Event()

    def _start_collection():
        agent = _DummyAgent()
        transcript = _WeakrefableTranscript([{"role": "user", "content": "collect wave " * 128}])
        ctx = ToolContext(
            repo_dir=tmp_path,
            drive_root=tmp_path,
            task_id=TASK,
            messages=transcript,
            emit_progress_fn=lambda text, _a=agent, **_kw: progress_lines.append(text),
        )
        ctx.task_lifecycle_bound = False

        def _collect_wave_copy(live_ctx):
            outer_collector = copy.copy(live_ctx)
            outer_collector._live_progress_ctx_ref = live_progress_ctx_ref(live_ctx)
            inner_collector = copy.copy(outer_collector)
            inner_collector._live_progress_ctx_ref = live_progress_ctx_ref(outer_collector)
            proxy = ReviewUsageProxy(inner_collector)
            proxy.release_live_context()
            return proxy, weakref.ref(outer_collector), weakref.ref(inner_collector)

        with tool_handoff(ctx, "review_change"):
            tok = _install_tool_result_sidecar(ctx, object())
            try:
                proxy, outer_ref, inner_ref = _collect_wave_copy(ctx)
                hold = hold_invocation()

                def _collect_seat(release):
                    try:
                        entered.set()
                        release_seat.wait(5.0)
                        return proxy.emit_progress_fn("seat done")
                    finally:
                        release()

                fut = start_observed(_collect_seat, hold, unstarted=hold, context=copy_review_context())
                assert entered.wait(5.0)
            finally:
                _restore_tool_result_sidecar(tok)

        gc.collect()
        # Both temporary collect_wave / collect_recorded_commit_actor copies are gone, while ctx is alive.
        assert outer_ref() is None
        assert inner_ref() is None
        proxy.emit_progress_fn("same-turn collected progress")
        assert progress_lines == ["same-turn collected progress"]
        return proxy, fut, weakref.ref(ctx), weakref.ref(transcript), weakref.ref(agent)

    proxy, fut, ctx_ref, transcript_ref, agent_ref = _start_collection()
    try:
        assert not fut.done()
        gc.collect()
        # Even while collect_seat is still blocked holding hold_invocation(), ctx/transcript/agent are freed.
        assert ctx_ref() is None
        assert transcript_ref() is None
        assert agent_ref() is None
        assert proxy.emit_progress_fn("post-turn progress") is None
        assert progress_lines == ["same-turn collected progress"]
    finally:
        release_seat.set()
        assert fut.result(timeout=5.0) is None
    assert progress_lines == ["same-turn collected progress"]


def test_non_weakrefable_usage_ctx_keeps_late_custody_containers_without_pinning_transcript(tmp_path):
    """A SimpleNamespace usage_ctx (cannot be weak-referenced) must still receive late custody
    entries via pre-bound shared containers while its transcript is freed once the caller drops it."""
    import gc
    import weakref
    from ouroboros.review_dispatch import ReviewUsageProxy

    def _run_with_namespace():
        transcript = _WeakrefableTranscript([{"role": "user", "content": "ns transcript " * 128}])
        ctx = SimpleNamespace(task_id=TASK, drive_root=tmp_path, messages=transcript)
        proxy = ReviewUsageProxy(ctx)
        proxy.release_live_context()
        # Late worker writes through the released proxy still reach ctx's shared containers.
        proxy._review_settled_attempts["k1"] = "settled-actor"
        proxy._review_pending_invocations["k2"] = {"pending_invocation_id": "inv-1"}
        proxy._review_detached_operations.append({"owner_id": "op-1"})
        assert ctx._review_settled_attempts == {"k1": "settled-actor"}
        assert ctx._review_pending_invocations == {"k2": {"pending_invocation_id": "inv-1"}}
        assert ctx._review_detached_operations == [{"owner_id": "op-1"}]
        return proxy, weakref.ref(transcript)

    proxy, transcript_ref = _run_with_namespace()
    gc.collect()
    assert transcript_ref() is None
    assert proxy._review_settled_attempts == {"k1": "settled-actor"}

"""An already-paid review operation owns its wait, controls and lifetime past its author.

Real consumers only: the substrate runner and custody seam dispatch the panel,
the real ``model_waitable`` wrapper parks a reviewer on a quota refusal inside
the operation's own ``TaskModelWait``, and the gateway/supervisor seams decide
and publish exactly as the Web/Host ingress would.
"""

from __future__ import annotations

import dataclasses
import gc
import json
import os
import queue
import subprocess
import sys
import threading
import time
import weakref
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
    """A real stamp and worker outlive the turn. Suspend time still counts against remote START."""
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
    assert stamp.reserve is None, "no worker can reserve the caller's next roster"

    gc.collect()
    assert ctx_ref() is None, "outliving review must not pin the finished turn's ToolContext"
    assert agent_ref() is None, "outliving review must not pin a temporary agent via emit_progress_fn"
    assert transcript_ref() is None, "outliving review must not pin the finished turn's transcript"

    author = operation.wait.author_frame
    assert author.tool_context is None
    assert author.started_wall == started_wall
    assert deadline_utils.task_wall_origin(author) == started_wall

    # The outliving review still finishes, resolves its wait row, and collects cleanly after GC.
    f.model.ready.set()
    until(lambda: operation.closed)
    resolved = [r for r in (load_task_result(f.root, TASK)["model_waits"] or {}).values() if r["wait_id"] == wait_id][0]
    assert resolved["state"] == "resolved" and resolved["resolution"] == "resource_available"
    assert _collect(run, f) == ("PASS", review_operation.COLLECTED)
    assert len(f.model.calls) == 2

    # Simulate a 1-hour machine sleep with module-local fake clocks (never mutating global time.monotonic), only now
    # that no parked reviewer polls through them, and verify the real execution_window_remaining() and execution_window_bounds().
    clock = SimpleNamespace(wall=started_wall + 3600.0, mono=author.started_monotonic + 10.0)
    with monkeypatch.context() as mp:
        mp.setattr(model_wait, "time", SimpleNamespace(time=lambda: clock.wall, monotonic=lambda: clock.mono))
        mp.setattr(deadline_utils, "time", SimpleNamespace(monotonic=lambda: clock.mono))
        mp.setattr(deadline_utils, "utc_now", lambda: datetime.fromtimestamp(clock.wall, tz=timezone.utc))
        mp.setattr(config, "get_task_abs_ceiling_sec", lambda: None)
        left, end = deadline_utils.execution_window_bounds(author, opened=clock.wall)
        assert left == pytest.approx(590.0)
        assert end == pytest.approx(started_wall + 10.0 + 590.0)


def test_plan_review_usage_ctx_releases_transcript_after_early_release(env, tmp_path):
    """A plan seat sent before a worker moves on delivers its progress to the first queue after GC."""
    from ouroboros.agent import OuroborosAgent
    from ouroboros.review_execution_projection import review_actor_progress_text
    from ouroboros.tools.tool_context import ToolContext

    f = env

    next_queue = queue.Queue()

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
        agent = object.__new__(OuroborosAgent)
        agent.tools = SimpleNamespace(_ctx=ctx)
        agent._current_chat_id, agent._current_task_metadata, agent._event_queue = 7, {}, f.events
        ctx.emit_progress_fn = agent._bind_task_progress_for_task({"id": TASK, "_attempt": 1})
        ctx.owner_message_admission_agent = agent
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
        agent._event_queue = ctx.event_queue = next_queue
        ctx.task_attempt = 2
        return row["review_operation"]["owner_id"], row["wait_id"], run, weakref.ref(ctx), weakref.ref(transcript), weakref.ref(agent)

    owner_id, wait_id, run, ctx_ref, transcript_ref, agent_ref = _run_plan_turn()
    operation = review_operation._LIVE[owner_id]
    assert not operation.closed

    gc.collect()
    assert ctx_ref() is None
    assert transcript_ref() is agent_ref() is None

    f.model.ready.set()
    until(lambda: operation.closed)
    resolved = [r for r in (load_task_result(f.root, TASK)["model_waits"] or {}).values() if r["wait_id"] == wait_id][0]
    assert resolved["state"] == "resolved" and resolved["resolution"] == "resource_available"
    assert _collect(run, f) == ("PASS", review_operation.COLLECTED)
    assert len(f.model.calls) == 2
    from ouroboros.reviewer_slot_config import reviewer_slot_last_executions
    assert reviewer_slot_last_executions()["one"]["review_record_id"] == "rec-1"
    received = review_actor_progress_text("plan_review", "answer_received", _slot())
    events = list(f.events.queue)
    assert next_queue.empty()
    assert any(received in event.get("text", "") and (event["task_id"], event["task_attempt"], event["chat_id"]) ==
               (TASK, 1, 7) for event in events)
    assert [e["phase"] for e in events if e.get("kind") == "review" and e.get("slot_id") == "one"] == ["started", "finished"]
    assert any(e.get("type") == "llm_usage" and e["task_id"] == TASK and e["usage"]["completion_tokens"] == 2 for e in events)


def test_interrupted_wave_keeps_its_own_attempt_and_credits_while_a_tool_finishes(env):
    """The tool still reads its messages. Once it finishes even a blocked stamp keeps only the first task's facts."""
    from ouroboros.review_dispatch import ReviewPaidStamp
    from ouroboros.review_wave import review_call, start_observed
    from ouroboros.serving_preferences import WorkRouteOptions
    from ouroboros.task_pacing import COST_CEILING_ACTIVE, COST_STOP_EXPLICIT, CostCeiling
    from ouroboros.tools.tool_context import ToolContext
    from ouroboros.usage_accounting import UsageScope, usage_scope
    from ouroboros.usage_admission import review_credit_cost_authority

    class Agent:
        pass

    entered, continue_send, finish_tool = threading.Event(), threading.Event(), threading.Event()
    observed, tool_threads = [], []
    options = WorkRouteOptions().replaced("openrouter::m/a", {"sort": "price"})
    scope = UsageScope(drive_root=env.root, task_id=TASK, root_task_id=TASK, root_limit_usd=7)

    def tool(ctx):
        tool_threads.append(threading.current_thread())
        assert finish_tool.wait(20)
        return ctx.messages[0]["content"], ctx.context_fit_plan["value"]

    def begin():
        transcript = _WeakrefableTranscript([{"role": "user", "content": "late tool"}])
        ctx = ToolContext(repo_dir=env.root, drive_root=env.root, task_id=TASK, messages=transcript,
                          work_route_options=options, task_metadata={"root_task_id": TASK})
        agent = Agent()
        agent.tools = SimpleNamespace(_ctx=ctx)
        ctx.emit_progress_fn = lambda *args, **kw: agent.tools
        ctx.owner_message_admission_agent = ctx._schema_reference_registry = agent
        ctx.begin_acceptance_fence = lambda: agent
        ctx.context_fit_plan = {"value": 42}
        ctx._execution_trace = {"transcript": transcript}
        ctx._selected_answer_context = (SimpleNamespace(messages=transcript, tools=agent.tools), None, False)
        ctx._reasoning_retirement_progress = ctx.emit_progress_fn
        ctx._primary_view = ("route", ctx.context_fit_plan)
        ctx._review_continuation_first_send_only = True
        ctx._pending_review_attempt = SimpleNamespace(review_record_id="rec", task_id=TASK, review_retry_key="rk")
        ctx.task_attempt = 1
        ctx._cost_ceiling = CostCeiling(COST_CEILING_ACTIVE, ceiling_usd=4.5)
        ctx._cost_stop_policy = {"authority": COST_STOP_EXPLICIT}
        with _parent(env) as parent, usage_scope(scope):
            parent.tool_context = ctx
            parent.reply_wait.emit_progress = ctx.emit_progress_fn
            expected = review_credit_cost_authority(ctx, TASK)
            assert expected is not None
            late_tool = start_observed(tool, ctx)
            call = review_call(ctx)

            def pay():
                entered.set()
                assert continue_send.wait(20)
                observed.append(call.task_id)

            stamp = call._review_paid_stamp = ReviewPaidStamp(pay, fail_closed=True)
            writer = start_observed(stamp)
            assert entered.wait(10)
            ctx.task_attempt = 2
            ctx.work_route_options = None
            ctx._pending_review_attempt = None
            ctx._review_continuation_first_send_only = False
            ctx._cost_ceiling = None
            ctx._cost_stop_policy.clear()
        return parent, call, late_tool, writer, [weakref.ref(x) for x in (ctx, transcript, agent)], expected

    try:
        parent, call, late_tool, writer, refs, expected = begin()
        assert parent.tool_context is None and all(ref() is not None for ref in refs)
        finish_tool.set()
        assert late_tool.result(10) == ("late tool", 42)
        # The result arrives before its thread lets go of the arguments. The stamp stays blocked meanwhile.
        [tool_thread] = tool_threads
        tool_thread.join(10)
        assert not tool_thread.is_alive()
        gc.collect()
        assert not writer.done() and all(ref() is None for ref in refs)
        assert call.work_route_options == options and call.task_attempt == 1
        assert call._pending_review_attempt.review_record_id == "rec" and call._review_continuation_first_send_only
        assert all(getattr(call, name, None) is None for name in (
            "messages", "owner_message_admission_agent", "begin_acceptance_fence",
            "_schema_reference_registry", "_execution_trace", "context_fit_plan", "_selected_answer_context",
            "_reasoning_retirement_progress", "_primary_view"))
        assert call.emit_progress_fn("late") is None
        with model_wait.operation_wait_scope(parent), usage_scope(scope), review_operation.review_operation_scope(
                request=_request(), slots=[_slot()], usage_ctx=call, task_id=TASK, reserved_operations={}) as binding:
            assert review_credit_cost_authority(call, TASK) == binding.operation.wait.credit_cost_policy == expected
    finally:
        finish_tool.set()
        continue_send.set()
    writer.result(10)
    call._review_paid_stamp()
    assert observed == [TASK] and call._review_paid_stamp.fired


@pytest.mark.parametrize("standalone", [True, False])
def test_replays_are_shared_but_late_execution_and_loss_belong_to_their_own_call(tmp_path, standalone):
    from ouroboros.review_wave import return_review_call, review_call
    from ouroboros.tools.tool_context import ToolContext

    transcript = _WeakrefableTranscript([{"role": "user", "content": "turn"}])
    cls = SimpleNamespace if standalone else ToolContext
    ctx = cls(repo_dir=tmp_path, drive_root=tmp_path, task_id=TASK, messages=transcript)
    a = review_call(ctx)
    a._review_detached_operations.append({"owner_id": "op-a"})
    return_review_call(ctx, a, [])
    assert ctx._review_detached_operations == [{"owner_id": "op-a"}]
    b = review_call(ctx)
    b._last_review_slot_executions["one"] = {"profile": "b"}
    return_review_call(ctx, b, [{"slot_id": "one"}])
    a._last_review_slot_executions.update(one={"profile": "a"}, two={"profile": "a"})
    a._review_custody_lost = True
    a._review_settled_attempts["first"] = "settled"
    a._review_pending_invocations["second"] = {"pending_invocation_id": "inv"}
    assert ctx._review_settled_attempts == {"first": "settled"}
    assert ctx._review_pending_invocations == {"second": {"pending_invocation_id": "inv"}}
    assert ctx._last_review_slot_executions == {"one": {"profile": "b"}}
    assert ctx._review_detached_operations == [] and not ctx._review_custody_lost
    ref = weakref.ref(transcript)
    del ctx, transcript
    gc.collect()
    assert ref() is None
    assert a._last_review_slot_executions == {"one": {"profile": "a"}, "two": {"profile": "a"}}
    assert a._review_settled_attempts["first"] == "settled"


def test_tool_bound_outliving_review_releases_context_and_transcript_across_contextvars(env, tmp_path):
    """An outliving review dispatched under tool_handoff + _TOOL_RESULT_STATE + run_review_coroutine
    + run_in_executor must not pin ToolContext, transcript, or Agent via copied contextvars on
    either the seat thread or an interrupted coroutine/executor thread."""
    import asyncio
    import contextvars
    from ouroboros.owner_pause import tool_handoff
    from ouroboros.review_wave import review_call, detach_review_call, run_review_coroutine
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
                    call = review_call(ctx)

                    async def _dispatch():
                        loop = asyncio.get_running_loop()
                        return await loop.run_in_executor(
                            None,
                            contextvars.copy_context().run,
                            lambda: run_review_request(
                                req, slots=[_slot()], drive_root=f.root, usage_ctx=call, llm=f.model
                            ),
                        )

                    run = run_review_coroutine(_dispatch())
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
                call = review_call(ctx)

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
                start_observed(asyncio.run, _blocked_coro(), done=fut)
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
    """A blocked collector holds the invocation, never its source, invocation log or tool-result slot."""
    from ouroboros.owner_pause import tool_handoff
    from ouroboros.review_wave import review_call, start_observed
    from ouroboros.tool_call_log import invocation_scope
    from ouroboros.tool_custody import hold_invocation
    from ouroboros.tools.tool_context import ToolContext
    from ouroboros.tools.tool_result import _install_tool_result_sidecar, _restore_tool_result_sidecar

    class Agent:
        pass

    lines = []
    entered, release_seat = threading.Event(), threading.Event()

    def start():
        agent = Agent()
        messages = _WeakrefableTranscript([{"role": "user", "content": "collect wave"}])
        ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=TASK, messages=messages,
                          emit_progress_fn=lambda text, _a=agent: lines.append(text))
        with invocation_scope({"_worker_future": agent}), tool_handoff(ctx, "review_change"):
            tok = _install_tool_result_sidecar(ctx, object())
            try:
                collector = review_call(ctx)
                inner = review_call(collector)
                emit = inner.emit_progress_fn
                def collect(release):
                    try:
                        entered.set()
                        assert release_seat.wait(20)
                        return emit("after GC")
                    finally:
                        release()
                hold = hold_invocation()
                future = start_observed(collect, hold, unstarted=hold)
                assert entered.wait(10)
            finally:
                _restore_tool_result_sidecar(tok)
        temporary = [weakref.ref(x) for x in (collector, inner)]
        del collector, inner
        gc.collect()
        assert all(ref() is None for ref in temporary)
        emit("same turn")
        assert lines == ["same turn"]
        return future, [weakref.ref(x) for x in (ctx, messages, agent)]

    try:
        future, refs = start()
        gc.collect()
        assert not future.done() and all(ref() is None for ref in refs)
    finally:
        release_seat.set()
    assert future.result(10) is None and lines == ["same turn"]


@pytest.mark.parametrize("standalone", [True, False])
def test_a_callback_no_weak_reference_can_hold_reports_until_its_turn_ends(tmp_path, standalone):
    """A slotted callable that names its own turn still reports from each review the turn started, also after
    the tool that started it returned and the turn moved on to another callback. No review keeps the turn."""
    from ouroboros.review_wave import review_call
    from ouroboros.review_waiting import review_invocation
    from ouroboros.tools.review_change_custody import change_task
    from ouroboros.tools.tool_context import ToolContext

    class Fixed:
        __slots__ = ("lines", "turn")

        def __init__(self, lines, turn):
            self.lines, self.turn = lines, turn

        def __call__(self, text, **kwargs):
            self.lines.append((text, kwargs))
            return len(self.lines)

    with pytest.raises(TypeError):
        weakref.ref(Fixed([], None))
    first, second, calls = [], [], []

    @review_invocation
    def start_review(author):
        calls.append(review_call(change_task(author)))
        return "started"

    messages = _WeakrefableTranscript([{"role": "user", "content": "slotted progress"}])
    fields = {"repo_dir": tmp_path, "drive_root": tmp_path, "task_id": TASK, "messages": messages}
    ctx = SimpleNamespace(**fields) if standalone else ToolContext(**fields)
    ctx.emit_progress_fn = Fixed(first, ctx)
    assert start_review(ctx) == "started"
    calls += [review_call(ctx), review_call(calls[0])]
    ctx.emit_progress_fn = Fixed(second, ctx)
    later = review_call(ctx)
    gc.collect()
    assert [call.emit_progress_fn(f"live {n}", narration=False) for n, call in enumerate(calls)] == [1, 2, 3]
    assert first == [(f"live {n}", {"narration": False}) for n in range(3)] and second == []
    assert later.emit_progress_fn("next callback") == 1 and second == [("next callback", {})]

    turn = weakref.ref(messages)
    del ctx, messages, fields
    gc.collect()
    assert turn() is None
    assert [call.emit_progress_fn("late") for call in (*calls, later)] == [None] * 4
    assert len(first) == 3 and len(second) == 1


def test_a_service_method_reports_for_as_long_as_its_service_lives(tmp_path):
    """The bound method is a temporary object. The review follows the service behind it, also past the turn."""
    from ouroboros.review_wave import review_call
    from ouroboros.tools.tool_context import ToolContext

    lines = []

    class Service:
        def report(self, text, **kwargs):
            lines.append((text, kwargs))
            return True

    service, replacement = Service(), Service()
    messages = _WeakrefableTranscript([{"role": "user", "content": "service progress"}])
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=TASK, messages=messages,
                      emit_progress_fn=service.report)
    call = review_call(ctx)
    ctx.emit_progress_fn = replacement.report
    turn, owner = weakref.ref(messages), weakref.ref(service)
    del ctx, messages
    gc.collect()
    assert turn() is None and call.emit_progress_fn("service update", narration=True) is True
    assert lines == [("service update", {"narration": True})]
    del service
    gc.collect()
    assert owner() is None and call.emit_progress_fn("late") is None and len(lines) == 1


class _Message(dict):
    pass


class _PeerFailure(Exception):
    pass


def _collect_and_leave(root, message):
    from ouroboros.owner_pause import tool_handoff
    from ouroboros.review_state_records import CommitAttemptRecord
    from ouroboros.tools.review_collection import collect_wave
    from ouroboros.tools.tool_context import ToolContext

    attempt = CommitAttemptRecord(
        ts="2026-01-01T00:00:00Z", task_id=TASK, tool_name="review_change", commit_message="",
        attempt=1, status="reviewing", paid=True, late_result_pending=True,
        review_retry_key="review:slow", review_record_id="rl-slow",
        triad_raw_results=[{"slot_id": slot, "model_id": slot, "operation_id": f"op-{slot}",
                            "operation_state": "in_flight", "late_result_pending": True}
                           for slot in ("first", "second")])
    record = {"record_id": attempt.review_record_id, "task_id": TASK, "surface": "change",
              "state": "pending", "brief": {"dispute_input": {}}}
    messages = _WeakrefableTranscript([message])
    ctx = ToolContext(repo_dir=root, drive_root=root, task_id=TASK, messages=messages)
    ctx.task_lifecycle_bound, ctx.task_attempt = True, 1
    write_task_result(root, TASK, "running", task_attempt=1, chat_id=7)
    with _parent(SimpleNamespace(root=root, events=queue.Queue())) as wait:
        wait.tool_context = ctx
        with pytest.raises(_PeerFailure), tool_handoff(ctx, "review_change"):
            collect_wave(ctx, root, attempt, record, reissue="review_change", read_only=True)
        assert ctx.messages is messages and messages, "the author still needs this turn"
    return {"context": weakref.ref(ctx), "transcript": weakref.ref(messages), "message": weakref.ref(messages[0])}


def test_collect_error_releases_the_turn_while_a_peer_still_reads(tmp_path, monkeypatch, provider_catalog_offline):
    """One receipt lookup fails after a second collector has entered its read."""
    from tests.launcher_network_guard import deny_real_network

    entered, resume, expired = threading.Event(), threading.Event(), threading.Event()
    threads = {}

    def read(root, *, row, **kwargs):
        slot = row["slot_id"]
        threads[slot] = threading.current_thread()
        if slot == "first":
            assert entered.wait(30)
            raise _PeerFailure
        entered.set()
        if not resume.wait(60):
            expired.set()
        return row

    monkeypatch.setattr(review_operation, "collect_recorded_review_actor", read)
    with deny_real_network() as attempts:
        try:
            refs = _collect_and_leave(tmp_path, _Message(role="user", content="hello"))
            threads["first"].join(60)
            assert not threads["first"].is_alive()
            gc.collect()
            retained = [name for name, ref in refs.items() if ref() is not None]
            assert threads["second"].is_alive() and not resume.is_set()
        finally:
            resume.set()
            for thread in list(threads.values()):
                thread.join(60)
                assert not thread.is_alive()
    assert not attempts and not expired.is_set()
    gc.collect()
    assert all(ref() is None for ref in refs.values()), "a reference survived both collectors"
    assert not retained, f"retained until the slow read returned: {retained}"

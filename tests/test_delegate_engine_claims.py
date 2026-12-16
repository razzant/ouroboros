"""#5147 through the real task tool, custody transaction, review rejoin and HTTP adapter.

Only the engine or a specific failure boundary is simulated. No live engine.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import delegate_custody as custody, delegate_custody_current as current, store
from ouroboros import delegate_engine_claims as claims, delegate_invocation as inv
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from ouroboros.gateways import claudexor_start_claims as wire
from tests import _delegated_transport_shared as transport
from tests._delegated_transport_shared import _owned_gateway_uses_each_test_transport  # noqa: F401

NOW = "2026-12-13T12:01:01.000Z"
CLAIM_ID = "sc-" + "1" * 32
DIGEST = "sha256:" + "e" * 64
BASE = "/v2/start-claims"


class ClaimEngine(transport.Engine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pending = {}
        self.claim_requests = []
        self.settle_requests = []
        self.support = True
        self.after_issue = None
        self.before_create_reply = None
        self.before_settle_reply = None
        self.create_result = "lost"
        self.settle_result = None

    def __call__(self, request):
        path = request.url.path
        if path == "/v2/operations" and self.support:
            return httpx.Response(200, json={"operations": [*transport.LOOKUPS, *(
                {"method": method, "path": route} for method, route in wire.ROUTES)]})
        if not path.startswith(BASE):
            return super().__call__(request)
        key = request.headers["Idempotency-Key"]
        self.claim_requests.append(path)
        body = json.loads(request.read())
        if path == BASE + "/runs" or path.startswith(BASE + "/threads/"):
            thread = path.split("/")[-2] if "/threads/" in path else None
            claim_id = CLAIM_ID if not self.pending else f"sc-{len(self.pending) + 1:032x}"
            echo = {"claimId": claim_id, "storeId": self.store,
                    "operation": wire.TURN if thread else wire.RUN, "threadId": thread, "requestDigest": DIGEST}
            assert key not in self.pending, "a new sender issued this key twice"
            self.pending[key] = {"echo": echo, "body": body, "job": None, "sealed": False}
            if self.after_issue is not None:
                self.after_issue(key)
            return httpx.Response(200, json={**echo, "state": "open", "issuedAt": NOW})
        row = self.pending[key]
        echo = row["echo"]
        claim_id = echo["claimId"]
        if path == f"{BASE}/{claim_id}/settle":
            observe = body.pop("observeOnly", None)
            assert observe in (None, True)
            self.settle_requests.append((key, observe))
            assert body == {name: value for name, value in echo.items() if name != "claimId"}
            if self.before_settle_reply is not None:
                self.before_settle_reply(observe)
            if self.settle_result is not None:
                code, alteration = self.settle_result
                return httpx.Response(code, json={**echo, "status": "refused", "decidedAt": NOW, **alteration})
            if row["job"] is None:
                if observe:
                    return httpx.Response(409, json={"code": "start_claim_pending", "retryable": True, "message": "pending"})
                row["sealed"] = True
                return httpx.Response(200, json={**echo, "status": "refused", "decidedAt": NOW})
            addressed = ({"threadId": echo["threadId"], "turnId": "turn-1"} if echo["threadId"] else {})
            return httpx.Response(200, json={**echo, "status": "accepted", "decidedAt": NOW,
                                             "handle": self._handle(row["job"], **addressed)})
        thread = echo["threadId"]
        assert path == (f"{BASE}/{claim_id}/threads/{thread}/turns" if thread else f"{BASE}/{claim_id}/runs")
        assert row["body"] == body and not row["sealed"], "create was for different bytes or an already sealed claim"
        assert row["job"] is None, "a claimed create was re-sent"
        self.creates.append((key, self.store, body))
        if self.before_create_reply is not None:
            return self.before_create_reply(key, body)
        if self.create_result != "not_received":
            row["job"] = self.accept(key, body, state="succeeded")
        if self.create_result == "5xx":
            return httpx.Response(503, json={"code": "unavailable", "message": "reply lost"})
        raise httpx.ReadTimeout("the create reply was lost")


def _tool(tmp_path, monkeypatch, engine_class=ClaimEngine):
    monkeypatch.setattr(transport, "Engine", engine_class)
    return transport._delegating(tmp_path, monkeypatch)


@pytest.mark.parametrize("result", ["lost", "5xx"])
def test_a_lost_claimed_create_binds_the_original_job_once(tmp_path, monkeypatch, result):
    registry, engine = _tool(tmp_path, monkeypatch)
    engine.create_result = result
    started = transport._start(registry)
    assert started["status"] == "started", started
    token = started["invocation_id"]
    assert engine.claim_requests == [BASE + "/runs", f"{BASE}/{CLAIM_ID}/runs", f"{BASE}/{CLAIM_ID}/settle"]
    assert len(engine.creates) == len(engine.commands) == 1
    assert c_record(tmp_path, token)["state"] == "started"
    assert transport._start(registry, retry_of=token)["reason"] == "invocation_already_started"
    assert len(transport._rows(tmp_path, custody.STARTED, token)) == 1


@pytest.mark.parametrize("bound_first", [False, True])
def test_a_claimed_create_error_keeps_the_accepted_commands_terminal_receipt(tmp_path, monkeypatch, bound_first):
    registry, engine = _tool(tmp_path, monkeypatch)
    problem = {"code": "subscription_window_exhausted", "status": 429, "message": "window spent"}

    def accept_then_refuse(key, body):
        engine.pending[key]["job"] = engine.accept(key, body, run=False, state="failed", spend=None, problem=problem)
        if bound_first:
            transport._sweep(tmp_path, engine, live={registry._ctx.task_id})
        return httpx.Response(429, json=problem)

    engine.before_create_reply = accept_then_refuse
    answer = transport._start(registry)
    assert answer["status"] == "started" and answer["run_id"] == "job-1", answer
    if bound_first:
        assert answer["accepted_start_state"] == "failed"
        assert answer["lookup"]["lookup"] == "not_read"
    else:
        assert answer["lookup"]["state"] == "failed" and answer["lookup"]["problem"] == problem
    assert answer["lookup"]["start_refusal"] == {"code": problem["code"], "status": 429}
    assert len(engine.settle_requests) == len(engine.creates) == 1 and not engine.lookups
    started, = transport._rows(tmp_path, custody.STARTED, answer["invocation_id"])
    assert started["accepted_start_state"] == "failed"


@pytest.mark.parametrize("corruption", [None, (201, {}), (404, {}), (409, {}), (200, {"storeId": "foreign"}),
    (200, {"claimId": "sc-" + "2" * 32}), (200, {"operation": wire.TURN}), (200, {"threadId": "other"}),
    (200, {"requestDigest": "sha256:" + "f" * 64}), (200, {"decidedAt": "not-a-timestamp"})])
def test_only_exact_http_200_sealed_refusal_closes_the_start(tmp_path, monkeypatch, corruption):
    registry, engine = _tool(tmp_path, monkeypatch)
    engine.create_result, engine.settle_result = "not_received", corruption
    answer = transport._start(registry)
    token = next(iter(engine.pending))
    assert bool(answer.get("definitely_unrun")) is (corruption is None), answer
    if corruption is not None:
        assert answer["pending_invocation_id"] == token
        assert c_record(tmp_path, token)["state"] == "pending"
        assert transport._start(registry, retry_of=token)["pending_invocation_id"] == token
        engine.settle_result = None
        answer = transport._start(registry, retry_of=token)
        assert answer["definitely_unrun"] is True
    assert c_record(tmp_path, token)["state"] == "failed_definite"
    with store.open_store(tmp_path, write=False) as view:
        failure = view.get_row("custody_refused", token)["failure"]
    assert failure[claims.RECEIPT]["claim_id"] == CLAIM_ID and not failure.get("start_sent")
    assert answer["claim_resolution"]["cost_kind"] == "unknown"
    assert len(engine.creates) == 1 and not engine.commands


def c_record(root, token):
    return custody.invocation_record(root, token)


@pytest.mark.parametrize("fault", ["admission", "first-read", "second-read"])
def test_first_tool_sender_returns_even_if_its_handoff_is_refused(tmp_path, monkeypatch, fault):
    from contextlib import contextmanager

    from ouroboros import delegate_resume, review_operation

    registry, engine = _tool(tmp_path, monkeypatch)
    real_read, real_admit = claims._read, delegate_resume._admit_start
    reads = 0

    def busy(*_args, **_kwargs):
        raise store.StoreBusy("fixture store busy", reason="contention")

    @contextmanager
    def admit(*args):
        with monkeypatch.context() as patch:
            patch.setattr(inv, "_read", busy)
            with real_admit(*args):
                yield

    def read(*args, **kwargs):
        nonlocal reads
        reads += 1
        if reads == (1 if fault == "first-read" else 2):
            busy()
        return real_read(*args, **kwargs)

    if fault == "admission":
        monkeypatch.setattr(delegate_resume, "_admit_start", admit)
    else:
        monkeypatch.setattr(claims, "_read", read)
    answer = transport._start(registry)
    key = answer["pending_invocation_id"]
    assert answer["reason"] == (delegate_resume.BUSY if fault == "admission" else delegate_resume.UNREADABLE)
    record = c_record(tmp_path, key)
    assert record["state"] == "pending" and record[inv.CLAIM] is None
    assert record[inv.CLAIM_RETURNED] is True
    [requested] = transport._rows(tmp_path, custody.START_REQUESTED, key)
    [returned] = transport._rows(tmp_path, custody.ENGINE_CLAIM_RETURNED, key)
    assert returned["request_event_id"] == requested["event_id"]
    assert returned["task_id"] == requested["task_id"] == record["task_id"] == registry._ctx.task_id
    sender = requested[inv.CLAIM_SENDER]
    assert sender == review_operation.controller_identity() == returned[inv.CLAIM_SENDER]
    monkeypatch.setattr(review_operation, "controller_identity", lambda: {**sender, "pid": sender["pid"] + 1})
    monkeypatch.setattr(review_operation, "controller_state", lambda _: "alive")
    closed, = transport._sweep(tmp_path, engine)
    assert closed["action"] == "invocation_closed" and closed["reason"] == "engine_claim_not_issued"
    assert c_record(tmp_path, key)["state"] == "failed_definite"
    assert not engine.claim_requests and not engine.creates and not engine.cancels


@pytest.mark.parametrize("request_kind", ["own", "different-event", "reserved"])
def test_ordinary_sender_lease_and_request_identity(tmp_path, monkeypatch, request_kind):
    from ouroboros.tools import delegate

    registry, engine = _tool(tmp_path, monkeypatch)
    register = delegate.claimed_start_request
    normal_operation = delegate.run_operation
    sender_events = []

    def publish(root, **facts):
        sender_events.append(facts.get("event_id"))
        if request_kind == "different-event":
            facts["event_id"] = "another-start-request"
        elif request_kind == "reserved":
            facts["handoff"] = inv.HANDOFF_UNSENT
        return register(root, **facts)

    def operation(source, function):
        [record] = custody.pending_invocations(tmp_path)
        key = record["invocation_id"]
        assert inv.CLAIM_RETURNED not in c_record(tmp_path, key)
        with engine.gateway() as gateway:
            _, observed = claims.settle_saved(tmp_path, gateway, record)
        assert observed["reason"] == ("engine_claim_first_handoff_reserved" if request_kind == "reserved"
                                      else "engine_claim_sender_active")
        return normal_operation(source, function)

    monkeypatch.setattr(delegate, "claimed_start_request", publish)
    monkeypatch.setattr(delegate, "run_operation", operation)
    result = transport._start(registry)
    if request_kind != "own":
        assert result.get("reason") == "engine_claim_lookup_only", result
        key = result["pending_invocation_id"]
        record = c_record(tmp_path, key)
        [requested] = transport._rows(tmp_path, custody.START_REQUESTED, key)
        [sender_event] = sender_events
        assert sender_event and sender_event != "another-start-request"
        assert requested["event_id"] == ("another-start-request" if request_kind == "different-event" else sender_event)
        assert claims.first_handoff(record) is (request_kind == "reserved")
        assert record["state"] == "pending" and inv.CLAIM_RETURNED not in record
        assert not transport._rows(tmp_path, custody.ENGINE_CLAIM_RETURNED, key)
        assert not engine.claim_requests and not engine.creates
    else:
        assert result["status"] == "started" and len(engine.creates) == len(engine.commands) == 1


class RegistrationClaimEngine(ClaimEngine):
    """Adds the addressed registry API to the same in-memory engine/store."""

    PROJECT = "prj-temporary"
    REGISTRY = "/v2/projects"

    def __init__(self, tmp_path):
        super().__init__(tmp_path)
        self.projects, self.releases = {}, []

    def __call__(self, request):
        path, method = request.url.path, request.method
        if path == "/v2/operations":
            operations = super().__call__(request).json()["operations"]
            return httpx.Response(200, json={"operations": [*operations,
                {"method": "GET", "path": f"{self.REGISTRY}/:id/registration"},
                {"method": "POST", "path": f"{self.REGISTRY}/:id/release"}]})
        if path == self.REGISTRY:
            if method == "GET":
                return httpx.Response(200, json={"projects": [
                    {"id": project, "root": root} for root, project in self.projects.items()]})
            assert method == "POST" and request.headers["Idempotency-Key"]
            root = json.loads(request.read())["root"]
            created = root not in self.projects
            return httpx.Response(200, json={"id": self.projects.setdefault(root, self.PROJECT),
                                             "root": root, "storeId": self.store, "created": created})
        if path.startswith(self.REGISTRY + "/"):
            _, _, _, project, operation = path.split("/")
            fields = json.loads(request.read()) if method == "POST" else request.url.params
            root = fields["expectedRoot"]
            assert fields["expectedStoreId"] == self.store and self.projects[root] == project
            receipt = {"projectId": project, "root": root, "storeId": self.store}
            if operation == "release":
                assert method == "POST" and set(fields) == {"expectedRoot", "expectedStoreId"}
                self.releases.append(project)
                del self.projects[root]
                return httpx.Response(200, json={**receipt, "state": "released"})
            assert operation == "registration" and method == "GET"
            candidate = fields.get("candidate")
            return httpx.Response(200, json={**receipt, "state": "present",
                **({"candidateMatch": "same" if candidate == root else "different"} if candidate else {})})
        return super().__call__(request)


def _shared_start_without_reply(root, engine, scope, workspace, task, key):
    """A different project's start in the registered folder; custody is committed before any wire send."""
    from ouroboros.task_results import write_task_result

    write_task_result(root, task, "running", root_task_id=task)
    request = {"prompt": task, "mode": "agent", "access": "workspace_write", "primaryHarness": "some-route",
               "scope": {"kind": "project", "root": scope},
               "execution": {"isolation": "live", "delegated": True, "workspaceRoot": workspace}}
    with engine.gateway() as gateway:
        mode = claims.opt_in(gateway)
        assert mode[inv.MODE] is True
        assert custody.record_start_requested(root, gateway=gateway, task_id=task, root_task_id=task,
            invocation_id=key, idempotency_key=key, route="some-route", request=request,
            project_id=engine.projects[scope], project_owned=False, project_persistent=True,
            daemon_store_id=engine.store, **mode)
        claim = wire.issue(gateway, wire.RUN, None, request, key)
        claim.pop("state")
        assert custody.emit(root, custody.ENGINE_CLAIM, {"invocation_id": key, "task_id": task, inv.CLAIM: claim})
        with pytest.raises(ClaudexorUnavailable):
            wire.create(gateway, claim, request, key)


def test_claim_refusal_releases_one_registration_and_its_two_uses_only_when_idle(tmp_path, monkeypatch):
    from ouroboros import delegate_registration_policy
    from ouroboros.task_results import write_task_result

    monkeypatch.setattr(delegate_registration_policy, "_CREATED_REPORTED", {})
    tmp_path = tmp_path.resolve()
    registry, engine = _tool(tmp_path, monkeypatch, RegistrationClaimEngine)
    folder = str(tmp_path)
    other = tmp_path / "other-project"
    other.mkdir()
    scope, project = str(other), engine.PROJECT
    engine.projects[scope] = "prj-existing"
    file = tmp_path / "keep.txt"
    file.write_text("the shared folder remains", encoding="utf-8")
    engine.create_result, engine.settle_result = "not_received", (503, {})
    creator = transport._start(registry)["pending_invocation_id"]
    owner = c_record(tmp_path, creator)["task_id"]
    key = current.owed_key(project, {"daemon_store_id": engine.store})

    def registration_rows(expected_uses, *, released=False):
        with store.open_store(tmp_path, write=False) as view:
            duties = view.set_rows(current.OWED)
            uses = view.set_rows(current._USES)
        assert set(duties) == (set() if released else {key})
        if not released:
            assert (duties[key]["invocation_id"], duties[key]["registration_root"]) == (creator, folder)
        assert uses == {key + "\n" + token: {"invocation_id": token} for token in expected_uses}
        assert engine.releases == ([project] if released else [])
        assert engine.projects == ({scope: "prj-existing"} if released else {scope: "prj-existing", folder: project})

    # An unanswered settle cannot retire even an otherwise unused registration.
    write_task_result(tmp_path, owner, "completed", root_task_id=owner)
    held, = transport._sweep(tmp_path, engine)
    assert (held["invocation_id"], held["action"], held["reason"]) == (
        creator, "invocation_retained", "engine_claim_unsettled")
    assert engine.settle_requests[-1] == (creator, None)
    assert c_record(tmp_path, creator)["state"] == "pending"
    registration_rows(())

    _shared_start_without_reply(tmp_path, engine, scope, folder, "live-owner", "live-use")
    job = engine.accept("live-use", engine.pending["live-use"]["body"], state="running")
    engine.pending["live-use"]["job"] = job
    engine.settle_result = None
    transport._sweep(tmp_path, engine, live={"live-owner"})
    assert engine.pending[creator]["sealed"] and c_record(tmp_path, creator)["state"] == "failed_definite"
    live, = transport._held(tmp_path, "live-use")
    assert not live.settled and engine.settle_requests[-1] == ("live-use", True)
    registration_rows(("live-use",))

    # Once the live holder ends, only the other, still-unanswered start may hold the folder.
    _shared_start_without_reply(tmp_path, engine, scope, folder, "unknown-owner", "unknown-use")
    engine.commands[job]["state"] = "succeeded"
    write_task_result(tmp_path, "live-owner", "completed", root_task_id="live-owner")
    transport._sweep(tmp_path, engine, live={"unknown-owner"})
    assert current.run(tmp_path, live.run_id).settled
    assert engine.settle_requests[-1] == ("unknown-use", True)
    assert c_record(tmp_path, "unknown-use")["state"] == "pending"
    registration_rows(("live-use", "unknown-use"))

    write_task_result(tmp_path, "unknown-owner", "completed", root_task_id="unknown-owner")
    closed, = transport._sweep(tmp_path, engine)
    assert (closed["invocation_id"], closed["action"], closed["claim_resolution"]["status"]) == (
        "unknown-use", "invocation_closed", "refused")
    assert engine.settle_requests[-1] == ("unknown-use", None) and engine.pending["unknown-use"]["sealed"]
    assert custody.pending_invocations(tmp_path) == []
    registration_rows((), released=True)
    assert transport._sweep(tmp_path, engine) == []
    registration_rows((), released=True)
    [retired] = transport._rows(tmp_path, custody.PROJECT_RETIRED)
    assert (retired["project_id"], retired["removal_outcome"]) == (project, "removed")
    assert [request[0] for request in engine.creates] == [creator, "live-use", "unknown-use"]
    assert list(engine.commands) == [job] and not engine.cancels
    assert file.read_text(encoding="utf-8") == "the shared folder remains"


@pytest.mark.parametrize("fault, explicit_retry", [
    ("claim_rollback", False), ("claim_ack_lost", False), ("return_rollback", False), ("return_ack_lost", False),
    ("claim_ack_lost", True),
])
def test_a_transient_custody_failure_leaves_the_return_available_to_recovery(tmp_path, monkeypatch, fault, explicit_retry):
    from ouroboros import review_operation

    registry, engine = _tool(tmp_path, monkeypatch)
    real_emit = custody.emit
    engine.create_result, engine.settle_result = "not_received", (503, {})
    affected = custody.ENGINE_CLAIM if fault.startswith("claim_") else custody.ENGINE_CLAIM_RETURNED
    fault_injected = False

    def failed_publication(root, kind, payload, **kwargs):
        nonlocal fault_injected
        if kind != affected or fault_injected:
            return real_emit(root, kind, payload, **kwargs)
        fault_injected = True
        if fault.endswith("ack_lost"):
            assert real_emit(root, kind, payload, **kwargs)
        return False

    monkeypatch.setattr(custody, "emit", failed_publication)
    held = transport._start(registry)
    key = held["pending_invocation_id"]
    saved = c_record(tmp_path, key)[inv.CLAIM]
    assert fault_injected and (saved is None if fault == "claim_rollback" else saved["claim_id"] == CLAIM_ID)
    creates = int(fault.startswith("return_"))
    assert len(engine.creates) == creates  # even a successful claim read-back after a lost ACK grants no create
    assert custody.pending_invocations(tmp_path)[0][inv.CLAIM] == saved
    opened = current.fold(custody.custody_rows(tmp_path))["open"][f"invocation:{key}"]
    [returned] = transport._rows(tmp_path, custody.ENGINE_CLAIM_RETURNED, key)
    assert opened[inv.CLAIM] == saved and opened[inv.CLAIM_RETURNED] is True
    sender = review_operation.controller_identity()
    assert returned[inv.CLAIM_SENDER] == sender
    # A different controller, with no local sender state, knows the process still lives.
    monkeypatch.setattr(review_operation, "controller_identity", lambda: {**sender, "pid": sender["pid"] + 1})
    monkeypatch.setattr(review_operation, "controller_state", lambda _: "alive")
    engine.settle_result = None
    if explicit_retry:
        closed = transport._start(registry, retry_of=key)
        assert closed["definitely_unrun"] is True and closed["claim_resolution"]["status"] == "refused"
    else:
        closed, = transport._sweep(tmp_path, engine)
        assert closed["action"] == "invocation_closed"
    assert len(engine.creates) == creates
    assert c_record(tmp_path, key)["state"] == "failed_definite"
    assert bool(engine.pending[key]["sealed"]) is (saved is not None)


@pytest.mark.parametrize("closed_before_drain", [False, True], ids=["retry-local-write", "already-closed"])
def test_a_repeated_store_busy_owes_only_the_original_sender_return(tmp_path, monkeypatch, closed_before_drain):
    from ouroboros import custody_owed, review_operation

    registry, engine = _tool(tmp_path, monkeypatch)
    monkeypatch.setattr(custody_owed, "_FACTS", {})
    monkeypatch.setattr(custody_owed, "_wake", None)
    sender = review_operation.controller_identity()
    engine.create_result, engine.settle_result = "not_received", (503, {})
    real_publish = current.publish

    def busy(root, event, **kwargs):
        if event["type"] == custody.ENGINE_CLAIM_RETURNED:
            raise store.StoreBusy("fixture return write busy", reason="contention")
        return real_publish(root, event, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(current, "publish", busy)
        key = transport._start(registry)["pending_invocation_id"]
        assert custody_owed.labels() == [key]
        assert custody_owed.drain() == custody_owed.drain() == 1
        assert not transport._rows(tmp_path, custody.ENGINE_CLAIM_RETURNED, key)
    with monkeypatch.context() as observer:
        observer.setattr(review_operation, "controller_identity", lambda: {**sender, "pid": sender["pid"] + 1})
        observer.setattr(review_operation, "controller_state", lambda _: "alive")
        engine.settle_result = (200, {}) if closed_before_drain else None
        transport._sweep(tmp_path, engine)
        assert engine.settle_requests[-1] == (key, True)  # no return proof from a failed local write
        before = c_record(tmp_path, key)
        assert before["state"] == ("failed_definite" if closed_before_drain else "pending")
    assert custody_owed.drain() == 0  # the real worker drains from the still-alive original process
    after = c_record(tmp_path, key)
    if closed_before_drain:
        assert after == before  # a durable closure wins; its earlier receipt is not rewritten
        assert not transport._rows(tmp_path, custody.ENGINE_CLAIM_RETURNED, key)
    else:
        assert after[inv.CLAIM_RETURNED] is True
        assert len(transport._rows(tmp_path, custody.ENGINE_CLAIM_RETURNED, key)) == 1
        monkeypatch.setattr(review_operation, "controller_identity", lambda: {**sender, "pid": sender["pid"] + 1})
        monkeypatch.setattr(review_operation, "controller_state", lambda _: "alive")
        transport._sweep(tmp_path, engine)
        assert engine.settle_requests[-1] == (key, None)
    assert c_record(tmp_path, key)["state"] == "failed_definite"
    assert len(engine.creates) == 1 and not engine.commands and not engine.cancels


def test_another_producer_cannot_save_the_same_claim_or_seal_it_mid_issue(tmp_path, monkeypatch):
    registry, engine = _tool(tmp_path, monkeypatch)
    original = custody.emit

    def compete_at_commit(root, kind, payload, **kwargs):
        ok = original(root, kind, payload, **kwargs)
        if kind == custody.ENGINE_CLAIM and ok:
            # Same exact values, a different event id/sender. That transition
            # cannot give both callers authority to send the create.
            assert not original(root, kind, payload, **kwargs)
        return ok

    monkeypatch.setattr(custody, "emit", compete_at_commit)

    def competing_reader(key):
        # The second transport has no saved outcome of its own. Even explicitly joining
        # an existing key in this process cannot complete the active producer's start.
        record = {**c_record(tmp_path, key), "invocation_id": key}
        with engine.gateway() as gateway:
            _, read = claims.settle_saved(tmp_path, gateway, record)
        assert read["reason"] == "engine_claim_sender_active"

    engine.after_issue = competing_reader
    first = transport._start(registry)
    assert first["status"] == "started" and len(engine.creates) == 1
    assert len(transport._rows(tmp_path, custody.ENGINE_CLAIM)) == 1


def _pending(root, engine, *, scope="", handoff=None):
    from ouroboros.task_results import write_task_result

    write_task_result(root, "t-root", "running", root_task_id="t-root")
    kwargs = ({"handoff": handoff} if handoff else {})
    request = {"prompt": "Read without writing", "mode": "ask", "access": "readonly", "_thread_id": "th-1"} if scope else {
        "prompt": "Read without writing", "mode": "ask", "access": "readonly"}
    with engine.gateway() as gateway:
        claim_mode = claims.opt_in(gateway)
    assert claim_mode[inv.MODE] is True
    assert custody.record_start_requested(root, task_id="t-owner", root_task_id="t-root", invocation_id="pending",
        idempotency_key="pending", request=request, route="some-route", handshake_store_id=engine.store,
        source="review_substrate" if scope else "delegated_subagent", surface=scope, **claim_mode, **kwargs)
    return {**c_record(root, "pending"), "invocation_id": "pending"}


@pytest.mark.parametrize("projection", ["custody_open", inv.INVOCATIONS])
@pytest.mark.parametrize("damage", ["missing", "invalid", "legacy"])
def test_missing_or_damaged_projection_is_not_proof_of_no_create(tmp_path, projection, damage):
    engine = ClaimEngine(tmp_path)
    record = _pending(tmp_path, engine)
    key = "invocation:pending" if projection == "custody_open" else "pending"
    with store.open_store(tmp_path, write=True) as txn:
        row = txn.get_row(projection, key)
        if damage == "legacy":
            txn.delete_row(projection, key)
        else:
            if damage == "missing":
                row.pop(inv.CLAIM)
            else:
                row[inv.CLAIM] = {"claim_id": "bad"}
            txn.put_row(projection, key, row)
    with engine.gateway() as gateway:
        _, answer = claims.settle_saved(tmp_path, gateway, record)
    assert answer["reason"] == "engine_claim_custody_unproven" and not engine.claim_requests


def test_the_sweep_watches_a_live_owner_even_with_no_local_worker(tmp_path, monkeypatch):
    from ouroboros import review_operation

    engine = ClaimEngine(tmp_path)
    _pending(tmp_path, engine)
    # The maintenance process has its own memory and an identity different from
    # the author who just committed the request and has not issued the claim yet.
    observed = dict(review_operation.controller_identity(), pid=99999)
    monkeypatch.setattr(review_operation, "controller_identity", lambda: observed)
    with monkeypatch.context() as m:
        m.setattr(review_operation, "controller_state", lambda sender: "alive")
        transport._sweep(tmp_path, engine, live={"t-owner"})
        assert c_record(tmp_path, "pending")["state"] == "pending"
        transport._sweep(tmp_path, engine, live=())  # even a missing supervisor row is not proof of worker exit
        assert c_record(tmp_path, "pending")["state"] == "pending"
    monkeypatch.setattr(review_operation, "controller_state", lambda sender: "dead")
    transport._sweep(tmp_path, engine, live=())
    assert c_record(tmp_path, "pending")["state"] == "failed_definite"
    assert not engine.claim_requests and not engine.creates


def test_pause_after_issue_leaves_the_saved_claim_without_a_create(tmp_path, monkeypatch):
    from ouroboros import owner_pause

    registry, engine = _tool(tmp_path, monkeypatch)
    original = owner_pause.admitted_again
    paused = False

    def pause(_key):
        nonlocal paused
        paused = True

    def gate(*, create=False):
        if paused:
            raise owner_pause.OwnerPauseRefused("owner_pause")
        original(create=create)

    engine.after_issue = pause
    monkeypatch.setattr(owner_pause, "admitted_again", gate)
    held = transport._start(registry)
    key = held["pending_invocation_id"]
    assert engine.claim_requests == [BASE + "/runs"] and not engine.creates
    assert c_record(tmp_path, key)[inv.CLAIM]["store_id"] == engine.store
    assert c_record(tmp_path, key)[inv.CLAIM_RETURNED] is True


@pytest.mark.parametrize("stage", ["before_issue", "before_create", "after_create"])
def test_a_control_refusal_never_seals_in_the_sender(tmp_path, monkeypatch, stage):
    from ouroboros import owner_pause

    registry, engine = _tool(tmp_path, monkeypatch)
    original = owner_pause.admitted_again
    paused = stage == "before_issue"

    def pause(*_args):
        nonlocal paused
        paused = True
        return httpx.Response(429, json={"code": "subscription_window_exhausted", "message": "spent",
                                         "context": {"resetsAt": NOW}})

    def gate(*, create=False):
        if paused:
            raise owner_pause.OwnerPauseRefused("owner_pause", held=True)
        original(create=create)

    if stage == "before_create":
        engine.after_issue = pause
    elif stage == "after_create":
        engine.before_create_reply = pause
    monkeypatch.setattr(owner_pause, "admitted_again", gate)
    result = transport._start(registry)
    assert not engine.settle_requests
    if stage == "before_issue":
        assert result["definitely_unrun"] and not engine.claim_requests
        assert len(transport._rows(tmp_path, custody.START_UNSENT)) == 1
    else:
        key = result["pending_invocation_id"]
        record = c_record(tmp_path, key)
        assert record["state"] == "pending" and record[inv.CLAIM_RETURNED]
        assert len(engine.creates) == (stage == "after_create")
        if stage == "after_create":
            assert record[inv.CLAIM_FAILURE]["status_code"] == 429
            assert record[inv.CLAIM_FAILURE]["reset_at"] == NOW


def test_dated_refusal_keeps_its_type_and_actions_beside_turn_closure(tmp_path):
    from ouroboros.gateways.claudexor import ClaudexorSubscriptionWindowExhausted
    from ouroboros.owner_pause import run_operation
    from ouroboros.review_thread_continuity import start_review_thread_turn

    engine = ClaimEngine(tmp_path)
    record = _pending(tmp_path, engine, scope="scope_review")
    source = SimpleNamespace(drive_root=tmp_path, task_id="t-owner", root_task_id="t-root")
    engine.before_create_reply = lambda *_: httpx.Response(429, json={
        "code": "subscription_window_exhausted", "message": "window spent", "context": {"resetsAt": NOW},
        "requiredActions": ["Wait for the subscription reset"]})
    engine.settle_result = (200, {"status": "turn_sealed", "turnId": "turn-42", "sealedAt": NOW})
    with engine.gateway() as gateway, pytest.raises(ClaudexorSubscriptionWindowExhausted) as failed:
        def send():
            return start_review_thread_turn(gateway, "th-1", record["request"], idempotency_key="pending")

        run_operation(source, claims.armed(tmp_path, "pending", "t-owner", send, first=True))
    refusal = failed.value
    assert refusal.code == "subscription_window_exhausted" and refusal.reset_at == NOW and refusal.status_code == 429
    assert refusal.required_actions == ("Wait for the subscription reset",)
    assert refusal.claim_resolution["status"] == "turn_sealed" and refusal.claim_resolution["decided_at"] == NOW
    with store.open_store(tmp_path, write=False) as txn:
        saved = txn.get_row("custody_refused", "pending")["failure"]
    assert saved[inv.CLAIM_FAILURE]["code"] == refusal.code
    assert saved[inv.RECEIPT]["sealed_at"] == NOW and saved[inv.RECEIPT]["turn_id"] == "turn-42"


def test_a_foreign_observer_needs_the_send_return_not_the_worker_exit(tmp_path, monkeypatch):
    from ouroboros import review_operation
    from ouroboros.owner_pause import run_operation

    engine = ClaimEngine(tmp_path)
    record = _pending(tmp_path, engine)
    old = review_operation.controller_identity()
    foreign = dict(old, pid=99999)
    source = SimpleNamespace(drive_root=tmp_path, task_id="t-owner", root_task_id="t-root")
    engine.create_result, engine.settle_result = "not_received", (503, {})
    with engine.gateway() as gateway, pytest.raises(ClaudexorUnavailable, match="still pending"):
        def send():
            return gateway.start_run(record["request"], idempotency_key="pending")

        run_operation(source, claims.armed(tmp_path, "pending", "t-owner", send, first=True))
    assert c_record(tmp_path, "pending")[inv.CLAIM_RETURNED]
    rows = custody.custody_rows(tmp_path)
    with store.open_store(tmp_path, write=True) as txn:
        current.write_fold(txn, current.fold(r for r in rows if r["type"] != custody.ENGINE_CLAIM_RETURNED), replace=True)
    monkeypatch.setattr(review_operation, "controller_identity", lambda: foreign)
    monkeypatch.setattr(review_operation, "controller_state", lambda _sender: "alive")
    engine.settle_result = None
    with engine.gateway() as gateway:
        _, read = claims.settle_saved(tmp_path, gateway, record)
        assert read["reason"] == "engine_claim_sender_unproven"
        assert engine.settle_requests[-1] == ("pending", True)
        with store.open_store(tmp_path, write=True) as txn:
            current.write_fold(txn, current.fold(rows), replace=False)
        _, read = claims.settle_saved(tmp_path, gateway, record)
    assert read["action"] == "invocation_closed"
    assert engine.settle_requests[-1] == ("pending", None) and len(engine.creates) == 1


def _paused_foreign_sender(root, busy, allow_return, returned, keep_alive):
    from ouroboros.owner_pause import OwnerPauseRefused, run_operation

    engine = ClaimEngine(root)
    record = _pending(root, engine)
    source = SimpleNamespace(drive_root=root, task_id="t-owner", root_task_id="t-root")
    try:
        with engine.gateway() as gateway:
            def hold_create(*_a):
                busy.set()  # wire.create has entered over the durably saved slot
                assert allow_return.wait(20)
                raise OwnerPauseRefused("owner_pause", held=True)

            engine.before_create_reply = hold_create
            run_operation(source, claims.armed(root, "pending", "t-owner", lambda: gateway.start_run(
                record["request"], idempotency_key="pending"), first=True))
    except OwnerPauseRefused:
        returned.set()
        assert keep_alive.wait(40)


def test_live_foreign_process_hands_back_only_its_finished_send(tmp_path):
    import multiprocessing

    runtime = multiprocessing.get_context("spawn")
    busy, release, returned, finish = (runtime.Event() for _ in range(4))
    child = runtime.Process(target=_paused_foreign_sender, args=(tmp_path, busy, release, returned, finish))
    child.start()
    try:
        assert busy.wait(20) and child.is_alive()
        record = c_record(tmp_path, "pending")
        engine = ClaimEngine(tmp_path)
        with engine.gateway() as gateway:
            wire.issue(gateway, wire.RUN, None, record["request"], "pending")  # the same fixture's recorded tuple
            _, active = claims.settle_saved(tmp_path, gateway, {**record, "invocation_id": "pending"})
            assert active["reason"] == "engine_claim_sender_unproven"
            assert engine.settle_requests == [("pending", True)]
            release.set()
            assert returned.wait(20) and child.is_alive()
            _, orphan = claims.settle_saved(tmp_path, gateway, {**record, "invocation_id": "pending"})
            assert orphan["action"] == "invocation_closed" and engine.settle_requests[-1] == ("pending", None)
    finally:
        release.set()
        finish.set()
        child.join(10)
        if child.is_alive():
            child.terminate()  # exact spawned fixture, never a name/PID scan
            child.join(5)
    assert child.exitcode == 0


@pytest.mark.parametrize("bad_context", [False, True])
def test_only_a_bound_superseded_reply_adds_the_head_to_a_definite_refusal(tmp_path, bad_context):
    from ouroboros.owner_pause import run_operation

    engine = ClaimEngine(tmp_path)
    source = SimpleNamespace(drive_root=tmp_path, task_id="t-owner", root_task_id="t-owner")
    body = {"prompt": "Continue", "continueFrom": "run-old", "mode": "ask", "access": "readonly"}
    engine.before_create_reply = lambda *_: httpx.Response(409, json={
        "code": "continuation_superseded", "retryable": False, "message": "superseded",
        "context": {"runId": "run-old", "head": "run-current", **({"storeId": "foreign"} if bad_context else {})}})
    with engine.gateway() as gateway:
        assert custody.record_start_requested(tmp_path, task_id="t-owner", invocation_id="pending",
            idempotency_key="pending", request=body, route="some-route", daemon_store_id=engine.store,
            continuation_of="run-old", **claims.opt_in(gateway))
        with pytest.raises(ClaudexorUnavailable) as error:
            run_operation(source, claims.armed(tmp_path, "pending", "t-owner", lambda: gateway.start_run(
                body, idempotency_key="pending"), first=True))
    assert error.value.status_code == 409 and error.value.claim_resolution["status"] == "refused"
    facts = claims.closed_result(c_record(tmp_path, "pending"))["facts"]
    assert facts.get("superseded_by_head") == (None if bad_context else "run-current")
    assert len(engine.creates) == 1 and engine.settle_requests == [("pending", None)]


def test_an_accepted_start_can_resume_its_cost_collection_after_lost_create_and_settle(tmp_path, monkeypatch):
    registry, engine = _tool(tmp_path, monkeypatch)
    engine.settle_result = (503, {})
    payload = transport._start(registry)
    token = payload["pending_invocation_id"]
    assert c_record(tmp_path, token)["state"] == "pending" and not transport._held(tmp_path, token)
    engine.settle_result = None
    first = transport._sweep(tmp_path, engine)  # owner gone: settle, bind and read the real cost once
    transport._sweep(tmp_path, engine)
    held, = transport._held(tmp_path, token)
    assert first[0]["settled"] and held.cost_usd == 0.25
    assert len(engine.commands) == len(engine.creates) == 1
    assert len(transport._rows(tmp_path, custody.STARTED, token)) == 1


def test_refusal_releases_ended_members_start_without_resuming_its_owner(tmp_path, monkeypatch):
    from ouroboros import claudexor_daemon
    from ouroboros.control_actor import owner_door
    from supervisor.owner_pause_control import request_owner_pause
    from tests._owner_pause_ended_helpers import _fence, _park_root, _tail_tree, _tick

    engine = ClaimEngine(tmp_path)

    def lost(root):
        request = {"prompt": "lost reply", "mode": "ask", "access": "readonly"}
        with engine.gateway() as gateway:
            claim_mode = claims.opt_in(gateway)
            assert custody.record_start_requested(root, task_id="child-dead", root_task_id="root-1",
                invocation_id="lost", idempotency_key="lost", request=request, route="some-route",
                handshake_store_id=engine.store, **claim_mode)
            issued = wire.issue(gateway, wire.RUN, None, request, "lost")  # the sender died after saving, before create
        assert custody.emit(root, custody.ENGINE_CLAIM, {"invocation_id": "lost", "task_id": "child-dead",
            inv.CLAIM: {name: value for name, value in issued.items() if name != "state"}})

    queue, workers, _ = _tail_tree(tmp_path, monkeypatch, tail=lost)
    assert request_owner_pause("root-1", request_id="press")["ok"]
    assert _tick(queue) == []
    _park_root(tmp_path, monkeypatch, queue, workers)
    assert queue.resume_budget_paused_task("root-1")["error"] == "owner_pause_effects_unsettled"
    transport._sweep(tmp_path, engine, live=workers.RUNNING)
    assert engine.settle_requests == [("lost", True)] and not engine.creates
    assert _fence(tmp_path)["state"] == "requested" and c_record(tmp_path, "lost")["state"] == "pending"
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", engine.gateway)
    with owner_door("api_task_resume"):
        queue.resume_budget_paused_task("root-1")
    assert c_record(tmp_path, "lost")["state"] == "failed_definite"
    assert engine.settle_requests[-1] == ("lost", None) and not engine.creates and not engine.cancels


def _paused_lost_claim(root, monkeypatch, *, child=False, sender_returned=True, owner_ended=True):
    from ouroboros import claudexor_daemon, review_operation, server_maintenance
    from ouroboros.owner_pause import run_operation
    from ouroboros.task_results import write_task_result
    from supervisor.owner_pause_control import request_owner_pause
    from tests._owner_pause_ended_helpers import _park_root, _tail_tree, _tick

    member = "child-dead" if child else "root-1"
    source = SimpleNamespace(drive_root=root, task_id=member, root_task_id="root-1")
    engine = ClaimEngine(root)
    engine.create_result, engine.settle_result = "not_received", (503, {})

    def lost(_root):
        request = {"prompt": "one original start", "mode": "ask", "access": "readonly"}
        with engine.gateway() as gateway:
            assert custody.record_start_requested(root, task_id=member, root_task_id="root-1", invocation_id="lost",
                idempotency_key=custody.idempotency_key("ordinary", member), request=request, route="some-route",
                source="delegated_subagent",
                daemon_store_id=engine.store, **claims.opt_in(gateway))
            with monkeypatch.context() as sender, pytest.raises(ClaudexorUnavailable, match="still pending"):
                if not sender_returned:
                    sender.setattr(claims, "_record_return", lambda *_: None)  # that sender's return was never proved
                run_operation(source, claims.armed(root, "lost", member,
                    lambda: gateway.start_run(request, idempotency_key="lost"), first=True))

    queue, workers, _ = _tail_tree(root, monkeypatch, owner_status="running" if child else "failed", tail=lost)
    assert c_record(root, "lost").get(inv.CLAIM_RETURNED, False) is sender_returned
    if owner_ended:
        write_task_result(root, member, "completed", result="The answer was delivered.", _terminal_observed=True)
        if not child:
            workers.RUNNING.pop(member)
    assert request_owner_pause("root-1", request_id="press")["ok"]
    assert _tick(queue) == []
    if child:
        with monkeypatch.context() as park:
            _park_root(root, park, queue, workers)
    engine.settle_requests.clear()
    engine.settle_result = None
    monkeypatch.setattr(review_operation, "controller_state", lambda _sender: "alive")
    monkeypatch.setattr(server_maintenance, "DATA_DIR", root)
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda **_: engine.gateway())
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", engine.gateway)
    return queue, engine, server_maintenance


def test_periodic_pause_resolves_a_completed_roots_real_delegate_start(tmp_path, monkeypatch):
    from functools import partial

    from ouroboros import claudexor_daemon, review_operation, server_maintenance
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor.owner_pause_control import request_owner_pause
    from tests._owner_pause_ended_helpers import _fence, _tail_tree, _tick

    queue, workers, _ = _tail_tree(tmp_path, monkeypatch, tail=lambda _: None)
    monkeypatch.setattr(transport, "_delegate_registry", partial(transport._delegate_registry, task_id="root-1"))
    registry, engine = _tool(tmp_path, monkeypatch)
    engine.create_result, engine.settle_result = "not_received", (503, {})
    key = transport._start(registry)["pending_invocation_id"]
    record = c_record(tmp_path, key)
    [requested] = transport._rows(tmp_path, custody.START_REQUESTED, key)
    [returned] = transport._rows(tmp_path, custody.ENGINE_CLAIM_RETURNED, key)
    assert requested["task_id"] == record["task_id"] == record["root_task_id"] == "root-1"
    assert returned["request_event_id"] == requested["event_id"] and record[inv.CLAIM_RETURNED] is True
    host_key = record["idempotency_key"]
    assert host_key == requested["idempotency_key"] and host_key != key
    assert len(host_key) == 64 and len(key) == 32
    assert engine.creates == [(key, engine.store, record["request"])]
    write_task_result(tmp_path, "root-1", "completed", result="Already answered.", _terminal_observed=True)
    workers.RUNNING.pop("root-1")
    assert request_owner_pause("root-1", request_id="after-answer")["ok"]
    assert _tick(queue) == [] and _fence(tmp_path)["state"] == "requested"
    monkeypatch.setattr(server_maintenance, "DATA_DIR", tmp_path)
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda **_: engine.gateway())
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", engine.gateway)
    monkeypatch.setattr(review_operation, "controller_state", lambda _: "alive")
    engine.settle_result = None
    engine.settle_requests.clear()
    server_maintenance._reconcile_delegated_runs(server_maintenance._live_task_ids)
    assert engine.settle_requests == [(key, None)]
    assert engine.pending[key]["sealed"] and c_record(tmp_path, key)["state"] == "failed_definite"
    assert claims.closed_result(c_record(tmp_path, key))["facts"]["claim_resolution"]["cost_kind"] == "unknown"
    _tick(queue)
    assert _fence(tmp_path)["release_reason"] == "late_work_settled" and not queue.RUNNING
    assert load_task_result(tmp_path, "root-1", strict=True)["result"] == "Already answered."
    assert len(engine.creates) == 1 and not engine.commands and not engine.cancels


@pytest.mark.parametrize("child", [False, True], ids=["answered-root", "ended-child-only"])
def test_periodic_pause_settles_the_returned_claim_without_resuming_any_member(tmp_path, monkeypatch, child):
    from ouroboros.task_results import load_task_result
    from tests._owner_pause_ended_helpers import _fence, _tick

    queue, engine, maintenance = _paused_lost_claim(tmp_path, monkeypatch, child=child)
    assert _fence(tmp_path)["state"] == "requested" and c_record(tmp_path, "lost")["state"] == "pending"
    maintenance._reconcile_delegated_runs(maintenance._live_task_ids)
    assert engine.settle_requests == [("lost", None)]
    assert c_record(tmp_path, "lost")["state"] == "failed_definite"
    with store.open_store(tmp_path, write=False) as txn:
        refusal = txn.get_row("custody_refused", "lost")["failure"]
    assert refusal[inv.RECEIPT]["claim_id"] == CLAIM_ID and refusal[inv.RECEIPT]["status"] == "refused"
    assert claims.closed_result(c_record(tmp_path, "lost"))["facts"]["claim_resolution"]["cost_kind"] == "unknown"
    _tick(queue)
    fence = _fence(tmp_path)
    assert fence["state"] == ("paused" if child else "released") and not fence.get("resume_grant")
    if child:
        assert [row["id"] for row in queue.PENDING] == ["root-1"] and "root-1" in queue.BUDGET_ROOT_FENCES
    else:
        assert fence["release_reason"] == "late_work_settled" and "root-1" not in queue.BUDGET_ROOT_FENCES
        assert load_task_result(tmp_path, "root-1", strict=True)["result"] == "The answer was delivered."
    assert len(engine.creates) == 1 and not engine.commands and not engine.cancels
    assert not queue.RUNNING


@pytest.mark.parametrize("change", ["owner_running", "sender_unreturned", "lease_busy", "fence_replaced", "fence_released",
    "same_fence_grant", "wrong_owner", "wrong_host_key", "foreign_store", "cancel", "panic", "generation_stopping"])
def test_periodic_pause_observes_without_deciding_when_handoff_proof_changes(tmp_path, monkeypatch, change):
    from contextlib import nullcontext
    from threading import Event

    from ouroboros import claudexor_daemon, task_store
    from ouroboros.owner_pause import launch_lock, next_fence, release_fence
    from tests._owner_pause_ended_helpers import _fence

    queue, engine, maintenance = _paused_lost_claim(tmp_path, monkeypatch, owner_ended=change != "owner_running",
                                                    sender_returned=change != "sender_unreturned")
    old = _fence(tmp_path)
    generation = Event()
    if change in ("wrong_owner", "wrong_host_key"):
        pending = custody.pending_invocations
        moved = {"task_id": "child-dead"} if change == "wrong_owner" else {"idempotency_key": custody.idempotency_key("another-request")}
        monkeypatch.setattr(custody, "pending_invocations", lambda root: [
            {**row, **moved} if row["invocation_id"] == "lost" else row for row in pending(root)])

    def gateway(**_):  # candidate was read; the final local gate must notice what changed before POST
        if change == "fence_replaced":
            with launch_lock(tmp_path, "root-1"):
                moved = next_fence("root-1", old, "next", {})
                task_store.patch_document(tmp_path, "root-1", lambda row: {**row, "owner_pause": moved})
                queue.BUDGET_ROOT_FENCES["root-1"]["fence_id"] = moved["fence_id"]
        elif change == "fence_released":
            with launch_lock(tmp_path, "root-1"):
                release_fence(tmp_path, "root-1", reason="owner_resume_tree", _wake=False)
        elif change == "same_fence_grant":
            with launch_lock(tmp_path, "root-1"):
                grant = {"grant_id": "grant-new", "owner_pause_fence_id": old["fence_id"], "authority": "explicit_resume"}
                task_store.patch_document(tmp_path, "root-1", lambda row: {
                    **row, "budget_pause": {"state": "resume_granted", "grant": grant}})
        elif change == "foreign_store":
            engine.store = "another-store"
        elif change == "cancel":
            from ouroboros.cancel_intents import active_intent, request_cancel

            request_cancel(tmp_path, "root-1", source="owner", allow_settled_target=True, scope="cascade")
            assert active_intent(tmp_path, "root-1", strict=True)
        elif change == "panic":
            from ouroboros.installation_stop import write_panic_input

            write_panic_input(tmp_path)  # only the test installation's durable signal, no worker to stop
        elif change == "generation_stopping":
            generation.set()
        return engine.gateway()

    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", gateway)
    with (claims._send_lease(tmp_path, "lost") if change == "lease_busy" else nullcontext()):
        maintenance._reconcile_delegated_runs(maintenance._live_task_ids, stop_event=generation)
    expected = [] if change in ("wrong_owner", "wrong_host_key", "foreign_store", "generation_stopping") else [("lost", True)]
    assert engine.settle_requests == expected
    assert c_record(tmp_path, "lost")["state"] == "pending"
    assert _fence(tmp_path)["state"] == ("released" if change == "fence_released" else "requested")
    assert len(engine.creates) == 1 and not engine.cancels


def test_periodic_pause_claim_reads_durable_authority_off_the_queue_lock(tmp_path, monkeypatch):
    from ouroboros import cancel_intents, delegate_recovery, delegate_terminal, installation_stop, owner_pause, task_store

    queue, engine, maintenance = _paused_lost_claim(tmp_path, monkeypatch)
    reads, checks, sends = [], [], []
    prepare_check = claims.paused_sweep_check

    def watch_decision(*args):
        check = prepare_check(*args)
        if check is None:
            return None

        def checked(raw):
            start = len(reads)
            allowed = check(raw)
            checks.append((allowed, start, len(reads)))
            return allowed

        return checked

    def watch(module, name):
        original = getattr(module, name)

        def checked(*args, **kwargs):
            reads.append((name, queue._queue_lock._is_owned()))
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, checked)

    probes = ((delegate_recovery, "owner_has_reserved_custody"), (owner_pause, "launch_lock"),
              (claims, "_current"), (owner_pause, "read_fence"), (owner_pause, "answered_phase_work"),
              (task_store, "signature"), (cancel_intents, "active_intents"), (installation_stop, "installation_panic"))
    for module, name in probes:
        watch(module, name)
    watch(delegate_terminal, "_refresh_custody_cost")
    monkeypatch.setattr(claims, "paused_sweep_check", watch_decision)
    engine.before_settle_reply = lambda _: sends.append((len(reads), queue._queue_lock._is_owned()))
    maintenance._reconcile_delegated_runs(maintenance._live_task_ids)

    assert engine.settle_requests == [("lost", None)]
    assert c_record(tmp_path, "lost")["state"] == "failed_definite"
    (sent_at, locked_at_send), = sends
    assert not locked_at_send
    # Include preparation, but require each proof to be read again at the actual decision.
    assert not [name for name, owned in reads[:sent_at] if owned]
    (allowed, first, last), = checks
    assert allowed is True and last <= sent_at
    assert {name for name, _ in reads[first:last]} == {name for _, name in probes}
    # Terminal cost reconciliation still runs; its later ownership checks are not admission reads.
    assert "_refresh_custody_cost" in {name for name, _ in reads[sent_at:]}


@pytest.mark.parametrize("moved", ["latch_removed", "latch_replaced", "member_parked", "durable_released"])
def test_periodic_pause_claim_rechecks_authority_at_the_handoff(tmp_path, monkeypatch, moved):
    from ouroboros import installation_stop, owner_pause
    from tests._owner_pause_ended_helpers import _fence

    queue, engine, maintenance = _paused_lost_claim(tmp_path, monkeypatch)
    old = _fence(tmp_path)
    original = installation_stop.installation_panic

    def later_panic_read(root, **kwargs):
        if moved == "durable_released":  # A census can publish this without the launch lock, before removing Q's latch.
            owner_pause.set_fence_state(root, "root-1", fence_id=old["fence_id"], state="released",
                                        expected_state=old["state"], release_reason="late_work_settled")
            return original(root, **kwargs)
        # Change only Q's facts, during a file-backed control read. Durable fence and signatures still match.
        with queue._queue_lock:
            if moved == "latch_removed":
                queue.BUDGET_ROOT_FENCES.pop("root-1", None)
            elif moved == "latch_replaced":
                queue.BUDGET_ROOT_FENCES["root-1"]["fence_id"] = "replacement"
            else:
                queue.PENDING.append({"id": "root-1", "root_task_id": "root-1"})
        return original(root, **kwargs)

    monkeypatch.setattr(installation_stop, "installation_panic", later_panic_read)
    maintenance._reconcile_delegated_runs(maintenance._live_task_ids)
    assert engine.settle_requests == [("lost", True)]
    assert c_record(tmp_path, "lost")["state"] == "pending"
    assert len(engine.creates) == 1 and not engine.cancels


@pytest.mark.parametrize("accepted", [False, True], ids=["sealed-refusal", "late-acceptance"])
def test_periodic_pause_keeps_the_exact_reply_after_the_handoff_even_if_pause_releases(tmp_path, monkeypatch, accepted):
    from ouroboros.owner_pause import launch_lock, release_fence
    from tests._owner_pause_ended_helpers import _fence

    queue, engine, maintenance = _paused_lost_claim(tmp_path, monkeypatch)
    if accepted:
        claim = engine.pending["lost"]
        claim["job"] = engine.accept("lost", claim["body"], state="running")

    def owner_control_after_handoff(observe):
        assert observe is None and not queue._queue_lock._is_owned()
        with launch_lock(tmp_path, "root-1", wait=False):
            release_fence(tmp_path, "root-1", reason="owner_resume_tree", _wake=False)

    engine.before_settle_reply = owner_control_after_handoff
    maintenance._reconcile_delegated_runs(maintenance._live_task_ids)
    assert _fence(tmp_path)["release_reason"] == "owner_resume_tree"
    assert engine.settle_requests == [("lost", None)] and not engine.cancels and len(engine.creates) == 1
    assert c_record(tmp_path, "lost")["state"] == ("started" if accepted else "failed_definite")
    kind = custody.STARTED if accepted else custody.START_FAILED
    assert len(transport._rows(tmp_path, kind, "lost")) == 1
    if accepted:
        held, = transport._held(tmp_path, "lost")
        assert not held.settled  # binding is a fact, not a stale Pause's stop
        engine.commands[engine.pending["lost"]["job"]]["state"] = "succeeded"
    maintenance._reconcile_delegated_runs(maintenance._live_task_ids)
    assert len(transport._rows(tmp_path, kind, "lost")) == 1 and engine.settle_requests == [("lost", None)]


def test_a_selected_review_handoff_can_send_once_and_then_rejoin(tmp_path):
    from ouroboros.owner_pause import run_operation
    from ouroboros.review_operation import controller_identity
    from ouroboros.review_session_custody import rejoin_recorded_review
    from ouroboros.review_thread_continuity import start_review_thread_turn, thread_turn_request

    engine = ClaimEngine(tmp_path)
    record = _pending(tmp_path, engine, scope="scope_review", handoff=inv.HANDOFF_UNSENT)
    source = SimpleNamespace(drive_root=tmp_path, task_id="t-owner", root_task_id="t-root")
    invocation = SimpleNamespace(retry_state={"pending_invocation_id": "pending"}, operation_id="")
    with engine.gateway() as gateway:
        _, holding = claims.settle_saved(tmp_path, gateway, record)
        assert holding["reason"] == "engine_claim_first_handoff_reserved"
        engine.settle_result = (503, {})

        def send():
            assert custody.emit(tmp_path, custody.START_HANDOFF, {"invocation_id": "pending", "task_id": "t-owner",
                                                                   inv.CLAIM_SENDER: controller_identity()})
            return start_review_thread_turn(gateway, "th-1", record["request"], idempotency_key="pending")

        with pytest.raises(ClaudexorUnavailable, match="still pending"):
            run_operation(source, claims.armed(tmp_path, "pending", "t-owner", send, first=False, required=True))
        engine.settle_result = None
        current_record = c_record(tmp_path, "pending")
        run, held, _ = rejoin_recorded_review(invocation, tmp_path, gateway, current_record, "", None)
    assert run == held.run_id and len(engine.creates) == 1
    assert engine.creates[0][2] == thread_turn_request(record["request"])


def test_reset_only_retires_an_empty_review_reservation_after_its_sender_died(tmp_path, monkeypatch):
    from ouroboros import delegate_custody_reconcile, review_operation

    engine = ClaimEngine(tmp_path)
    _pending(tmp_path, engine, scope="scope_review", handoff=inv.HANDOFF_UNSENT)
    monkeypatch.setattr(delegate_custody_reconcile, "attach_only_gateway", engine.gateway)
    monkeypatch.setattr(review_operation, "controller_state", lambda _sender: "alive")
    delegate_custody_reconcile.observe_review_pending_starts(tmp_path)
    assert c_record(tmp_path, "pending")["state"] == "pending"
    monkeypatch.setattr(review_operation, "controller_state", lambda _sender: "dead")
    delegate_custody_reconcile.observe_review_pending_starts(tmp_path)
    assert c_record(tmp_path, "pending")["state"] == "failed_definite"
    assert not engine.claim_requests and len(transport._rows(tmp_path, custody.START_UNSENT)) == 1


@pytest.mark.parametrize("match", [True, False])
def test_remote_stop_placeholder_allows_only_the_same_accepted_job_to_be_recovered(tmp_path, match):
    from ouroboros.execution_domain import REMOTE_ENGINE
    from ouroboros.remote_stops import PANIC_STOP_UNCONFIRMED

    engine = ClaimEngine(tmp_path)
    ref = {"kind": REMOTE_ENGINE, "connection": "test", "store": engine.store}
    body = {"prompt": "test", "mode": "ask", "access": "readonly"}
    with engine.gateway() as gateway:
        gateway.engine_ref = ref
        assert custody.record_start_requested(tmp_path, task_id="t-owner", invocation_id="pending",
            idempotency_key="pending", request=body, route="some-route", daemon_store_id=engine.store,
            engine_ref=ref, **claims.opt_in(gateway))
        issued = wire.issue(gateway, wire.RUN, None, body, "pending")
        assert custody.emit(tmp_path, custody.ENGINE_CLAIM, {"invocation_id": "pending", "task_id": "t-owner",
            inv.CLAIM: {k: v for k, v in issued.items() if k != "state"}})
        job = engine.pending["pending"]["job"] = engine.accept("pending", body, run=False)
        assert custody.emit(tmp_path, custody.CONTAINMENT_FAULT, {"invocation_id": "pending", "task_id": "t-owner",
            "run_id": job if match else "job-other", "engine_ref": ref, "reason": PANIC_STOP_UNCONFIRMED})
        run = engine.bind_run(job)
        record = {**c_record(tmp_path, "pending"), "invocation_id": "pending"}
        accepted, outcome = claims.settle_saved(tmp_path, gateway, record, bind=False)
        if match:
            assert accepted.run_id == job != run
            assert accepted.facts["jobId"] == job and accepted.facts["runId"] == run
        else:
            assert accepted is None and outcome["reason"] == "engine_claim_malformed_handle"
        assert engine.settle_requests == [("pending", True)]
        engine.settle_result = (200, {})  # a refusal must never erase its provisional stop
        assert claims.settle_saved(tmp_path, gateway, record, bind=False)[0] is None
        assert c_record(tmp_path, "pending")["state"] == "pending"


@pytest.mark.parametrize("flavor", ["ordinary", "connection-test", "old-connection-test-placeholder"])
def test_a_verified_remote_stop_keeps_its_job_until_started_and_bills_the_binding_once(tmp_path, monkeypatch, flavor):
    from ouroboros import execution_domain, remote_deadline, remote_stops, usage_store
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.task_results import write_task_result
    from ouroboros.usage_accounting import UsageScope, usage_scope

    class ImmediateStop(ClaimEngine):
        def __call__(self, request):
            response = super().__call__(request)
            if request.url.path.endswith("/control"):
                self.commands[self.cancels[-1]].update(state="cancelled", seq=17)
            return response

    engine = ImmediateStop(tmp_path)
    ref = {"kind": execution_domain.REMOTE_ENGINE, "connection": "test", "store": engine.store,
           "ssh_host": "fixture", "engine_home": "/fixture", "principal": "SHA256:fixture-host-key/1000"}
    body = {"prompt": "test", "mode": "ask", "access": "readonly", "model": "my-model"}
    # As Settings' test_session submits it: the invocation is its owner, with no queue task.
    probe = flavor != "ordinary"
    task = "test-connection" if probe else "t-owner"
    key = task if probe else "pending"
    category = "connection_test" if probe else "subagent"
    source = remote_stops.SWEEP_OWNED_SOURCE if probe else "delegated_subagent"

    def gateway():
        client = engine.gateway()
        client.engine_ref = ref
        return client

    monkeypatch.setattr(execution_domain, "engine_factory", lambda *_a, **_kw: gateway)
    monkeypatch.setattr(remote_deadline, "mark_owed", lambda *_a: None)
    monkeypatch.setattr(remote_deadline, "note_stop_requested", lambda *_a, **_kw: "recorded")
    monkeypatch.setattr(remote_stops, "grant_found", lambda *_a: "marked")
    if not probe:
        write_task_result(tmp_path, task, "running", root_task_id=task)

    def lose_queued_reply(key, request):
        engine.pending[key]["job"] = engine.accept(key, request, run=False)
        raise httpx.ReadTimeout("the queued job's create reply was lost")

    engine.before_create_reply = lose_queued_reply
    with gateway() as client:
        with usage_scope(UsageScope(task_id=task, root_task_id=task, category=category, source=source,
                                    non_task_operation=probe)):
            assert custody.record_start_requested(tmp_path, task_id=task, root_task_id=task, invocation_id=key,
                idempotency_key=key, request=body, route="some-route", daemon_store_id=engine.store,
                engine_ref=ref, category=category, source=source, **claims.opt_in(client))
        issued = wire.issue(client, wire.RUN, None, body, key)
        claim = {name: value for name, value in issued.items() if name != "state"}
        assert custody.emit(tmp_path, custody.ENGINE_CLAIM, {"invocation_id": key, "task_id": task, inv.CLAIM: claim})
        with pytest.raises(ClaudexorUnavailable):
            wire.create(client, claim, body, key)
    job = engine.pending[key]["job"]
    remote_stops.record_owed_stops(tmp_path, runs=[], starts=custody.pending_invocations(tmp_path))
    real_emit = custody.emit
    monkeypatch.setattr(remote_stops, "_LOOKED_UP", {})

    def attempts(root):
        if not (root / usage_store.STORE_REL).exists():
            return []  # This fixture has no legacy money journal to import.
        with usage_store.hold(root, write=False, migrate=False) as ledger:
            rows = ledger.attempt_rows()
        return usage_store.decode_attempts(rows)

    binding_attempts = []

    def refuse_binding_after_stop(root, kind, payload, **kw):
        if kind == custody.STARTED:
            binding_attempts.append((engine.cancels.copy(), attempts(root)))
            return False
        return real_emit(root, kind, payload, **kw)

    with monkeypatch.context() as fault:
        fault.setattr(custody, "emit", refuse_binding_after_stop)
        transport._sweep(tmp_path, engine)  # the Stop reaches the job despite the refusal to publish STARTED
    assert binding_attempts == [([job], [])]
    placeholder = current.run(tmp_path, job)
    assert placeholder is not None and placeholder._pending_stop_binding and not remote_stops.owed(placeholder)
    assert not placeholder.started_ts and engine.cancels == [job]
    assert placeholder.terminal_state == "cancelled" and placeholder.terminal_source
    assert not placeholder.ledger_recorded and c_record(tmp_path, key)["state"] == "pending"
    assert not attempts(tmp_path)
    transport._sweep(tmp_path, engine)  # the invocation lookup is paced; do not repeat the confirmed Stop
    stop = current.run(tmp_path, job)
    assert stop._pending_stop_binding and not remote_stops.owed(stop)
    assert stop.terminal_state == "cancelled" and stop.terminal_source
    assert not stop.ledger_recorded and c_record(tmp_path, key)["state"] == "pending"
    assert not transport._rows(tmp_path, custody.STARTED, key) and engine.cancels == [job]
    if flavor == "old-connection-test-placeholder":
        with store.open_store(tmp_path, write=True) as txn:
            saved = txn.custody_row(job)
            txn.put_custody(job, {**saved, "category": "subagent"}, state=current.HELD)

    original = read_actor_source_bytes(tmp_path, stop.task_id, stop.terminal_source)
    observed = json.loads(original)
    assert observed == engine._detail(job) and observed["summary"]["runId"] is None
    assert not attempts(tmp_path)

    run = engine.bind_run(job, state="cancelled")
    refreshed = engine._detail(job)

    def bind_over_the_saved_end(root, kind, payload, **kw):
        if kind != custody.STARTED:
            return real_emit(root, kind, payload, **kw)
        assert payload["run_id"] == job and payload["invocation_id"] == key
        # The run sweep precedes the pending-start sweep. It may refresh the job's
        # terminal observation before STARTED, but must not book the provisional job.
        before = current.run(root, job)
        assert before._pending_stop_binding and not before.started_ts and not remote_stops.owed(before)
        assert before.terminal_state == "cancelled" and before.observation_seq == refreshed["lastSeq"]
        assert before.observation_seq > stop.observation_seq and before.terminal_source != stop.terminal_source
        prior = read_actor_source_bytes(root, before.task_id, before.terminal_source)
        assert json.loads(prior) == refreshed and refreshed["summary"]["runId"] == run
        assert not before.settled and not before.ledger_recorded and not attempts(root)

        landed = real_emit(root, kind, payload, **kw)
        assert landed
        bound = current.run(root, job)  # before any post-bind remote read can refresh it
        assert (bound.terminal_state, bound.terminal_reason, bound.observation_seq, bound.terminal_source) == (
            before.terminal_state, before.terminal_reason, before.observation_seq, before.terminal_source)
        assert bound.started_ts and not getattr(bound, "_pending_stop_binding", False) and not remote_stops.owed(bound)
        assert not bound.settled and not bound.ledger_recorded and not attempts(root)
        assert read_actor_source_bytes(root, bound.task_id, bound.terminal_source) == prior
        return landed

    monkeypatch.setattr(custody, "emit", bind_over_the_saved_end)
    monkeypatch.setattr(remote_stops, "_LOOKED_UP", {})  # next due lookup, now returns job and its assigned run
    transport._sweep(tmp_path, engine)
    transport._sweep(tmp_path, engine)
    result = c_record(tmp_path, key)
    assert (result["state"], result["run_id"], result["accepted_start_state"]) == ("started", job, "cancelled")
    assert custody.pending_invocations(tmp_path) == [] and current.run(tmp_path, run) is None
    final = current.run(tmp_path, job)
    assert final.settled and final.ledger_recorded and final.terminal_state == "cancelled"
    assert final.route_id == "some-route" and final.cost_usd == 0.25
    assert read_actor_source_bytes(tmp_path, stop.task_id, stop.terminal_source) == original
    kinds = (custody.TERMINAL_OBSERVED, custody.STARTED, custody.LEDGER_RECORDED, custody.SETTLED)
    chain = [row for row in custody.custody_rows(tmp_path) if row.get("run_id") == job and row["type"] in kinds]
    assert [row["type"] for row in chain] == [custody.TERMINAL_OBSERVED, *kinds]
    assert chain[0]["source_ref"] == stop.terminal_source and chain[1]["source_ref"] == final.terminal_source
    [charge] = attempts(tmp_path)
    assert (charge["run_id"], charge["subscription_route"], charge["cost_usd"]) == (job, "some-route", 0.25)
    assert (charge["kind"], charge["state"], charge["cost_final"]) == ("subscription_session", "settled", True)
    assert (charge["task_id"], charge["root_task_id"]) == (task, task)
    assert charge["category"] == final.category == category and charge["source"] == final.source == source
    assert placeholder.category == ""  # no category on a transient Stop row before STARTED
    assert engine.cancels == [job] and engine.creates == [(key, engine.store, body)]
    assert [path for path in engine.claim_requests if not path.endswith("/settle")] == [
        f"{BASE}/runs", f"{BASE}/{CLAIM_ID}/runs"]


def test_an_older_engine_still_uses_plain_start(tmp_path, monkeypatch):
    registry, engine = _tool(tmp_path, monkeypatch)
    engine.support = False
    result = transport._start(registry)
    assert result["status"] == "started" and len(engine.creates) == 1
    assert not engine.claim_requests and inv.MODE not in c_record(tmp_path, result["invocation_id"])


@pytest.mark.parametrize("fault", ["admission", "first-claim-read", "second-claim-read", "accepted"])
def test_fresh_review_sender_returns_its_exact_start_even_before_claim_entry(tmp_path, monkeypatch, fault):
    from contextlib import contextmanager

    from ouroboros import delegate_resume, execution_domain, review_operation
    from ouroboros.review_execution import ReviewRouteUnavailable, SessionInvocation, run_delegated_review_session
    from ouroboros.subagents import DelegationRoute
    from ouroboros.task_results import write_task_result

    task = "review-owner"
    write_task_result(tmp_path, task, "running", root_task_id=task, task_attempt=1)
    engine = ClaimEngine(tmp_path)
    monkeypatch.setattr(execution_domain, "seat_gateway", lambda *_a, **_k: ({}, engine.gateway()))
    real_admit, real_read = delegate_resume._admit_start, claims._read
    stamps, tokens = [], []
    reads = 0

    def busy(*_args, **_kwargs):
        raise store.StoreBusy("fixture store busy", reason="contention")

    @contextmanager
    def admit(*args):
        with monkeypatch.context() as patch:
            patch.setattr(inv, "_read", busy)
            with real_admit(*args):
                yield

    def read(*args, **kwargs):
        nonlocal reads
        if tokens:
            reads += 1
            if reads == (1 if fault == "first-claim-read" else 2):
                busy()
        return real_read(*args, **kwargs)

    def checkpoint(key):
        assert stamps == ["paid"]
        record = c_record(tmp_path, key)
        assert record[inv.CLAIM] is None and not record.get(inv.CLAIM_RETURNED)
        # An adviser may observe the slot but cannot close it while this sender owns submission.
        with engine.gateway() as gateway:
            _, live = claims.settle_saved(tmp_path, gateway, {**record, "invocation_id": key}, adviser_check=lambda: True)
        assert live["action"] == "invocation_retained"
        tokens.append(key)

    if fault == "admission":
        monkeypatch.setattr(delegate_resume, "_admit_start", admit)
    elif fault != "accepted":
        monkeypatch.setattr(claims, "_read", read)

    state = {}
    invocation = SessionInvocation(task, "scope_review", "seat", 10, operation_id="review-op", retry_state=state,
                                   session_route=DelegationRoute("some-route"),
                                   dispatch_stamp=lambda: stamps.append("paid"), pending_invocation_checkpoint=checkpoint)
    launch = {"prompt": "Read this frozen subject", "root": str(tmp_path), "custody_drive": tmp_path,
              "invocation": invocation}
    if fault == "accepted":
        result = run_delegated_review_session(**launch)  # engine accepts once, loses the create reply; settle recovers it
        assert (result["run_id"], result["text"], result["spend"]) == ("run-1", "the complete answer", 0.25)
        assert len(engine.creates) == len(engine.commands) == 1 and state == {}
        [key] = tokens
        assert engine.creates[0][0] == key and engine.creates[0][2]["access"] == "readonly"
        assert not transport._rows(tmp_path, custody.START_UNSENT, key)
        return

    with pytest.raises(ReviewRouteUnavailable) as refusal:
        run_delegated_review_session(**launch)
    assert refusal.value.code == (delegate_resume.BUSY if fault == "admission" else delegate_resume.UNREADABLE)
    assert refusal.value.engine_claim == "unknown"  # a sender return isn't itself a closure
    [key] = tokens
    assert state["pending_invocation_id"] == key
    record = c_record(tmp_path, key)
    assert record["state"] == "pending" and record[inv.CLAIM] is None
    assert record[inv.CLAIM_RETURNED] is True
    [request] = transport._rows(tmp_path, custody.START_REQUESTED, key)
    [returned] = transport._rows(tmp_path, custody.ENGINE_CLAIM_RETURNED, key)
    assert (returned["request_event_id"], returned["task_id"], returned[inv.CLAIM_SENDER]) == (
        request["event_id"], task, request[inv.CLAIM_SENDER])

    sender = request[inv.CLAIM_SENDER]
    monkeypatch.setattr(review_operation, "controller_identity", lambda: {**sender, "pid": sender["pid"] + 1})
    monkeypatch.setattr(review_operation, "controller_state", lambda _: "alive")
    record = {**record, "invocation_id": key}
    with engine.gateway() as gateway:
        _, passive = claims.settle_saved(tmp_path, gateway, record, decide=False)
        assert passive["action"] == "invocation_retained"  # the return is evidence, not authority to close
        _, closed = claims.settle_saved(tmp_path, gateway, record, adviser_check=lambda: True)
    assert closed["action"] == "invocation_closed" and closed["reason"] == "engine_claim_not_issued"
    assert c_record(tmp_path, key)["state"] == "failed_definite"
    assert not engine.claim_requests and not engine.creates and not engine.cancels


@pytest.mark.parametrize("other_run_id", ["run-1", "different-run"])
def test_review_claim_immediate_acceptance_requires_local_binding(tmp_path, monkeypatch, other_run_id):
    from ouroboros import execution_domain, usage_store
    from ouroboros.review_execution import ReviewRouteUnavailable, SessionInvocation, run_delegated_review_session
    from ouroboros.subagents import DelegationRoute
    from ouroboros.task_results import write_task_result
    from ouroboros.usage_accounting import UsageScope, usage_scope

    task = "review-owner"
    engine = ClaimEngine(tmp_path)
    write_task_result(tmp_path, task, "running", root_task_id=task, task_attempt=1)
    monkeypatch.setattr(execution_domain, "seat_gateway", lambda *_a, **_k: ({}, engine.gateway()))
    foreign = custody.RunCustody(run_id=other_run_id, task_id="other-owner", invocation_id="other-invocation",
                                 daemon_store_id="store-b")
    assert custody.record_started(tmp_path, foreign)
    with store.open_store(tmp_path, write=False) as txn:
        before = txn.custody_row(other_run_id)
    usage = usage_store.read_usage_records(tmp_path)
    state = {}
    invocation = SessionInvocation(task, "scope_review", "seat", 10, operation_id="review-op", retry_state=state,
                                   session_route=DelegationRoute("some-route"))
    launch = {"prompt": "Read this frozen subject", "root": str(tmp_path), "custody_drive": tmp_path,
              "invocation": invocation}
    with usage_scope(UsageScope(drive_root=tmp_path, task_id=task, root_task_id=task, source="review_substrate")):
        if other_run_id == "run-1":
            with pytest.raises(ReviewRouteUnavailable) as unbound:
                run_delegated_review_session(**launch)
            assert unbound.value.code == "accepted_start_unbound" and unbound.value.engine_claim == "accepted"
            assert not getattr(unbound.value, "delegated_run_id", "")
        else:
            result = run_delegated_review_session(**launch)
            assert result["custody_durable"] and (result["run_id"], result["text"], result["spend"]) == (
                "run-1", "the complete answer", 0.25)

    [(key, _, _)] = engine.creates
    assert engine.settle_requests == [(key, None)] and not engine.cancels and not engine.lookups
    with store.open_store(tmp_path, write=False) as txn:
        assert txn.custody_row(other_run_id) == before
    assert custody._CUSTODY[other_run_id] is foreign
    if other_run_id == "run-1":
        assert state == {"pending_invocation_id": key} and c_record(tmp_path, key)["state"] == "pending"
        assert not any(path.startswith("/v2/runs/") for _, path in engine.paths)
        assert not transport._rows(tmp_path, custody.STARTED, key)
        assert usage_store.read_usage_records(tmp_path) == usage
    else:
        [started] = transport._rows(tmp_path, custody.STARTED, key)
        assert started["source"] == "review_substrate" and started["daemon_store_id"] == engine.store
        assert started["window_started_at"] == c_record(tmp_path, key)["requested_at"]
        assert c_record(tmp_path, key)["state"] == "started" and state == {}


def test_review_claim_rejoins_with_its_measured_remote_body(tmp_path, monkeypatch):
    """#5537 composition: stand in for mapping only, not the actual meter, claim transport or custody."""
    from dataclasses import replace

    from ouroboros import execution_domain, usage_store
    from ouroboros.review_execution import SessionInvocation, run_delegated_review_session
    from ouroboros.review_session_preparation import measure_first_send
    from ouroboros.subagents import DelegationRoute
    from ouroboros.task_results import write_task_result
    from ouroboros.usage_accounting import UsageScope, usage_scope

    task = "review-owner"
    delivery = {"first_send_basis": "remote_body_unobserved", "input_limit": {"prompt_budget": 1000}}
    tokens, stamps, bodies = [], [], []

    class Engine(ClaimEngine):
        def __call__(self, request):
            if request.url.path == f"{BASE}/{CLAIM_ID}/runs":
                bodies.append(request.content)
            return super().__call__(request)

    engine = Engine(tmp_path)
    write_task_result(tmp_path, task, "running", root_task_id=task, task_attempt=1)

    def gateway(*_args, **_kwargs):
        client = engine.gateway()
        start = client.start_run

        def mapped(request, **kwargs):
            body = {**request, "instructions": "Read the copy under /engine/雪/report."}
            measure_first_send(delivery, body)
            return start(body, **kwargs)

        client.start_run = mapped
        return {}, client

    monkeypatch.setattr(execution_domain, "seat_gateway", gateway)
    invocation = SessionInvocation(task, "result", "seat", 10, operation_id="review-op", source_delivery=delivery,
                                   session_route=DelegationRoute("some-route"),
                                   pending_invocation_checkpoint=tokens.append, dispatch_stamp=lambda: stamps.append("paid"))
    scope = UsageScope(drive_root=tmp_path, task_id=task, root_task_id=task, source="review_substrate")
    launch = dict(prompt="Read this frozen result", root=str(tmp_path), custody_drive=tmp_path)
    with usage_scope(scope):
        result = run_delegated_review_session(**launch, invocation=invocation)
        [key], [wire_body] = tokens, bodies
        [requested] = transport._rows(tmp_path, custody.START_REQUESTED, key)
        [started] = transport._rows(tmp_path, custody.STARTED, key)
        seen, mapped_body = result["review_source_delivery"], json.loads(wire_body)
        assert (seen["first_send_basis"], seen["first_send_chars"], seen["first_send_bytes"]) == (
            "remote_http_body", len(wire_body.decode("utf-8")), len(wire_body))
        assert seen["first_send_chars"] < seen["first_send_bytes"]
        assert seen["input_limit"]["prompt_chars"] == len(mapped_body["prompt"]) + len(mapped_body["instructions"])
        assert requested["work_order_source_request"]["first_send_basis"] == "remote_body_unobserved"
        assert started["work_order_source_request"] == seen == current.run(tmp_path, result["run_id"]).work_order_source_request
        assert started["daemon_store_id"] == engine.store and started["window_started_at"] == requested["ts"]
        usage = usage_store.read_usage_records(tmp_path)
        custody._CUSTODY.clear()
        recovered = run_delegated_review_session(**launch, invocation=replace(invocation, source_delivery={},
            retry_state={"pending_invocation_id": key}, reconcile_only=True))
    assert result["custody_durable"] and recovered["idempotent_recovery"]
    assert (recovered["run_id"], recovered["text"], recovered["spend"]) == (
        result["run_id"], "the complete answer", 0.25)
    assert recovered["review_source_delivery"] == seen
    assert usage_store.read_usage_records(tmp_path) == usage
    assert stamps == ["paid"] and len(bodies) == len(engine.creates) == len(engine.commands) == 1
    assert engine.settle_requests == [(key, None)] and not engine.lookups and not engine.cancels


def _continued_review(root, engine, monkeypatch, *, already_entered=False, surface="scope_review"):
    from datetime import timedelta

    from ouroboros import execution_domain, review_custody, review_ledger
    from ouroboros.review_continuation import PREFIX
    from ouroboros.review_execution import SessionInvocation, run_delegated_review_session
    from ouroboros.task_results import write_task_result
    from ouroboros.tools import review_helpers, review_subject

    task, key, slot, operation = "review-owner", "continued-start", "seat", PREFIX + "decision"
    write_task_result(root, task, "running", root_task_id=task, task_attempt=1)
    subject_reads = []
    subject = {"kind": review_subject.SUBJECT_KIND_INDEX}
    monkeypatch.setattr(review_ledger, "load_record", lambda _root, record_id: (
        {"task_id": task, "surface": "commit_gate", "subject": subject} if record_id == "original-review" else None))
    monkeypatch.setattr(review_subject, "require_live_index_reader", lambda *a: subject_reads.append(a))
    monkeypatch.setattr(review_helpers, "review_wave_budget_gate", lambda *_a, **_k: None)
    monkeypatch.setattr(execution_domain, "seat_gateway", lambda *_a, **_k: ({}, engine.gateway()))
    request = {"prompt": "Read the recorded index", "mode": "ask", "access": "readonly",
               "scope": {"kind": "project", "root": str(root)}, "primaryHarness": "some-route",
               "harnesses": ["some-route"], "authPreference": "subscription", "model": "review-model"}
    with engine.gateway() as gateway:
        mode = claims.opt_in(gateway)
    end = review_custody.utc_now() + timedelta(minutes=-1 if already_entered else 3)
    assert custody.record_start_requested(root, task_id=task, root_task_id=task, invocation_id=key,
        idempotency_key=key, request=request, route="some-route", daemon_store_id=engine.store,
        source="deep_self_review" if surface == "deep_self_review" else f"review_substrate:{surface}",
        operation_id=operation, surface=surface,
        slot_id=slot, generation_end_at=end.isoformat(),
        handoff=inv.HANDOFF_UNSENT, **mode)

    def run(state):
        return run_delegated_review_session(prompt=request["prompt"], root=str(root), custody_drive=root,
            invocation=SessionInvocation(task, surface, slot, 10, retry_state=state, reconcile_only=True,
                                         first_send_only=True, operation_id=operation, review_record_id="original-review"))

    return task, key, request, run, subject_reads


@pytest.mark.parametrize("fence", ["pause", "pause_resume", "source_changed"])
def test_continued_claim_issue_does_not_launch_and_create_checks_again(tmp_path, monkeypatch, fence):
    from ouroboros import owner_pause
    from ouroboros.review_execution import ReviewRouteUnavailable

    engine = ClaimEngine(tmp_path)
    task, key, body, run, reads = _continued_review(tmp_path, engine, monkeypatch)
    state = {"pending_invocation_id": key}

    def interrupt(issued_key):
        assert issued_key == key and not owner_pause.episode_armed(episode)
        assert reads and reads[-1][1] == body
        if fence == "source_changed":
            from ouroboros.tools import review_subject

            def edited(*_args):
                raise ValueError("the live reviewed index moved")

            monkeypatch.setattr(review_subject, "require_live_index_reader", edited)
        else:
            owner_pause.install_fence(tmp_path, task, request_id="during-claim-issue")
            if fence == "pause_resume":
                owner_pause.release_fence(tmp_path, task, reason="owner_resume")

    engine.after_issue = interrupt
    with owner_pause.review_episode(task) as episode:
        with pytest.raises((ReviewRouteUnavailable, ClaudexorUnavailable)):
            run(state)
        assert not owner_pause.episode_armed(episode)
    assert engine.claim_requests[0] == BASE + "/runs" and not engine.creates and not engine.commands
    assert not engine.settle_requests  # the engine would have sealed it if asked
    assert state["pending_invocation_id"] == key and c_record(tmp_path, key)[inv.CLAIM]["claim_id"] == CLAIM_ID
    assert c_record(tmp_path, key)["state"] == "pending" and not transport._held(tmp_path, key)


@pytest.mark.parametrize("claimed", [True, False])
def test_paused_expired_continuation_joins_original_receipt_without_reader_or_send(tmp_path, monkeypatch, claimed):
    from ouroboros import execution_domain, owner_pause, usage_store
    from ouroboros.review_execution import ReviewPollUnavailable

    engine = ClaimEngine(tmp_path)
    engine.support = claimed
    task, key, body, run, reads = _continued_review(tmp_path, engine, monkeypatch, already_entered=True)
    assert custody.emit(tmp_path, custody.START_HANDOFF, {"invocation_id": key, "task_id": task})
    if claimed:
        with engine.gateway() as gateway:
            claim = wire.issue(gateway, wire.RUN, None, body, key)
            claim.pop("state")
            assert custody.emit(tmp_path, custody.ENGINE_CLAIM, {"invocation_id": key, "task_id": task, inv.CLAIM: claim})
            with pytest.raises(ClaudexorUnavailable):  # the original create reached the engine, its reply did not
                wire.create(gateway, claim, body, key)
    else:
        with engine.gateway() as gateway:
            original = gateway.start_run(body, idempotency_key=key)
        engine.commands[original["jobId"]]["state"] = "succeeded"
    before = list(engine.creates)
    owner_pause.install_fence(tmp_path, task, request_id="after-accepted-create")
    for index in range(2):
        if index and claimed:
            other_root = tmp_path / "other-store"
            other_root.mkdir()
            other = ClaimEngine(other_root, store="store-b")
            foreign = other.commands[other.accept("unrelated", body, state="succeeded", spend=9.0)]
            foreign["text"] = "a different review in another store"
            assert foreign["run"] == c_record(tmp_path, key)["run_id"]
            usage = usage_store.read_usage_records(tmp_path)
            cell = {"pending_invocation_id": key}
            with monkeypatch.context() as moved, owner_pause.review_episode(task) as episode:
                moved.setattr(execution_domain, "seat_gateway", lambda *_a, **_k: ({}, other.gateway()))
                with pytest.raises(ReviewPollUnavailable) as unavailable:
                    run(cell)
                assert unavailable.value.delegated_run_id == foreign["run"]
                assert cell["pending_invocation_id"] == key and not owner_pause.episode_armed(episode)
            assert other.paths == [("POST", "/v2/handshake")]
            assert not other.claim_requests and not other.cancels
            assert usage_store.read_usage_records(tmp_path) == usage
        with owner_pause.review_episode(task) as episode:
            result = run({"pending_invocation_id": key})
            assert not owner_pause.episode_armed(episode)
        assert result["run_id"] == "run-1" and result["text"] == "the complete answer" and result["spend"] == 0.25
    assert engine.creates == before and len(engine.commands) == 1 and not engine.cancels and not reads
    assert len(transport._rows(tmp_path, custody.STARTED, key)) == 1


def _lose_review_create_reply(tmp_path, engine, task, key, body):
    assert custody.emit(tmp_path, custody.START_HANDOFF, {"invocation_id": key, "task_id": task})
    with engine.gateway() as gateway:
        claim = wire.issue(gateway, wire.RUN, None, body, key)
        claim.pop("state")
        assert custody.emit(tmp_path, custody.ENGINE_CLAIM, {"invocation_id": key, "task_id": task, inv.CLAIM: claim})
        with pytest.raises(ClaudexorUnavailable):
            wire.create(gateway, claim, body, key)


@pytest.mark.parametrize("surface", ["scope_review", "deep_self_review"])
def test_review_reconciliation_and_stop_do_not_touch_a_foreign_store_with_the_same_run_id(tmp_path, monkeypatch, surface):
    from ouroboros import usage_store
    from ouroboros.task_results import STATUS_CANCELLED, STATUS_INTERRUPTED

    engine = ClaimEngine(tmp_path)
    task, key, body, _, _ = _continued_review(tmp_path, engine, monkeypatch, already_entered=True, surface=surface)
    _lose_review_create_reply(tmp_path, engine, task, key, body)
    panel = surface == "scope_review"
    if panel:  # only its own panel reads this invocation
        with engine.gateway() as gateway:
            _, receipt = claims.settle_saved(tmp_path, gateway, {**c_record(tmp_path, key), "invocation_id": key}, decide=False)
    else:  # the single system review session can be observed by the body, with no panel ownership
        [receipt] = transport._sweep(tmp_path, engine, live={task})
    assert receipt["action"] == "accepted_start_bound"
    held = current.run(tmp_path, receipt["run_id"])
    assert held.review_owned is panel and held.resume_start_state is None and not held.settled
    assert held.window_started_at is not None
    assert held.daemon_store_id == engine.store

    other_root = tmp_path / "other-store"
    other_root.mkdir()
    other = ClaimEngine(other_root, store="store-b")
    foreign = other.commands[other.accept("unrelated", body, state="succeeded", spend=9.0)]
    foreign["text"] = "not the content from the original review"
    assert foreign["run"] == held.run_id
    usage = usage_store.read_usage_records(tmp_path)

    reason = "review_run_store_mismatch" if panel else "run_store_mismatch"
    deliberate_terminal = STATUS_CANCELLED if panel else STATUS_INTERRUPTED
    [observed] = custody.reconcile_task_runs(tmp_path, task, gateway_factory=other.gateway)
    assert observed["action"] == "unreadable" and observed["reason"] == reason
    foreign["state"] = "running"
    [stopped] = custody.reconcile_task_runs(tmp_path, task, gateway_factory=other.gateway,
                                           deliberate_terminal=deliberate_terminal)
    assert stopped["action"] == "cancel_pending" and stopped["reason"] == reason
    assert other.paths and set(other.paths) == {("POST", "/v2/handshake")}
    assert not other.claim_requests and not other.cancels and not other.creates
    assert not current.run(tmp_path, held.run_id).settled
    assert usage_store.read_usage_records(tmp_path) == usage

    # Returning to the admitting store allows the same Stop, and only A's terminal can settle it.
    [original] = engine.commands.values()
    original["state"] = "running"
    [stopping] = custody.reconcile_task_runs(tmp_path, task, gateway_factory=engine.gateway,
                                            deliberate_terminal=deliberate_terminal)
    assert stopping["outcome"] == custody.CANCEL_REQUESTED and engine.cancels == [held.run_id]
    original["state"] = "succeeded"
    [settled] = custody.reconcile_task_runs(tmp_path, task, gateway_factory=engine.gateway)
    assert settled["action"] == "settle_attempted" and current.run(tmp_path, held.run_id).settled
    assert current.run(tmp_path, held.run_id).cost_usd == 0.25
    assert len(engine.creates) == 1 and engine.settle_requests == [(key, True)]


@pytest.mark.parametrize("collides", [True, False])
def test_accepted_review_recovery_preserves_a_locally_bound_run_from_another_store(tmp_path, monkeypatch, collides):
    from ouroboros import usage_store

    engine = ClaimEngine(tmp_path)
    task, key, body, _, _ = _continued_review(tmp_path, engine, monkeypatch, already_entered=True, surface="deep_self_review")
    _lose_review_create_reply(tmp_path, engine, task, key, body)
    [accepted] = engine.commands.values()
    run_id = accepted["run"]
    foreign = custody.RunCustody(run_id=run_id if collides else "different-run", task_id="other-owner",
                                 invocation_id="other-invocation", daemon_store_id="store-b")
    assert custody.record_started(tmp_path, foreign)
    with store.open_store(tmp_path, write=False) as txn:
        before = txn.custody_row(foreign.run_id)
    usage = usage_store.read_usage_records(tmp_path)

    result = transport._sweep(tmp_path, engine, live={task, foreign.task_id})
    with store.open_store(tmp_path, write=False) as txn:
        assert txn.custody_row(foreign.run_id) == before
    assert custody._CUSTODY[foreign.run_id] is foreign
    assert len(engine.creates) == 1 and engine.settle_requests == [(key, True)] and not engine.cancels
    assert usage_store.read_usage_records(tmp_path) == usage
    if collides:
        assert not result and not transport._rows(tmp_path, custody.STARTED, key)
        assert c_record(tmp_path, key)["state"] == "pending"
    else:
        assert len(result) == 1 and result[0]["action"] == "accepted_start_bound"
        assert c_record(tmp_path, key)["state"] == "started"
        entry = current.run(tmp_path, run_id)
        assert (entry.invocation_id, entry.daemon_store_id) == (key, engine.store)


def test_live_sweep_observes_pending_then_binds_late_acceptance(tmp_path, monkeypatch):
    registry, engine = _tool(tmp_path, monkeypatch)
    # The engine did not finish accepting during the submitter's wait.
    engine.create_result, engine.settle_result = "not_received", (503, {})
    held = transport._start(registry)
    key = held["pending_invocation_id"]
    owner = c_record(tmp_path, key)["task_id"]
    engine.settle_result = None
    posted = list(engine.creates)
    transport._sweep(tmp_path, engine, live={owner})
    assert engine.settle_requests[-1] == (key, True)
    assert not engine.pending[key]["sealed"]
    assert c_record(tmp_path, key)["state"] == "pending"
    engine.pending[key]["job"] = engine.accept(key, engine.pending[key]["body"], state="succeeded")
    transport._sweep(tmp_path, engine, live={owner})
    bound, = transport._held(tmp_path, key)
    assert c_record(tmp_path, key)["state"] == "started" and bound.run_id
    assert engine.settle_requests[-1] == (key, True) and engine.creates == posted
    transport._sweep(tmp_path, engine, live={owner})
    assert len(transport._rows(tmp_path, custody.STARTED, key)) == 1


@pytest.mark.parametrize("decision", ["accepted_unavailable", "accepted_unretained"])
def test_unreachable_original_job_never_adopts_current_generation_match(tmp_path, monkeypatch, decision):
    registry, engine = _tool(tmp_path, monkeypatch)
    engine.create_result, engine.settle_result = "not_received", (503, {})
    initial = transport._start(registry)
    key = initial["pending_invocation_id"]
    owner = c_record(tmp_path, key)["task_id"]
    # A new registration in the same engine/store has the same body/key but a different command.
    engine.accept(key, engine.pending[key]["body"], state="succeeded")
    engine.settle_result = (200, {"status": decision, "acceptedAs": {"kind": "job", "id": "job-original"},
                                  **({"reason": "generation_unavailable"} if decision == "accepted_unavailable" else {})})
    transport._sweep(tmp_path, engine, live={owner})
    assert engine.settle_requests[-1] == (key, True)
    assert not transport._held(tmp_path, key) and len(engine.creates) == 1
    observed = c_record(tmp_path, key)[claims.RECEIPT]
    assert observed["accepted_as"]["id"] == "job-original"
    assert c_record(tmp_path, key)["state"] == "pending"
    assert custody.invocation_record(tmp_path, key, rows=custody.custody_rows(tmp_path))[claims.RECEIPT] == observed
    engine.settle_result = (404, {})
    retried = transport._start(registry, retry_of=key)
    assert retried["claim_resolution"]["accepted_as"]["id"] == "job-original"
    assert retried["pending_invocation_id"] == key and len(engine.creates) == 1
    from ouroboros import execution_domain

    def unavailable(*_a, **_k):
        raise ClaudexorUnavailable("daemon_unreachable", "owned engine disconnected")

    monkeypatch.setattr(execution_domain, "start_engine", unavailable)
    during_outage = transport._start(registry, retry_of=key)
    assert during_outage["claim_resolution"]["accepted_as"]["id"] == "job-original"
    assert during_outage["pending_invocation_id"] == key and len(engine.creates) == 1


def test_turn_seal_closes_original_command_and_remembers_turn_after_retry(tmp_path):
    from ouroboros.owner_pause import run_operation
    from ouroboros.review_operation import controller_identity
    from ouroboros.review_thread_continuity import start_review_thread_turn

    engine = ClaimEngine(tmp_path)
    record = _pending(tmp_path, engine, scope="scope_review", handoff=inv.HANDOFF_UNSENT)
    engine.create_result = "not_received"
    engine.settle_result = (200, {"status": "turn_sealed", "turnId": "retained-turn", "sealedAt": NOW})
    source = SimpleNamespace(drive_root=tmp_path, task_id="t-owner", root_task_id="t-root")
    with engine.gateway() as gateway:
        def send():
            assert custody.emit(tmp_path, custody.START_HANDOFF, {"invocation_id": "pending", "task_id": "t-owner",
                                                                   inv.CLAIM_SENDER: controller_identity()})
            return start_review_thread_turn(gateway, "th-1", record["request"], idempotency_key="pending")

        with pytest.raises(ClaudexorUnavailable, match="recorded the turn") as exc:
            run_operation(source, claims.armed(tmp_path, "pending", "t-owner", send, first=False, required=True))
        assert exc.value.claim_resolution == {"status": "turn_sealed", "thread_id": "th-1", "turn_id": "retained-turn",
                                               "sealed_at": NOW, "decided_at": NOW, "cost_kind": "unknown"}
    assert not custody.pending_invocations(tmp_path)
    assert not transport._held(tmp_path, "pending")
    # An explicit Retry's accepted job is a different key. No new call or bound run for the sealed invocation.
    engine.accept("separate-retry", {"prompt": "Read without writing"}, state="succeeded")
    saved = c_record(tmp_path, "pending")
    assert claims.closed_result(saved)["facts"]["claim_resolution"]["turn_id"] == "retained-turn"
    assert len(engine.creates) == 1 and not transport._rows(tmp_path, custody.STARTED, "pending")


def test_owed_remote_stop_does_not_search_a_new_registration(tmp_path, monkeypatch):
    from ouroboros import execution_domain, remote_deadline, remote_stops

    engine = ClaimEngine(tmp_path)
    ref = {"kind": execution_domain.REMOTE_ENGINE, "connection": "test", "store": engine.store}
    body = {"prompt": "test", "mode": "ask", "access": "readonly"}
    monkeypatch.setattr(remote_deadline, "mark_owed", lambda *_a: None)

    def different_generation(*_args):
        pytest.fail("the current task group cannot identify this claim's old job")

    def lose_create_reply(key, request):
        engine.pending[key]["job"] = engine.accept(key, request, run=False)
        raise httpx.ReadTimeout("the old generation's create reply was lost")

    monkeypatch.setattr(remote_stops, "find_started_runs", different_generation)
    engine.before_create_reply = lose_create_reply
    with engine.gateway() as gateway:
        gateway.engine_ref = ref
        assert custody.record_start_requested(tmp_path, task_id="t-owner", invocation_id="pending",
            idempotency_key="pending", request=body, route="some-route", daemon_store_id=engine.store,
            engine_ref=ref, **claims.opt_in(gateway))
        issued = wire.issue(gateway, wire.RUN, None, body, "pending")
        claim = {key: value for key, value in issued.items() if key != "state"}
        assert custody.emit(tmp_path, custody.ENGINE_CLAIM, {"invocation_id": "pending", "task_id": "t-owner",
            inv.CLAIM: claim})
        with pytest.raises(ClaudexorUnavailable):
            wire.create(gateway, claim, body, "pending")
        job = engine.pending["pending"]["job"]
        remote_stops.record_owed_stops(tmp_path, runs=[], starts=custody.pending_invocations(tmp_path))
        engine.settle_result = (200, {"status": "accepted_unavailable", "reason": "generation_unavailable",
                                      "acceptedAs": {"kind": "job", "id": job}})
        [pending] = custody.pending_invocations(tmp_path)
        read, = remote_stops.resolve_owed_start(tmp_path, gateway, pending)
    assert read["action"] == "invocation_retained" and not engine.cancels
    assert read["claim_resolution"]["accepted_as"]["id"] == job
    assert len(engine.creates) == 1 and c_record(tmp_path, "pending")["state"] == "pending"

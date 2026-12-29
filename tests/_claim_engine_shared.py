"""An engine that keeps start claims, for the suites whose starts are decided by one (``delegate_engine_claims``)."""
from __future__ import annotations

import json

import httpx

from ouroboros import delegate_custody as custody, delegate_engine_claims as claims, delegate_invocation as inv
from ouroboros.gateways import claudexor_start_claims as wire
from tests import _delegated_transport_shared as transport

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
        self.issue_state = "open"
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
            return httpx.Response(200, json={**echo, "state": self.issue_state, "issuedAt": NOW})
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


class RegistrationClaimEngine(ClaimEngine):
    """Adds the addressed registry API to the same in-memory engine/store."""

    PROJECT = "prj-temporary"
    REGISTRY = "/v2/projects"

    def __init__(self, tmp_path):
        super().__init__(tmp_path)
        self.projects, self.releases, self.refused_releases = {}, [], 0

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
                if any(job["state"] in ("queued", "running") and pending["job"] == job_id
                       and pending["body"]["execution"]["workspaceRoot"] == root
                       for job_id, job in self.commands.items() for pending in self.pending.values()):
                    self.refused_releases += 1
                    return httpx.Response(409, json={"code": "project_has_active_run", "message": "unfinished work"})
                self.releases.append(project)
                del self.projects[root]
                return httpx.Response(200, json={**receipt, "state": "released"})
            assert operation == "registration" and method == "GET" and set(fields) == {"expectedRoot", "expectedStoreId"}
            return httpx.Response(200, json={**receipt, "state": "present"})
        return super().__call__(request)


def _continued_review(root, engine, monkeypatch, *, already_entered=False, surface="scope_review",
                      credit_approval=None, window_sec=180):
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
    if credit_approval is not None:
        request.update(primaryHarness="codex", harnesses=["codex"], creditApproval=credit_approval)
    with engine.gateway() as gateway:
        mode = claims.opt_in(gateway)
    end = review_custody.utc_now() + timedelta(seconds=-60 if already_entered else window_sec)
    assert custody.record_start_requested(root, task_id=task, root_task_id=task, invocation_id=key,
        idempotency_key=key, request=request, route=request["primaryHarness"], daemon_store_id=engine.store,
        source="deep_self_review" if surface == "deep_self_review" else f"review_substrate:{surface}",
        operation_id=operation, surface=surface,
        slot_id=slot, generation_end_at=end.isoformat(),
        handoff=inv.HANDOFF_UNSENT, **mode)

    def run(state):
        return run_delegated_review_session(prompt=request["prompt"], root=str(root), custody_drive=root,
            invocation=SessionInvocation(task, surface, slot, 10, retry_state=state, reconcile_only=True,
                                         first_send_only=True, operation_id=operation, review_record_id="original-review"))

    return task, key, request, run, subject_reads

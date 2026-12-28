"""An engine that keeps start claims, for the suites whose starts are decided by one (``delegate_engine_claims``)."""
from __future__ import annotations

import json

import httpx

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

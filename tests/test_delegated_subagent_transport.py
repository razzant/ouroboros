"""Phase 3: Claudexor transport, the nanny verbs, and their accounting/failure classes."""

from __future__ import annotations

import json
from contextlib import contextmanager
import pathlib
import httpx
import pytest
from ouroboros.config import (
    CLAUDEXOR_MIN_VERSION,
    CLAUDEXOR_PROTOCOL_MAJOR,
)
from ouroboros.gateways import claudexor as cx
from ouroboros.loop_llm_call import (
    SUBSCRIPTION_WINDOW_EXHAUSTED,
    classify_llm_exception,
)

from tests._delegated_transport_shared import (  # noqa: F401  (autouse fixture applies on import)
    _LiveRunStub,
    _event_types,
    _gateway,
    _nanny_ctx,
    _owned_gateway_uses_each_test_transport,
)
from tests._usage_store_testing import ledger_rows


def test_discovery_missing_descriptor_is_a_typed_refusal(tmp_path):
    with pytest.raises(cx.ClaudexorUnavailable) as excinfo:
        cx.discover_daemon(tmp_path)
    assert excinfo.value.code == "daemon_not_discovered"


def test_discovery_reads_host_port_and_token(tmp_path):
    daemon_dir = tmp_path / ".claudexor" / "v3" / "daemon"
    daemon_dir.mkdir(parents=True)
    (daemon_dir / "token").write_text("tok\n", encoding="utf-8")
    (daemon_dir / "control-api.json").write_text(json.dumps({
        "host": "127.0.0.1", "port": 4242, "tokenPath": str(daemon_dir / "token"),
    }), encoding="utf-8")
    endpoint = cx.discover_daemon(tmp_path)
    assert (endpoint.host, endpoint.port, endpoint.token) == ("127.0.0.1", 4242, "tok")


@pytest.mark.parametrize("host,loopback", [
    ("127.0.0.1", True), ("localhost", True), ("fe80::1%lo0", False),
    # The exfiltration shapes: a plain external name, a name that merely LOOKS like a
    # loopback literal, an address that resolves off-host, and the wildcard bind.
    ("evil.example.com", False), ("127.0.0.1.evil.com", False),
    ("10.0.0.5", False), ("0.0.0.0", False), ("169.254.169.254", False),
])
def test_the_daemon_token_is_only_ever_sent_to_loopback(tmp_path, host, loopback):
    """P34P1.3: `discover_daemon` accepted ANY host from control-api.json and the
    gateway shipped the whole-/v2 bearer there. The loopback boundary was documented
    and unenforced, so anything able to write one file under ~/.claudexor could
    redirect the daemon token to a host it controls — token exfiltration plus
    authenticated SSRF, from a file write. The refusal is typed and happens BEFORE any
    client exists; a name is never resolved (a name that resolves to loopback now can
    resolve elsewhere on the next lookup), so only literal loopback addresses and the
    exact name `localhost` pass."""
    daemon_dir = tmp_path / ".claudexor" / "v3" / "daemon"
    daemon_dir.mkdir(parents=True)
    (daemon_dir / "token").write_text("super-secret-daemon-token\n", encoding="utf-8")
    (daemon_dir / "control-api.json").write_text(json.dumps({
        "host": host, "port": 4242, "tokenPath": str(daemon_dir / "token"),
    }), encoding="utf-8")

    if loopback:
        endpoint = cx.discover_daemon(tmp_path)
        assert endpoint.host == host and endpoint.token == "super-secret-daemon-token"
        return
    with pytest.raises(cx.ClaudexorUnavailable) as excinfo:
        cx.discover_daemon(tmp_path)
    assert excinfo.value.code == "daemon_endpoint_not_loopback"
    assert host in str(excinfo.value)
    # The token must not have travelled: the refusal precedes client construction.
    assert "super-secret-daemon-token" not in str(excinfo.value)


@pytest.mark.parametrize("token_name, token_bytes", [
    # A path out of a JSON descriptor can carry an embedded null: `read_text` raises a
    # bare `ValueError`, which is NOT an `OSError`.
    ("to\x00ken", None),
    # The token FILE can hold bytes that are not UTF-8: `UnicodeDecodeError` is likewise
    # a `ValueError` and not an `OSError`.
    ("token", b"\xff\xfetok"),
])
def test_an_unreadable_token_is_a_typed_refusal_not_a_bare_ValueError(
        tmp_path, token_name, token_bytes):
    """The half of the v6.87.44 widening nothing could falsify.

    The suite referenced `daemon_token_unreadable` nowhere and its only `tokenPath`
    fixture was a valid path, so reverting the catch to `except OSError` left every test
    green while a `ValueError` escaped `discover_daemon` untyped — past the
    `except ClaudexorUnavailable` in `subagents.py` and `delegate.py`, as a traceback.
    The `isinstance` assertion below is the actual claim: the caller's handler catches it.
    """
    daemon_dir = tmp_path / ".claudexor" / "v3" / "daemon"
    daemon_dir.mkdir(parents=True)
    token_path = str(daemon_dir / token_name)
    if token_bytes is not None:
        pathlib.Path(token_path).write_bytes(token_bytes)
    (daemon_dir / "control-api.json").write_text(json.dumps({
        "host": "127.0.0.1", "port": 4242, "tokenPath": token_path,
    }), encoding="utf-8")

    with pytest.raises(cx.ClaudexorUnavailable) as excinfo:
        cx.discover_daemon(tmp_path)
    assert excinfo.value.code == "daemon_token_unreadable"
    assert isinstance(excinfo.value, cx.ClaudexorUnavailable)
    # The descriptor read four lines up refuses the identical shape. Asserting the pair
    # is what keeps them from drifting apart again.
    (daemon_dir / "control-api.json").unlink()
    (daemon_dir / "control-api.json").write_bytes(b"\xff\xfe{}")
    with pytest.raises(cx.ClaudexorUnavailable) as sibling:
        cx.discover_daemon(tmp_path)
    assert sibling.value.code == "daemon_descriptor_unreadable"


def test_handshake_sends_the_protocol_header_and_pins_the_minimum_version():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["header"] = request.headers.get(cx.PROTOCOL_HEADER)
        seen["auth"] = request.headers.get("Authorization")
        return httpx.Response(200, json={
            "protocolMajor": CLAUDEXOR_PROTOCOL_MAJOR,
            "compatible": True,
            "engine": {"version": CLAUDEXOR_MIN_VERSION},
        })

    with _gateway(handler) as gateway:
        gateway.handshake()
    assert seen["header"] == str(CLAUDEXOR_PROTOCOL_MAJOR)
    assert seen["auth"] == "Bearer secret-token"


def test_handshake_refuses_an_engine_older_than_the_minimum():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "protocolMajor": CLAUDEXOR_PROTOCOL_MAJOR, "compatible": True,
            "engine": {"version": "0.9.0"},
        })

    with _gateway(handler) as gateway:
        with pytest.raises(cx.ClaudexorUnavailable) as excinfo:
            gateway.handshake()
    assert excinfo.value.code == "engine_too_old"


def test_handshake_refuses_an_incompatible_protocol():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"protocolMajor": 2, "compatible": False})

    with _gateway(handler) as gateway:
        with pytest.raises(cx.ClaudexorUnavailable) as excinfo:
            gateway.handshake()
    assert excinfo.value.code == "protocol_incompatible"


def test_project_registration_is_a_required_first_step():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.url.path == "/v2/projects":
            assert request.headers.get("Idempotency-Key")
            return httpx.Response(200, json={"id": "prj-1", "root": "/tmp/x"})
        return httpx.Response(404, json={
            "code": "project_not_registered", "message": "register the root first", "retryable": False,
        })

    with _gateway(handler) as gateway:
        assert gateway.register_project("/tmp/x") == "prj-1"
        with pytest.raises(cx.ClaudexorUnavailable) as excinfo:
            gateway.start_run({"prompt": "hi"})
    assert excinfo.value.code == "project_not_registered"
    assert ("POST", "/v2/projects") in calls


def test_the_window_class_is_chosen_by_the_code_not_by_sniffing_the_context():
    """`quota` was never a Claudexor code. The classifier keys on the real one —
    `subscription_window_exhausted`, the RunFailureCode the engine actually emits — so
    an unrelated refusal carrying a stray reset-shaped key is not announced as a spent
    subscription window and put on a retry timer."""
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={
            "code": "subscription_window_exhausted", "message": "window spent", "retryable": True,
            "context": {"resetsAt": "2030-01-01T00:00:00Z"},
        })

    with _gateway(handler) as gateway:
        with pytest.raises(cx.ClaudexorSubscriptionWindowExhausted) as excinfo:
            gateway.get_run("run-1")
    assert excinfo.value.reset_at == "2030-01-01T00:00:00Z"

    def conflict(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(409, json={
            "code": "idempotency_conflict", "message": "same key, different body",
            "retryable": False, "context": {"cooldownUntil": "2030-01-01T00:00:00Z"},
        })

    with _gateway(conflict) as gateway:
        with pytest.raises(cx.ClaudexorUnavailable) as excinfo:
            gateway.get_run("run-1")
    assert excinfo.value.code == "idempotency_conflict"
    assert not isinstance(excinfo.value, cx.ClaudexorSubscriptionWindowExhausted)


def test_an_unreachable_daemon_is_a_typed_refusal_not_a_crash():
    def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    with _gateway(handler) as gateway:
        with pytest.raises(cx.ClaudexorUnavailable) as excinfo:
            gateway.handshake()
    assert excinfo.value.code == "daemon_unreachable"


def test_the_daemon_token_is_never_returned_to_callers():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"snapshots": []})

    with _gateway(handler) as gateway:
        assert "secret-token" not in json.dumps(gateway.quota_snapshots())


def test_managed_secret_write_uses_the_non_journaled_control_route():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["method"] = request.method
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"name": "anthropic", "stored": True})

    with _gateway(handler) as gateway:
        receipt = gateway.set_secret("anthropic", "test-value")

    assert seen == {
        "method": "POST",
        "path": "/v2/secrets",
        "body": {"name": "anthropic", "value": "test-value"},
    }
    assert receipt == {"name": "anthropic", "stored": True}


def test_a_per_request_bound_reaches_httpx_and_absence_is_not_an_unbounded_call():
    """The per-request bound had no pin at all: `_request` could be mutated to ignore
    `timeout_sec` outright and 253 tests stayed green, because everything that exercises
    it goes through `MockTransport`, which sees the request and never the timeout. So the
    one caller that needs it — a `delegate_wait` poll bounded by what its window has left
    — was relying on transport behaviour nothing checked.

    Both directions matter, and the second is the subtle one. Present, the value must
    ARRIVE at the client call (a bound that is computed and dropped is a 60s read wearing
    a five-second name). Absent, the kwarg must not be passed AT ALL: httpx reads an
    explicit `timeout=None` as "no timeout whatsoever", the exact opposite of the client
    default it would otherwise inherit, so the harmless-looking `timeout=timeout_sec`
    turns every ordinary call unbounded."""
    calls = []

    class _Recorder:
        @contextmanager
        def stream(self, method, path, **kwargs):
            calls.append(kwargs)
            yield httpx.Response(200, json={"id": path.rsplit("/", 1)[-1], "summary": {}})

    gateway = cx.ClaudexorGateway(cx.DaemonEndpoint("127.0.0.1", 1, "secret-token"))
    gateway.close()
    gateway._client = _Recorder()

    gateway.get_run("run-1", timeout_sec=5.0)
    assert "timeout" in calls[-1], "a computed bound that never reaches httpx is not a bound"
    assert calls[-1]["timeout"].read == 5.0, calls[-1]
    assert calls[-1]["timeout"].connect == cx._CONNECT_TIMEOUT_SEC, calls[-1]

    gateway.get_run("run-2")
    assert "timeout" not in calls[-1], \
        "an absent bound must inherit the client default, and httpx reads timeout=None as NO timeout"


# -- 3.4 the nanny verbs -------------------------------------------------------


# -- 3.6 accounting ------------------------------------------------------------


# -- 3.7 the failure class -----------------------------------------------------


def test_the_transport_error_code_is_the_failure_class_name():
    assert cx.ClaudexorSubscriptionWindowExhausted("x").code == SUBSCRIPTION_WINDOW_EXHAUSTED


def test_the_window_class_keeps_reset_as_fact_without_sleeping_the_call():
    exc = cx.ClaudexorSubscriptionWindowExhausted("spent", reset_at="2030-01-01T00:00:00Z")
    classification = classify_llm_exception(exc)
    assert classification.kind == SUBSCRIPTION_WINDOW_EXHAUSTED
    assert classification.kind != "quota_exhausted"
    # Configured alternatives and the caller-owned visible wait handle access.
    # A dated reset does not grant this call a blind sleep or another dispatch.
    assert classification.retry_same_request is False
    assert classification.retry_after_sec is None
    assert classification.reset_at == "2030-01-01T00:00:00Z"


def _control_problem(code: str, context: dict, status: int = 409) -> cx.ClaudexorUnavailable:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={
            "code": code, "message": f"{code} refusal", "retryable": False, "context": context})

    with _gateway(handler) as gateway:
        with pytest.raises(cx.ClaudexorUnavailable) as excinfo:
            gateway.get_run("run-1")
    return excinfo.value


def test_a_dated_pool_refusal_keeps_its_cause_without_inventing_quota_or_retry():
    """The existing transport wrapper may carry a dated pool refusal, but its
    own code still distinguishes unavailable routes from a spent quota window.
    A reset is observation, never proof of recovery or permission to resend a run."""
    reset = "2030-01-01T00:00:00Z"
    dated_failure = {"code": "credential_pool_exhausted", "resetsAt": reset,
                     "safeMessage": "every account is cooling down"}
    for dated in (_control_problem("credential_pool_exhausted", {"resetsAt": reset}),
                  cx.run_failure_error("run-1", "failed", dated_failure)):
        assert isinstance(dated, cx.ClaudexorSubscriptionWindowExhausted)
        assert (dated.code, dated.reset_at) == ("credential_pool_exhausted", reset)
    dated_run = cx.run_failure_error("run-1", "failed", dated_failure)
    assert dated_run.reported_cause == "every account is cooling down"
    # Dated or not, a pool refusal keeps its own cause. Nothing schedules a new
    # delegated run or sleeps this classifier's caller until the reported reset.
    dated_class = classify_llm_exception(dated_run)
    assert (dated_class.kind, dated_class.retry_same_request) == ("provider_error", False)
    assert dated_class.provider_code == "credential_pool_exhausted"
    assert dated_class.reset_at == reset and dated_class.retry_after_sec is None

    # Other direction: an absent, empty or null reset is structural: a plain refusal
    # under the SAME code, the engine's words still carried beside it.
    undated_failure = {"code": "credential_pool_exhausted",
                       "safeMessage": "every enabled account refused the model"}
    undated = [
        _control_problem("credential_pool_exhausted", {}),
        _control_problem("credential_pool_exhausted", {"resetsAt": ""}),
        _control_problem("credential_pool_exhausted", {"resetsAt": None}),
        cx.run_failure_error("run-1", "failed", undated_failure),
        cx.run_failure_error("run-1", "failed", {**undated_failure, "resetsAt": ""}),
    ]
    for exc in undated:
        assert type(exc) is cx.ClaudexorUnavailable
        assert exc.code == "credential_pool_exhausted"
    run_undated = undated[3]
    assert run_undated.reported_cause == "every enabled account refused the model"
    # It classifies exactly as a plain refusal of the same code: no timer, no instant.
    classification = classify_llm_exception(run_undated)
    assert classification == classify_llm_exception(
        cx.ClaudexorUnavailable("credential_pool_exhausted", str(run_undated)))
    assert classification.kind == "provider_error"
    assert classification.kind != SUBSCRIPTION_WINDOW_EXHAUSTED
    assert (classification.retry_after_sec, classification.reset_at) == (None, "")

    # A spent subscription window keeps its unconditional mapping (the engine always
    # dates it): even an undated one stays the window class.
    for context in ({"resetsAt": reset}, {}):
        window = _control_problem("subscription_window_exhausted", context, status=429)
        assert isinstance(window, cx.ClaudexorSubscriptionWindowExhausted)
        assert classify_llm_exception(window).kind == SUBSCRIPTION_WINDOW_EXHAUSTED


def test_an_invalid_request_stays_a_permanent_plain_refusal():
    """The code decides: a stray reset instant never turns a request refusal into a
    timer, and the engine's 400 stays non-retryable."""
    exc = _control_problem("invalid_request", {"resetsAt": "2030-01-01T00:00:00Z"}, status=400)
    assert type(exc) is cx.ClaudexorUnavailable and exc.code == "invalid_request"
    classification = classify_llm_exception(exc)
    assert classification.kind == "bad_request"
    assert classification.retry_same_request is False
    assert (classification.retry_after_sec, classification.reset_at) == (None, "")


def test_a_billing_refusal_stays_permanently_classified():
    classification = classify_llm_exception(RuntimeError("402 payment required"))
    assert classification.kind == "quota_exhausted"
    assert classification.retry_same_request is False
    assert classification.retry_after_sec is None


# -- 4. the executor axis actually reaches dispatch -----------------------------


# One row of the rule table per case, resolved through the REAL dispatch entry point
# rather than through the pure function it wraps.


# -- 4. mutating AND read-only children, one nanny, one transport ---------------


# -- 5. the delegated-run marker and the containment it must actually deliver ----
#
# Without `execution.delegated`, Claudexor gives an in-place (`live`) run the OPERATOR's
# real `$HOME` — which holds `~/.claudexor/v3/daemon/token`, a bearer token for the whole
# `/v2` control API. A mutating delegated child is exactly that shape.


# -- 3.8 custody is durable, not process-local ---------------------------------


def test_an_absent_run_closes_now_and_its_registration_survives_for_the_sweep(tmp_path):
    """P34R.4 decoupled (owner 2026-08-30): CLOSED_ABSENT lands immediately;
    the registration survives replay on project_owned (no wholesale clear) and
    the registration sweep repeats a lost removal in its owning store."""
    import ouroboros.delegate_custody as dc
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    from tests._bound_registration import BoundRegistry, ROOT, owner_facts

    class _AbsentRunGateway(BoundRegistry):
        """get_run 404s (run gone); remove_project is temporarily unreachable."""
        store_identity = "store-a"

        def __init__(self): self.removals, self.remove_fails = [], True
        def handshake(self, **_kw): return {}
        def get_run(self, rid, **_kw):
            from tests._shared import run_absent_in
            raise run_absent_in("store-a")
        def release_registered(self, pid):
            self.removals.append(pid)
            if self.remove_fails:
                raise ClaudexorUnavailable("daemon_unreachable", "socket died", status_code=0)
            return "absent"  # after the outage the registration is gone (``registered_root``)
        def registered_root(self, pid):
            return ROOT if self.remove_fails else None
        def close(self): pass

    from ouroboros.delegate_custody_reconcile import retire_registrations
    from ouroboros.task_results import write_task_result
    for task_id in ('t-a', 't-b'):
        write_task_result(tmp_path, task_id, 'completed')
    gateway = _AbsentRunGateway()
    dc.record_started(tmp_path, dc.RunCustody(
        run_id="run-gone", task_id="t-a", route_id="r", model="m",
        project_id="prj-owned", project_owned=True, ledger_root=str(tmp_path), **owner_facts("store-a")))
    dc._CUSTODY.clear()

    def sweep(engine):  # the settlement pass, then the registration duty
        outcomes = dc.reconcile_orphaned_runs(tmp_path, set(), gateway_factory=lambda: engine)
        retire_registrations(tmp_path, lambda: (set(), ()), gateway_factory=lambda: engine)
        return outcomes

    # 1. Retire unreachable: the run FACT lands now; the debt survives.
    out = sweep(gateway)
    assert [o["action"] for o in out] == ["absent"]
    kinds = _event_types(tmp_path)
    assert "delegate_run_project_retire_failed" in kinds, "the failure is disclosed"
    assert "delegate_run_closed_absent" in kinds, "fact lands independently"
    assert dc.open_runs(tmp_path) == [], "run custody is over"
    owned = dc.owned_project_registrations(tmp_path)
    assert [c.run_id for c in owned] == ["run-gone"] and owned[0].project_owned is True

    # 2. Daemon recovers: the sweep discharges the obligation.
    gateway.remove_fails = False
    dc._CUSTODY.clear()
    sweep(gateway)
    kinds = _event_types(tmp_path)
    assert "delegate_run_project_retired" in kinds
    assert dc.owned_project_registrations(tmp_path) == []
    assert gateway.removals == ["prj-owned"] * 2, "the same release again; the engine answers absent"
    assert next(row for row in dc.custody_rows(tmp_path) if row["type"] == dc.PROJECT_RETIRED
                )["removal_outcome"] == "gone_after_unknown"

    # 3. The release itself can confirm absence in its addressed store.
    class _AllGone(_AbsentRunGateway):
        def release_registered(self, pid): return "absent"

    dc.record_started(tmp_path, dc.RunCustody(
        run_id="run-gone-2", task_id="t-b", route_id="r", model="m",
        project_id="prj-2", project_owned=True, ledger_root=str(tmp_path), **owner_facts("store-a")))
    dc._CUSTODY.clear()
    out = sweep(_AllGone())
    assert [o["action"] for o in out] == ["absent"]
    assert dc.open_runs(tmp_path) == []
    dc._CUSTODY.clear()


# -- 3.9 cancellation reports only what it verified ----------------------------


# -- 3.10 settlement is atomic --------------------------------------------------


def test_settlement_follows_the_ledger_and_the_registration_debt_survives(tmp_path, monkeypatch):
    """Decoupled (owner 2026-08-30): settlement follows the ledger row alone —
    a sibling holding the shared project must not turn a SUCCEEDED run into an
    unsettled one; the registration debt survives on project_owned for the
    sweep, and the idempotent ledger row is never written twice."""
    import ouroboros.delegate_custody as dc
    import ouroboros.tools.delegate as delegate
    from ouroboros.gateways import claudexor as gw

    from tests._bound_registration import BoundRegistry, owner_facts

    failing = {"now": True}

    class _Stub(BoundRegistry, _LiveRunStub):
        def get_run(self, rid, **_kw):
            return {"lastSeq": 9, "summary": {"state": "succeeded", "spendUsd": 0.0,
                                              "inputTokens": 3, "outputTokens": 2}}
        def release_registered(self, pid):
            if failing["now"]:
                raise gw.ClaudexorUnavailable("daemon_unreachable", "cannot retire")
            return "released"

    monkeypatch.setattr(gw, "ClaudexorGateway", lambda *a, **k: _Stub())
    delegate._CUSTODY.clear()
    entry = delegate._RunCustody(
        run_id="run-1", task_id="t-a", route_id="r", model="m",
        project_id="prj-ours", project_owned=True, **owner_facts(), root_task_id="t-a", ledger_root=str(tmp_path))
    assert dc.record_started(tmp_path, entry) is True, "the authoritative row must land"
    ctx = _nanny_ctx(tmp_path)

    first = json.loads(delegate._read_run(ctx, "run-1"))
    assert first["settlement"]["settled"] is True, "settles on the ledger row"
    assert first["settlement"]["project_retired"] is False, "the debt is disclosed"
    entry = dc.replay(tmp_path)["run-1"]  # the durable collector fact, not a pre-collection object
    assert entry.settled is True and entry.project_owned is True
    assert "delegate_run_settled" in _event_types(tmp_path)
    assert [c.run_id for c in dc.owned_project_registrations(tmp_path)] == ["run-1"]

    failing["now"] = False
    second = json.loads(delegate._read_run(ctx, "run-1"))
    delegate._CUSTODY.clear()
    assert second["settlement"]["settled"] is True
    rows = ledger_rows(tmp_path)
    sessions = [r for r in rows if r.get("kind") == "subscription_session"]
    assert len(sessions) == 1, "the idempotent ledger row must not be written twice"
    assert dc.replay(tmp_path)["run-1"].settled is True

    # An idempotent re-start writes a SECOND started row for the same run. Replaying it
    # must not forget the settlement, or the orphan sweep would be handed a run that has
    # already finished and would try to cancel and re-retire it forever.
    dc.record_started(tmp_path, delegate._RunCustody(
        run_id="run-1", task_id="t-a", route_id="r", model="m",
        project_id="prj-ours", project_owned=True, root_task_id="t-a", ledger_root=str(tmp_path)))
    delegate._CUSTODY.clear()
    assert dc.replay(tmp_path)["run-1"].settled is True
    assert "run-1" not in {c.run_id for c in dc.open_runs(tmp_path)}


# -- 3.11 a large result is delivered, not severed -----------------------------


# -- 3.12 reconciliation on restart / parent terminalization -------------------


def test_the_public_wait_is_event_only_and_its_outer_bound_matches_task_lifetime():
    """The model cannot request a fake return window: delegate_wait is a sleep on runs, its retired window
    settings bind nothing any more, and the windowed read's own bounds and idle-rail lease are gone with it."""
    import os

    from ouroboros import config, delegate_progress
    from ouroboros.config import RETIRED_SETTING_KEYS, SETTINGS_DEFAULTS
    from ouroboros.loop_tool_execution import _DEADLINE_CLAMPED_TOOLS, _PER_CALL_TIMEOUT_TOOLS
    from ouroboros.tools.delegate import get_tools

    def entry():
        return next(e for e in get_tools() if e.schema["name"] == "delegate_wait")

    assert "wait_sec" not in entry().schema["parameters"]["properties"]
    # Lifetime + 120 when the task has one (the pre-#1196 meaning); none without one (retired
    # pin: the 6 h operation window): the wait wakes on cancel/deadline controls itself.
    previous_lifetime = os.environ.pop("OUROBOROS_TASK_ABS_CEILING_SEC", None)
    try:
        assert entry().timeout_sec is None
        os.environ["OUROBOROS_TASK_ABS_CEILING_SEC"] = "3600"
        assert entry().timeout_sec == 3600 + 120
    finally:
        os.environ.pop("OUROBOROS_TASK_ABS_CEILING_SEC", None)
        if previous_lifetime is not None:
            os.environ["OUROBOROS_TASK_ABS_CEILING_SEC"] = previous_lifetime
    for retired in ("DELEGATE_WAIT_WINDOW_MAX_SEC", "DELEGATE_WAIT_CEILING_SEC"):
        assert not hasattr(config, retired), retired
    assert not hasattr(delegate_progress, "EXTERNAL_WAIT_LEASE_CEILING_SEC")
    # ...and neither escape hatch applies to this tool, which is why the ToolEntry
    # value really is the bound. The task deadline is a separate concern and is
    # honoured INSIDE the tool (its sleep wakes on the deadline), which is why the
    # outer clamp still must not apply: it would thread-kill the graceful return.
    assert "delegate_wait" not in _PER_CALL_TIMEOUT_TOOLS
    assert "delegate_wait" not in _DEADLINE_CLAMPED_TOOLS

    for key in ("OUROBOROS_DELEGATE_WAIT_SEC", "OUROBOROS_DELEGATE_WAIT_MAX_SEC"):
        # No window to configure: the two keys are retired, never read and never offered.
        assert key in RETIRED_SETTING_KEYS and key not in SETTINGS_DEFAULTS


# ---------------------------------------------------------------------------
# BR1-2: the delegate split has no import cycle — one-way seams only
# ---------------------------------------------------------------------------


def test_delegate_split_modules_import_standalone_without_the_facade():
    """The module split's seam pattern is ONE-WAY: an extracted module never
    imports the facade back. `delegate_interactions` used to import `_fail` /
    `_emit` / `_owned_run` from `ouroboros.tools.delegate` — a cycle with the
    facade's own top-level import of the cluster. Each extracted module must
    import standalone in a FRESH interpreter, and none of them may pull the
    facade into sys.modules as a side effect."""
    import subprocess
    import sys

    for module in ("ouroboros.delegate_shared",
                   "ouroboros.delegate_interactions",
                   "ouroboros.delegate_output",
                   "ouroboros.delegate_progress",
                   "ouroboros.delegate_containment",
                   "ouroboros.delegate_custody"):
        probe = (
            f"import sys; import {module}; "
            "assert 'ouroboros.tools.delegate' not in sys.modules, "
            f"'{module} pulled the facade back in'"
        )
        result = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True, text=True, timeout=120,
        )
        assert result.returncode == 0, (
            f"{module} failed to import standalone: {result.stderr}")


def test_facade_reexports_are_the_same_objects_as_their_owners():
    """Monkeypatch targets keep working only when the facade re-export IS the
    owner's object — probe identity, not just importability."""
    from ouroboros import delegate_shared
    from ouroboros.tools import delegate

    assert delegate._fail is delegate_shared._fail
    assert delegate._emit is delegate_shared._emit
    assert delegate._owned_run is delegate_shared._owned_run


# ---------------------------------------------------------------------------
# Pre-admission continuation_superseded transport proof (Part A)
# ---------------------------------------------------------------------------


_PROVEN_CONTINUATION_VERSION = "6.3.0"
_PROVEN_CONTINUATION_SHA = "0ff3df717c2e807fdbd3a233487e35d81993fdea"


def _cont_problem(ctx=None, **overrides):
    body = {"code": "continuation_superseded", "message": "x", "retryable": False,
            "context": {"runId": "run-pred", "head": "run-head"} if ctx is None else ctx}
    body.update(overrides)
    return body


def _bound_continuation_gateway(
    tmp_path, handler, *, store_id="store-a", with_descriptor=True, engine_ref=None,
    version=_PROVEN_CONTINUATION_VERSION, sha=_PROVEN_CONTINUATION_SHA, serving_mode="", do_handshake=True,
):
    from ouroboros.gateways import claudexor_metadata as metadata

    tmp_path.mkdir(parents=True, exist_ok=True)
    descriptor = tmp_path / "control-api.json"
    descriptor.write_text("{}", encoding="utf-8")
    endpoint = (
        cx.DaemonEndpoint("127.0.0.1", 1, "secret-token", str(descriptor), metadata.descriptor_stamp(descriptor))
        if with_descriptor else cx.DaemonEndpoint("127.0.0.1", 1, "secret-token")
    )

    def dispatch(request):
        if request.url.path == "/v2/handshake":
            engine = {"version": version, **({"sha": sha} if sha is not None else {})}
            body = {"protocolMajor": CLAUDEXOR_PROTOCOL_MAJOR, "compatible": True, "engine": engine,
                    **({"servingMode": serving_mode} if serving_mode else {})}
            if store_id and request.headers.get("x-claudexor-store-identity") == "1":
                body["storeId"] = store_id
            return httpx.Response(200, json=body)
        return handler(request)

    gateway = cx.ClaudexorGateway(endpoint)
    gateway._client = httpx.Client(
        base_url="http://127.0.0.1:1", transport=httpx.MockTransport(dispatch), headers=dict(gateway._client.headers),
    )
    if do_handshake:
        gateway.handshake()
    else:
        gateway._engine_version, gateway._engine_build_sha, gateway._store_identity = version, sha or "", store_id
    if engine_ref is not None:
        gateway.engine_ref = dict(engine_ref)
    return gateway, descriptor


@pytest.mark.parametrize("predecessor,expected", [(None, 0), ("run-pred", 1)],
                         ids=["ordinary-start", "direct-continuation"])
def test_start_run_captures_one_endpoint_generation_only_for_direct_continuation(
        tmp_path, monkeypatch, predecessor, expected):
    from ouroboros.gateways import claudexor_metadata as metadata

    generation_reads = []
    original = metadata.endpoint_generation

    def observed(endpoint):
        generation_reads.append(endpoint.descriptor_path)
        return original(endpoint)

    def handler(request):
        assert (request.method, request.url.path) == ("POST", "/v2/runs")
        assert request.headers["Idempotency-Key"] == "inv-normal"
        assert request.headers["X-Claudexor-Store-Identity"] == "1"
        assert len(generation_reads) == expected
        return httpx.Response(202, json={"jobId": "job-normal", "storeId": "store-a"})

    gateway, _ = _bound_continuation_gateway(tmp_path, handler)
    monkeypatch.setattr(metadata, "endpoint_generation", observed)
    request = {"prompt": "read", "access": "readonly", "mode": "ask"}
    if predecessor:
        request["continueFrom"] = predecessor
    assert gateway.start_run(request, idempotency_key="inv-normal") == {"jobId": "job-normal", "storeId": "store-a"}
    assert len(generation_reads) == expected


def test_start_run_tags_pre_admission_continuation_superseded_on_verified_direct_post(tmp_path):
    from ouroboros.gateways import claudexor_metadata as metadata
    from ouroboros.gateways.claudexor_observation import PreAdmissionContinuationRejection, canonical_request_digest

    problem = _cont_problem({"runId": "run-pred", "head": "run-head-2"})
    req = {"prompt": "continue", "continueFrom": "run-pred", "access": "readonly", "mode": "ask"}

    def handler(request):
        assert request.method == "POST" and request.url.path == "/v2/runs"
        assert request.headers.get("Idempotency-Key") == "inv-continue-1"
        return httpx.Response(409, json=problem)

    gateway, _ = _bound_continuation_gateway(tmp_path, handler, store_id="store-a")
    with pytest.raises(cx.ClaudexorUnavailable) as excinfo:
        gateway.start_run(req, idempotency_key="inv-continue-1")
    proof = getattr(excinfo.value, "pre_admission_continuation_rejection", None)
    assert isinstance(proof, PreAdmissionContinuationRejection)
    assert proof.route == ("POST", "/v2/runs") and proof.status_code == 409 and proof.code == "continuation_superseded"
    assert proof.requested_predecessor_id == "run-pred" and proof.predecessor_run_id == "run-pred"
    assert proof.predecessor_matched is True and proof.verified_on(gateway) is True
    assert proof.engine_head == "run-head-2"
    assert proof.store_id == "store-a" and proof.idempotency_key == "inv-continue-1"
    assert proof.request_digest == canonical_request_digest(req)
    assert proof.endpoint_generation == metadata.endpoint_generation(gateway._endpoint)
    assert proof.engine_version == _PROVEN_CONTINUATION_VERSION and proof.engine_build_sha == _PROVEN_CONTINUATION_SHA
    assert proof.engine_ref == ()

    work_ref = {"kind": "work", "descriptor": "/srv/work/control-api.json", "store": "store-a"}
    problem_with_store = _cont_problem({"runId": "run-pred", "head": "run-head-2", "storeId": "store-a"})
    gateway_work, _ = _bound_continuation_gateway(
        tmp_path / "work", lambda _r: httpx.Response(409, json=problem_with_store), store_id="store-a", engine_ref=work_ref,
    )
    with pytest.raises(cx.ClaudexorUnavailable) as work_exc:
        gateway_work.start_run(req, idempotency_key="inv-work-1")
    work_proof = getattr(work_exc.value, "pre_admission_continuation_rejection", None)
    assert isinstance(work_proof, PreAdmissionContinuationRejection) and dict(work_proof.engine_ref) == work_ref
    assert work_proof.predecessor_matched is True and work_proof.verified_on(gateway_work) is True


def test_start_run_preserves_job_to_run_predecessor_mismatch_fact_for_core_alias_proof(tmp_path):
    from ouroboros.gateways.claudexor_observation import PreAdmissionContinuationRejection, canonical_request_digest

    seen_requests = []
    req = {"prompt": "continue", "continueFrom": "job-pred", "access": "readonly", "mode": "ask"}
    problem = _cont_problem({"runId": "run-pred", "head": "run-head-2"})

    def handler(request):
        seen_requests.append((request.method, request.url.path))
        return httpx.Response(409, json=problem)

    gateway, descriptor = _bound_continuation_gateway(tmp_path, handler, store_id="store-a")
    with pytest.raises(cx.ClaudexorUnavailable) as excinfo:
        gateway.start_run(req, idempotency_key="inv-job-1")
    proof = getattr(excinfo.value, "pre_admission_continuation_rejection", None)
    assert isinstance(proof, PreAdmissionContinuationRejection)
    assert seen_requests == [("POST", "/v2/runs")]
    assert proof.requested_predecessor_id == "job-pred" and proof.predecessor_run_id == "run-pred"
    assert proof.predecessor_matched is False and proof.engine_head == "run-head-2"
    assert proof.request_digest == canonical_request_digest(req)
    assert proof.verified_on(gateway) is True
    descriptor.write_text('{"rotated": true}', encoding="utf-8")
    assert proof.verified_on(gateway) is False


def test_pre_admission_continuation_producers_tracks_pinned_runtime_without_open_ended_future_versions():
    import re
    from ouroboros import claudexor_runtime
    from ouroboros.gateways.claudexor_observation import PRE_ADMISSION_CONTINUATION_PRODUCERS

    pin = claudexor_runtime.load_runtime_pin()
    assert pin is not None
    assert (pin.version, pin.build_sha) in PRE_ADMISSION_CONTINUATION_PRODUCERS, (
        "Advancing claudexor_runtime_pin.json requires auditing POST /v2/runs pre-admission "
        "continuation_superseded before allowlisting the new (version, build_sha) pair."
    )
    for version, sha in PRE_ADMISSION_CONTINUATION_PRODUCERS:
        assert re.fullmatch(r"\d+\.\d+\.\d+", version), version
        assert re.fullmatch(r"[0-9a-f]{40}", sha), sha
    major, minor, patch = (int(part) for part in pin.version.split("."))
    assert (f"{major}.{minor + 1}.0", pin.build_sha) not in PRE_ADMISSION_CONTINUATION_PRODUCERS
    assert (f"{major}.{minor}.{patch + 1}", pin.build_sha) not in PRE_ADMISSION_CONTINUATION_PRODUCERS
    assert (pin.version, "b" * 40) not in PRE_ADMISSION_CONTINUATION_PRODUCERS


@pytest.mark.parametrize("case,status,raw_body,req_patch,gw_kwargs", [
    ("retryable_true", 409, _cont_problem(retryable=True), {}, {}),
    ("retryable_missing", 409, {k: v for k, v in _cont_problem().items() if k != "retryable"}, {}, {}),
    ("retryable_null", 409, _cont_problem(retryable=None), {}, {}),
    ("non_409_status", 400, _cont_problem(), {}, {}),
    ("wrong_code", 409, _cont_problem(code="idempotency_conflict"), {}, {}),
    ("top_level_job_id", 409, _cont_problem(jobId="job-1"), {}, {}),
    ("top_level_state", 409, _cont_problem(state="failed"), {}, {}),
    ("top_level_handle", 409, _cont_problem(handle={"jobId": "job-1"}), {}, {}),
    ("top_level_run_id", 409, _cont_problem(runId="run-own"), {}, {}),
    ("context_job_id", 409, _cont_problem({"runId": "run-pred", "head": "run-head", "jobId": "job-1"}), {}, {}),
    ("context_state", 409, _cont_problem({"runId": "run-pred", "head": "run-head", "state": "failed"}), {}, {}),
    ("context_missing", 409, {"code": "continuation_superseded", "message": "x", "retryable": False}, {}, {}),
    ("context_not_dict", 409, _cont_problem(ctx=["run-pred"]), {}, {}),
    ("empty_run_id", 409, _cont_problem({"runId": "", "head": "run-head"}), {}, {}),
    ("whitespace_run_id", 409, _cont_problem({"runId": " run-pred ", "head": "run-head"}), {}, {}),
    ("non_string_run_id", 409, _cont_problem({"runId": 123, "head": "run-head"}), {}, {}),
    ("run_id_equals_key", 409, _cont_problem({"runId": "inv-1", "head": "run-head"}), {}, {}),
    ("empty_head", 409, _cont_problem({"runId": "run-pred", "head": ""}), {}, {}),
    ("head_equals_predecessor", 409, _cont_problem({"runId": "run-pred", "head": "run-pred"}), {}, {}),
    ("head_equals_requested_predecessor", 409, _cont_problem({"runId": "run-canon", "head": "run-pred"}), {}, {}),
    ("head_equals_reported_predecessor", 409, _cont_problem({"runId": "run-canon", "head": "run-canon"}), {}, {}),
    ("head_equals_key", 409, _cont_problem({"runId": "run-pred", "head": "inv-1"}), {}, {}),
    ("context_store_mismatch", 409, _cont_problem({"runId": "run-pred", "head": "run-head", "storeId": "store-b"}), {}, {}),
    ("problem_store_mismatch", 409, _cont_problem(storeId="store-b"), {}, {}),
    ("no_continue_from", 409, _cont_problem(), {"continueFrom": None}, {}),
    ("partial_json_body", 409, b'{"code":"continuation_superseded","retryable":false', {}, {}),
    ("non_json_body", 409, b"continuation_superseded", {}, {}),
    ("json_array_body", 409, b'["continuation_superseded"]', {}, {}),
    ("empty_store_identity", 409, _cont_problem(), {}, {"store_id": ""}),
    ("no_descriptor", 409, _cont_problem(), {}, {"with_descriptor": False}),
    ("work_ref_store_mismatch", 409, _cont_problem(), {},
     {"engine_ref": {"kind": "work", "descriptor": "/srv/work/control-api.json", "store": "store-b"}}),
    ("legacy_min_version", 409, _cont_problem(), {}, {"version": CLAUDEXOR_MIN_VERSION}),
    ("known_version_foreign_build_sha", 409, _cont_problem(), {}, {"version": "6.4.0"}),
    ("short_build_sha", 409, _cont_problem(), {}, {"sha": "0ff3df717"}),
    ("missing_build_sha", 409, _cont_problem(), {}, {"sha": None}),
    ("unknown_build_sha", 409, _cont_problem(), {}, {"sha": "a" * 40}),
    ("recovery_only_handshake", 409, _cont_problem(), {}, {"serving_mode": "recovery_only"}),
    ("unhandshaken_gateway", 409, _cont_problem(), {}, {"do_handshake": False}),
])
def test_start_run_leaves_non_contract_continuation_refusals_untagged(
        tmp_path, case, status, raw_body, req_patch, gw_kwargs):
    case_dir = tmp_path / case
    case_dir.mkdir()
    req = {"prompt": "continue", "continueFrom": "run-pred", "access": "readonly", "mode": "ask", **req_patch}
    if req.get("continueFrom") is None:
        req.pop("continueFrom", None)

    def handler(_request):
        if isinstance(raw_body, bytes):
            return httpx.Response(status, content=raw_body, headers={"content-type": "application/json"})
        return httpx.Response(status, json=raw_body)

    gateway, _ = _bound_continuation_gateway(case_dir, handler, **gw_kwargs)
    with pytest.raises(cx.ClaudexorUnavailable) as excinfo:
        gateway.start_run(req, idempotency_key="inv-1")
    assert getattr(excinfo.value, "pre_admission_continuation_rejection", None) is None, case


def test_start_run_leaves_other_routes_rotated_descriptor_lost_reply_and_unattached_problem_untagged(tmp_path):
    problem = _cont_problem()
    req = {"prompt": "continue", "continueFrom": "run-pred", "access": "readonly", "mode": "ask"}

    # 1. Thread turn POST via _thread_id (POST /v2/threads/:id/turns) must NEVER tag.
    gw_thread, _ = _bound_continuation_gateway(tmp_path / "thread", lambda _r: httpx.Response(409, json=problem))
    with pytest.raises(cx.ClaudexorUnavailable) as exc_thread:
        gw_thread.start_run({**req, "_thread_id": "thr-1"}, idempotency_key="inv-thr")
    assert getattr(exc_thread.value, "pre_admission_continuation_rejection", None) is None

    # 2. Other HTTP routes (GET /v2/runs/:id, POST /v2/runs/lookup) must NEVER tag.
    gw_other, _ = _bound_continuation_gateway(tmp_path / "other", lambda _r: httpx.Response(409, json=problem))
    for call in (lambda: gw_other.get_run("run-pred"), lambda: gw_other.lookup_run(req, idempotency_key="inv-1")):
        with pytest.raises(cx.ClaudexorUnavailable) as exc_other:
            call()
        assert getattr(exc_other.value, "pre_admission_continuation_rejection", None) is None

    # 3. Descriptor rotated/changed across POST /v2/runs must NEVER tag.
    holder = {}
    gw_rot, desc = _bound_continuation_gateway(
        tmp_path / "rotated",
        lambda _r: (holder["descriptor"].write_text('{"rotated": true}', encoding="utf-8"),
                    httpx.Response(409, json=problem))[1],
    )
    holder["descriptor"] = desc
    with pytest.raises(cx.ClaudexorUnavailable) as exc_rot:
        gw_rot.start_run(req, idempotency_key="inv-rot")
    assert getattr(exc_rot.value, "pre_admission_continuation_rejection", None) is None

    # 4. Lost response / transport error must NEVER tag.
    def drop(_request):
        raise httpx.ConnectError("connection dropped after POST")

    gw_drop, _ = _bound_continuation_gateway(tmp_path / "drop", drop)
    with pytest.raises(cx.ClaudexorUnavailable) as exc_drop:
        gw_drop.start_run(req, idempotency_key="inv-drop")
    assert getattr(exc_drop.value, "pre_admission_continuation_rejection", None) is None

    # 5. Unattached httpx.Response passed directly to _problem never raises RuntimeError or tags.
    bare = object.__new__(cx.ClaudexorGateway)
    unattached = bare._problem(httpx.Response(409, json=problem))
    assert isinstance(unattached, cx.ClaudexorUnavailable)
    assert unattached.code == "continuation_superseded" and unattached.status_code == 409
    assert getattr(unattached, "_response_route", "missing") is None
    assert getattr(unattached, "pre_admission_continuation_rejection", None) is None

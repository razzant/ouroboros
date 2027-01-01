"""The Claudexor status read: one fetch in flight per variant, each facet its own freshness.

Concurrent status requests share the read already in flight instead of fanning the
daemon out again, an owner wake reads anew, and every facet keeps its own last answered
value: a failed or unasked facet serves it again as stale, under its own observation
time and this read's error, while the facets that answered stay as read.
"""

from __future__ import annotations

import threading
import asyncio
import json
from concurrent.futures import Future

import httpx

import pytest

from ouroboros.gateway import claudexor_accounts as accounts


@pytest.fixture(autouse=True)
def _fresh_status_state(monkeypatch):
    monkeypatch.setattr(accounts, "_STATUS_IN_FLIGHT", {}, raising=False)
    monkeypatch.setattr(accounts, "_FACET_MEMORY", {}, raising=False)
    monkeypatch.setattr(accounts, "_ACCOUNTS_REVISION", 0)


def _payload(*, home="/home-a", reads=None, errors=None, harnesses=("codex",), accounts_value="a1",
             quota=("q1",)):
    reads = {"catalog": "ok", "accounts": "ok", "quota": "ok", **(reads or {})}
    body = {
        "daemon": {"state": "running"}, "config_dir": home, "reads": reads,
        "harnesses": [{"id": name} for name in harnesses] if reads["catalog"] == "ok" else [],
        "profiles": {"profiles": [accounts_value]} if reads["accounts"] == "ok" else {},
        "quota": [{"id": row} for row in quota] if reads["quota"] == "ok" else [],
        "quota_absences": [],
    }
    if errors:
        body["_facet_errors"] = dict(errors)
    return body


def test_concurrent_requests_share_one_read_and_get_their_own_copy(monkeypatch):
    entered, release, reads, waiting = threading.Event(), threading.Event(), [], []

    def reader(include_models):
        reads.append(include_models)
        entered.set()
        release.wait(10)
        return _payload()

    class CountingFuture(Future):
        def result(self, timeout=None):
            if not self.done():
                waiting.append(1)
            return super().result(timeout)

    monkeypatch.setattr(accounts, "_read_status_payload", reader)
    monkeypatch.setattr(accounts, "Future", CountingFuture)
    results = []
    first = threading.Thread(target=lambda: results.append(accounts._status_payload(False)))
    first.start()
    assert entered.wait(10)
    joiners = [threading.Thread(target=lambda: results.append(accounts._status_payload(False))) for _ in range(3)]
    for thread in joiners:
        thread.start()
    for _ in range(1000):
        if len(waiting) == 3:
            break
        threading.Event().wait(0.01)
    assert len(waiting) == 3, "every later request joined the read in flight"
    release.set()
    for thread in (first, *joiners):
        thread.join(10)
    assert reads == [False], "one daemon fan-out served four requests"
    assert len(results) == 4 and all(result == results[0] for result in results)
    assert len({id(result) for result in results}) == 4, "each caller owns its copy"
    assert accounts._STATUS_IN_FLIGHT == {}, "a finished read is never joined later"


def test_an_owner_wake_and_another_variant_read_anew(monkeypatch):
    entered, release, reads = threading.Event(), threading.Event(), []

    def reader(include_models):
        reads.append(include_models)
        if len(reads) == 1:
            entered.set()
            release.wait(10)
        return _payload()

    monkeypatch.setattr(accounts, "_read_status_payload", reader)
    background = threading.Thread(target=lambda: accounts._status_payload(False))
    background.start()
    assert entered.wait(10)
    accounts._status_payload(True)  # the models variant is its own read
    accounts._status_payload(False, join=False)  # an owner wake reads after its own start
    release.set()
    background.join(10)
    assert sorted(reads) == [False, False, True]


@pytest.mark.parametrize("include_models", [False, True], ids=["plain", "models"])
@pytest.mark.parametrize("readback_fails", [False, True], ids=["status-ok", "status-error"])
def test_a_get_after_restart_does_not_join_old_daemon_status(monkeypatch, tmp_path, include_models, readback_fails):
    from starlette.requests import Request

    from ouroboros import claudexor_daemon, claudexor_restart

    entered, release = threading.Event(), threading.Event()
    reads, tokens = [], []
    receipt = {"stop": "stopped", "serving": True, "error": None,
               "runs": {"status": "known", "total": 0, "ouroboros": 0, "other": 0}}
    old_ca = {"given": ["NODE_EXTRA_CA_CERTS"], "kept": []}
    new_ca = {"given": [], "kept": []}

    class ReleaseOnJoin(Future):
        def result(self, timeout=None):
            # On the broken implementation, let the accidental join deliver
            # the old value so the wire assertion fails without a timer.
            if not self.done():
                release.set()
            return super().result(timeout)

    def reader(models):
        reads.append(models)
        result = _payload(home=str(tmp_path))
        if len(reads) == 1:
            result["daemon"]["extra_ca"] = old_ca
            entered.set()
            assert release.wait(10)
        elif len(reads) == 2 and readback_fails:
            raise RuntimeError("replacement status unavailable")
        else:
            result["daemon"]["extra_ca"] = new_ca
        return result

    def restart(token):
        tokens.append(token)
        return receipt

    async def receive():
        return {"type": "http.request", "body": b'{"token":"test-preview"}', "more_body": False}

    def get():
        return accounts.api_claudexor_status(Request({"type": "http", "method": "GET",
            "path": "/api/claudexor/status", "headers": [],
            "query_string": b"include=models" if include_models else b""}))

    monkeypatch.setattr(claudexor_daemon, "owned_config_dir", lambda: tmp_path)
    monkeypatch.setattr(claudexor_restart, "restart_engine", restart)
    monkeypatch.setattr(accounts, "_read_status_payload", reader)
    monkeypatch.setattr(accounts, "Future", ReleaseOnJoin)

    async def exercise():
        old = asyncio.create_task(get())
        try:
            assert await asyncio.to_thread(entered.wait, 10)
            response = await accounts.api_claudexor_restart(Request({"type": "http", "method": "POST",
                "path": "/api/claudexor/restart", "headers": []}, receive))
            body = json.loads(response.body)
            assert response.status_code == 200 and body["restart"] == receipt
            if readback_fails:
                assert body["status"] == {"error": "RuntimeError: Claudexor status failed"}
            else:
                assert body["status"]["daemon"]["extra_ca"] == new_ca
            fresh = await get()
            assert fresh.status_code == 200 and json.loads(fresh.body)["daemon"]["extra_ca"] == new_ca
            assert not release.is_set(), "a post-restart GET finished without releasing the old read"
        finally:
            release.set()
            previous = await old
        assert previous.status_code == 200 and json.loads(previous.body)["daemon"]["extra_ca"] == old_ca
        assert reads == [include_models, False, include_models] and tokens == ["test-preview"]

    asyncio.run(exercise())


@pytest.mark.parametrize("verb,op,status", [
    ("GET", "snapshot", 404), ("DELETE", "cancel", 410), ("POST", "reconcile", 404),
])
def test_login_confirmation_status_does_not_join_a_pre_absence_read(monkeypatch, verb, op, status):
    from starlette.requests import Request
    from ouroboros.gateways import claudexor

    entered, release = threading.Event(), threading.Event()
    calls = []

    def reader(include_models):
        calls.append(include_models)
        if len(calls) == 1:
            before_login = _payload(accounts_value="before")
            entered.set()
            assert release.wait(5)
            return before_login
        return _payload(accounts_value="after")

    def get():
        return accounts.api_claudexor_status(Request({"type": "http", "method": "GET",
            "path": "/api/claudexor/status", "query_string": b"", "headers": []}))

    class MissingJobGateway:
        def __init__(self, _endpoint): pass
        def __enter__(self): return self
        def __exit__(self, *_args): pass
        def handshake(self): pass

        def setup_job_call(self, job_id, actual_op, **_kwargs):
            assert (job_id, actual_op) == ("setup-synthetic", op)
            raise claudexor.ClaudexorUnavailable("setup_job_not_found", "missing job", status_code=status)

    monkeypatch.setattr(accounts, "_read_status_payload", reader)
    monkeypatch.setattr(claudexor, "discover_daemon_at", lambda _path: None)
    monkeypatch.setattr(claudexor, "ClaudexorGateway", MissingJobGateway)

    async def concurrent_browser_reads():
        before = asyncio.create_task(get())
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            operation = (accounts.api_claudexor_login_job_reconcile if op == "reconcile"
                         else accounts.api_claudexor_login_job)
            problem = await operation(Request({"type": "http", "method": verb,
                "path_params": {"job_id": "setup-synthetic"}, "headers": []}))
            assert problem.status_code == status
            fresh = await asyncio.wait_for(get(), 3)
            assert fresh.status_code == 200
            body = json.loads(fresh.body)
            assert (body["reads"]["accounts"], body["profiles"]["profiles"]) == ("ok", ["after"])
            assert calls == [False, False]
        finally:
            release.set()
            await before
        assert json.loads(before.result().body)["reads"]["accounts"] == "not_read"

    asyncio.run(concurrent_browser_reads())


def test_a_failed_facet_serves_its_last_read_without_refreshing_its_time(monkeypatch):
    clock = iter(["2026-10-10T10:00:00Z", "2026-10-10T10:05:00Z", "2026-10-10T10:10:00Z"])
    monkeypatch.setattr("ouroboros.utils.utc_now_iso", lambda: next(clock))
    script = iter([
        _payload(harnesses=("codex",), accounts_value="a1", quota=("q1",)),
        _payload(reads={"accounts": "failed"}, errors={"accounts": "daemon_busy"}, harnesses=("codex", "claude")),
        _payload(reads={"accounts": "failed", "quota": "failed"},
                 errors={"accounts": "daemon_busy", "quota": "malformed_response"}),
    ])
    monkeypatch.setattr(accounts, "_read_status_payload", lambda include_models: next(script))

    first = accounts._status_payload(False)
    assert first["facets"]["accounts"] == {"observed_at": "2026-10-10T10:00:00Z", "stale": False, "error": None}
    second = accounts._status_payload(False)
    # The refused facet is not blanked: its last read returns, stale, at its own time.
    assert second["profiles"] == {"profiles": ["a1"]} and second["reads"]["accounts"] == "failed"
    assert second["facets"]["accounts"] == {"observed_at": "2026-10-10T10:00:00Z", "stale": True,
                                            "error": "daemon_busy"}
    # One facet's error leaves the others as read, fresh, at this read's time.
    assert [row["id"] for row in second["harnesses"]] == ["codex", "claude"]
    assert second["facets"]["catalog"] == {"observed_at": "2026-10-10T10:05:00Z", "stale": False, "error": None}
    assert second["daemon"]["state"] == "running" and "_facet_errors" not in second
    third = accounts._status_payload(False)
    assert third["facets"]["accounts"]["observed_at"] == "2026-10-10T10:00:00Z", "stale never refreshes its time"
    assert third["quota"] == [{"id": "q1"}] and third["facets"]["quota"] == {
        "observed_at": "2026-10-10T10:05:00Z", "stale": True, "error": "malformed_response"}


def test_the_catalog_facet_carries_the_time_the_engine_composed_it(monkeypatch, tmp_path):
    # The engine may answer from a recent composition (dated by generatedAt): through the real
    # read, the facet keeps that time instead of this read's, and falls back to the read time
    # when the engine's time has no zone or lies past what UTC can hold.
    from types import SimpleNamespace

    from ouroboros import claudexor_daemon as owned
    from ouroboros.gateways import claudexor as wire

    composed = iter(["2026-11-14T17:59:50.250Z", "2026-11-14T17:59:50.250Z", "2026-11-14T18:09:00",
                     "0001-01-01T00:00:00+14:00"])

    class Gateway:
        engine_version = "6.1.2"

        def __init__(self, _endpoint): pass
        def __enter__(self): return self
        def __exit__(self, *_args): return False
        def handshake(self, **_kw): return {}
        def operations(self): raise wire.ClaudexorUnavailable("internal", "catalog unreadable")
        def agent_capabilities(self): return {"harnesses": [], "generatedAt": next(composed)}
        def harnesses(self): return []
        def credential_profiles(self): return {"profiles": [], "accountPools": []}
        def quota_snapshots(self): return []

    monkeypatch.setattr(owned, "get_owned_daemon", lambda: SimpleNamespace(status_dict=lambda: {"state": "running"}))
    monkeypatch.setattr(owned, "owned_config_dir", lambda: tmp_path / "cfg")
    monkeypatch.setattr(wire, "discover_daemon_at", lambda _path: object())
    monkeypatch.setattr(wire, "ClaudexorGateway", Gateway)
    clock = {"now": ""}
    monkeypatch.setattr("ouroboros.utils.utc_now_iso", lambda: clock["now"])

    def read(now):
        clock["now"] = now
        return accounts._status_payload(False)

    first = read("2026-11-14T18:00:00+00:00")
    assert first["reads"]["catalog"] == "ok" and "_facet_observed" not in first
    assert first["facets"]["catalog"] == {"observed_at": "2026-11-14T17:59:50.250000+00:00", "stale": False,
                                          "error": None}
    assert first["reads"]["accounts"] == "ok"
    assert first["facets"]["accounts"]["observed_at"] == first["facets"]["quota"]["observed_at"] == (
        "2026-11-14T18:00:00+00:00"), "other facets: the read time"
    held = read("2026-11-14T18:05:00+00:00")  # the same composition, answered again five minutes later
    assert held["facets"]["catalog"]["observed_at"] == "2026-11-14T17:59:50.250000+00:00", "never stamped as new"
    assert read("2026-11-14T18:10:00+00:00")["facets"]["catalog"]["observed_at"] == "2026-11-14T18:10:00+00:00"
    assert read("2026-11-14T18:15:00+00:00")["facets"]["catalog"]["observed_at"] == "2026-11-14T18:15:00+00:00"


def test_a_facet_never_read_stays_empty_and_homes_never_share_memory(monkeypatch):
    script = iter([
        _payload(home="/home-a"),
        _payload(home="/home-b", reads={"accounts": "not_read"}, errors={"accounts": "daemon_unreachable"}),
    ])
    monkeypatch.setattr(accounts, "_read_status_payload", lambda include_models: next(script))
    accounts._status_payload(False)
    other_home = accounts._status_payload(False)
    assert other_home["profiles"] == {}, "another daemon home never inherits this one's accounts"
    assert other_home["facets"]["accounts"] == {"observed_at": None, "stale": False, "error": "daemon_unreachable"}


def test_the_catalog_is_remembered_per_variant_and_the_accounts_are_shared(monkeypatch):
    script = iter([
        _payload(harnesses=("codex",), accounts_value="a1"),  # a read without per-harness models
        _payload(reads={"catalog": "failed", "accounts": "failed"},
                 errors={"catalog": "daemon_busy", "accounts": "daemon_busy"}),  # the models variant
    ])
    monkeypatch.setattr(accounts, "_read_status_payload", lambda include_models: next(script))
    accounts._status_payload(False)
    with_models = accounts._status_payload(True)
    assert with_models["harnesses"] == [] and with_models["facets"]["catalog"] == {
        "observed_at": None, "stale": False, "error": "daemon_busy"}, "rows without models never stand in"
    assert with_models["profiles"] == {"profiles": ["a1"]} and with_models["facets"]["accounts"]["stale"] is True


def _named_payload(*, enabled=True, **kwargs):
    payload = _payload(**kwargs)
    payload["profiles"] = {"profiles": [{"profile": {
        "harness_id": "codex", "profile_id": "work", "enabled": enabled}}],
        "accountPools": [{"harness_id": "codex", "next_up": {"profileId": "work"}}],
        "routing_evidence": {"old": True}}
    payload["unified_accounts"] = True
    return payload


@pytest.mark.parametrize("deleted", [False, True])
def test_a_late_full_status_joiner_cannot_return_accounts_from_before_confirmation(monkeypatch, tmp_path, deleted):
    from ouroboros import claudexor_daemon as owned
    from ouroboros.gateways import claudexor as wire

    monkeypatch.setattr(owned, "owned_config_dir", lambda: tmp_path)
    entered, release, consumed, deliver = [threading.Event() for _ in range(4)]

    class DelayedConsumer(Future):
        def result(self, timeout=None):
            value = super().result(timeout)
            if threading.current_thread().name == "delayed-status-joiner":
                consumed.set()
                assert deliver.wait(10)
            return value

    def reader(_models):
        entered.set()
        assert release.wait(10)
        return _named_payload(home=str(tmp_path))

    class Gateway:
        def __init__(self, _endpoint): pass
        def __enter__(self): return self
        def __exit__(self, *_exc): pass
        def handshake(self): pass
        def update_credential_profile(self, *_args, **_kw): return {"ok": True}
        def delete_credential_profile(self, *_args): return {"removed": True}

    monkeypatch.setattr(wire, "discover_daemon_at", lambda _home: object())
    monkeypatch.setattr(wire, "ClaudexorGateway", Gateway)
    monkeypatch.setattr(accounts, "Future", DelayedConsumer)
    monkeypatch.setattr(accounts, "_read_status_payload", reader)
    answers = []
    owner = threading.Thread(target=lambda: accounts._status_payload(False))
    joiner = threading.Thread(name="delayed-status-joiner",
                              target=lambda: answers.append(accounts._status_payload(False)))
    owner.start()
    try:
        assert entered.wait(10)
        joiner.start()
        release.set()
        assert consumed.wait(10)
        if deleted:
            accounts._remove_credential_profile("codex", "work")
        else:
            accounts._update_credential_profile("codex", "work", False)
    finally:
        release.set()
        deliver.set()
        owner.join(10)
        if joiner.ident:
            joiner.join(10)
    answer = answers[0]
    assert answer["reads"]["accounts"] == "not_read"
    assert answer["unified_accounts"] is False
    assert not any(row["profile"]["enabled"] for row in answer["profiles"].get("profiles", []))
    assert "account_revision" not in answer and "accountRevision" not in answer


@pytest.mark.parametrize("result", ["ok", "failed", "not_read", "crossed"])
def test_setup_can_use_a_newer_success_from_the_same_account_revision(monkeypatch, result):
    from ouroboros.gateway import models, onboarding

    calls = []

    def reader(with_models):
        calls.append(with_models)
        if not with_models:
            return _payload(accounts_value="new")
        accounts._status_payload(False)  # Accounts finishes while setup is still reading the models
        if result == "crossed":
            accounts._advance_accounts_revision()
        return _payload(accounts_value="old", reads={"accounts": "ok" if result == "crossed" else result})

    monkeypatch.setattr(accounts, "_read_status_payload", reader)
    monkeypatch.setattr(models, "_subscription_model_catalog", lambda: {"items": [], "model_sources": []})
    snapshot = onboarding._read_harness_snapshot()
    if result == "ok":
        assert calls == [True, False] and snapshot["profiles"]["profiles"] == ["new"]
        assert snapshot["reads"]["accounts"] == "ok" and not snapshot["facets"]["accounts"]["stale"]
    else:
        assert onboarding.verified_harness_discoveries(snapshot)[1].code == "daemon_unavailable"


def test_an_older_full_variant_does_not_replace_newer_shared_facets(monkeypatch):
    entered, release = threading.Event(), threading.Event()

    def reader(models):
        if not models:
            entered.set()
            assert release.wait(10)
        payload = _named_payload(enabled=not models, quota=("new" if models else "old",))
        if not models:
            payload.update(resources=[{"obsolete": True}], availability_scope={"obsolete": True})
        return payload

    monkeypatch.setattr(accounts, "_read_status_payload", reader)
    answers = []
    old = threading.Thread(target=lambda: answers.append(accounts._status_payload(False)))
    old.start()
    try:
        assert entered.wait(10)
        newest = accounts._status_payload(True)
    finally:
        release.set()
        old.join(10)
    assert answers[0]["profiles"] == newest["profiles"]
    assert answers[0]["quota"] == [{"id": "new"}]
    assert answers[0]["reads"] == {"catalog": "ok", "accounts": "not_read", "quota": "not_read"}
    assert answers[0]["facets"]["quota"]["observed_at"] == newest["facets"]["quota"]["observed_at"]
    assert "resources" not in answers[0] and "availability_scope" not in answers[0]


def test_resources_keep_their_own_order_beside_a_quota_answer_that_never_observed_them():
    """An answered quota read whose operations catalog was unread could not negotiate resources: it
    observed none. It neither erases the last observed list nor outranks an older read's own one."""
    def read(sequence, row, state="ok", **extra):
        payload = _payload(quota=(row,), reads={"quota": state})
        payload.update(extra)
        return accounts._with_facet_memory(payload, read_sequence=sequence)

    blind, seen = {"resource_capabilities_read": "failed"}, {"resource_capabilities_read": "ok"}
    newer = read(3, "r3", **blind)
    assert newer["reads"]["quota"] == "ok" and "resources" not in newer, "a client keeps its own list"
    older = read(2, "r2", resources=[{"id": "two"}], availability_scope={"old": True}, **seen)
    assert (older["reads"]["quota"], older["quota"]) == ("not_read", [{"id": "r3"}]), "its rows are older"
    assert older["resources"] == [{"id": "two"}], "its own negotiated list is the newest one observed"
    assert "availability_scope" not in older, "the scope binds the rows it came with"
    assert read(1, "r1", resources=[{"id": "one"}], **seen)["resources"] == [{"id": "two"}], "an older list is not"
    # Beside rows it discards, the host leaves a list only when a read at least as new observed it.
    assert "resources" not in read(5, "r5", **blind)
    assert "resources" not in read(4, "r4", **blind), "evidence older than this read is not its own"
    # A failed read serves the remembered rows and list, stale, whatever their order.
    failed = read(6, "r6", state="failed")
    assert (failed["quota"], failed["resources"]) == ([{"id": "r5"}], [{"id": "two"}])
    assert failed["facets"]["quota"]["stale"] is True
    # A newer explicit list (an empty one too) or a negotiated absence replaces them.
    assert read(7, "r7", resources=[], **seen)["resources"] == []
    assert read(8, "r8", state="failed")["resources"] == []
    assert "resources" not in read(9, "r9", **seen)
    assert "resources" not in read(10, "r10", state="failed")


def test_full_facets_keep_their_individual_read_times(monkeypatch):
    monkeypatch.setattr("ouroboros.utils.utc_now_iso", lambda: "2026-11-13T19:00:30Z")
    payload = _payload()
    payload["_facet_observed_at"] = {
        "accounts": "2026-11-13T19:00:01Z", "quota": "2026-11-13T19:00:02Z",
        "catalog": "2026-11-13T19:00:29Z"}
    answer = accounts._with_facet_memory(payload)
    assert {facet: info["observed_at"] for facet, info in answer["facets"].items()} == {
        "accounts": "2026-11-13T19:00:01Z", "quota": "2026-11-13T19:00:02Z",
        "catalog": "2026-11-13T19:00:29Z"}
    assert "_facet_observed_at" not in answer


def test_manifest_policy_is_ordered_independently_from_retained_membership():
    first = _named_payload()
    first["profiles"]["login_capable_harnesses"] = ["codex", "other"]
    initial = accounts._with_facet_memory(first, read_sequence=1)
    failed = _payload(reads={"accounts": "failed"})
    failed["profiles"] = {"login_capable_harnesses": ["codex"]}
    current = accounts._with_facet_memory(failed, read_sequence=3)
    assert current["profiles"]["profiles"] == initial["profiles"]["profiles"]
    assert current["facets"]["accounts"]["observed_at"] == initial["facets"]["accounts"]["observed_at"]
    assert current["reads"]["accounts"] == "failed"
    assert current["profiles"]["login_capable_harnesses"] == ["codex"]
    # An older successful roster may fill membership, but cannot restore old policy.
    older = _named_payload(enabled=False)
    older["profiles"]["login_capable_harnesses"] = ["codex", "other"]
    answer = accounts._with_facet_memory(older, read_sequence=2)
    assert answer["profiles"]["login_capable_harnesses"] == ["codex"]
    assert answer["profiles"]["profiles"][0]["profile"]["enabled"] is False
    revision = accounts.account_read_revision()
    accounts._account_changed("codex", "work", False, home="/home-a")
    fenced = accounts.coherent_accounts(answer, revision)
    assert fenced["profiles"]["login_capable_harnesses"] == ["codex"]


def test_account_mutation_rpc_and_memory_confirmation_have_one_order(monkeypatch, tmp_path):
    from ouroboros import claudexor_daemon as owned
    from ouroboros.gateways import claudexor as wire

    monkeypatch.setattr(owned, "owned_config_dir", lambda: tmp_path)
    accounts._with_facet_memory(_named_payload(home=str(tmp_path)))
    entered, release, second_entered = [threading.Event() for _ in range(3)]
    engine = {"enabled": True}

    class Gateway:
        def __init__(self, _endpoint): pass
        def __enter__(self): return self
        def __exit__(self, *_exc): pass
        def handshake(self): pass
        def update_credential_profile(self, _harness, _profile, *, enabled):
            engine["enabled"] = enabled
            if not enabled:
                entered.set()
                assert release.wait(10)
            else:
                second_entered.set()

    monkeypatch.setattr(wire, "discover_daemon_at", lambda _home: object())
    monkeypatch.setattr(wire, "ClaudexorGateway", Gateway)
    first = threading.Thread(target=lambda: accounts._update_credential_profile("codex", "work", False))
    second = threading.Thread(target=lambda: accounts._update_credential_profile("codex", "work", True))
    first.start()
    try:
        assert entered.wait(10)
        second.start()
        # A second RPC may not overtake confirmation of the first mutation.
        assert not second_entered.wait(0.1)
    finally:
        release.set()
        first.join(10)
        if second.ident:
            second.join(10)
    held = accounts._FACET_MEMORY[(str(tmp_path), "accounts", False)]["value"]["profiles"]
    assert engine["enabled"] is True and held["profiles"][0]["profile"]["enabled"] is True
    assert held["accountPools"] == [] and "routing_evidence" not in held


@pytest.mark.parametrize("operation,view", [
    ("status", b""), ("status", b"view=quota"), ("wake", b""), ("restart", b"")])
def test_handler_fences_a_confirmation_while_resuming_the_thread_result(monkeypatch, tmp_path, operation, view):
    from starlette.requests import Request
    from ouroboros import claudexor_daemon as owned
    from ouroboros.gateway import claudexor_passive

    monkeypatch.setattr(owned, "owned_config_dir", lambda: tmp_path)
    from types import SimpleNamespace
    from ouroboros import claudexor_restart

    monkeypatch.setattr(owned, "get_owned_daemon", lambda: SimpleNamespace(clear_start_failure_latch=lambda **_: None))
    monkeypatch.setattr(owned, "ensure_owned_gateway", lambda: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(claudexor_restart, "restart_engine", lambda _token: {"outcome": "restarted"})
    monkeypatch.setattr(accounts, "_read_status_payload", lambda _models: _named_payload(home=str(tmp_path)))
    monkeypatch.setattr(claudexor_passive, "_PASSIVE_IN_FLIGHT", {})
    monkeypatch.setattr(claudexor_passive, "_read_quota_payload", lambda **_kw: _named_payload(home=str(tmp_path)))

    async def resumed_after_confirmation(function, *args):
        payload = function(*args)  # worker completed with pre-mutation accounts
        accounts._account_changed("codex", "work", False)
        return payload  # HTTP coroutine resumes after the other client's write

    monkeypatch.setattr(accounts.asyncio, "to_thread", resumed_after_confirmation)
    async def receive():
        return {"type": "http.request", "body": b'{"token":"test-preview"}', "more_body": False}

    handler = getattr(accounts, "api_claudexor_" + operation)
    response = asyncio.run(handler(Request({
        "type": "http", "method": "GET" if operation == "status" else "POST",
        "path": "/api/claudexor/" + operation, "query_string": view, "headers": []}, receive)))
    payload = json.loads(response.body)
    if operation == "restart":
        assert payload["restart"] == {"outcome": "restarted"}
        payload = payload["status"]
    assert response.status_code == 200 and payload["reads"]["accounts"] == "not_read"
    assert not any(row["profile"]["enabled"] for row in payload["profiles"].get("profiles", []))


@pytest.mark.parametrize("operation,view,crossed", [
    ("status", b"", False), ("status", b"view=quota", False), ("wake", b"", False), ("restart", b"", False),
    ("status", b"", True)])
def test_the_loop_fence_waits_for_held_facet_memory_only_after_a_crossed_write(
        monkeypatch, tmp_path, operation, view, crossed):
    # A models read commits its catalog holding _STATUS_LOCK; a large catalog's deep copy takes tens of ms.
    # The fence the event loop runs at arrival and at resume never waits for it. Only an answer crossed by
    # a confirmed write takes the lock, to read the held memory whole.
    from starlette.requests import Request

    from ouroboros import claudexor_daemon as owned

    monkeypatch.setattr(owned, "owned_config_dir", lambda: tmp_path)
    loop, order, copying, release = threading.current_thread(), [], threading.Event(), threading.Event()

    class WitnessLock:  # names each thread that found the lock held; a waiter lets the holder finish
        def __init__(self):
            self.lock, self.waiters = threading.Lock(), []

        def __enter__(self):
            if not self.lock.acquire(blocking=False):
                self.waiters.append(threading.current_thread())
                release.set()
                self.lock.acquire()

        def __exit__(self, *_exc):
            self.lock.release()

    class Catalog:  # per-harness models whose deep copy keeps the committing worker inside the lock
        def __deepcopy__(self, _memo):
            order.append("copying")
            copying.set()
            assert release.wait(10)
            order.append("copied")
            return {}

    def commit_models_read():
        read = _named_payload(home=str(tmp_path), enabled=not crossed)
        read["harnesses"] = [{"id": "codex", "models": Catalog()}]
        accounts._with_facet_memory(read, True, account_revision=accounts.account_read_revision())

    witness, worker = WitnessLock(), threading.Thread(target=commit_models_read)
    monkeypatch.setattr(accounts, "_STATUS_LOCK", witness)

    async def finished_read(_function, *_args):  # the worker's read is done: only the loop's fence remains
        if crossed:
            accounts._account_changed("codex", "work", False)  # another client's confirmed write
            worker.start()
            assert copying.wait(10)
        payload = _named_payload(home=str(tmp_path))
        if view != b"view=quota":
            payload["facets"] = {facet: {"observed_at": None, "stale": False, "error": None}
                                 for facet in accounts._FACET_FIELDS}
        return {"status": payload, "restart": {"outcome": "restarted"}} if operation == "restart" else payload

    monkeypatch.setattr(accounts.asyncio, "to_thread", finished_read)

    async def receive():
        return {"type": "http.request", "body": b'{"token":"test-preview"}', "more_body": False}

    if not crossed:
        worker.start()
        assert copying.wait(10)
    try:
        response = asyncio.run(getattr(accounts, "api_claudexor_" + operation)(Request({
            "type": "http", "method": "GET" if operation == "status" else "POST",
            "path": "/api/claudexor/" + operation, "query_string": view, "headers": []}, receive)))
        order.append("answered")
    finally:
        release.set()
        if worker.ident:
            worker.join(10)
    payload = json.loads(response.body)
    payload = payload["status"] if operation == "restart" else payload
    enabled = [row["profile"]["enabled"] for row in payload["profiles"].get("profiles", [])]
    assert response.status_code == 200
    if crossed:
        assert (witness.waiters, order) == ([loop], ["copying", "copied", "answered"]), "one coherent snapshot"
        assert payload["reads"]["accounts"] == "not_read" and payload["facets"]["accounts"]["stale"] is True
        assert enabled == [False]
    else:
        assert (witness.waiters, order) == ([], ["copying", "answered", "copied"]), "the loop never waited"
        assert payload["reads"]["accounts"] == "ok" and enabled == [True]


@pytest.mark.parametrize("transport,code", [
    (503, "daemon_busy"),
    (httpx.ReadTimeout, "daemon_busy"),
    (httpx.ConnectTimeout, "daemon_busy"),  # live process with a published address
    (httpx.ConnectError, "daemon_starting"),  # nothing listening yet: a startup to join
])
def test_a_live_daemon_that_accepts_and_stays_silent_is_not_answering(monkeypatch, tmp_path, transport, code):
    from ouroboros.gateways import claudexor as gateway_mod
    from tests.test_claudexor_startup_failure import _OOM_REACHED, _Stand

    stand = _Stand(monkeypatch, tmp_path, returncode=None, banner=_OOM_REACHED)
    descriptor = stand.config_dir / "daemon" / "control-api.json"  # it served: control was published
    descriptor.parent.mkdir(parents=True, exist_ok=True)
    descriptor.write_text('{"host": "127.0.0.1", "port": 45690, "tokenPath": "token"}', encoding="utf-8")

    handshakes = []

    class Silent:
        def __init__(self, _endpoint): pass
        def __enter__(self): return self
        def __exit__(self, *_exc): pass
        def handshake(self, *, timeout_sec=None):  # the real transport keeps the httpx class as the cause
            handshakes.append(timeout_sec)
            if transport == 503:
                raise gateway_mod.ClaudexorUnavailable("daemon_busy", "busy", status_code=503)
            raise gateway_mod.ClaudexorUnavailable("daemon_unreachable", "no answer") from transport("fixture")

    monkeypatch.setattr(gateway_mod, "ClaudexorGateway", Silent)
    monkeypatch.setattr(stand.manager, "_startup_pids", lambda: {4242})  # a daemon already in custody
    from ouroboros import claudexor_daemon as owned
    monkeypatch.setattr(owned, "get_owned_daemon", lambda: stand.manager)
    with pytest.raises(gateway_mod.ClaudexorUnavailable) as caught:
        owned.ensure_owned_gateway(admission_wait_sec=1, startup_wait_sec=1, model_wait=1.0)
    error = caught.value
    assert (error.code, error.status_code) == (code, 503)
    assert stand.manager._last_error.startswith(f"{code}: ")
    assert ("retry joins the same daemon" if code == "daemon_busy"
            else "retry joins the same startup") in str(error)
    if code == "daemon_busy":
        from ouroboros import model_concurrency

        assert len(handshakes) == 1  # return to the caller's Stop check and polling cadence
        notes = []
        with model_concurrency.slot_wait_notes(lambda elapsed, sent, said: notes.append(said)):
            model_concurrency.engine_wait_turn(0, None, error.code)
        assert "busy" in str(error) and "local Claudexor engine is busy" in notes[0]
        assert "starting" not in notes[0]
    assert stand.spawned == [], "a live daemon is joined, never respawned"


def test_a_discarded_account_answer_carries_no_failure_while_an_unasked_one_keeps_its_cause():
    # A roster that failed AND crossed a confirmed write is discarded: `not_read` with no failure
    # attached (the server log keeps it). An unasked facet keeps the error that kept it unasked.
    revision = accounts.account_read_revision()
    accounts._account_changed("codex", "work", False, home="/home-a")
    full = accounts._with_facet_memory(_payload(reads={"accounts": "failed"}, errors={"accounts": "roster_timeout"}),
                                       account_revision=revision)
    assert full["reads"]["accounts"] == "not_read"
    assert full["facets"]["accounts"]["error"] is None
    passive = {"view": "quota", "profiles": {}, "quota": [], "quota_absences": [], "unified_accounts": False,
               "reads": {"catalog": "not_read", "accounts": "failed", "quota": "ok"},
               "read_errors": {"accounts": {"code": "roster_timeout"}}, "timings_ms": {}}
    fenced = accounts.coherent_accounts(passive, revision)
    assert fenced["reads"]["accounts"] == "not_read" and "accounts" not in fenced["read_errors"]
    assert passive["read_errors"] == {"accounts": {"code": "roster_timeout"}}, "the reader's own record is unchanged"
    unasked = accounts._with_facet_memory(_payload(
        reads={"catalog": "not_read", "accounts": "not_read", "quota": "not_read"},
        errors={"catalog": "daemon_unreachable", "accounts": "daemon_unreachable", "quota": "daemon_unreachable"}))
    assert unasked["facets"]["accounts"]["error"] == "daemon_unreachable"

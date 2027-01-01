"""Rejoin a model request after an engine restart behind the same SSH session."""
from contextlib import nullcontext
import hashlib
import json
import time

import httpx
import pytest

from ouroboros import llm_claudexor as transport, remote_engines
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from ouroboros.model_wait import ModelWaitInterrupted
from ouroboros.transport_custody import physical_attempt_tracker
from tests import _remote_engine_stand as stand
from tests._native_model_testing import (
    MODEL, Gateway, live_wait as live_wait, main_call as main_call, result, round_attempts, setup as setup, substituted,
)
from tests._usage_store_testing import ledger_rows
from tests.test_llm_claudexor import engine_clock as engine_clock

pytest_plugins = ("tests._remote_engine_stand",)


@pytest.mark.parametrize("changed_store", [False, True])
def test_lost_create_finds_the_original_key_after_token_rotation(main_call, host, monkeypatch, changed_store):
    ctx, *_ = main_call
    model = MODEL.replace("::", "@vps::")
    monkeypatch.setenv("OUROBOROS_MODEL", model)
    host.confirm("main", "codex")
    create = "/v2/model-operations"
    lookup, operation = create + "/lookup", create + "/original"
    data = json.dumps(result(knowledge="exact", cash=0)).encode()
    ref = {"resourceId": "answer", "sha256": "sha256:" + hashlib.sha256(data).hexdigest(), "sizeBytes": len(data)}
    accepted = []

    def serve(server, path):
        if path == "/v2/operations":
            return server._reply(200, {"operations": [{"method": "POST", "path": lookup}]})
        if path == create:
            accepted.append(host.state["calls"][-1])
            monkeypatch.setattr(stand, "TOKEN", "rotated")
            (host.engine_home / "daemon" / "token").write_text(stand.TOKEN)
            if changed_store:
                host.state["store"] = "other"
            server.close_connection = True  # accepted, but the create reply never arrives
            return
        if path == lookup:
            return server._reply(200, {"id": "original"})
        if path == operation:
            return server._reply(200, {"id": "original", "state": "succeeded", "dispatch": {"state": "response_received"},
                                       "response": {"state": "ready", "ref": ref}})
        if path == operation + "/result":
            return server._bytes(data)
        if path == operation + "/ack":
            return server._reply(200, {"id": "original", "response": {"state": "acknowledged", "ref": ref}})
        return server._reply(404, {"code": "unexpected"})

    host.state["model_api"] = serve
    with round_attempts(ctx.drive_root):
        def send():
            return ctx.llm.chat([], model, model_role="main", timeout=10, caller_deadline_ts=time.time() + 25)

        if changed_store:
            with pytest.raises(transport.ClaudexorModelError) as caught:
                send()
            assert caught.value.problem["code"] == "remote_engine_changed" and caught.value.new_generation_forbidden
        else:
            answer, _ = send()
            assert answer["content"] == result()["message"]["content"]
    row, = ledger_rows(ctx.drive_root)
    assert row["state"] == ("unresolved" if changed_store else "settled")
    post, = accepted
    reads = [step for step in host.state["calls"] if step["path"].startswith(create)]
    assert [step["path"] for step in reads] == [create, lookup] + (
        [] if changed_store else [lookup, operation, operation + "/result", operation + "/ack"])
    assert post["key"] == row["attempt_id"]
    for step in reads:
        if step["path"] == lookup:
            assert {**step, "path": create} == post
    assert sum(step["master"] for step in host.ssh_calls()) == 1


@pytest.mark.parametrize("managed,refuse_again", [(False, None), (False, 401), (False, 403), (True, None)])
def test_status_reconnect_uses_the_callers_own_window(main_call, monkeypatch, managed, refuse_again):
    ctx, gateway, *_ = main_call
    replacement = Gateway()
    gateway.pending = True
    gateway.store_identity = replacement.store_identity = "original"
    gateway.engine_ref = replacement.engine_ref = {"kind": "remote", "store": "original", "connection": "vps"}
    opens, reads = [], []

    def refused(operation_id, **kw):
        reads.append(operation_id)
        raise ClaudexorUnavailable("forbidden", "old token", status_code=refuse_again or 403)

    def reopen(ref, *, timeout_sec, attach=True, renew_until=None):
        assert ref == gateway.engine_ref
        opens.append((timeout_sec, attach, renew_until))
        return replacement

    monkeypatch.setattr(remote_engines, "bound_gateway", reopen)
    monkeypatch.setattr(gateway, "get_model_operation", refused)
    if refuse_again:
        monkeypatch.setattr(replacement, "get_model_operation", refused)
    if managed:
        monkeypatch.setattr(transport, "caller_allowance", lambda: 330)
    with round_attempts(ctx.drive_root) if managed else nullcontext():
        assert (physical_attempt_tracker() is not None) is managed
        if refuse_again:
            with pytest.raises(transport.ClaudexorModelError) as caught:
                ctx.llm.chat([], MODEL, timeout=10)
            assert caught.value.code == "model_outcome_unknown" and caught.value.same_operation_recoverable
        else:
            assert ctx.llm.chat([], MODEL, timeout=10)[0]["content"] == result()["message"]["content"]
    (timeout, attach, end), = opens
    assert 0 < timeout <= 10 and attach is managed  # two handshakes, 315 + 10 fits in 330
    assert end is not None and end <= time.monotonic() + (330 if managed else 10)
    assert reads + replacement.reads == ["op-0", "op-0"]
    assert len(gateway.creates) == 1 and not replacement.creates and not replacement.lookups
    row, = ledger_rows(ctx.drive_root)
    assert row["state"] == ("unresolved" if refuse_again else "settled")


@pytest.mark.parametrize("second", ["connect", "descriptor", "after_success", "managed"])
def test_rejoin_attempt_belongs_to_one_outage(main_call, engine_clock, monkeypatch, second):
    ctx, gateway, *_ = main_call
    renewed, last = Gateway(), Gateway()
    gateway.pending = True
    opens = []
    for client in (gateway, renewed, last):
        client.store_identity = "original"
        client.engine_ref = {"kind": "remote", "store": "original", "connection": "vps"}

    def forbidden(operation_id, **kwargs):
        gateway.reads.append(operation_id)
        raise ClaudexorUnavailable("forbidden", "old token", status_code=403)

    def reconnect(ref, **kwargs):
        opens.append(ref)
        assert len(opens) <= 2
        return renewed if len(opens) == 1 else last

    def control():
        if second == "descriptor" and gateway.closed:
            renewed.store_identity = ""  # stale between handshake and the next read

    def read(operation_id, **kwargs):
        renewed.read_error = bool(renewed.reads) or second != "after_success"
        renewed.pending = True
        return Gateway.get_model_operation(renewed, operation_id, **kwargs)

    monkeypatch.setattr(gateway, "get_model_operation", forbidden)
    monkeypatch.setattr(renewed, "get_model_operation", read)
    monkeypatch.setattr(remote_engines, "bound_gateway", reconnect)
    with round_attempts(ctx.drive_root) if second == "managed" else nullcontext():
        assert ctx.llm.chat([], MODEL, timeout=10, model_poll_control=control)[0]["content"] == result()["message"]["content"]
    assert last.reads == ["op-0"] and len(opens) == 2
    assert len(gateway.creates) == 1 and not renewed.creates and not last.creates
    assert gateway.reads == ["op-0"]
    assert renewed.reads == ["op-0"] * {"connect": 1, "descriptor": 0, "after_success": 2, "managed": 1}[second]
    row, = ledger_rows(ctx.drive_root)
    assert row["state"] == "settled"


@pytest.mark.parametrize("failure", ["connect", "closed", "reset", "token"])
def test_failed_reconnect_can_still_collect_the_accepted_answer(setup, engine_clock, monkeypatch, failure):
    root, gateway, client = setup
    gateway.pending = True
    other = Gateway()
    gateway.store_identity = other.store_identity = "original"
    gateway.engine_ref = other.engine_ref = {"kind": "remote", "connection": "vps", "store": "original"}
    opens = []

    def unavailable(operation_id, **kwargs):
        gateway.reads.append(operation_id)
        if failure == "token":
            raise ClaudexorUnavailable("unauthorized", "old token", status_code=401)
        # The old SSH forward still accepts every connection but gets no reply on the old port.
        cause = {"connect": httpx.ConnectTimeout, "closed": httpx.RemoteProtocolError, "reset": httpx.ReadError}
        raise ClaudexorUnavailable("daemon_unreachable", "no reply") from cause[failure]("disconnected")

    def reconnect(ref, *, timeout_sec, attach, renew_until):
        assert ref == gateway.engine_ref and not attach
        opens.append((engine_clock.now, timeout_sec, renew_until))
        if len(opens) == 1:
            raise ClaudexorUnavailable("daemon_unreachable", "offline") from httpx.ConnectError("not back yet")
        return other

    monkeypatch.setattr("ouroboros.claudexor_model_recovery.time", engine_clock)
    monkeypatch.setattr(gateway, "get_model_operation", unavailable)
    monkeypatch.setattr(remote_engines, "bound_gateway", reconnect)
    assert client.chat([], MODEL, timeout=3)[0]["content"] == result()["message"]["content"]
    (first, window, end), (later, left, deadline) = opens
    assert first < later < end == deadline == first + 3 and left == end - later < window
    assert gateway.reads == ["op-0", "op-0"] and other.reads == ["op-0"]
    row, = ledger_rows(root)
    assert row["state"] == "settled" and gateway.creates == [row["attempt_id"]] and not other.creates


@pytest.mark.parametrize("status,renew_later", [(401, False), (403, False), (403, True)])
def test_refused_handshake_waits_when_the_forward_was_not_renewed(setup, engine_clock, monkeypatch, status, renew_later):
    from ouroboros import remote_ssh

    root, gateway, client = setup
    gateway.pending, gateway.store_identity = True, "original"
    gateway.engine_ref = {"kind": "remote", "connection": "vps", "store": "original", "principal": "user",
                          "ssh_host": "host", "engine_home": "/engine"}
    probes, handshakes, renewals = [], [], []

    def read(operation_id, **kwargs):
        probes.append((operation_id, engine_clock.now))
        if len(probes) == 1 or renew_later:
            raise ClaudexorUnavailable("daemon_unreachable", "closed") from httpx.RemoteProtocolError("no reply")
        gateway.pending = False
        return gateway.detail(0)

    class Refused(Gateway):
        def __init__(self, facts):
            super().__init__()
            handshakes.append(facts["port"])

        def handshake(self, **kwargs):
            raise ClaudexorUnavailable("forbidden", "refused", status_code=status)

    def renew(row, facts, end):
        renewals.append(engine_clock.now)
        return None if len(renewals) == 1 else {"port": 2}

    monkeypatch.setattr(gateway, "get_model_operation", read)
    monkeypatch.setattr(remote_engines, "engine_connection", lambda *a, **kw: {**gateway.engine_ref, "remote_root": "/r"})
    monkeypatch.setattr(remote_engines, "tunnel", lambda *a, **kw: {"port": 1})
    monkeypatch.setattr(remote_engines, "RemoteEngineGateway", Refused)
    monkeypatch.setattr(remote_ssh, "renew_forward", renew)
    if renew_later:
        with pytest.raises(transport.ClaudexorModelError) as caught:
            client.chat([], MODEL, timeout=3)
        assert caught.value.problem["code"] == "forbidden" and caught.value.same_operation_recoverable
    else:
        expected = result()["message"]
        expected["nativeContinuation"]["route"][transport.CONTINUATION_ENGINE_KEY] = ["vps", "host", "/engine", "original", "user"]
        assert client.chat([], MODEL, timeout=3)[0] == expected
    assert probes == [("op-0", .25), ("op-0", .5)]
    assert handshakes == ([1, 1, 2] if renew_later else [1])
    assert renewals == ([.25, .5] if renew_later else [.25])
    row, = ledger_rows(root)
    assert gateway.creates == [row["attempt_id"]] and row["state"] == ("unresolved" if renew_later else "settled")


def test_recovery_only_handshake_keeps_the_new_store_without_its_capabilities(tmp_path):
    from ouroboros.gateways import claudexor_metadata as metadata
    from ouroboros.gateways.claudexor import ClaudexorGateway, DaemonEndpoint

    descriptor = tmp_path / "forward"
    descriptor.write_text("unchanged")
    endpoint = DaemonEndpoint("127.0.0.1", 1, "t", str(descriptor), metadata.descriptor_stamp(descriptor))
    with ClaudexorGateway(endpoint) as old, ClaudexorGateway(endpoint) as new:
        body = {"engine": {"version": "6.12.0", "sha": "build"}, "storeId": "B"}
        metadata.remember_handshake(old, {**body, "storeId": "A"})
        metadata.remember_handshake(new, body)
        assert old.store_identity == "" and new.store_identity == "B"
        metadata.remember_handshake(new, {**body, "servingMode": "recovery_only"})
        assert metadata.remembered_engine(new) is None
        assert old.store_identity == "" and new.store_identity == "B"


@pytest.mark.parametrize("change", ["remembered", "unseen", "same", "offline", "expired"])
def test_remote_replay_requires_fresh_store_proof(setup, engine_clock, monkeypatch, change):
    from ouroboros.gateways import claudexor_metadata as metadata
    from ouroboros.gateways.claudexor import ClaudexorGateway, DaemonEndpoint

    root, gateway, client = setup
    descriptor = root / "forward"
    descriptor.parent.mkdir(exist_ok=True)
    descriptor.write_text("unchanged")
    fresh = Gateway()
    gateway._endpoint = fresh._endpoint = DaemonEndpoint(
        "127.0.0.1", 1, "t", str(descriptor), metadata.descriptor_stamp(descriptor))
    gateway.engine_ref = fresh.engine_ref = {"kind": "remote", "connection": "vps", "store": "A"}
    monkeypatch.setattr(Gateway, "store_identity", ClaudexorGateway.store_identity, raising=False)
    metadata.remember_handshake(gateway, {"storeId": "A"})
    proofs = []

    def lose_reply(ref, *, idempotency_key, **kwargs):
        gateway.creates.append(idempotency_key)
        if change == "remembered":
            metadata.remember_handshake(fresh, {"storeId": "B"})
        raise ClaudexorUnavailable("daemon_unreachable", "lost create reply")

    def prove(ref, *, timeout_sec, attach, renew_until):
        assert not attach and 0 < timeout_sec <= 3 and ref == gateway.engine_ref
        proofs.append((engine_clock.now, timeout_sec, renew_until))
        if change == "offline" and len(proofs) == 1:
            raise ClaudexorUnavailable("remote_engine_offline", "no proof yet")
        if change == "expired":
            engine_clock.now += timeout_sec
        if change in ("remembered", "unseen"):
            metadata.remember_handshake(fresh, {"storeId": "B"})
            raise ClaudexorUnavailable("remote_engine_changed", "different store")
        metadata.remember_handshake(fresh, {"storeId": "A"})
        return fresh

    monkeypatch.setattr("ouroboros.claudexor_model_recovery.time", engine_clock)
    monkeypatch.setattr(gateway, "create_model_operation", lose_reply)
    monkeypatch.setattr(remote_engines, "bound_gateway", prove)
    if change in ("same", "offline"):
        assert client.chat([], MODEL, timeout=3)[0]["content"] == result()["message"]["content"]
        assert fresh.creates == gateway.creates and len(fresh.acks) == 1
    else:
        with pytest.raises(transport.ClaudexorModelError) as caught:
            client.chat([], MODEL, timeout=3)
        assert caught.value.same_operation_recoverable and caught.value.new_generation_forbidden
        if change != "expired":
            assert not gateway.store_identity and caught.value.problem["code"] == "remote_engine_changed"
        assert not (fresh.creates or fresh.reads or fresh.acks)
    row, = ledger_rows(root)
    assert gateway.creates == [row["attempt_id"]] and not gateway.acks
    assert row["state"] == ("settled" if fresh.creates else "unresolved")
    assert len(proofs) == (2 if change == "offline" else 1)
    assert gateway.lookups == ([] if change == "remembered" else gateway.creates * len(proofs))
    assert all(at + left == end == 3 for at, left, end in proofs)


def test_stale_descriptor_starts_the_nested_window_before_reopen(main_call, engine_clock, monkeypatch):
    ctx, gateway, *_ = main_call
    gateway.pending, gateway.store_identity = True, "original"
    gateway.engine_ref = {"kind": "remote", "store": "original", "connection": "vps"}
    renewed = Gateway()
    renewed.store_identity, renewed.engine_ref = gateway.store_identity, gateway.engine_ref
    bounds = []

    def control():
        if gateway.creates:
            gateway.store_identity = ""

    def reconnect(ref, *, timeout_sec, attach=True, renew_until=None):
        bounds.append((timeout_sec, attach, renew_until))
        engine_clock.now += 3
        return renewed

    def read(operation_id, *, timeout_sec):
        bounds.append(timeout_sec)
        return Gateway.get_model_operation(renewed, operation_id, timeout_sec=timeout_sec)

    monkeypatch.setattr("ouroboros.claudexor_model_recovery.time", engine_clock)
    monkeypatch.setattr(remote_engines, "bound_gateway", reconnect)
    monkeypatch.setattr(renewed, "get_model_operation", read)
    assert ctx.llm.chat([], MODEL, timeout=10, model_poll_control=control)[0]["content"] == result()["message"]["content"]
    assert bounds == [(10, False, engine_clock.now + 7), 7]
    assert len(gateway.creates) == 1 and renewed.reads == ["op-0"] and not renewed.creates


@pytest.mark.parametrize("remote", [True, False])
def test_stop_during_store_change_defers_cancel_to_the_original_store(main_call, monkeypatch, remote):
    from ouroboros.terminal_cost_reconciliation import reconcile_abandoned_usage

    ctx, gateway, *_ = main_call
    gateway.pending = True
    gateway.store_identity = "original"
    foreign, restored = Gateway(), Gateway()
    foreign.store_identity, restored.store_identity = "different", "original"
    restored.pending = True
    opens = []

    def reconnect(*args, **kwargs):
        opens.append(args)
        if len(opens) == 1:
            if remote:
                raise ClaudexorUnavailable("remote_engine_changed", "another store")
            return foreign
        return restored

    if remote:
        gateway.engine_ref = {"kind": "remote", "connection": "vps", "store": "original"}

        def forbidden(*args, **kwargs):
            raise ClaudexorUnavailable("unauthorized", "old token", status_code=401)

        monkeypatch.setattr(gateway, "get_model_operation", forbidden)
        monkeypatch.setattr(remote_engines, "bound_gateway", reconnect)
    else:
        gateway.read_error = True
        monkeypatch.setattr(transport, "read_owned_gateway", reconnect)
        monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", reconnect)
    with round_attempts(ctx.drive_root), pytest.raises(ModelWaitInterrupted) as caught:
        ctx.llm.chat([], MODEL, model_poll_control=lambda: "cancelled" if opens else None)
    assert caught.value.code == "model_operation_interrupted" and caught.value.previous_error.cancel_pending
    assert caught.value.control_reason == "cancelled" and caught.value.operation_id == "op-0"
    assert len(opens) == 1 and len(gateway.creates) == 1 and not gateway.cancels
    row, = ledger_rows(ctx.drive_root)
    assert row["state"] == "unresolved" and row["interruption_cause"] == "cancelled"
    assert row["physical_failure"]["cancel_pending"] is True
    reconcile_abandoned_usage(ctx.drive_root)
    reconcile_abandoned_usage(ctx.drive_root)
    assert restored.cancels == [("op-0", "host_cancelled")] and not restored.creates
    assert not (foreign.reads or foreign.creates or foreign.lookups or foreign.cancels or foreign.acks)


@pytest.mark.parametrize("remote", [True, False])
@pytest.mark.parametrize("mismatch", [False, True])
def test_one_shot_stop_during_ack_store_change_reaches_the_caller(setup, monkeypatch, remote, mismatch):
    root, gateway, client = setup
    gateway.store_identity = "original"
    if mismatch:
        gateway.results, gateway.dispatch = [substituted(), result()], ["response_received"] * 2
    if remote:
        gateway.engine_ref = {"kind": "remote", "connection": "vps", "store": "original"}
    download, check = gateway.get_model_result, transport.same_operation_store
    stop = []

    def rotate(*args, **kwargs):
        raw = download(*args, **kwargs)
        gateway.store_identity = "different"
        return raw

    def observe(client, store):
        same = check(client, store)
        if not same:
            stop.append("cancelled")  # Stop arrives during the final store check
        return same

    def forbidden(*args, **kwargs):
        pytest.fail("ACK must not reconnect after a store change")

    monkeypatch.setattr(gateway, "get_model_result", rotate)
    monkeypatch.setattr(transport, "same_operation_store", observe)
    monkeypatch.setattr(transport, "read_owned_gateway", forbidden)
    monkeypatch.setattr(remote_engines, "bound_gateway", forbidden)
    with pytest.raises(transport.ClaudexorModelError) as caught:
        client.chat([], MODEL, model_poll_control=lambda: stop.pop() if stop else None)
    assert caught.value.code == "model_operation_interrupted" and caught.value.control_reason == "cancelled"
    assert len(gateway.creates) == 1 and not (gateway.acks or gateway.cancels or stop)
    assert any(row["attempt_id"] == gateway.creates[0] and row["state"] == "settled" for row in ledger_rows(root))


@pytest.mark.parametrize("source,field,value", [
    ("create", "response", ["unexpected"]), ("lookup", "dispatch", "unexpected"), ("get", "response", []),
])
def test_malformed_spare_operation_stops_the_fallback_walk(main_call, monkeypatch, source, field, value):
    from ouroboros.observability import read_call_payload
    from tests._native_model_testing import A, B, C, SIBLING, THIRD, _BAD, _says, _scripted_round

    ctx, gateway, *_ = main_call
    create, lookup = gateway.create_model_operation, gateway.lookup_model_operation
    opens = []
    gateway.store_identity = "original"
    gateway.engine_ref = {"kind": "remote", "connection": "vps", "store": "original"}

    def accept(*args, **kwargs):
        if gateway.uploads[-1][0]["model"] != B:
            return create(*args, **kwargs)
        gateway.lose_create = source == "lookup"
        accepted = create(*args, **kwargs)
        return {"id": accepted["id"]} if source == "get" else {**accepted, field: value}

    def find(*args, **kwargs):
        if not opens:
            raise ClaudexorUnavailable("unauthorized", "old token", status_code=401)
        return {**lookup(*args, **kwargs), field: value}

    def reopen(ref, **kwargs):
        opens.append(ref)
        renewed = Gateway()
        renewed.store_identity, renewed.engine_ref = gateway.store_identity, ref
        renewed.lookup_model_operation = find
        return renewed

    monkeypatch.setattr(remote_engines, "bound_gateway", reopen)
    monkeypatch.setattr(gateway, "create_model_operation", accept)
    monkeypatch.setattr(gateway, "lookup_model_operation", find)
    monkeypatch.setattr(gateway, "get_model_operation", lambda operation, **kw: {"id": operation, "state": "succeeded", field: value})
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD], {A: [_BAD], B: [_says(B)], C: [_says(C)]})
    assert run.models == [A, B] and [payload["model"] for payload, _ in run.uploads] == [A, B]
    assert len(opens) == int(source == "lookup")
    pending = run.usage["_pending_transport_outcome"]
    assert pending["operation_id"] == "op-1" and pending["same_operation_recoverable"] and pending["new_generation_forbidden"]
    row, = [row for row in ledger_rows(ctx.drive_root) if row["state"] == "unresolved"]
    manifest, *_ = read_call_payload(ctx.drive_root, task_id=ctx.task_id, call_id=row["attempt_id"] + "_model_request")
    assert manifest["operation_id"] == "op-1" and row["attempt_id"] == gateway.creates[-1]


def test_tracked_lookup_keeps_its_key_through_repeated_unauthorized_reads_until_stop(main_call, engine_clock, monkeypatch):
    ctx, gateway, *_ = main_call
    gateway.lose_create = True
    gateway.store_identity = "original"
    gateway.engine_ref = {"kind": "remote", "connection": "vps", "store": "original"}
    opens, lookups = [], []

    def refuse(ref, *, idempotency_key, **kwargs):
        lookups.append(idempotency_key)
        raise ClaudexorUnavailable("forbidden", "old token", status_code=403)

    def reopen(ref, **kwargs):
        opens.append(ref)
        return gateway

    monkeypatch.setattr(gateway, "lookup_model_operation", refuse)
    monkeypatch.setattr(remote_engines, "bound_gateway", reopen)
    with round_attempts(ctx.drive_root), pytest.raises(ModelWaitInterrupted) as caught:
        ctx.llm.chat([], MODEL, timeout=1, model_poll_control=lambda: "cancelled" if len(opens) == 2 else None)
    assert caught.value.control_reason == "cancelled" and not caught.value.operation_id
    assert len(gateway.creates) == 1 and lookups == gateway.creates * 2 and not gateway.cancels


def test_unavailable_replacement_backs_off_until_deadline(setup, engine_clock, monkeypatch):
    root, gateway, client = setup
    gateway.pending, gateway.store_identity = True, "original"
    gateway.engine_ref = {"kind": "remote", "connection": "one", "store": "original"}
    attaches = []

    def offline(ref, *, attach, **kwargs):
        assert not attach
        attaches.append(engine_clock.now)
        raise ClaudexorUnavailable("remote_engine_offline", "no tunnel")

    def control():
        if gateway.creates:
            gateway.store_identity = ""

    monkeypatch.setattr(remote_engines, "bound_gateway", offline)
    with pytest.raises(transport.ClaudexorModelError) as caught:
        client.chat([], MODEL, caller_deadline_ts=engine_clock.end, model_poll_control=control)
    assert attaches[:4] == [.25, .5, 1, 2] and attaches == sorted(set(attaches)) and attaches[-1] < 10
    assert len(gateway.creates) == 1 and not gateway.reads and engine_clock.now == 10
    assert caught.value.control_reason == "deadline" and caught.value.cancel_pending
    assert caught.value.operation_id == "op-0" and ledger_rows(root)[0]["state"] == "unresolved"

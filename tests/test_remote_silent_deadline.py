"""Permission records for saved silence periods and a deferred owner press (no subprocess or sockets)."""

import json
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import config, remote_deadline as deadline, remote_identity, remote_session_policy
from ouroboros.gateways.claudexor import ClaudexorGateway, ClaudexorUnavailable
from tests.test_remote_session_control import Engine


REF = {"kind": "remote", "connection": "test", "ssh_host": "test.invalid", "engine_home": "/engine",
       "store": "store-1", "principal": "fixture-host/1000", "remote_root": "/test-copies"}
PATH = "/v2/runs/run/deadline"


class _Engine(Engine):
    def __init__(self):
        super().__init__(REF)
        self.tunnel = REF
        self.deadline_clock = deadline.ServerClock(offset=60, margin=5, grace=7)
        self.snapshot = {}
        self.before_get = self.before_patch = None
        self.after_read = lambda: self._once("before_get")
        self.during_patch = lambda: self._once("before_patch")

    def _once(self, attr):
        hook = getattr(self, attr)
        setattr(self, attr, None)
        if hook:
            hook()

    @property
    def snapshot(self):
        return self.deadlines["run"]

    @snapshot.setter
    def snapshot(self, value):
        self.deadlines["run"] = value

    @property
    def methods(self):
        return [method for method, _ in self.calls]

    @property
    def patches(self):
        return self.bodies


def _refuse(status, code, *, method="PATCH", observed_method=None, parsed=True):
    request = httpx.Request(observed_method or method, f"http://127.0.0.1{PATH}")
    problem = {"code": code, "message": "test engine reply"}
    response = httpx.Response(status, request=request, **({"json": problem} if parsed else {"text": "no problem body"}))

    def fail():
        raise ClaudexorGateway._problem(None, response, method)

    return fail


def _lost():
    raise ClaudexorUnavailable("daemon_unreachable", "test reply lost", status_code=0)


def _offline(_record):
    raise ClaudexorUnavailable("daemon_unreachable", "test engine offline", status_code=0)


@pytest.fixture
def world(tmp_path, monkeypatch):
    world = SimpleNamespace(now=1_800_000_000.0, period=7200, root=tmp_path, engine=_Engine())

    def configured(ref):
        assert ref == REF
        assert not deadline._LOCK.locked(), "read live Settings before taking the permission lock"
        return world.period

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(remote_identity, "installation_id", lambda: "test-installation")
    monkeypatch.setattr(deadline, "_panicked", lambda _root: False)
    monkeypatch.setattr(deadline, "time", SimpleNamespace(time=lambda: world.now))
    monkeypatch.setattr(remote_session_policy, "silent_period_sec", configured)
    return world


def _start(world, **kwargs):
    deadline.start_deadline(world.engine, {}, "i", root=world.root, **kwargs)


def _post(world, **origin):
    wire = deadline.note_posting(world.engine, "i", root=world.root)
    world.engine.snapshot = {**wire, "revision": 0, "state": "armed", "stopGraceSec": 7, **origin}
    deadline.note_started("i", {"runId": "run", "deadline": world.engine.snapshot},
                          root=world.root, clock=world.engine.deadline_clock)
    return wire


def _stored(world):
    return deadline.read("i", world.root)


def _press(world, until, *, gateway_for=None):
    return deadline.change_policy("i", deadline.POLICY_FINISH if until is not None else deadline.POLICY_STOP,
                                  finish_until=until, root=world.root, gateway_for=gateway_for or (lambda _: world.engine))


def _renew(world):
    return deadline.renew_due(world.root, gateway_for=lambda _: world.engine)["i"]


@pytest.mark.parametrize("posting_period,expected", [(14400, 7200), (3600, 3600), (900, 900)])
def test_saved_period_starts_at_posting_and_can_only_shrink_before_then(world, posting_period, expected):
    _start(world)
    assert _stored(world)["period_sec"] == 7200
    world.now += 600  # staging does not spend the sliding period
    world.period = posting_period
    assert deadline._epoch(_post(world)["at"]) == world.now + expected + 60 - 5 - 7
    view = deadline.view(_stored(world))
    assert (view["period_sec"], view["ends_at"], view["deadline_origin"]) == (expected, world.now + expected, "own")
    world.now += 400
    world.period = 900 if expected > 900 else 14400
    assert _renew(world) == "set"
    assert deadline._epoch(world.engine.patches[-1]["at"]) == world.now + expected + 60 - 5 - 7


def test_retry_only_narrows_absolute_bound_and_finish_keeps_the_pressed_time(world):
    now = world.now
    deadline.start_deadline(world.engine, {"maxSeconds": 3500}, "i", root=world.root, bound_at=now + 4000)
    assert _stored(world)["bound_at"] == now + 3500
    world.now += 100
    _start(world, bound_at=now + 1800)
    world.now += 100
    deadline.start_deadline(world.engine, {"maxSeconds": 4500}, "i", root=world.root, bound_at=now + 4100)
    assert _stored(world)["bound_at"] == now + 1800
    world.now += 200
    assert deadline._epoch(_post(world, successorOf="prior")["at"]) == now + 1800 + 60 - 5 - 7
    answer = _press(world, now + 7200)
    assert answer["outcome"] == "set"
    view = answer["view"]
    assert (view["policy"], view["finish_until"], view["ends_at"]) == (deadline.POLICY_FINISH, now + 7200, now + 1800)
    assert (view["bound_at"], view["deadline_origin"]) == (now + 1800, "successor")
    world.engine.snapshot.update(at=deadline._iso(now + 1820 + 60 - 7), revision=2)
    assert _renew(world) == "set", "clock-slack tolerance must not keep a deadline beyond the hard bound"
    assert deadline.view(_stored(world))["ends_at"] == now + 1800


@pytest.mark.parametrize("bounded", [True, False], ids=["hard-bound", "rolling-slack"])
def test_margin_change_only_shortens_the_engine_deadline_when_it_exceeds_a_hard_bound(world, bounded):
    bound = world.now + world.period
    _start(world, bound_at=bound if bounded else None)
    _post(world)
    original = world.engine.snapshot["at"]
    # A GET refreshes offset (+2s), margin (+4s), leaves grace as before. The unchanged wire instant
    # now promises a stop two seconds later; its centre plus grace still fits under the hard bound.
    world.engine.snapshot["serverNow"] = deadline._iso(world.now + 62 + 7)
    world.engine.before_get = lambda: setattr(world, "now", world.now + 14)
    assert _renew(world) == ("set" if bounded else "kept")
    assert len(world.engine.patches) == int(bounded)
    if bounded:
        assert world.engine.patches[0]["expectedRevision"] == 0
        assert deadline._epoch(world.engine.patches[0]["at"]) == deadline._epoch(original) - 2
    else:
        assert world.engine.snapshot["at"] == original
    assert deadline.view(_stored(world))["ends_at"] == bound + (0 if bounded else 2)


def test_a_large_finite_task_end_does_not_mask_the_tighter_wire_cap(world):
    deadline.start_deadline(world.engine, {"maxSeconds": 600}, "i", root=world.root, bound_at=1e308)
    bound = world.now + 600
    assert _stored(world)["bound_at"] == bound
    world.now += 100
    assert deadline._epoch(_post(world)["at"]) == bound + 60 - 5 - 7
    assert deadline.view(_stored(world))["ends_at"] == bound


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), True, "1800000500", -1e308])
def test_a_wire_cap_does_not_mask_an_invalid_or_unrepresentable_earlier_bound(world, invalid):
    with pytest.raises(ClaudexorUnavailable) as error:
        deadline.start_deadline(world.engine, {"maxSeconds": 600}, "i", root=world.root, bound_at=invalid)
    assert error.value.unsent and error.value.code == "remote_deadline_bound_invalid"
    assert _stored(world) is None and not world.engine.methods


def test_staging_cannot_give_time_back_to_an_expired_bound(world):
    _start(world, bound_at=world.now + 120)
    world.now += 108  # exactly the margin plus stop grace remains: the engine's deadline would already be due
    with pytest.raises(ClaudexorUnavailable) as error:
        _post(world)
    assert error.value.unsent and error.value.code == "remote_deadline_already_reached"
    assert not _stored(world).get("posted") and not world.engine.methods
    assert deadline.view(_stored(world))["ends_at"] is None


def test_a_slow_settings_read_leaves_no_start_when_the_absolute_bound_expires(world, monkeypatch):
    period = remote_session_policy.silent_period_sec

    def delayed_period(ref):
        world.now += 90
        return period(ref)

    monkeypatch.setattr(remote_session_policy, "silent_period_sec", delayed_period)
    with pytest.raises(ClaudexorUnavailable) as error:
        _start(world, bound_at=world.now + 90)
    assert error.value.unsent and error.value.code == "remote_deadline_already_reached"
    assert _stored(world) is None and not world.engine.methods


@pytest.mark.parametrize("disable_during_staging", [True, False], ids=["disabled-after-transfer", "still-enabled"])
def test_legacy_remote_start_readmits_after_staging(world, monkeypatch, disable_during_staging):
    from ouroboros import remote_engines
    from ouroboros.route_choice import live_route_scope
    from ouroboros.settings_integrity import task_settings_scope, task_settings_snapshot

    path = world.root / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    row = {"name": REF["connection"], "ssh_host": REF["ssh_host"], "engine_home": REF["engine_home"],
           "enabled": True, "trusted": True}
    settings = {remote_engines.ENGINE_CONNECTIONS_KEY: [row], remote_engines.TRUST_KEY: json.dumps({
        row["name"]: {"store": REF["store"], "principal": REF["principal"]}})}
    path.write_text(json.dumps(settings), encoding="utf-8")
    view = task_settings_snapshot(settings, {})

    gateway = object.__new__(remote_engines.RemoteEngineGateway)
    gateway.tunnel = gateway.engine_ref = dict(REF)
    gateway._store_identity, gateway.deadline_clock = REF["store"], world.engine.deadline_clock
    gateway.deadline_capable, gateway.deadline_boundary = True, "cgroup"
    effects, bodies = [], []
    monkeypatch.setattr(gateway, "serves", lambda *_: False)
    monkeypatch.setattr(gateway, "_record_phase", lambda key, phase, **_expected: effects.append(phase))

    def transfer():
        effects.append("transfer")
        if disable_during_staging:
            path.write_text(json.dumps({**settings, remote_engines.ENGINE_CONNECTIONS_KEY: [
                {**row, "enabled": False}]}), encoding="utf-8")
        assert remote_engines.engine_connection(row["name"])["enabled"]  # the scoped route still sees On
        return {"prompt": "staged", "access": "readonly"}

    def transport(request):
        effects.append("post")
        assert (request.method, request.url.path, request.headers["Idempotency-Key"]) == ("POST", "/v2/runs", "i")
        body = json.loads(request.content)
        bodies.append(body)
        return httpx.Response(200, json={"runId": "run", "deadline": {
            **body["deadline"], "revision": 0, "state": "armed", "stopGraceSec": 7}})

    with (task_settings_scope(view), live_route_scope(),
          httpx.Client(base_url="http://test.invalid", transport=httpx.MockTransport(transport)) as client):
        gateway._client = client
        if disable_during_staging:
            with pytest.raises(ClaudexorUnavailable) as refused:
                gateway.start_run({}, idempotency_key="i", prepared_transfer=transfer)
            assert refused.value.code == "remote_engine_disabled" and refused.value.unsent
        else:
            assert gateway.start_run({}, idempotency_key="i", prepared_transfer=transfer)["runId"] == "run"

    saved = _stored(world)
    if disable_during_staging:
        # The custody phase was recorded. Its final check refused the request before any POST.
        assert effects == ["staging", "transfer", "posting"] and not bodies
        assert saved["state"] == "terminal" and saved["ended"] == "remote_engine_disabled"
        assert not saved.get("posted") and not saved.get("run_id")
    else:
        assert effects == ["staging", "transfer", "posting", "post"]
        [body] = bodies
        assert body["prompt"] == "staged" and body["deadline"]["at"] == saved["requested_at"]
        assert saved["state"] == "confirmed" and saved["run_id"] == "run"


@pytest.mark.parametrize("when,why", [("staging", "disabled"), ("staging", "untrusted"), ("posting", "disabled")])
def test_claimed_remote_start_readmits_and_closes_only_a_proven_staging_slot(world, monkeypatch, when, why):
    from ouroboros import delegate_custody as custody, delegate_engine_claims as claims
    from ouroboros import delegate_invocation as inv, remote_engines, review_operation, store
    from ouroboros.remote_retirement import RUNLESS_DUTIES
    from ouroboros.route_choice import live_route_scope
    from ouroboros.settings_integrity import task_settings_scope, task_settings_snapshot

    path = world.root / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    row = {"name": REF["connection"], "ssh_host": REF["ssh_host"], "engine_home": REF["engine_home"],
           "enabled": True, "trusted": True}
    settings = {remote_engines.ENGINE_CONNECTIONS_KEY: [row], remote_engines.TRUST_KEY: json.dumps({
        row["name"]: {"store": REF["store"], "principal": REF["principal"]}})}
    path.write_text(json.dumps(settings), encoding="utf-8")
    view = task_settings_snapshot(settings, {})
    gateway = object.__new__(remote_engines.RemoteEngineGateway)
    gateway.tunnel, gateway.engine_ref = dict(REF), dict(REF)
    gateway._store_identity, gateway.deadline_clock = REF["store"], world.engine.deadline_clock
    gateway.deadline_capable, gateway.deadline_boundary = True, "cgroup"
    gateway.custody_root = world.root
    monkeypatch.setattr(gateway, "serves", lambda *_: False)
    sender = {"pid": 101, "birth": "test-sender"}
    monkeypatch.setattr(review_operation, "controller_identity", lambda: sender)

    def register():
        assert custody.emit(world.root, custody.START_REQUESTED, {"invocation_id": "i", "run_id": "",
            "task_id": "test-task", "root_task_id": "test-task", "request": {"prompt": "original"},
            "engine_ref": gateway.engine_ref, "daemon_store_id": REF["store"], inv.MODE: True, inv.CLAIM_SENDER: sender})

    def revoke():
        changed = ({remote_engines.ENGINE_CONNECTIONS_KEY: [{**row, "enabled": False}]} if why == "disabled"
                   else {remote_engines.TRUST_KEY: "{}"})
        path.write_text(json.dumps({**settings, **changed}), encoding="utf-8")
        assert remote_engines.engine_connection(row["name"])["trusted"]  # the scoped route still sees the old grant

    def transfer():
        [intent] = custody.pending_invocations(world.root)
        assert intent["remote_start_phase"] == "staging" and intent[inv.CLAIM] is None
        if when == "staging":
            revoke()
        # A revoked full start must not even request scope trust on the way out.
        return {"prompt": "staged", "access": "full" if why == "untrusted" else "readonly"}

    def posting(_body):
        if when == "posting":
            [pending] = custody.pending_invocations(world.root)
            assert pending["remote_start_phase"] == "posting"
            revoke()

    def transport(request):
        pytest.fail(f"The withdrawn recipient got a request: {request.method} {request.url.path}")

    with (task_settings_scope(view), live_route_scope(),
          httpx.Client(base_url="http://test.invalid", transport=httpx.MockTransport(transport)) as client):
        gateway._client = client
        start = claims.armed(world.root, "i", "test-task", gateway.start_run, first=True, required=True, register=register)
        with pytest.raises(ClaudexorUnavailable) as refused:
            start({}, idempotency_key="i", prepared_transfer=transfer, posting=posting)
    assert refused.value.code == f"remote_engine_{why}"
    saved = custody.invocation_record(world.root, "i")
    assert saved[inv.CLAIM] is None and not saved.get("run_id")
    with store.open_store(world.root, write=False) as txn:
        closed = txn.get_row("custody_refused", "i")
        duty = txn.get_row(RUNLESS_DUTIES, "i")
        opened = txn.get_row("custody_open", "invocation:i")
    if when == "staging":
        assert refused.value.engine_claim == "unsent" and saved["state"] == "failed_definite"
        assert opened is None
        assert closed["failure"]["reason"] == refused.value.code and closed["failure"][inv.CLAIM_RETURNED] is True
        assert duty["staged"] is True and duty["closure_event_id"] == closed["failure"]["event_id"]
        assert not _stored(world).get("posted")
    else:
        assert refused.value.engine_claim == "unknown" and saved["state"] == "pending"
        assert saved[inv.CLAIM_RETURNED] is True
        assert opened[inv.CLAIM] is None
        assert closed is None and duty is None and _stored(world)["posted"]


def test_old_run_without_a_period_never_reads_todays_settings(world):
    _start(world)
    _post(world)
    deadline._update("i", world.root, lambda row: row.pop("period_sec"))
    world.period = 14400
    assert _renew(world) == "set"
    assert deadline.view(_stored(world))["period_sec"] == 900
    assert deadline._epoch(world.engine.patches[-1]["at"]) == world.now + 900 + 60 - 5 - 7


def test_proven_first_deferred_patch_refusal_retires_the_press_and_resumes_normal_renewal(world):
    _start(world)
    _post(world)
    wanted = world.now + 14400
    assert _press(world, wanted, gateway_for=_offline)["outcome"] == "unreachable"
    world.engine.before_patch = _refuse(409, "run_deadline_frozen")
    assert _renew(world) == "run_deadline_frozen"
    record = _stored(world)
    assert record.get("asked") is None and record["policy"] == deadline.POLICY_STOP
    assert (record["change"]["state"], record["change"]["code"], record["change"]["finish_until"]) == (
        "not_applied", "run_deadline_frozen", wanted)
    world.now += 400
    assert _renew(world) == "set"
    assert deadline._epoch(world.engine.patches[-1]["at"]) == world.now + 7200 + 60 - 5 - 7
    assert _stored(world)["change"]["state"] == "not_applied"


@pytest.mark.parametrize("method,status,code,evidence", [
    ("GET", 409, "run_deadline_frozen", "parsed"), ("PATCH", 409, "run_deadline_frozen", "wrong_method"),
    ("PATCH", 409, "run_deadline_frozen", "unparsed"), ("PATCH", 409, "daemon_unreachable", "parsed"),
    ("PATCH", 401, "unauthorized", "parsed"), ("PATCH", 407, "proxy_auth", "parsed"),
    ("PATCH", 408, "request_timeout", "parsed"), ("PATCH", 429, "rate_limited", "parsed"),
    ("PATCH", 409, "run_deadline_revision_conflict", "parsed"), ("PATCH", 409, "run_deadline_closed", "parsed"),
    ("PATCH", 404, "run_deadline_absent", "parsed"),
    ("PATCH", 409, "run_deadline_expired", "parsed"), ("PATCH", 503, "run_deadline_record_unavailable", "parsed"),
])
def test_a_read_or_nonfinal_reply_never_retires_this_press(world, method, status, code, evidence):
    _start(world)
    _post(world)
    fail = _refuse(status, code, method=method, observed_method="GET" if evidence == "wrong_method" else None,
                   parsed=evidence != "unparsed")
    if method == "GET":
        world.engine.before_get = fail
    else:
        world.engine.before_patch = fail
    answer = _press(world, world.now + 14400)
    assert len(world.engine.patches) == int(method == "PATCH")
    assert answer["view"]["policy"] == deadline.POLICY_STOP
    record = _stored(world)
    if code in ("run_deadline_closed", "run_deadline_absent"):
        assert world.engine.methods == ["GET", "PATCH"]
        assert answer["outcome"] == record["state"] == "terminal" and "asked" not in record
        assert (answer["view"]["change"]["state"], answer["view"]["change"]["code"]) == ("unknown", "ended")
    else:
        assert record["change"]["state"] != "not_applied"
    if evidence != "parsed" or status == 408 or code == "daemon_unreachable":
        assert record.get("asked") and answer["view"]["ends_at"] is None


@pytest.mark.parametrize("retry", ["exact", "new_margin", "new_press"])
def test_refused_retry_preserves_an_older_unsettled_command(world, retry):
    _start(world)
    _post(world)
    wanted = world.now + 14400
    world.engine.before_patch = _lost
    assert _press(world, wanted)["outcome"] == "unconfirmed"
    earlier = _stored(world)["asked"]
    if retry == "new_press":
        _press(world, None, gateway_for=_offline)
    elif retry == "new_margin":
        world.engine.deadline_clock = deadline.ServerClock(offset=60, margin=6, grace=7)
    world.engine.before_patch = _refuse(409, "run_deadline_frozen")
    assert _renew(world) == "run_deadline_frozen"
    state = _stored(world)
    view = deadline.view(state)
    assert (state["asked"]["id"], view["ends_at"]) == (earlier["id"], None)
    assert state["change"]["state"] == ("not_applied" if retry == "new_press" else "unconfirmed")
    assert view["pending_change"] == ({"policy": deadline.POLICY_FINISH, "at": world.now,
                                       "finish_until": wanted, "state": "unconfirmed", "code": ""}
                                      if retry == "new_press" else None)
    assert (world.engine.patches[0] == world.engine.patches[1]) is (retry == "exact")
    world.engine.snapshot.update(at=earlier["at"], revision=1)  # the earlier command lands after all
    shrink = retry == "new_margin"
    clock = world.engine.deadline_clock
    assert clock.to_local(earlier["at"]) + clock.margin + clock.grace == wanted + int(shrink)
    before = len(world.engine.methods)
    assert _renew(world) == ("set" if shrink else "kept")
    assert world.engine.methods[before:] == (["GET", "PATCH"] if shrink else ["GET"])
    corrected = deadline._iso(wanted + clock.offset - clock.margin - clock.grace)
    assert world.engine.patches[2:] == ([{"at": corrected, "expectedRevision": 1}] if shrink else [])
    state = _stored(world)
    view = deadline.view(state)
    assert not state.get("asked") and view["pending_change"] is None
    assert (view["policy"], view["finish_until"], view["ends_at"]) == (deadline.POLICY_FINISH, wanted, wanted)
    assert (state["confirmed"]["revision"], state["confirmed"]["at"]) == (1 + int(shrink), corrected)


def test_deferred_finish_lands_but_failed_readback_has_no_renewal_refusal(world):
    _start(world)
    _post(world)
    wanted = world.now + 14400
    assert _press(world, wanted, gateway_for=_offline)["outcome"] == "unreachable"

    def fail_next_get():
        world.engine.before_get = _refuse(503, "daemon_busy", method="GET")

    lost = ClaudexorUnavailable("daemon_unreachable", "test reply lost", status_code=0)
    lost.lands = True
    world.engine.patch_error = lost
    world.engine.before_patch = fail_next_get
    assert _renew(world) == "daemon_busy"
    assert world.engine.methods == ["GET", "PATCH", "GET"]
    state = _stored(world)
    assert state["asked"]["press_id"] == state["press_id"] and state["change"]["state"] == "unconfirmed"
    assert world.engine.snapshot["revision"] == 1 and world.engine.snapshot["at"] == state["asked"]["at"]
    view = deadline.view(state)
    assert (view["policy"], view["ends_at"], view["refused_code"]) == (deadline.POLICY_STOP, None, "")
    assert _renew(world) == "kept" and world.engine.methods == ["GET", "PATCH", "GET", "GET"]
    view = deadline.view(_stored(world))
    assert (view["policy"], view["ends_at"], view["change"]) == (deadline.POLICY_FINISH, wanted, None)


@pytest.mark.parametrize("last_refused", [False, True], ids=["reply-lost", "patch-refused"])
def test_finish_stays_visible_through_repeated_keep_stop_presses_at_one_revision(world, last_refused):
    _start(world)
    _post(world)
    pressed, wanted = world.now, world.now + 14400
    world.engine.before_patch = _lost
    assert _press(world, wanted)["outcome"] == "unconfirmed"
    finish = world.engine.patches[-1]["at"]
    pending = {"policy": deadline.POLICY_FINISH, "finish_until": wanted, "at": pressed,
               "state": "unconfirmed", "code": ""}

    def nodes(value):
        if isinstance(value, dict):
            return 1 + sum(nodes(child) for child in value.values())
        if isinstance(value, list):
            return 1 + sum(nodes(child) for child in value)
        return 1

    evidence_sizes = []
    for index in range(8):  # advancing time makes these distinct PATCH bodies, all on the same CAS
        world.now += 1
        refused = last_refused and index == 7
        world.engine.before_patch = _refuse(409, "run_deadline_frozen") if refused else _lost
        before = len(world.engine.methods)
        answer = _press(world, None)
        assert answer["outcome"] == ("refused" if refused else "unconfirmed")
        record = _stored(world)
        evidence_sizes.append(nodes(record["asked"]))
        view = deadline.view(record)
        assert answer["view"] == view
        assert (view["policy"], view["ends_at"], view["pending_change"]) == (deadline.POLICY_STOP, None, pending)
        assert view["change"]["state"] == ("not_applied" if refused else "unconfirmed")
        assert world.engine.methods[before:] == (["GET", "PATCH"] if refused else ["GET", "PATCH", "GET"])
    assert len({body["at"] for body in world.engine.patches}) == 9
    assert {body["expectedRevision"] for body in world.engine.patches} == {0}
    # Four Keeps have already filled the prior, both policy witnesses and the range of displaced ends.
    assert max(evidence_sizes[4:]) <= evidence_sizes[3]

    world.engine.snapshot.update(at=finish, revision=1, state=deadline.CLOSED)
    before = len(world.engine.methods)
    assert _renew(world) == "terminal" and world.engine.methods[before:] == ["GET"]
    record = _stored(world)
    assert (record["policy"], record["finish_until"], record["confirmed"]["at"]) == (deadline.POLICY_FINISH, wanted, finish)
    assert "asked" not in record and deadline.view(record)["pending_change"] is None


@pytest.mark.parametrize("direct", [False, True], ids=["ambiguous-read", "own-patch-receipt"])
def test_compacted_choice_with_the_same_wire_end_cannot_own_a_read_back(world, direct):
    _start(world, bound_at=world.now + 7000)
    _post(world)
    for offset in (15000, 3100, 3200, 3300):
        world.engine.before_patch = _lost
        assert _press(world, world.now + offset)["outcome"] == "unconfirmed"
    if not direct:
        world.engine.before_patch = _lost
    latest = _press(world, None)
    first, last = world.engine.patches[0], world.engine.patches[-1]
    assert first == last  # both paths hit the hard cap, despite opposite permission policies
    if direct:
        assert latest["outcome"] == "set" and latest["view"]["change"] is None
        return
    assert latest["outcome"] == "unconfirmed"
    world.engine.snapshot.update(at=first["at"], revision=1, state=deadline.CLOSED)
    assert _renew(world) == "terminal"
    view = deadline.view(_stored(world))
    assert view["change"]["state"] == "unknown"
    assert (view["policy"], view["pending_change"], view["deadline_state"]) == (deadline.POLICY_STOP, None, deadline.CLOSED)


def test_a_definite_refusal_cannot_close_a_press_registered_while_it_was_in_flight(world):
    _start(world)
    _post(world)

    def later_press():
        assert _press(world, world.now + 10800, gateway_for=_offline)["outcome"] == "unreachable"
        _refuse(409, "run_deadline_frozen")()

    world.engine.before_patch = later_press
    assert _press(world, world.now + 14400)["outcome"] == "refused"
    state = _stored(world)
    assert state["change"]["state"] == "unconfirmed" and state["change"]["finish_until"] == world.now + 10800
    assert _renew(world) == "set"
    assert _stored(world)["finish_until"] == world.now + 10800


def test_a_compacted_inflight_press_does_not_read_its_failed_get_as_a_patch_refusal(world):
    _start(world)
    _post(world)
    wanted = world.now + 14400

    def overtaken():
        for offset in (3600, 4200, 4800):
            world.engine.before_patch = _lost
            assert _press(world, world.now + offset)["outcome"] == "unconfirmed"
        assert str(wanted) not in json.dumps(_stored(world)["asked"])  # just the older command's wire range remains
        world.engine.before_get = _refuse(409, "run_deadline_frozen", method="GET")

    world.engine.patch_error = ClaudexorUnavailable("daemon_unreachable", "test reply lost", status_code=0)
    world.engine.before_patch = overtaken
    first = _press(world, wanted)
    assert (first["outcome"], first["code"]) == ("unconfirmed", "run_deadline_frozen")
    assert first["view"]["change"]["finish_until"] == world.now + 4800 and len(world.engine.patches) == 4


@pytest.mark.parametrize("sent", [False, True], ids=["deferred-before-patch", "patch-outcome-unknown"])
def test_renewal_of_an_inherited_deadline_retires_only_a_proven_unsent_press(world, sent):
    _start(world)
    _post(world)
    wanted = world.now + 14400
    if sent:
        world.engine.before_patch = _lost
    _press(world, wanted, gateway_for=None if sent else _offline)
    world.engine.snapshot["inheritedFrom"] = "parent-run"
    assert _renew(world) == ("pending" if sent else "kept")
    state = _stored(world)
    assert state["deadline_origin"] == "inherited" and state["policy"] == deadline.POLICY_STOP
    assert len(world.engine.patches) == int(sent) and bool(state.get("asked")) is sent
    assert state["change"]["state"] == ("unconfirmed" if sent else "not_applied")
    if not sent:
        assert state["change"]["code"] == "inherited"


@pytest.mark.parametrize("old_revision", [None, True, -1, 0, "7", 1.5])
def test_later_confirmed_permission_has_a_higher_record_revision_even_on_the_same_clock(world, old_revision):
    _start(world)
    _post(world)
    old = _stored(world)
    if old_revision is None:
        old.pop("record_revision")
    else:
        old["record_revision"] = old_revision
    deadline._path("i", world.root).write_text(json.dumps(old), encoding="utf-8")
    assert deadline.view(_stored(world))["record_revision"] is None

    earlier = _press(world, world.now + 14400)["view"]
    stale = _stored(world)
    later = _press(world, None)["view"]
    assert earlier["policy"] == deadline.POLICY_FINISH and later["policy"] == deadline.POLICY_STOP
    assert earlier["change"] is later["change"] is None
    assert 0 < earlier["record_revision"] < later["record_revision"]
    assert deadline.view(_stored(world)) == later  # the same projection returned by the later GET

    deadline._save(stale, world.root)  # a late observer cannot reuse the revision of the record it read
    observed = deadline.view(_stored(world))
    assert observed["record_revision"] == later["record_revision"] + 1
    assert observed["policy"] == deadline.POLICY_STOP and observed["change"] is None


@pytest.mark.parametrize("sent", [False, True])
def test_elapsed_local_finish_proves_nonapplication_only_for_a_press_that_never_left(world, sent):
    _start(world)
    _post(world)
    wanted = world.now + 500
    if sent:
        world.engine.before_patch = _lost
    _press(world, wanted, gateway_for=None if sent else _offline)
    world.now += 501
    assert _renew(world) == "run_deadline_passed"
    state = _stored(world)
    assert len(world.engine.patches) == int(sent)
    assert state["change"]["state"] == ("unconfirmed" if sent else "not_applied")
    assert bool(state.get("asked")) is sent
    assert (deadline.view(state)["ends_at"] is None) is sent


def test_wait_for_the_record_lock_can_spend_the_remaining_time_before_patch(world, monkeypatch):
    _start(world)
    _post(world)
    claim = deadline._claim_ask
    wanted = world.now + 90

    def delayed_claim(*args, **kwargs):
        result = claim(*args, **kwargs)
        world.now += 90
        return result

    monkeypatch.setattr(deadline, "_claim_ask", delayed_claim)
    answer = _press(world, wanted)
    assert answer["outcome"] == "run_deadline_passed" and not world.engine.patches
    assert answer["view"]["change"]["state"] == "not_applied"
    assert _stored(world).get("asked") is None


def test_late_armed_get_cannot_overwrite_same_revision_enforcement_after_another_press(world):
    _start(world)
    _post(world)
    later = world.now + 10800
    stop_report = {"result": "unresolved", "reason": "the stop is in progress"}

    def other_window():
        world.engine.snapshot.update(state=deadline.ENFORCING, enforcement=stop_report)
        newest = _press(world, later)
        assert newest["outcome"] == deadline.ENFORCING
        assert newest["view"]["change"]["finish_until"] == later

    # Engine captures this GET while armed, then the other window has observed enforcement before it returns.
    world.engine.before_get = other_window
    first = _press(world, world.now + 14400)
    assert first["outcome"] == deadline.ENFORCING and world.engine.methods == ["GET", "GET"]
    assert _stored(world)["confirmed"]["revision"] == 0
    assert (first["view"]["deadline_state"], first["view"]["enforcement"]) == (deadline.ENFORCING, stop_report)
    assert first["view"]["change"]["finish_until"] == later


def test_same_revision_enforcement_observed_after_claim_prevents_patch(world, monkeypatch):
    _start(world)
    _post(world)
    claim = deadline._claim_ask

    def observe_after_claim(*args, **kwargs):
        assert claim(*args, **kwargs) == "" and _stored(world)["asked"]
        world.engine.snapshot["state"] = deadline.ENFORCING
        deadline.note_started("i", {"runId": "run", "deadline": world.engine.snapshot},
                              root=world.root, clock=world.engine.deadline_clock)
        return ""

    monkeypatch.setattr(deadline, "_claim_ask", observe_after_claim)
    answer = _press(world, world.now + 14400)
    assert answer["outcome"] == deadline.ENFORCING and world.engine.methods == ["GET"]
    assert answer["view"]["deadline_state"] == deadline.ENFORCING and not _stored(world).get("asked")


def test_recovery_read_cannot_regress_enforcement_at_the_same_engine_revision(world):
    _start(world)
    _post(world)
    stop_report = {"result": "unresolved", "reason": "the stop is in progress"}

    def renew_while_recovery_reads():
        world.engine.snapshot.update(state=deadline.ENFORCING, enforcement=stop_report)
        assert _renew(world) == deadline.ENFORCING

    world.engine.before_get = renew_while_recovery_reads  # recovery's reply was captured while armed
    assert deadline.bind_found("i", "run", gateway=world.engine, root=world.root) == "bound"
    view = deadline.view(_stored(world))
    assert (view["deadline_state"], view["enforcement"]) == (deadline.ENFORCING, stop_report)
    assert world.engine.methods == ["GET", "GET"]
    world.engine.snapshot.update(state=deadline.ARMED)  # ordinary renewals must also reject the stale state
    world.engine.snapshot.pop("enforcement")
    assert _renew(world) == deadline.ENFORCING and world.engine.methods == ["GET", "GET", "GET"]

    world.engine.snapshot.update(revision=1)
    assert deadline.bind_found("i", "run", gateway=world.engine, root=world.root) == "bound"
    record = _stored(world)
    assert (record["confirmed"]["revision"], record["deadline_state"], record.get("enforcement")) == (1, deadline.ARMED, None)
    assert world.engine.methods == ["GET"] * 4

    world.engine.snapshot.update(state=deadline.CLOSED, revision=0)
    assert deadline.bind_found("i", "run", gateway=world.engine, root=world.root) == "bound"
    record = _stored(world)
    assert (record["confirmed"]["revision"], record["deadline_state"], record.get("ended")) == (1, deadline.ARMED, None)
    assert deadline.maybe_running(record) and world.engine.methods == ["GET"] * 5


@pytest.mark.parametrize("recovered", [False, True], ids=["start-receipt", "recovered-read"])
@pytest.mark.parametrize("word,revision,expected", [
    (deadline.CLOSED, 1, "terminal"), (deadline.EXPIRED, 1, "terminal"),
    (deadline.ARMED, 1, "confirmed"), (deadline.EXPIRED, None, "unconfirmed"),
], ids=["closed", "expired", "elapsed-but-armed", "expired-without-revision"])
def test_binding_settles_a_whole_terminal_deadline(world, recovered, word, revision, expected):
    _start(world)
    wire = deadline.note_posting(world.engine, "i", root=world.root)
    world.engine.snapshot = {**wire, "revision": revision, "state": word}
    if word != deadline.CLOSED:
        world.now += world.period + 1  # elapsed time alone says nothing about the engine's stop
    if recovered:
        assert deadline.bind_found("i", "run", gateway=world.engine, root=world.root) == "bound"
    else:
        deadline.note_started("i", {"runId": "run", "deadline": world.engine.snapshot},
                              root=world.root, clock=world.engine.deadline_clock)
    record = _stored(world)
    terminal = expected == "terminal"
    assert (record["run_id"], record["state"], record.get("ended")) == ("run", expected, word if terminal else None)
    assert (record.get("confirmed") or {}).get("revision") == revision
    assert deadline.maybe_running(record) is not terminal
    assert bool(deadline.live_records(world.root)) is not terminal
    if terminal:
        assert deadline.renew_due(world.root, gateway_for=lambda _: world.engine) == {}
        assert deadline.panic_summary(world.root, rows=[record]) == []
    assert world.engine.methods == (["GET"] if recovered else [])


@pytest.mark.parametrize("matched", [True, False], ids=["exact-revision", "later-revision"])
def test_recovering_a_terminal_deadline_settles_the_retained_press_by_evidence(world, matched):
    _start(world)
    _post(world)
    world.engine.before_patch = _lost
    finish = world.now + 14400
    assert _press(world, finish)["outcome"] == "unconfirmed"
    asked = _stored(world)["asked"]
    world.engine.snapshot.update(state=deadline.CLOSED, at=asked["at"], revision=asked["revision"] + (1 if matched else 2))

    assert deadline.bind_found("i", "run", gateway=world.engine, root=world.root) == "bound"
    record = _stored(world)
    assert record["state"] == "terminal" and "asked" not in record
    if matched:
        assert record["policy"] == deadline.POLICY_FINISH and record["finish_until"] == finish and "change" not in record
    else:
        assert record["policy"] == deadline.POLICY_STOP and record["change"]["state"] == "unknown"
    assert world.engine.methods == ["GET", "PATCH", "GET", "GET"]


@pytest.mark.parametrize("race", ["before-claim", "renewal-before-claim", "after-patch", "lost-readback", "older-patch",
                                  "initial-closed", "initial-refused", "older-patch-closed"])
def test_terminal_observation_settles_only_the_press_whose_send_fate_it_knows(world, race):
    _start(world)
    _post(world)
    wanted = world.now + 14400

    def ended():
        deadline.note_run_end("run", {"state": "succeeded"}, engine_ref=REF, root=world.root)
        assert _stored(world)["state"] == "terminal"

    def patch_lost_at_end():
        ended()
        world.engine.snapshot.update(state=deadline.CLOSED, revision=2)  # read-back is beyond the attempted revision
        _lost()

    def patch_lost_before_terminal_read():
        world.engine.before_get = _refuse(404, "run_deadline_absent", method="GET")
        _lost()

    def renewal_observes_end():
        world.engine.snapshot["state"] = deadline.CLOSED
        assert _renew(world) == "terminal"
        world.engine.snapshot["state"] = deadline.ARMED  # the press's own GET still sees its older snapshot

    if race in ("older-patch", "older-patch-closed"):
        world.engine.before_patch = _lost
        assert _press(world, wanted - 3600)["outcome"] == "unconfirmed"
        assert _stored(world)["asked"]["press_id"] == _stored(world)["press_id"]
    world.engine.calls.clear()
    world.engine.patches.clear()
    if race == "after-patch":
        world.engine.before_patch = patch_lost_at_end
    elif race == "lost-readback":
        world.engine.before_patch = patch_lost_before_terminal_read
    elif race == "renewal-before-claim":
        world.engine.before_get = renewal_observes_end
    elif race in ("initial-closed", "older-patch-closed"):
        world.engine.snapshot["state"] = deadline.CLOSED
    elif race == "initial-refused":
        world.engine.before_get = _refuse(409, "run_deadline_closed", method="GET")
    else:
        world.engine.before_get = ended  # GET returns its older armed snapshot; claim sees the newer local terminal

    answer = _press(world, wanted)
    saw_patch = race in ("after-patch", "lost-readback")
    assert world.engine.methods == (["GET", "PATCH", "GET"] if saw_patch else
                                    ["GET", "GET"] if race == "renewal-before-claim" else ["GET"])
    assert answer["outcome"] == "terminal"
    record = _stored(world)
    assert "asked" not in record and record["policy"] == deadline.POLICY_STOP
    assert answer["view"] == deadline.view(record)
    change = answer["view"]["change"]
    assert (change["state"], change["code"]) == (("unknown", "ended") if saw_patch else ("not_applied", "terminal"))
    assert change["finish_until"] == wanted


def test_incomplete_terminal_read_keeps_the_effect_of_a_retried_press_unknown(world):
    _start(world)
    _post(world)

    def revision_moved():
        world.engine.snapshot.update(revision=2)
        _lost()

    def terminal_without_deadline():
        world.engine.snapshot = {"state": deadline.CLOSED}
        _lost()

    world.engine.before_patch = revision_moved
    first = _press(world, world.now + 14400)
    assert first["outcome"] == "moved" and first["view"]["change"]["code"] == "moved"
    world.engine.before_patch = terminal_without_deadline
    before = len(world.engine.methods)
    assert _renew(world) == "terminal" and world.engine.methods[before:] == ["GET", "PATCH", "GET"]
    record = _stored(world)
    assert record["confirmed"]["revision"] == 2 and "asked" not in record
    assert (record["change"]["state"], record["change"]["code"]) == ("unknown", "ended")

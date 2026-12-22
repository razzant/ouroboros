"""A remote helper stays controllable and truthfully said from its one start to its confirmed stop and its result
(``ouroboros.remote_deadline``, the listing in ``gateway/engine_connections``): an explicit change meets a Stop as a
renewal does; waiting, a confirmed change, a refusal and a lost answer each keep their own word and never promise an
end nobody confirmed; an unclear answer is settled by a read, never by time, one set at a time, and only its same
body is sent again; a Stop pressed meanwhile survives every other write, nothing is written without the folder's lock,
and Panic's marks never wait for another writer while a boot keeps its input until they land; the permission belongs
to the invocation, its engine and store, never to a bare run id or an unnamed store, which is shown, never renewed;
a run found after its start's answer was lost gets control with no second POST, a legacy review successor too; what
ended or was stopped is never lengthened; a long limit needs the owner's own choice and a finish time is never
outgrown; a group promises only what each of its sessions does, a session whose permission cannot be read included;
periodic work reads the live records, never the history; each run on a card is answered by the place its recorded run
names.

Pure state: an in-memory engine answers the deadline routes, every record and custody row lives in this test's
folders; no process, socket, SSH, engine or Panic is involved.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import remote_deadline as deadline
from ouroboros.gateways.claudexor import ClaudexorUnavailable

REF = {"kind": "remote", "connection": "vps", "ssh_host": "ops@build-box", "engine_home": "/srv/engine",
       "store": "store-1", "principal": "SHA256:test-host-key/1000", "remote_root": "/srv/copies"}
OTHER = {**REF, "store": "store-2"}  # the same connection proving another store: another engine


class Engine:
    """An engine's deadline routes kept in memory (run-deadline/1): ``GET``/``PATCH /v2/runs/:id/deadline`` only, so
    any start or other request a test did not expect fails loudly. ``patch_error`` is raised by the next PATCH (one
    whose ``lands`` is true changes the deadline first: its answer is what is lost); ``patch_reply`` ``(lands, body)``
    answers the next PATCH with that body; ``after_read`` runs once a read has answered and ``during_patch`` while a
    PATCH is on its way, as a Stop pressed meanwhile would; a PATCH another set overtook meanwhile lands nothing and is
    refused (409), as the engine's CAS refuses it."""

    stages_workspace = True

    def __init__(self, ref=REF, *, boundary="cgroup"):
        self.engine_ref = dict(ref)
        self.deadline_capable, self.deadline_boundary = True, boundary
        self.deadline_clock = deadline.ServerClock(0.0, deadline.SAFETY_SEC, 5.0)
        self.deadlines, self.calls, self.bodies = {}, [], []
        self.patch_error = self.patch_reply = self.after_read = self.during_patch = None
        self.closed = False

    def hold(self, run_id, at, *, revision=0, state="armed", **extra):
        self.deadlines[run_id] = {"at": deadline._iso(at), "revision": revision, "state": state, "stopGraceSec": 5,
                                  **extra}

    def _request(self, method, path, json_body=None, **_kwargs):
        self.calls.append((method, path))
        assert path.startswith("/v2/runs/") and path.endswith("/deadline"), f"unexpected request {method} {path}"
        held = self.deadlines[path.split("/")[3]]
        if method == "GET":
            answer = dict(held)
            if self.after_read is not None:
                self.after_read()
            return answer
        assert method == "PATCH" and json_body["expectedRevision"] == held["revision"]
        self.bodies.append(dict(json_body))
        (error, self.patch_error), (reply, self.patch_reply) = (self.patch_error, None), (self.patch_reply, None)
        if self.during_patch is not None:
            self.during_patch()
        moved = held["revision"] != json_body["expectedRevision"]  # another set landed meanwhile: the CAS refuses
        if not moved and ((error is None and (reply is None or reply[0])) or getattr(error, "lands", False)):
            held.update(at=json_body["at"], revision=held["revision"] + 1)
        if error is not None:
            raise error
        if moved:
            raise ClaudexorUnavailable("run_deadline_revision_conflict", "Another set landed first.", status_code=409)
        return dict(held) if reply is None else reply[1]

    def sets(self):
        return [call for call in self.calls if call[0] == "PATCH"]

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def _own_records(tmp_path, monkeypatch):
    from ouroboros import config

    folder = tmp_path / "permissions"
    monkeypatch.setattr(deadline, "_dir", lambda root=None: folder)
    monkeypatch.setattr(deadline, "_panicked", lambda root=None: (tmp_path / "panic_stop.flag").exists())
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")  # a custody lookup reads this test's folder only
    return folder


def _record(invocation="inv-1", run_id="run-1", *, now=None, ref=REF, **extra):
    """A started session's permission as ``start_deadline`` and ``note_started`` leave it: policy stop, a confirmed
    end one period from ``now``, its engine declaring the cgroup boundary."""
    now = time.time() if now is None else now
    record = {"invocation_id": invocation, "run_id": run_id, "connection": ref["connection"], "engine_ref": dict(ref),
              "installation_id": "inst-test", "policy": deadline.POLICY_STOP, "finish_until": None,
              "period_sec": deadline.PERIOD_SEC, "bound_at": now + 7200, "grace": 5.0, "state": "confirmed",
              "boundary": "cgroup", "deadline_state": "armed", "deadline_origin": "own", "posted": now,
              "confirmed": {"at": deadline._iso(now + 600), "local": now + 600, "revision": 0, "read": now,
                            "margin": deadline.SAFETY_SEC, "grace": 5.0}, **extra}
    deadline._write(record)
    return record


def _lost(cause):
    error = ClaudexorUnavailable("daemon_unreachable", "Claudexor control PATCH /v2/runs/... failed", status_code=0)
    error.__cause__ = cause
    return error


def _held_at(engine, run_id="run-1"):
    return deadline._epoch(engine.deadlines[run_id]["at"])


def test_an_explicit_change_meets_a_stop_as_a_renewal_does(tmp_path):
    engine = Engine()
    engine.hold("run-1", time.time() + 600)
    _record()
    until = time.time() + 3000
    # A Stop pressed while the change's read was out: the change sends nothing, says why, shows the confirmed policy.
    engine.after_read = lambda: deadline.note_stop_requested("run-1", engine_ref=REF)
    answer = deadline.change_policy("inv-1", deadline.POLICY_FINISH, finish_until=until, gateway_for=lambda _r: engine)
    assert answer["outcome"] == "stopping" and not engine.sets(), "nothing lengthens a session whose Stop was asked"
    assert answer["view"]["policy"] == deadline.POLICY_STOP
    assert (answer["view"]["change"]["state"], answer["view"]["change"]["code"]) == ("not_applied", "stopping")
    # Asked again after the Stop: refused before anything is sent.
    engine.after_read = None
    reads = len(engine.calls)
    with pytest.raises(ValueError, match="stop was asked"):
        deadline.change_policy("inv-1", deadline.POLICY_FINISH, finish_until=until, gateway_for=lambda _r: engine)
    assert len(engine.calls) == reads
    assert deadline.renew_due(gateway_for=lambda _r: engine) == {}, "nor does a renewal"


def test_a_stop_while_a_set_is_on_its_way_lets_that_set_stand_and_nothing_new_leaves(tmp_path):
    engine = Engine()
    engine.hold("run-1", time.time() + 600)
    _record()
    engine.during_patch = lambda: deadline.note_stop_requested("run-1", engine_ref=REF)
    assert deadline.renew_due(gateway_for=lambda _r: engine) == {"inv-1": "set"}, "asked before the Stop, it landed"
    record = deadline.read("inv-1")
    assert record["stop_requested"] and "asked" not in record, "the Stop survives the set's own save"
    engine.during_patch = None
    assert deadline.renew_due(gateway_for=lambda _r: engine) == {}
    with pytest.raises(ValueError, match="stop was asked"):
        deadline.change_policy("inv-1", deadline.POLICY_STOP, gateway_for=lambda _r: engine)
    assert len(engine.sets()) == 1, "no set leaves after the Stop"


def test_what_ended_or_owes_a_stop_is_never_lengthened(tmp_path):
    engine = Engine()
    engine.hold("run-1", time.time() + 600)
    record = _record(state="terminal", ended="cancelled")
    with pytest.raises(ValueError, match="ended there"):
        deadline.change_policy("inv-1", deadline.POLICY_STOP, gateway_for=lambda _r: engine)
    assert deadline.apply(engine, record, explicit=True, policy=(deadline.POLICY_STOP, None)) == "terminal"
    assert engine.calls == [], "an ended session is not even read"
    _record("inv-2", "run-2", owed_stop=True)
    engine.hold("run-2", time.time() + 600)
    with pytest.raises(ValueError, match="stop was asked"):
        deadline.change_policy("inv-2", deadline.POLICY_STOP, gateway_for=lambda _r: engine)
    with pytest.raises(ValueError, match="still to come"):  # a finish time already past is no choice to send
        deadline.change_policy("inv-1", deadline.POLICY_FINISH, finish_until=time.time() - 1, gateway_for=lambda _r: engine)
    (tmp_path / "panic_stop.flag").write_text("panic")
    _record("inv-3", "run-3")
    with pytest.raises(ValueError, match="stop was asked"):
        deadline.change_policy("inv-3", deadline.POLICY_STOP, gateway_for=lambda _r: engine)
    assert engine.calls == []


def test_a_lost_answer_is_settled_by_one_read_and_claims_no_end_while_it_may_land(tmp_path):
    engine = Engine()
    engine.hold("run-1", time.time() + 600)
    _record()
    lost = _lost(httpx.ReadTimeout("no answer"))
    lost.lands = True  # the engine took it; only its answer was lost
    engine.patch_error = lost
    until = time.time() + 3000
    answer = deadline.change_policy("inv-1", deadline.POLICY_FINISH, finish_until=until, gateway_for=lambda _r: engine)
    assert answer["outcome"] == "set" and len(engine.sets()) == 1, "one read found it landed; nothing was sent again"
    view = answer["view"]
    assert view["policy"] == deadline.POLICY_FINISH and view["change"] is None
    assert view["ends_at"] is not None and abs(view["ends_at"] - until) < 10
    # Lost and not landed (yet): sent, not confirmed, no end claimed, never sent twice.
    _record("inv-2", "run-2")
    engine.hold("run-2", time.time() + 600)
    engine.patch_error = _lost(httpx.ReadTimeout("no answer"))
    answer = deadline.change_policy("inv-2", deadline.POLICY_FINISH, finish_until=until, gateway_for=lambda _r: engine)
    assert answer["outcome"] == "unconfirmed" and len(engine.sets()) == 2
    assert answer["view"]["policy"] == deadline.POLICY_STOP, "never shown applied before its engine confirmed it"
    assert answer["view"]["ends_at"] is None, "the end it may have moved is not promised"
    assert answer["view"]["change"]["state"] == "unconfirmed" and answer["view"]["change"]["finish_until"] == until
    [summary] = [line for line in deadline.panic_summary() if line["computer"] == "vps"]
    assert (summary["latest_end"], summary["ends_unknown"]) == (None, 1)
    # It lands late: the next read settles it, and the owner's choice is the session's.
    asked = deadline.read("inv-2")["asked"]
    engine.deadlines["run-2"].update(at=asked["at"], revision=asked["revision"] + 1)
    assert deadline.renew_due(gateway_for=lambda _r: engine)["inv-2"] == "kept"
    view = deadline.view(deadline.read("inv-2"))
    assert view["policy"] == deadline.POLICY_FINISH and view["change"] is None and view["ends_at"] is not None


def test_a_success_without_its_receipt_or_an_unclear_failure_is_read_once_and_never_sent_again(tmp_path):
    engine = Engine()
    for n in range(1, 5):
        engine.hold(f"run-{n}", time.time() + 600)
        _record(f"inv-{n}", f"run-{n}")
    until = time.time() + 3000

    def press(invocation):
        return deadline.change_policy(invocation, deadline.POLICY_FINISH, finish_until=until,
                                      gateway_for=lambda _r: engine)

    engine.patch_reply = (True, {})  # an empty 200: it proves nothing, the read finds it landed
    assert press("inv-1")["outcome"] == "set"
    engine.patch_reply = (False, {"at": deadline._iso(until), "revision": 7, "state": "armed"})  # incoherent
    answer = press("inv-2")
    assert answer["outcome"] == "unconfirmed" and answer["view"]["ends_at"] is None
    assert deadline.read("inv-2")["asked"], "it stays asked until a read settles it"
    gateway_fault = ClaudexorUnavailable("bad_gateway", "502 from the tunnel", status_code=502)
    gateway_fault.lands = True  # a 5xx outside the contract proves neither a refusal nor a new bound
    engine.patch_error = gateway_fault
    assert press("inv-3")["outcome"] == "set"
    engine.patch_error = ClaudexorUnavailable("run_deadline_outcome_unknown", "cannot tell", status_code=503)
    assert press("inv-4")["outcome"] == "unconfirmed"
    assert len(engine.sets()) == 4, "each unclear answer was settled by a read, never by a second set"


def test_a_set_whose_answer_was_lost_is_never_sent_again_and_only_reads_settle_it(tmp_path):
    engine = Engine()
    now = time.time()
    engine.hold("run-1", now + 600)
    old = now - 10 * deadline.RENEW_EVERY_SEC  # long ago: still no proof that it did not land, nor that it will not
    asked = {"at": deadline._iso(now + 3000), "local": now + 3000, "revision": 0, "sent": old,
             "policy": deadline.POLICY_FINISH, "finish_until": now + 3000}
    change = {"policy": deadline.POLICY_FINISH, "finish_until": now + 3000, "at": old,
                                 "code": "daemon_unreachable", "state": "unconfirmed"}
    _record(asked=asked, change=change)
    engine.hold("run-2", now + 600)
    _record("inv-2", "run-2", asked=asked, change=change)
    assert deadline.view(deadline.read("inv-1"))["ends_at"] is None
    # Still at its revision: a renewal reads, says it may land yet, and sends nothing, not even the same body.
    assert deadline.renew_due(gateway_for=lambda _r: engine) == {"inv-1": "pending", "inv-2": "pending"}
    record = deadline.read("inv-1")
    assert engine.sets() == [] and record["asked"]["at"] == asked["at"] and record["change"]["state"] == "unconfirmed"
    assert deadline.view(record)["ends_at"] is None, "no end is claimed while it may land"
    # The owner's later choice goes as itself at that same revision: the engine's CAS lands one of the two at most.
    answer = deadline.change_policy("inv-1", deadline.POLICY_STOP, gateway_for=lambda _r: engine)
    [press] = engine.bodies
    assert answer["outcome"] == "set" and press["expectedRevision"] == 0 and press["at"] != asked["at"]
    assert (answer["view"]["policy"], answer["view"]["change"]) == (deadline.POLICY_STOP, None)
    assert answer["view"]["ends_at"] is not None and "asked" not in deadline.read("inv-1"), "the earlier can no longer land"
    # Had the earlier one landed first, the CAS refuses the press, which proves nothing of either: the earlier one is
    # unsettled again and the press stays pending; the next pass reads the end in effect, then sends the latest choice.
    engine.patch_error = ClaudexorUnavailable("run_deadline_revision_conflict", "the deadline moved", status_code=409)
    engine.during_patch = lambda: engine.deadlines["run-2"].update(at=asked["at"], revision=1)
    answer = deadline.change_policy("inv-2", deadline.POLICY_STOP, gateway_for=lambda _r: engine)
    engine.during_patch = None
    assert (answer["outcome"], answer["code"]) == ("refused", "run_deadline_revision_conflict")
    held = deadline.read("inv-2")["asked"]
    assert held["at"] == asked["at"] and "prior" not in held and answer["view"]["ends_at"] is None
    assert (answer["view"]["policy"], answer["view"]["change"]["state"]) == (deadline.POLICY_STOP, "unconfirmed")
    assert deadline.renew_due(gateway_for=lambda _r: engine) == {"inv-1": "kept", "inv-2": "set"}
    view = deadline.view(deadline.read("inv-2"))
    assert (view["policy"], view["change"]) == (deadline.POLICY_STOP, None) and view["ends_at"] is not None
    assert len(engine.bodies) == 3 and _held_at(engine, "run-2") < deadline._epoch(asked["at"]), (
        "the latest, stricter end holds: nothing renewed it under the earlier, longer choice")


def test_a_lost_press_still_the_latest_is_sent_again_as_it_left_and_renewal_goes_on(tmp_path):
    engine = Engine()
    engine.hold("run-1", time.time() + 600)
    _record()
    until = time.time() + 3000
    engine.patch_error = _lost(httpx.ReadTimeout("no answer"))
    answer = deadline.change_policy("inv-1", deadline.POLICY_FINISH, finish_until=until, gateway_for=lambda _r: engine)
    [first] = engine.bodies
    assert answer["outcome"] == "unconfirmed" and first["expectedRevision"] == 0 and answer["view"]["ends_at"] is None
    assert (answer["view"]["change"]["state"], answer["view"]["change"]["finish_until"]) == ("unconfirmed", until)
    assert deadline.renew_due(gateway_for=lambda _r: engine) == {"inv-1": "set"}
    held = engine.deadlines["run-1"]
    assert engine.bodies == [first, first] and (held["at"], held["revision"]) == (first["at"], 1)
    assert [row["invocation_id"] for row in deadline.records()] == ["inv-1"], "no new start, no second permission"
    view = deadline.view(deadline.read("inv-1"))
    assert (view["policy"], view["finish_until"], view["change"]) == (deadline.POLICY_FINISH, until, None)
    assert abs(view["ends_at"] - until) < 10
    assert deadline.renew_due(gateway_for=lambda _r: engine) == {"inv-1": "kept"} and len(engine.bodies) == 2
    assert deadline.change_policy("inv-1", deadline.POLICY_STOP, gateway_for=lambda _r: engine)["outcome"] == "set"
    assert deadline.renew_due(now=time.time() + 400, gateway_for=lambda _r: engine) == {"inv-1": "set"}
    assert len(engine.bodies) == 4 and engine.deadlines["run-1"]["revision"] == 3


@pytest.mark.parametrize("same", [True, False], ids=["same-choice", "other-choice"])
def test_a_press_made_while_an_earlier_one_is_on_its_way_is_never_spoken_for_by_its_return(tmp_path, same):
    until = time.time() + 3000
    second = (deadline.POLICY_FINISH, until) if same else (deadline.POLICY_STOP, None)
    engine = Engine()
    for n, later_lands in ((1, True), (2, False)):
        engine.hold(f"run-{n}", time.time() + 600)
        _record(f"inv-{n}", f"run-{n}")
        pressed = []

        def press_meanwhile(n=n, later_lands=later_lands):  # goes as itself at the revision the first one awaits
            engine.during_patch = None
            engine.patch_error = None if later_lands else _lost(httpx.ReadTimeout("no answer either"))
            pressed.append(deadline.change_policy(f"inv-{n}", second[0], finish_until=second[1],
                                                  gateway_for=lambda _r: engine))

        engine.during_patch = press_meanwhile
        engine.patch_error = _lost(httpx.ReadTimeout("no answer"))
        engine.patch_error.lands = True  # the first lands unless the later one already did: the CAS lands one at most
        first = deadline.change_policy(f"inv-{n}", deadline.POLICY_FINISH, finish_until=until, gateway_for=lambda _r: engine)
        assert pressed[0]["outcome"] == ("set" if later_lands else "unconfirmed")
        assert first["outcome"] == ("set" if same or not later_lands else "conflict"), "each said by its own end"
        record = deadline.read(f"inv-{n}")
        if later_lands:
            assert (record["policy"], record.get("change"), record.get("asked")) == (second[0], None, None)
        else:  # never shown applied before a read proves it; the first one is kept beside the later one, once
            assert record["policy"] == deadline.POLICY_STOP and record["change"]["state"] == "unconfirmed"
            assert record["asked"]["prior"]["finish_until"] == until and "prior" not in record["asked"]["prior"]
    # The later choice is the session's either way: its own end proves it in effect; another end sends it once more.
    assert deadline.renew_due(gateway_for=lambda _r: engine) == {"inv-1": "kept", "inv-2": "kept" if same else "set"}
    assert len(engine.bodies) == (4 if same else 5)
    view = deadline.view(deadline.read("inv-2"))
    assert (view["policy"], view["change"]) == (second[0], None) and view["ends_at"] is not None


@pytest.mark.parametrize("same", [True, False], ids=["same-choice", "other-choice"])
def test_a_press_is_kept_before_connecting_and_a_later_press_wins(tmp_path, same):
    engine = Engine()
    engine.hold("run-1", time.time() + 600)
    _record()
    until = time.time() + 3000
    later = (deadline.POLICY_FINISH, until) if same else (deadline.POLICY_STOP, None)
    clicks = []

    def slow_connection(_record):
        clicks.append(deadline.read("inv-1")["press_id"])
        assert not engine.calls, "the press is durable before talking to the engine"
        answer = deadline.change_policy("inv-1", later[0], finish_until=later[1], gateway_for=lambda _r: engine)
        assert answer["outcome"] == "set"
        clicks.append(deadline.read("inv-1")["press_id"])
        return engine

    first = deadline.change_policy("inv-1", deadline.POLICY_FINISH, finish_until=until, gateway_for=slow_connection)
    assert first["outcome"] == "conflict" and len(engine.bodies) == 1
    final = deadline.read("inv-1")
    assert clicks[0] != clicks[1] == final["press_id"]
    assert (final["policy"], final["finish_until"], final.get("change")) == (*later, None)


def test_connection_error_reports_its_own_press_without_changing_a_later_one(tmp_path):
    engine = Engine()
    engine.hold("run-1", time.time() + 600)
    _record()
    until = time.time() + 3000

    def fail_newer(_record):
        raise ClaudexorUnavailable("newer_test_error", "second connection did not answer", status_code=0)

    def fail_older(_record):
        newer = deadline.change_policy("inv-1", deadline.POLICY_FINISH, finish_until=until, gateway_for=fail_newer)
        assert (newer["outcome"], newer["code"]) == ("unreachable", "newer_test_error")
        raise ClaudexorUnavailable("older_test_error", "first connection did not answer", status_code=0)

    first = deadline.change_policy("inv-1", deadline.POLICY_FINISH, finish_until=until, gateway_for=fail_older)
    assert (first["outcome"], first["code"]) == ("unreachable", "older_test_error")
    assert first["view"]["change"]["code"] == "newer_test_error" and engine.calls == []


def test_an_answer_lost_again_leaves_the_explicit_command_for_reads_only(tmp_path):
    engine = Engine()
    engine.hold("run-1", time.time() + 600)
    _record()
    engine.patch_error = _lost(httpx.ReadTimeout("initial answer lost"))
    deadline.change_policy("inv-1", deadline.POLICY_FINISH, finish_until=time.time() + 3000, gateway_for=lambda _r: engine)
    engine.patch_error = _lost(httpx.ReadTimeout("recovery answer lost"))
    assert deadline.renew_due(gateway_for=lambda _r: engine) == {"inv-1": "unconfirmed"}
    assert deadline.renew_due(gateway_for=lambda _r: engine) == {"inv-1": "pending"}
    command, repeated = engine.bodies
    assert command == repeated and deadline.view(deadline.read("inv-1"))["ends_at"] is None
    engine.deadlines["run-1"].update(at=command["at"], revision=1)
    assert deadline.renew_due(gateway_for=lambda _r: engine) == {"inv-1": "kept"}
    assert deadline.read("inv-1")["policy"] == deadline.POLICY_FINISH and len(engine.bodies) == 2


def test_a_renewal_read_before_a_later_press_neither_sends_nor_writes_over_it(tmp_path):
    engine = Engine()
    engine.hold("run-1", time.time() + 600)
    _record()
    until = time.time() + 3000
    engine.patch_error = _lost(httpx.ReadTimeout("no answer"))
    deadline.change_policy("inv-1", deadline.POLICY_FINISH, finish_until=until, gateway_for=lambda _r: engine)

    def press_meanwhile():
        engine.after_read = None
        assert deadline.change_policy("inv-1", deadline.POLICY_FINISH, finish_until=until,
                                      gateway_for=lambda _r: engine)["outcome"] == "set", "the same choice goes as itself"

    engine.after_read = press_meanwhile
    assert deadline.renew_due(gateway_for=lambda _r: engine) == {"inv-1": "conflict"}
    first, later = engine.bodies
    assert first["expectedRevision"] == later["expectedRevision"] == 0, "the renewal's older copy sent nothing"
    record = deadline.read("inv-1")
    assert (record["policy"], record.get("change"), record.get("asked")) == (deadline.POLICY_FINISH, None, None)
    assert record["confirmed"]["revision"] == 1, "nor wrote its older read over the later one"


def test_a_copy_read_before_its_set_settled_never_puts_back_that_set_or_its_word(tmp_path):
    engine = Engine()
    engine.hold("run-1", time.time() + 600)
    _record()
    engine.patch_error = _lost(httpx.ReadTimeout("no answer"))
    deadline.change_policy("inv-1", deadline.POLICY_FINISH, finish_until=time.time() + 3000, gateway_for=lambda _r: engine)
    stale = deadline.read("inv-1")
    assert stale["asked"] and stale["change"]["state"] == "unconfirmed"
    [first] = engine.bodies
    engine.deadlines["run-1"].update(at=first["at"], revision=1)
    assert deadline.renew_due(gateway_for=lambda _r: engine) == {"inv-1": "kept"}
    deadline._save(stale)
    record = deadline.read("inv-1")
    assert not record.get("asked") and record.get("change") is None and record["policy"] == deadline.POLICY_FINISH
    assert deadline.view(record)["ends_at"] is not None
    assert deadline.renew_due(gateway_for=lambda _r: engine) == {"inv-1": "kept"} and engine.bodies == [first]


def test_a_clock_measured_since_sends_the_latest_press_once_more_inside_its_bound_under_its_own_key(tmp_path):
    engine = Engine()
    engine.hold("run-1", time.time() + 600)
    _record()
    until = int(time.time()) + 3000  # exact on the engine's millisecond wire
    engine.patch_error = _lost(httpx.ReadTimeout("no answer"))
    deadline.change_policy("inv-1", deadline.POLICY_FINISH, finish_until=until, gateway_for=lambda _r: engine)
    first = deadline.read("inv-1")["asked"]
    clock = engine.deadline_clock
    widened = engine.deadline_clock = deadline.ServerClock(clock.offset, clock.margin + 1.0, clock.grace)
    # Its exact end no longer fits: never sent again as it left; the same choice goes once inside the new bound, at the
    # revision the first awaits, under its own key; the first stays beside it to be settled by its own end.
    engine.patch_error = _lost(httpx.ReadTimeout("no answer again"))
    assert deadline.renew_due(gateway_for=lambda _r: engine) == {"inv-1": "unconfirmed"}
    sent, again = engine.bodies
    assert again["expectedRevision"] == sent["expectedRevision"] == 0
    corrected = deadline._iso(until + widened.offset - widened.margin - widened.grace)
    assert again["at"] == corrected
    assert widened.to_local(sent["at"]) + widened.margin + widened.grace == until + 1
    held = deadline.read("inv-1")["asked"]
    assert held["id"] != first["id"] and held["press_id"] == first["id"] and held["prior"] == first
    assert deadline.view(deadline.read("inv-1"))["ends_at"] is None, "no end is claimed while either may land"
    assert deadline.renew_due(gateway_for=lambda _r: engine) == {"inv-1": "pending"}, "once: then reads alone"
    # The first lands late. It proves the press's choice at revision 1; its old end needs one shortening CAS.
    engine.deadlines["run-1"].update(at=first["at"], revision=1)
    before = len(engine.calls)
    assert deadline.renew_due(gateway_for=lambda _r: engine) == {"inv-1": "set"}
    assert [method for method, _ in engine.calls[before:]] == ["GET", "PATCH"]
    assert engine.bodies == [sent, again, {"at": corrected, "expectedRevision": 1}]
    state = deadline.read("inv-1")
    view = deadline.view(state)
    assert (view["policy"], view["finish_until"], view["change"], view["ends_at"]) == (
        deadline.POLICY_FINISH, until, None, until)
    assert not state.get("asked") and view["pending_change"] is None
    assert (state["confirmed"]["revision"], state["confirmed"]["at"]) == (2, corrected)
    assert deadline.renew_due(gateway_for=lambda _r: engine) == {"inv-1": "kept"} and len(engine.bodies) == 3


def test_a_later_press_that_never_left_goes_in_place_of_an_earlier_unsettled_set_never_as_that_one(tmp_path):
    engine = Engine()
    engine.hold("run-1", time.time() + 600)
    _record(policy=deadline.POLICY_FINISH, finish_until=time.time() + 5400)  # a longer earlier choice in force
    engine.patch_error = _lost(httpx.ReadTimeout("no answer"))
    deadline.change_policy("inv-1", deadline.POLICY_FINISH, finish_until=time.time() + 3000, gateway_for=lambda _r: engine)
    earlier = deadline.read("inv-1")["asked"]

    def unreachable(_record):
        raise ClaudexorUnavailable("daemon_unreachable", "no answer from that computer", status_code=0)

    assert deadline.change_policy("inv-1", deadline.POLICY_STOP, gateway_for=unreachable)["outcome"] == "unreachable"
    assert deadline.read("inv-1")["change"]["state"] == "unconfirmed", "the latest press stays pending"
    # Once the engine answers, the latest (and stricter) press goes once in place of the earlier unsettled set, at the
    # revision that one awaits, under its own key: never that set again, and nothing under the longer choice.
    assert deadline.renew_due(gateway_for=lambda _r: engine) == {"inv-1": "set"}
    first, renewal = engine.bodies
    assert renewal["expectedRevision"] == first["expectedRevision"] == 0 and renewal["at"] != earlier["at"]
    assert _held_at(engine) < time.time() + deadline.PERIOD_SEC + 60
    record = deadline.read("inv-1")
    assert (record["policy"], record.get("change"), record.get("asked")) == (deadline.POLICY_STOP, None, None)


@pytest.mark.parametrize("status", [0, 200], ids=["no_headers", "unreadable_success_body"])
def test_first_deferred_policy_send_gets_one_recovery_then_only_reads(status):
    engine = Engine()
    engine.hold("run-1", time.time() + 600)
    _record()
    engine.patch_error = _lost(httpx.ReadTimeout("earlier set answer lost"))
    deadline.change_policy("inv-1", deadline.POLICY_FINISH, finish_until=time.time() + 3000,
                           gateway_for=lambda _r: engine)

    def unreachable(_record):
        raise ClaudexorUnavailable("daemon_unreachable", "test connection did not answer", status_code=0)

    assert deadline.change_policy("inv-1", deadline.POLICY_STOP, gateway_for=unreachable)["outcome"] == "unreachable"
    press = deadline.read("inv-1")["press_id"]
    assert len(engine.bodies) == 1
    use_engine = lambda _record: engine
    before = len(engine.calls)
    engine.patch_error = ClaudexorUnavailable("daemon_unreachable", "test PATCH answer lost", status_code=status)
    assert deadline.renew_due(gateway_for=use_engine) == {"inv-1": "unconfirmed"}
    assert [method for method, _ in engine.calls[before:]] == ["GET", "PATCH", "GET"]
    held = deadline.read("inv-1")["asked"]
    assert held["press_id"] == press != held["id"] and not held.get("replayed")
    earlier, deferred = engine.bodies
    assert earlier != deferred
    assert deadline.view(deadline.read("inv-1"))["ends_at"] is None

    engine.patch_error = _lost(httpx.ReadTimeout("the one recovery answer is lost too"))
    before = len(engine.calls)
    assert deadline.renew_due(gateway_for=use_engine) == {"inv-1": "unconfirmed"}
    assert [method for method, _ in engine.calls[before:]] == ["GET", "PATCH", "GET"]
    assert deadline.renew_due(gateway_for=use_engine) == {"inv-1": "pending"}
    assert engine.bodies == [earlier, deferred, deferred]
    assert deadline.view(deadline.read("inv-1"))["ends_at"] is None

    engine.deadlines["run-1"].update(at=deferred["at"], revision=1)
    assert deadline.renew_due(gateway_for=use_engine) == {"inv-1": "kept"}
    final = deadline.read("inv-1")
    assert (final["policy"], final.get("change"), len(engine.bodies)) == (deadline.POLICY_STOP, None, 3)


def test_a_latest_press_set_is_never_sent_past_its_bounds_expired_inherited_stopped_or_after_panic(tmp_path):
    engine = Engine()
    engine.hold("run-1", time.time() + 600)
    _record()
    until = time.time() + 3000
    engine.patch_error = _lost(httpx.ReadTimeout("no answer"))
    deadline.change_policy("inv-1", deadline.POLICY_FINISH, finish_until=until, gateway_for=lambda _r: engine)
    clock = engine.deadline_clock
    engine.deadline_clock = deadline.ServerClock(clock.offset, clock.margin + 1.0, clock.grace)
    assert deadline.renew_due(now=until + 60, gateway_for=lambda _r: engine) == {"inv-1": "run_deadline_passed"}, (
        "its end passed: nothing goes, neither as it left nor inside the clock measured since")
    engine.deadlines["run-1"]["inheritedFrom"] = "run-parent"
    assert deadline.renew_due(gateway_for=lambda _r: engine) == {"inv-1": "pending"}
    del engine.deadlines["run-1"]["inheritedFrom"]
    engine.after_read = lambda: deadline.note_stop_requested("run-1", engine_ref=REF)
    assert deadline.renew_due(gateway_for=lambda _r: engine) == {"inv-1": "stopping"}, "a Stop meanwhile outranks it"
    engine.after_read = None
    (tmp_path / "panic_stop.flag").write_text("panic")
    assert deadline.renew_due(gateway_for=lambda _r: pytest.fail("no engine is asked after Panic")) == {}
    (tmp_path / "panic_stop.flag").unlink()
    deadline.note_stop_requested("run-1", engine_ref=REF)
    assert deadline.renew_due(gateway_for=lambda _r: pytest.fail("a stopped run is never renewed")) == {}
    assert len(engine.bodies) == 1 and engine.deadlines["run-1"]["revision"] == 0


def test_a_press_is_answered_by_its_own_set_never_by_another_writers_left_meanwhile(tmp_path, monkeypatch):
    engine = Engine()
    engine.hold("run-1", time.time() + 600)
    _record()
    theirs = {"id": "theirs", "at": deadline._iso(time.time() + 900), "local": time.time() + 900, "revision": 0,
              "sent": time.time() + 1, "policy": deadline.POLICY_STOP, "finish_until": None}

    def read_then_lost(_gateway, _run_id):
        deadline._update("inv-1", None, lambda record: record.update(asked=theirs))
        raise _lost(httpx.ReadTimeout("no answer"))

    monkeypatch.setattr(deadline, "read_remote", read_then_lost)
    answer = deadline.change_policy("inv-1", deadline.POLICY_FINISH, finish_until=time.time() + 3000,
                                    gateway_for=lambda _r: engine)
    assert (answer["outcome"], answer["code"]) == ("unreachable", "daemon_unreachable") and engine.calls == []
    assert deadline.read("inv-1")["asked"]["id"] == "theirs", "their set stays theirs"
    assert (answer["view"]["change"]["state"], answer["view"]["change"]["code"]) == ("unconfirmed", "daemon_unreachable"), (
        "still the latest press: once the engine answers, renewals carry it")


def test_a_saved_automatic_renewal_replays_its_exact_ask_on_restart_and_continues_renewing(tmp_path):
    now = 1_800_000_000.0
    engine = Engine()
    engine.hold("run-1", now + 600)
    _record(now=now)
    engine.patch_error = _lost(httpx.ReadTimeout("no answer"))
    assert deadline.renew_due(now=now, gateway_for=lambda _r: engine) == {"inv-1": "unconfirmed"}
    saved = deadline.read("inv-1")
    asked = saved["asked"]
    assert asked["revision"] == 0 and "policy" not in asked and deadline.view(saved)["ends_at"] is None
    assert deadline.renew_due(now=now + 30, gateway_for=lambda _r: engine) == {"inv-1": "set"}
    assert len(engine.sets()) == 2 and engine.deadlines["run-1"]["revision"] == 1
    assert engine.deadlines["run-1"]["at"] == asked["at"]
    after = deadline.read("inv-1")
    assert "asked" not in after and after["confirmed"]["revision"] == 1 and deadline.view(after)["ends_at"] is not None
    engine.hold("run-2", now + 800)
    _record("inv-2", "run-2", now=now)
    engine.patch_error = _lost(httpx.ReadTimeout("no answer"))
    assert deadline.apply(engine, deadline.read("inv-2"), now=now) == "unconfirmed"
    asked2, before_sets = deadline.read("inv-2")["asked"], len(engine.sets())
    assert now + 760 < now + 800 and now + 760 < deadline._epoch(asked2["at"]) < now + 760 + deadline.RENEW_EVERY_SEC
    assert deadline.apply(engine, deadline.read("inv-2"), now=now + 760) == "set"
    assert engine.deadlines["run-2"]["revision"] == 2 and len(engine.sets()) == before_sets + 2
    assert "asked" not in deadline.read("inv-2") and _held_at(engine, "run-2") > deadline._epoch(asked2["at"])
    engine.hold("run-3", now + 300)
    _record("inv-3", "run-3", now=now, bound_at=now + 500,
            asked={"id": "a3", "at": deadline._iso(now + 500 - deadline.SAFETY_SEC - 5),
                   "local": now + 500, "revision": 0, "sent": now})
    engine.deadline_clock = deadline.ServerClock(0.0, deadline.SAFETY_SEC + 3.0, 5.0)  # a wider margin measured since
    assert deadline.apply(engine, deadline.read("inv-3"), now=now + 10) == "set", "once more, never as it left"
    held, sent = engine.deadlines["run-3"], engine.bodies[-1]
    assert (held["revision"], sent["expectedRevision"]) == (1, 0)
    assert sent["at"] != deadline._iso(now + 500 - deadline.SAFETY_SEC - 5), "never its old end"
    assert deadline._epoch(held["at"]) <= now + 500 - deadline.SAFETY_SEC - 3.0 - 5, "inside the new bound and bound_at"
    assert "asked" not in deadline.read("inv-3"), "its exact next end proves it; the saved one can no longer land"


def test_a_saved_automatic_renewal_is_never_replayed_after_a_mid_read_stop(tmp_path):
    now = 1_800_000_000.0
    engine = Engine()
    engine.hold("run-1", now + 600)
    asked = {"id": "auto-1", "at": deadline._iso(now + 890), "local": now + 900, "revision": 0, "sent": now}
    _record(now=now, asked=asked)
    engine.after_read = lambda: deadline.note_stop_requested("run-1", engine_ref=REF)
    assert deadline.renew_due(now=now + 30, gateway_for=lambda _r: engine) == {"inv-1": "stopping"}
    assert engine.sets() == [] and engine.deadlines["run-1"]["revision"] == 0
    saved = deadline.read("inv-1")
    assert saved["stop_requested"] and saved["asked"]["id"] == "auto-1" and deadline.view(saved)["ends_at"] is None


def test_a_stop_or_panic_after_write_unlock_blocks_send_and_preserves_replay_uncertainty(tmp_path, monkeypatch):
    from contextlib import contextmanager

    now = 1_800_000_000.0
    engine = Engine()
    engine.hold("run-1", now + 600)
    asked = {"id": "auto-1", "at": deadline._iso(now + 890), "local": now + 900, "revision": 0, "sent": now}
    _record(now=now, asked=asked)
    engine.hold("run-2", now + 600)
    _record("inv-2", "run-2", now=now)
    real_held, trigger = deadline._held, []

    @contextmanager
    def stop_after_unlock(root=None, *, wait=True):
        with real_held(root, wait=wait):
            yield
        if trigger:
            trigger.pop()()

    monkeypatch.setattr(deadline, "_held", stop_after_unlock)
    trigger.append(lambda: deadline.note_stop_requested("run-1", engine_ref=REF))
    assert deadline.apply(engine, deadline.read("inv-1"), now=now + 30) == "stopping"
    saved = deadline.read("inv-1")
    assert engine.sets() == [] and saved["stop_requested"] and saved["asked"]["id"] == "auto-1"
    assert deadline.view(saved)["ends_at"] is None, "blocked replay never discards an original ask's uncertainty"
    trigger.append(lambda: (tmp_path / "panic_stop.flag").write_text("panic"))
    assert deadline.apply(engine, deadline.read("inv-2"), now=now + 30) == "stopping"
    fresh = deadline.read("inv-2")
    assert engine.sets() == [] and "asked" not in fresh and deadline.view(fresh)["ends_at"] is not None


def test_a_short_inherited_child_is_never_patched_while_an_editable_successor_is():
    now = time.time()
    engine = Engine()
    engine.hold("run-child", now + 300, inheritedFrom="run-parent")
    _record("inv-child", "run-child", now=now)
    assert deadline.renew_due(now=now, gateway_for=lambda _r: engine) == {"inv-child": "kept"}
    answer = deadline.change_policy("inv-child", deadline.POLICY_FINISH, finish_until=now + 3000,
                                    gateway_for=lambda _r: engine)
    assert answer["outcome"] == "inherited" and answer["view"]["policy"] == deadline.POLICY_STOP
    assert (answer["view"]["change"]["state"], answer["view"]["change"]["code"]) == ("not_applied", "inherited")
    assert engine.sets() == [] and engine.deadlines["run-child"]["revision"] == 0
    engine.hold("run-succ", now + 300, successorOf="run-prev")
    _record("inv-succ", "run-succ", now=now)
    assert deadline.renew_due(now=now, gateway_for=lambda _r: engine) == {"inv-child": "kept", "inv-succ": "set"}
    assert engine.sets() == [("PATCH", "/v2/runs/run-succ/deadline")] and engine.deadlines["run-succ"]["revision"] == 1
    assert deadline.change_policy("inv-succ", deadline.POLICY_FINISH, finish_until=now + 3000,
                                  gateway_for=lambda _r: engine)["outcome"] == "set"
    assert engine.deadlines["run-succ"]["revision"] == 2 and engine.deadlines["run-child"]["revision"] == 0


def test_a_set_that_can_no_longer_land_is_settled_by_reads_and_says_only_what_they_prove(tmp_path):
    now = time.time()
    engine = Engine()
    change = {"policy": deadline.POLICY_FINISH, "finish_until": now + 3000, "at": now, "code": "lost",
              "state": "unconfirmed"}

    def asked(key):
        return {"id": key, "at": deadline._iso(now + 3000), "local": now + 3000, "revision": 0, "sent": now,
                "policy": deadline.POLICY_FINISH, "finish_until": now + 3000}

    engine.hold("run-1", now + 600, revision=1)  # the very next revision holds another end: it did not land
    _record(asked=asked("a1"), change=change)
    engine.hold("run-2", now + 600, revision=2)  # two revisions on: whether it landed meanwhile is not known
    _record("inv-2", "run-2", asked=asked("a2"), change=change)
    # Settled, each is out of play: a new set under the policy its engine confirmed may leave.
    assert deadline.renew_due(gateway_for=lambda _r: engine) == {"inv-1": "set", "inv-2": "set"}
    one, two = deadline.view(deadline.read("inv-1")), deadline.view(deadline.read("inv-2"))
    assert (one["change"]["state"], one["change"]["code"]) == ("not_applied", "not_landed")
    assert (two["change"]["state"], two["change"]["code"]) == ("unknown", "moved")
    assert one["policy"] == two["policy"] == deadline.POLICY_STOP, "never promoted on what a read does not prove"
    assert "asked" not in deadline.read("inv-1") and "asked" not in deadline.read("inv-2")


def test_a_long_limit_needs_the_owners_choice_an_inherited_one_is_its_parents_and_a_finish_time_is_never_outgrown():
    now = int(time.time())  # exact on the engine's millisecond wire
    engine = Engine()
    engine.hold("run-1", now + 10 * deadline.PERIOD_SEC)  # someone else's far deadline, no choice of the owner
    _record(now=now)
    assert deadline.renew_due(gateway_for=lambda _r: engine) == {"inv-1": "set"}
    assert _held_at(engine) < now + deadline.PERIOD_SEC + 60
    # A child's deadline is its parent's (its snapshot says it inherits): never changed here.
    engine.hold("run-2", now + 10 * deadline.PERIOD_SEC, inheritedFrom="run-parent")
    _record("inv-2", "run-2", now=now, deadline_origin="inherited")
    # The owner's finish time, less than a period ahead and already past: what the engine holds is never pushed past it.
    for n, until in ((3, now + 300), (4, now - 60)):
        engine.hold(f"run-{n}", until - deadline.SAFETY_SEC - 5)  # as its set left: early by the margin and the grace
        _record(f"inv-{n}", f"run-{n}", now=now, policy=deadline.POLICY_FINISH, finish_until=until)
    outcomes = deadline.renew_due(gateway_for=lambda _r: engine)
    assert outcomes == {"inv-1": "kept", "inv-2": "kept", "inv-3": "kept", "inv-4": "kept"}
    assert _held_at(engine, "run-3") <= now + 300 and _held_at(engine, "run-4") <= now - 60
    assert deadline.earliest(deadline.read("inv-3"), now + 600) == now + 300, "the finish time bounds every ask"
    assert len(engine.sets()) == 1


def test_panic_marks_never_wait_for_another_writer_and_land_beside_the_record(tmp_path, monkeypatch):
    from ouroboros import platform_layer

    _record()
    assert deadline._LOCK.acquire()
    try:  # this process is writing a record: Panic's mark does not wait for it, and it lands
        assert deadline.mark_owed() == 1
    finally:
        deadline._LOCK.release()
    assert deadline.read("inv-1")["owed_stop"], "every read carries it"
    _record("inv-2", "run-2")

    def held_elsewhere(path, **kwargs):  # another process holds the folder's lock
        kwargs["outcome"]["reason"] = "contention"
        return None

    monkeypatch.setattr(platform_layer, "acquire_exclusive_file_lock", held_elsewhere)
    assert deadline.mark_owed() == 1 and deadline.read("inv-2")["owed_stop"]
    assert deadline.renew_due(gateway_for=lambda _r: pytest.fail("nothing owed is renewed")) == {}
    monkeypatch.setattr(deadline, "_mark", lambda *_a: (_ for _ in ()).throw(OSError("read-only")))
    _record("inv-3", "run-3")
    with pytest.raises(TimeoutError):  # a mark that did not land is said, never taken for done
        deadline.mark_owed()
    (tmp_path / "panic_stop.flag").write_text("panic")
    assert deadline.renew_due(gateway_for=lambda _r: pytest.fail("no engine is asked after Panic")) == {}


def test_a_start_found_after_its_lost_answer_gets_control_without_a_second_post(tmp_path):
    engine = Engine()
    _record("inv-lost", "", posted=time.time(), confirmed=None, state="unconfirmed")
    assert deadline.renew_due(gateway_for=lambda _r: engine) == {} and engine.calls == []
    assert deadline.bind_found("inv-lost", "run-found", gateway=Engine(OTHER)) == "other_engine"
    engine.hold("run-found", time.time() + 400)
    assert deadline.bind_found("inv-lost", "run-found", gateway=engine) == "bound"
    record = deadline.read("inv-lost")
    assert record["run_id"] == "run-found" and record["confirmed"]["revision"] == 0, "its deadline is read once"
    assert deadline.bind_found("inv-lost", "run-other", gateway=engine) == "other_run", "never over another run"
    assert deadline.renew_due(gateway_for=lambda _r: engine) == {"inv-lost": "set"}  # renewed like any started one
    answer = deadline.change_policy("inv-lost", deadline.POLICY_FINISH, finish_until=time.time() + 3000,
                                    gateway_for=lambda _r: engine)
    assert answer["outcome"] == "set" and answer["view"]["policy"] == deadline.POLICY_FINISH
    assert {method for method, _path in engine.calls} == {"GET", "PATCH"}, "no start was sent again"


def test_a_legacy_review_successor_found_by_lookup_gets_its_permission_through_the_same_seam(tmp_path, monkeypatch):
    from ouroboros import delegate_accepted, delegate_collection, review_session_custody
    from ouroboros import delegate_custody as custody

    entry = custody.RunCustody(run_id="run-parent", task_id="task-1", invocation_id="inv-parent", engine_ref=dict(REF))
    seat = SimpleNamespace(surface="review", slot_id="slot-1", operation_id="op-1")
    token = custody.idempotency_key("review_continue", entry.invocation_id, entry.run_id)
    monkeypatch.setattr(custody, "invocation_record", lambda _root, key: {
        "state": "pending", "request": {"continueFrom": "run-parent"}, "task_id": "task-1", "surface": "review",
        "slot_id": "slot-1", "operation_id": "op-1", "invocation_id": key})
    monkeypatch.setattr(delegate_accepted, "locate", lambda _gateway, _record: SimpleNamespace(
        bindable=True, run_id="run-next", store_id="store-1", outcome="found"))
    monkeypatch.setattr(delegate_accepted, "bind_started", lambda _root, successor, **_kw: (successor, True, False))
    monkeypatch.setattr(delegate_collection, "record_terminal_money", lambda *_a, **_kw: None)
    monkeypatch.setattr(review_session_custody, "_legacy_capture", lambda _root, _entry, _seat, successor, _c: successor)
    _record(token, "", posted=time.time(), confirmed=None, state="unconfirmed")
    engine = Engine()
    engine.hold("run-next", time.time() + 400)
    successor = review_session_custody.join_recorded_review_continuation(engine, tmp_path, entry, {}, seat, seen=set())
    assert successor.run_id == "run-next" and deadline.read(token)["run_id"] == "run-next"
    assert engine.calls == [("GET", "/v2/runs/run-next/deadline")], "its deadline read once, nothing sent"
    assert deadline.bind_found(token, "run-next", gateway=Engine(OTHER)) == "other_engine"


def test_a_permission_belongs_to_its_engine_and_store_never_to_a_bare_run_id(tmp_path):
    _record("inv-here", "run-7")
    _record("inv-there", "run-7", ref=OTHER)  # another engine numbered its own run the same
    deadline.note_stop_requested("run-7", engine_ref=OTHER)
    assert deadline.read("inv-there").get("stop_requested") and not deadline.read("inv-here").get("stop_requested")
    deadline.note_run_end("run-7", {"state": "succeeded"}, engine_ref=REF)
    assert deadline.read("inv-here")["state"] == "terminal" and deadline.read("inv-there")["state"] != "terminal"
    deadline.note_run_end("run-8", {"state": "succeeded"}, engine_ref=REF)  # no record of it: nothing changes
    deadline.note_stop_requested("run-7", engine_ref=None)  # a bare run id names no permission
    assert not deadline.read("inv-here").get("stop_requested")
    # A store one side does not name proves nothing: it is read and shown, never given control.
    _record("inv-old", "run-9", ref={**REF, "store": ""})
    assert not deadline.bound_to(deadline.read("inv-old"), REF)
    deadline.note_stop_requested("run-9", engine_ref=REF)
    assert not deadline.read("inv-old").get("stop_requested")
    assert deadline.bind_found("inv-old", "run-9", gateway=Engine({**REF, "store": ""})) == "other_engine"
    assert deadline.view(deadline.read("inv-old"))["computer"] == "vps"


def test_a_group_promises_only_what_each_of_its_sessions_does(tmp_path):
    _record("inv-a", "run-a")
    _record("inv-b", "run-b", boundary="")  # its engine no longer declares that a deadline stops every process
    _record("inv-c", "", posted=None, state="unconfirmed", confirmed=None)  # never left this computer
    [group] = deadline.panic_summary()
    assert (group["unconfirmed"], group["ends_unknown"], group["latest_end"]) == (2, 1, None)
    assert deadline.promised_end(deadline.view(deadline.read("inv-a"))) is not None
    assert deadline.promised_end(deadline.view(deadline.read("inv-b"))) is None


@pytest.mark.parametrize("later", ["finish", "unconfirmed", "unreadable", "ended", "legacy_unbound"])
def test_addressed_permission_and_panic_use_the_same_observation(monkeypatch, later):
    """Cross the real GET handler's two reads without sleeping or contacting an engine."""
    import asyncio
    import json

    from starlette.requests import Request

    from ouroboros import config, remote_identity, remote_stops
    from ouroboros import delegate_custody as custody
    from ouroboros.gateway import engine_connections

    now = 1_900_000_000.0
    primary = {**REF, "principal": ""} if later == "legacy_unbound" else REF
    secondary = {**OTHER, "connection": "other-box"}
    monkeypatch.setenv("OUROBOROS_ENGINE_CONNECTIONS", "[]")
    monkeypatch.setattr(remote_identity, "installation_id", lambda: "inst-test")
    monkeypatch.setattr(remote_identity, "this_computer_name", lambda: "Local")
    owed = {"runs": 1, "starts": 1}
    monkeypatch.setattr(remote_stops, "owed_stop_counts", lambda _root: {"vps": owed})
    data = config.DATA_DIR
    data.mkdir(exist_ok=True)
    for number, ref in ((1, primary), (2, secondary)):
        assert custody.record_started(data, custody.RunCustody(
            run_id=f"run-{number}", task_id="task-1", invocation_id=f"inv-{number}", route_id="codex", model="m",
            access="full", mode="agent", ledger_root=str(data), engine_ref=dict(ref), daemon_store_id=ref["store"]))
    # A write already on its way before Stop may still be confirmed after Stop; the intent remains visible.
    before = _record(now=now, ref=primary, stop_requested=now + 1)
    peer = _record("inv-2", "run-2", now=now, ref=secondary)

    def cross_census():
        live = deadline.current_sessions()
        if later == "unreadable":
            deadline._path("inv-1").write_text("{torn", encoding="utf-8")
        elif later == "unconfirmed":
            deadline._write({**before, "asked": {"sent": now, "revision": 0, "at": deadline._iso(now + 3000)}})
        elif later == "ended":
            deadline._write({**before, "state": "terminal", "ended": "completed"})
        elif later == "finish":
            deadline._write({**before, "policy": deadline.POLICY_FINISH, "finish_until": now + 3000,
                             "confirmed": {**before["confirmed"], "at": deadline._iso(now + 3000),
                                           "local": now + 3000, "revision": 1}})
        return live

    monkeypatch.setattr(engine_connections, "_live_records", cross_census)
    response = asyncio.run(engine_connections.api_engine_connections(
        Request({"type": "http", "query_string": b"runs=run-1"})))
    assert response.status_code == 200
    answer = json.loads(response.body)
    assert answer["stop_ledger_read"] and answer["connections"][0]["owed_stops"] == owed
    assert answer["places"][0]["invocation_id"] == "inv-1"
    groups = {row["computer"]: row for row in answer["panic"]}
    assert groups["other-box"] == {"computer": "other-box", "unconfirmed": 1, "finishing": 0,
                                    "latest_end": deadline.view(peer)["ends_at"], "ends_unknown": 0}
    cells = {row["invocation_id"]: row for row in answer["sessions"]}
    if later in ("unreadable", "legacy_unbound"):
        assert "inv-1" not in cells
    else:
        assert cells["inv-1"]["stop_requested"] is True and cells["inv-1"]["record_revision"] == 2
    if later == "ended":
        assert cells["inv-1"]["ended"] == "completed" and "vps" not in groups
    elif later == "finish":
        end = now + 3000 + deadline.SAFETY_SEC + 5
        assert cells["inv-1"]["ends_at"] == end
        assert groups["vps"] == {"computer": "vps", "unconfirmed": 1, "finishing": 1,
                                  "latest_end": end, "ends_unknown": 0}
    else:
        assert "inv-1" not in cells or cells["inv-1"]["ends_at"] is None
        assert groups["vps"] == {"computer": "vps", "unconfirmed": 1, "finishing": 0,
                                  "latest_end": None, "ends_unknown": 1}


def test_file_card_reads_counts_after_waiting_is_observed(monkeypatch):
    from ouroboros import config, delegate_custody as custody, remote_returns
    from ouroboros.gateway import engine_connections

    data = config.DATA_DIR
    data.mkdir(exist_ok=True)
    row = custody.RunCustody(run_id="run-1", task_id="task-1", invocation_id="inv-1", route_id="codex", model="m",
                             access="full", mode="agent", ledger_root=str(data), engine_ref=dict(REF),
                             daemon_store_id="store-1", snapshot_id="shared-snapshot", capture_id="continuation-capture")
    assert custody.record_started(data, row)
    predecessor = custody.delegated_capture_dir(data, row.task_id, row.snapshot_id)
    predecessor.mkdir(parents=True)
    remote_returns.record_full_return(predecessor, "", "another-invocation",
                                      {"state": "applied", "changed_files": 9, "evidence": {"files": 3}})
    cap = custody.delegated_capture_dir(data, row.task_id, custody.capture_key(row))
    (cap / remote_returns.RETURNED_DIRNAME).mkdir(parents=True)
    live = _record(state="terminal", ended="completed", returned={"state": "applied", "ignored": 1, "at": 1})
    remote_returns.record_unreturned("inv-1", [remote_returns.owed("test.txt", 9, remote_returns.NO_ROOM)])
    monkeypatch.setenv("OUROBOROS_ENGINE_CONNECTIONS", "[]")
    monkeypatch.setattr(engine_connections, "_live_records", lambda: [live])
    monkeypatch.setattr(remote_returns, "time", SimpleNamespace(time=lambda: 2))
    waiting = engine_connections._waiting
    waiting_reads = []

    def finishes_during_read(invocation):
        waiting_reads.append(invocation)
        (cap / remote_returns.RETURNED_DIRNAME / "test.txt").write_bytes(b"test file")
        remote_returns.keep_manifest(cap, {"returned": ["test.txt"], "settled": ["test.txt"], "unreturned": []},
                                     "", invocation)
        remote_returns.record_full_return(cap, "", invocation, {"state": "applied", "changed_files": 2})
        remote_returns.record_unreturned(invocation, [], settled=["test.txt"])
        return waiting(invocation)

    monkeypatch.setattr(engine_connections, "_waiting", finishes_during_read)
    [session] = engine_connections._listing(["run-1"])["sessions"]
    assert session["returned"] == {"state": "applied", "changed_files": 2, "ignored": 1, "evidence_files": 0, "at": 2}
    assert session["files_waiting"] == [] and waiting_reads == ["inv-1"]


@pytest.mark.parametrize("permission", ["absent", "unreadable", "different_store"])
def test_requested_card_keeps_delivery_when_its_permission_is_unusable(monkeypatch, permission):
    from ouroboros import config, delegate_custody as custody, remote_returns
    from ouroboros.gateway import engine_connections

    data = config.DATA_DIR
    data.mkdir(exist_ok=True)
    row = custody.RunCustody(run_id="run-1", task_id="task-1", invocation_id="inv-1", route_id="codex", model="m",
                             access="full", mode="agent", ledger_root=str(data), engine_ref=dict(REF),
                             daemon_store_id="store-1", snapshot_id="shared-snapshot", capture_id="own-capture")
    assert custody.record_started(data, row)
    cap = custody.delegated_capture_dir(data, row.task_id, custody.capture_key(row))
    old = custody.delegated_capture_dir(data, row.task_id, row.snapshot_id)
    monkeypatch.setattr(remote_returns, "time", SimpleNamespace(time=lambda: 12.0))
    for folder in (cap, old):
        (folder / remote_returns.RETURNED_DIRNAME).mkdir(parents=True)
    (cap / remote_returns.RETURNED_DIRNAME / "report.txt").write_bytes(b"report")
    remote_returns.keep_manifest(cap, {"returned": ["report.txt"], "settled": ["report.txt"], "unreturned": []},
                                 "", row.invocation_id)
    remote_returns.record_full_return(cap, "", row.invocation_id, {"state": "no_changes", "changed_files": 0})
    remote_returns.record_full_return(old, "", "another-invocation", {"state": "applied", "changed_files": 9})
    if permission == "different_store":
        _record(ref=OTHER, returned={"state": "applied", "changed_files": 9, "at": 500})
    elif permission == "unreadable":
        _record()
        (deadline._dir(data) / "inv-1.json").write_text("not JSON")
    monkeypatch.setenv("OUROBOROS_ENGINE_CONNECTIONS", "[]")
    monkeypatch.setattr(engine_connections, "_live_records", lambda: [])
    result = engine_connections._listing([row.run_id])
    assert result["sessions"] == []  # the receipt does not create controls or disclose waiting files
    assert result["places"] == [{"run_id": row.run_id, "computer": REF["connection"],
                                  "invocation_id": row.invocation_id,
                                  "returned": {"state": "no_changes", "changed_files": 0, "ignored": 1,
                                               "evidence_files": 0, "at": 12.0}}]
    assert engine_connections._listing()["places"] == []


def test_an_unchanged_full_file_receipt_does_not_retime_the_card():
    first = {"state": "applied", "changed_files": 1, "ignored": 1, "evidence_files": 1, "at": 3}
    _record()
    deadline.note_returned("inv-1", {"ignored": 1, "at": 2}, refresh_count=True)
    assert deadline.view(deadline.read("inv-1"))["returned"] is None
    deadline.note_returned("inv-1", first)
    deadline.note_returned("inv-1", {**first, "state": "already_applied", "at": 4})
    assert deadline.view(deadline.read("inv-1"))["returned"] == {**first, "state": "already_applied"}
    deadline.note_returned("inv-1", {"ignored": 2, "at": 5}, refresh_count=True)
    assert deadline.read("inv-1")["returned"] == {**first, "state": "already_applied", "ignored": 2, "at": 5}


def test_a_card_asks_each_run_by_id_and_gets_its_recorded_place_and_its_own_session(tmp_path, monkeypatch):
    from ouroboros import config, remote_identity, remote_returns
    from ouroboros import delegate_custody as custody
    from ouroboros.gateway import engine_connections
    from ouroboros.gateway.engine_connections import _listing

    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setattr(remote_identity, "this_computer_name", lambda: "MacBook Pro")
    monkeypatch.setenv("OUROBOROS_ENGINE_CONNECTIONS", "[]")
    for run_id, invocation, ref in (("run-done", "inv-done", REF), ("run-here", "inv-here", {}),
                                    ("run-moved", "inv-moved", REF), ("run-live", "inv-live", REF)):
        assert custody.record_started(data, custody.RunCustody(
            run_id=run_id, task_id="task-1", invocation_id=invocation, route_id="codex", model="m", access="full",
            mode="agent", ledger_root=str(data), engine_ref=dict(ref), daemon_store_id="store-1"))
    _record("inv-done", "run-done", state="terminal", ended="completed")  # ended, nothing waits: not listed live
    # A permission of another engine and store is not this run's, though it carries its id.
    _record("inv-moved", "run-moved", ref=OTHER, state="terminal", ended="completed")
    _record("inv-live", "run-live")
    _record("inv-orphan", "run-orphan")  # no custody row holds it: the listing never finds it by scanning history
    remote_returns.record_unreturned("inv-live", [{"path": "trace.zip", "reason": "too large"},
                                                  {"path": "", "bytes": None, "reason": ""},
                                                  {"path": "empty.log", "bytes": 0, "reason": "no room on this computer"}],
                                     root=data)
    answer = _listing(["run-done", "run-here", "run-moved", "run-nobody", " "])
    places = {place["run_id"]: place["computer"] for place in answer["places"]}
    assert places == {"run-done": "vps", "run-here": "local", "run-moved": "vps", "run-nobody": ""}
    sessions = {session["run_id"]: session for session in answer["sessions"]}
    assert sessions["run-done"]["ended"] == "completed", "an ended session's history answers by id"
    assert not {"run-moved", "run-here", "run-orphan"} & set(sessions)
    assert sorted(sessions["run-live"]["files_waiting"], key=lambda item: item["path"]) == [
        {"path": "", "reason": "", "bytes": None},
        {"path": "empty.log", "reason": "no room on this computer", "bytes": 0},
        {"path": "trace.zip", "reason": "too large", "bytes": None}]
    # Panic's lines count each session that may run there once: ``run-live``; ``run-moved``, held open there with no
    # permission of it on that engine and store, so its end is unknown; and ``run-orphan``, whose live permission
    # custody does not hold (a line, never a card).
    assert [(line["unconfirmed"], line["ends_unknown"]) for line in answer["panic"]] == [(3, 1)]
    plain = _listing()
    assert plain["places"] == [] and {s["run_id"] for s in plain["sessions"]} == {"run-live"}
    # Custody unreadable for the live list: another engine's session under the same id stays beside the bound one,
    # so the card says the id is ambiguous instead of giving either one's policy or controls.
    _record("inv-dup", "run-live", ref=OTHER)
    monkeypatch.setattr(engine_connections, "_live_records", lambda: deadline.records())
    listed = _listing(["run-live"])["sessions"]
    assert sorted(s["invocation_id"] for s in listed if s["run_id"] == "run-live") == ["inv-dup", "inv-live"]


def test_without_the_folders_lock_no_record_is_written_and_no_set_leaves_yet_a_stop_still_holds(tmp_path, monkeypatch,
                                                                                                   _own_records):
    from ouroboros import platform_layer

    engine = Engine()
    engine.hold("run-1", time.time() + 400)
    _record()
    before = (_own_records / "inv-1.json").read_bytes()

    def refused(path, **kwargs):  # a folder whose lock the kernel refuses, or a holder that never lets go
        kwargs["outcome"]["reason"] = "kernel_refused"
        return None

    monkeypatch.setattr(platform_layer, "acquire_exclusive_file_lock", refused)
    assert deadline.renew_due(gateway_for=lambda _r: engine) == {"inv-1": "record_busy"}
    assert engine.sets() == [] and (_own_records / "inv-1.json").read_bytes() == before, "read, never set or written"
    answer = deadline.change_policy("inv-1", deadline.POLICY_FINISH, finish_until=time.time() + 3000,
                                    gateway_for=lambda _r: engine)
    assert (answer["outcome"], answer["code"]) == ("record_busy", "kernel_refused") and engine.sets() == []
    with pytest.raises(ClaudexorUnavailable) as start:
        deadline.start_deadline(engine, {"maxSeconds": 600}, "inv-new")
    assert start.value.code == "remote_permission_unwritten" and getattr(start.value, "unsent", False)
    assert deadline.read("inv-new") is None
    # A Stop still holds without the lock: its live marker carries it, every read sees it, nothing lengthens the run.
    assert deadline.note_stop_requested("run-1", engine_ref=REF) == "marked"
    assert (_own_records / "inv-1.json").read_bytes() == before and deadline.read("inv-1")["stop_requested"]
    assert deadline.renew_due(gateway_for=lambda _r: pytest.fail("a stopped run is never renewed")) == {}
    with pytest.raises(ValueError, match="stop was asked"):
        deadline.change_policy("inv-1", deadline.POLICY_STOP, gateway_for=lambda _r: engine)
    assert deadline.note_stop_requested("run-unknown", engine_ref=REF) == "no_permission", "no match is no write"
    monkeypatch.setattr(deadline, "_mark", lambda *_a: (_ for _ in ()).throw(OSError("read-only")))
    _record("inv-2", "run-2")
    assert deadline.note_stop_requested("run-2", engine_ref=REF) == "unrecorded"
    assert not deadline.read("inv-2").get("stop_requested"), "never claimed where it was not kept"


def test_one_set_at_a_time_another_writers_set_wins_and_an_older_copy_writes_nothing_over_newer_facts(tmp_path):
    engine = Engine()
    now = time.time()
    engine.hold("run-1", now + 400)
    _record()
    theirs = {"id": "theirs", "at": deadline._iso(now + 3000), "local": now + 3000, "revision": 0, "sent": now,
              "policy": deadline.POLICY_FINISH, "finish_until": now + 3000}
    # Another writer's set leaves while this renewal's read is out: nothing else is sent, and its set is kept.
    engine.after_read = lambda: deadline._update("inv-1", None, lambda record: record.update(asked=theirs))
    assert deadline.renew_due(gateway_for=lambda _r: engine) == {"inv-1": "pending"}
    assert engine.sets() == [] and deadline.read("inv-1")["asked"]["id"] == "theirs"
    engine.after_read = None
    # A copy of an older engine revision saves its own facts only around a later one, whenever either was read.
    stale = deadline.read("inv-1")
    stale.pop("asked")
    deadline._update("inv-1", None, lambda record: record.update(
        confirmed={**record["confirmed"], "revision": 3, "at": deadline._iso(now + 900), "local": now + 900}))
    deadline._save(stale)
    record = deadline.read("inv-1")
    assert record["asked"]["id"] == "theirs" and record["confirmed"]["revision"] == 3
    assert deadline.view(record)["ends_at"] is None, "no end is claimed while their set may land"
    deadline._save({**stale, "confirmed": {**stale["confirmed"], "revision": 4}})
    assert deadline.read("inv-1")["confirmed"]["revision"] == 4, "a later revision is written"
    # Only the copy that settled that set drops it; an ended record keeps none, leaves the live index and never
    # lives again.
    deadline._save({**deadline.read("inv-1"), "asked": None, "_settled": "theirs"})
    assert not deadline.read("inv-1").get("asked")
    deadline._update("inv-1", None, lambda fresh: fresh.update(asked=theirs))
    deadline.note_run_end("run-1", {"state": "succeeded"}, engine_ref=REF)
    assert "asked" not in deadline.read("inv-1") and deadline.live_records() == []
    deadline._save(stale)
    assert deadline.read("inv-1")["state"] == "terminal" and deadline.live_records() == []


def test_only_a_proven_engine_store_and_run_are_renewed_or_changed_and_history_stays_readable(tmp_path):
    _record("inv-old", "run-9", ref={**REF, "store": ""})  # an older record: no store was ever proven for it
    asked = []
    assert deadline.renew_due(gateway_for=lambda record: asked.append(record) or Engine()) == {"inv-old": "unbound"}
    assert asked == [], "no engine is asked for a record it cannot be bound to"
    with pytest.raises(ValueError, match="does not prove"):
        deadline.change_policy("inv-old", deadline.POLICY_STOP, gateway_for=lambda _r: pytest.fail("never asked"))
    assert deadline.view(deadline.read("inv-old"))["computer"] == "vps", "its card's history stays readable"
    _record()  # named whole, but reached through a gateway that proves another store
    elsewhere = Engine(OTHER)
    elsewhere.hold("run-1", time.time() + 400)
    assert deadline.renew_due(gateway_for=lambda _r: elsewhere) == {"inv-1": "unbound", "inv-old": "unbound"}
    assert elsewhere.calls == [] and elsewhere.closed


def test_without_the_engines_measured_clock_nothing_is_set_and_no_end_is_guessed(tmp_path):
    engine = Engine()
    engine.deadline_clock = None  # its answers carry no serverNow: server time cannot be said in this Mac's
    engine.hold("run-1", time.time() + 400)
    _record()
    assert deadline.renew_due(gateway_for=lambda _r: engine) == {"inv-1": "clock_unknown"}
    record = deadline.read("inv-1")
    assert engine.sets() == [] and record["confirmed"]["local"] is None and deadline.view(record)["ends_at"] is None


def test_an_unreadable_permission_is_a_session_whose_end_is_unknown_never_dropped_or_written_over(tmp_path,
                                                                                                   _own_records):
    import json

    _record("inv-ok", "run-ok")
    _record("inv-bad", "run-bad")
    kept = (_own_records / "inv-bad.json").read_text(encoding="utf-8")
    (_own_records / "inv-bad.json").write_text("{torn", encoding="utf-8")
    [stand] = [row for row in deadline.live_records() if row.get("unreadable")]
    assert stand["invocation_id"] == "inv-bad" and deadline.maybe_running(stand)
    lines = {line["computer"]: line for line in deadline.panic_summary()}
    assert (lines[""]["unconfirmed"], lines[""]["ends_unknown"], lines[""]["latest_end"]) == (1, 1, None)
    assert lines["vps"]["unconfirmed"] == 1 and deadline.read("inv-bad") is None
    assert deadline.stop_wanted({"invocation_id": "inv-bad"}), "what it holds is unknown: never lengthened"
    engine = Engine()
    engine.hold("run-ok", time.time() + 400)
    assert "inv-bad" not in deadline.renew_due(gateway_for=lambda _r: engine)
    with pytest.raises(deadline.RecordUnwritten):
        deadline._write({"invocation_id": "inv-bad", "run_id": "run-bad", "state": "confirmed"})
    # Panic marks both, the unreadable one beside it: once it can be read again, it owes its stop.
    assert deadline.mark_owed() == 2 and deadline.read("inv-ok")["owed_stop"]
    assert (_own_records / "inv-bad.json").read_text(encoding="utf-8") == "{torn"
    (_own_records / "inv-bad.json").write_text(kept, encoding="utf-8")
    assert deadline.read("inv-bad")["owed_stop"] and json.loads(kept).get("owed_stop") is None


def test_periodic_work_reads_the_live_records_never_the_sessions_history(tmp_path, monkeypatch):
    for n in range(4):
        _record(f"inv-done-{n}", f"run-done-{n}", state="terminal", ended="completed")
    _record()
    reads = []
    real = deadline._read_file
    monkeypatch.setattr(deadline, "_read_file", lambda path: reads.append(path.name) or real(path))
    assert [row["invocation_id"] for row in deadline.live_records()] == ["inv-1"]
    assert {f"inv-done-{n}.json" for n in range(4)} <= set(reads), "the first look of a process rebuilds once"
    reads.clear()
    started = []
    monkeypatch.setattr(deadline, "_RENEWER", None)
    monkeypatch.setattr(deadline, "start_renewer", lambda root=None: started.append(root))
    for _tick in range(3):
        deadline.ensure_renewer()
    assert reads == [] and len(started) == 3, "a tick lists the live index alone"
    engine = Engine()
    engine.hold("run-1", time.time() + 400)
    assert deadline.renew_due(gateway_for=lambda _r: engine) == {"inv-1": "set"}
    assert set(reads) == {"inv-1.json"}, "a renewal pass reads the live records alone"


def test_panics_marks_land_without_any_lock_and_a_boot_keeps_its_input_until_they_do(tmp_path, monkeypatch):
    from ouroboros import delegate_custody as custody
    from ouroboros import delegate_custody_current as current
    from ouroboros import remote_stops

    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    assert custody.record_started(data, custody.RunCustody(
        run_id="run-1", task_id="task-1", invocation_id="inv-1", route_id="codex", model="m", access="full",
        mode="agent", ledger_root=str(data), engine_ref=dict(REF), daemon_store_id="store-1"))
    _record()
    real, broken = deadline._mark, [True]
    monkeypatch.setattr(deadline, "_mark", lambda *args: (_ for _ in ()).throw(OSError("read-only")) if broken[0]
                        else real(*args))
    with pytest.raises(TimeoutError):  # its mark could not be written: said once the custody intent is durable
        remote_stops.record_owed_stops(data)
    assert remote_stops.owed(current.run(data, "run-1")) and not deadline.read("inv-1").get("owed_stop")
    broken[0] = False
    assert deadline._LOCK.acquire()
    try:  # a writer of this process holds the records: Panic's marks land anyway, waiting for nobody
        assert remote_stops.record_owed_stops(data) == {"runs": 1, "starts": 0}
    finally:
        deadline._LOCK.release()
    assert deadline.read("inv-1")["owed_stop"] and deadline.mark_owed() == 0, "nothing more to mark"


@pytest.mark.parametrize("answer", [{"state": "armed"}, {"state": "armed", "at": "soon", "revision": 2},
                                    {"state": "armed", "at": "2026-11-24T10:00:00Z", "revision": True}],
                         ids=["no-at", "bad-at", "no-revision"])
def test_an_answer_that_does_not_name_the_deadline_whole_changes_nothing_and_sends_nothing(tmp_path, answer):
    engine = Engine()
    engine.deadlines["run-1"] = dict(answer)
    _record()
    before = deadline.read("inv-1")
    assert deadline.renew_due(gateway_for=lambda _r: engine) == {"inv-1": "unknown"}
    assert engine.sets() == [] and deadline.read("inv-1")["confirmed"] == before["confirmed"], "no earlier snapshot "\
        "stands in for it"


def test_an_answer_of_an_older_revision_than_the_record_holds_is_not_taken_for_the_current_one(tmp_path):
    engine = Engine()
    now = time.time()
    engine.hold("run-1", now + 400, revision=2)
    _record(confirmed={"at": deadline._iso(now + 600), "local": now + 600, "revision": 5, "read": now})
    assert deadline.renew_due(gateway_for=lambda _r: engine) == {"inv-1": "unknown"}
    assert engine.sets() == [] and deadline.read("inv-1")["confirmed"]["revision"] == 5


def test_a_later_revision_or_choice_saved_while_the_read_was_out_lets_no_set_leave(tmp_path):
    now = time.time()
    engines = {"inv-1": Engine(), "inv-2": Engine()}
    engines["inv-1"].hold("run-1", now + 400)
    engines["inv-2"].hold("run-2", now + 400)
    _record()
    _record("inv-2", "run-2")
    # Another writer read the engine further, or confirmed the owner's newer choice, while this read was out.
    engines["inv-1"].after_read = lambda: deadline._update("inv-1", None, lambda record: record.update(
        confirmed={**record["confirmed"], "revision": 1}))
    engines["inv-2"].after_read = lambda: deadline._update("inv-2", None, lambda record: record.update(
        policy=deadline.POLICY_FINISH, finish_until=now + 3000, policy_at=time.time()))
    assert deadline.renew_due(gateway_for=lambda record: engines[record["invocation_id"]]) == {
        "inv-1": "conflict", "inv-2": "conflict"}
    assert engines["inv-1"].sets() == engines["inv-2"].sets() == []
    assert deadline.read("inv-1")["confirmed"]["revision"] == 1 and deadline.read("inv-2")["policy_at"]


def test_the_remote_cancel_says_what_it_recorded_and_never_claims_more(tmp_path, monkeypatch):
    from ouroboros import remote_engines
    from ouroboros.gateways.claudexor import ClaudexorGateway

    sent = []

    def cancel(self, run_id, *, reason=""):  # the engine's own cancel, substituted: no socket, tunnel or process
        sent.append((run_id, reason))
        if run_id == "run-lost":
            raise _lost(httpx.ReadTimeout("no answer"))
        return {"accepted": True, "status": "cancelling"}

    monkeypatch.setattr(ClaudexorGateway, "cancel_run", cancel)
    adapter = object.__new__(remote_engines.RemoteEngineGateway)  # the adapter alone, never connected
    adapter.engine_ref, adapter.permission_root = dict(REF), None
    _record()
    assert adapter.cancel_run("run-1", reason="owner stop") == {"accepted": True, "status": "cancelling",
                                                                "stopIntent": "recorded"}
    assert deadline.read("inv-1")["stop_requested"] and sent == [("run-1", "owner stop")]
    assert adapter.cancel_run("run-unknown")["stopIntent"] == "no_permission", "no match is never a write"
    _record("inv-lost", "run-lost")
    with pytest.raises(ClaudexorUnavailable) as lost:  # its answer lost: the stop it kept still says so
        adapter.cancel_run("run-lost")
    assert lost.value.stop_intent == "recorded" and deadline.read("inv-lost")["stop_requested"]
    _record("inv-busy", "run-busy")
    assert deadline._LOCK.acquire()
    try:  # Panic's stop waits for no writer, sends its cancel at once, and its intent still holds
        assert adapter.cancel_run("run-busy", reason="owner_panic", wait=False)["stopIntent"] == "marked"
    finally:
        deadline._LOCK.release()
    assert deadline.read("inv-busy")["stop_requested"] and sent[-1] == ("run-busy", "owner_panic")
    assert deadline.renew_due(gateway_for=lambda _r: pytest.fail("a stopped run is never renewed")) == {}
    monkeypatch.setattr(deadline, "note_stop_requested", lambda *_a, **_k: (_ for _ in ()).throw(OSError("full")))
    answer = adapter.cancel_run("run-other")  # its stop could not be kept here: said, and the cancel still goes
    assert answer["stopIntent"] == "unrecorded:OSError" and sent[-1] == ("run-other", "")


def test_every_session_custody_or_the_live_permissions_hold_counts_once_and_unknown_is_never_none(tmp_path,
                                                                                                    _own_records):
    from ouroboros import config
    from ouroboros import delegate_custody as custody

    data = config.DATA_DIR
    data.mkdir(parents=True, exist_ok=True)
    assert custody.record_started(data, custody.RunCustody(  # open there; its permission is missing
        run_id="run-open", task_id="task-1", invocation_id="inv-open", route_id="codex", model="m", access="full",
        mode="agent", ledger_root=str(data), engine_ref=dict(REF), daemon_store_id="store-1"))
    for invocation, phase in (("inv-sent", "posting"), ("inv-staged", "staging")):
        assert custody.record_start_requested(
            data, run_id="", task_id="task-1", invocation_id=invocation, idempotency_key=invocation,
            request={"prompt": "p", "scope": {"kind": "project", "root": "/x"}}, route="codex", engine_ref=dict(REF))
        # a phase only moves forward: the start's ``staging`` first, then its ``posting``
        # (``delegate_pending.remote_phase_admits`` admits the second only while the first still stands)
        assert custody.emit(data, custody.REMOTE_START_PHASE, {"run_id": "", "invocation_id": invocation,
                                                               "phase": "staging", "connection": "vps"})
        if phase == "posting":
            assert custody.emit(data, custody.REMOTE_START_PHASE, {"run_id": "", "invocation_id": invocation,
                                                                   "phase": "posting", "expected_phase": "staging",
                                                                   "connection": "vps"})
    _record("inv-test", "run-test")  # a connection test: custody here does not hold it
    (_own_records / "inv-sent.json").write_text("{torn", encoding="utf-8")  # an older version's, never indexed
    sessions = {row["invocation_id"]: row for row in deadline.current_sessions()}
    assert set(sessions) == {"inv-open", "inv-sent", "inv-test"}, "a start that never left is none; each counts once"
    assert all(deadline.maybe_running(row) for row in sessions.values())
    assert sessions["inv-open"]["unreadable"] and sessions["inv-sent"]["unreadable"]
    assert sessions["inv-test"]["uncustodied"]
    [line] = deadline.panic_summary()
    assert (line["computer"], line["unconfirmed"], line["ends_unknown"], line["latest_end"]) == ("vps", 3, 2, None)
    deadline.note_run_end("run-test", {"state": "succeeded"}, engine_ref=REF)
    assert "inv-test" not in {row["invocation_id"] for row in deadline.current_sessions()}


def test_custody_speaks_for_a_session_only_as_its_own_invocation_engine_and_store(monkeypatch):
    """A run number custody settled on one engine never ends another engine's live session of that number, and a
    permission of another engine and store under a pending start's id never stands for that start: its end stays
    unknown. The session's own settled run still ends it."""
    from ouroboros import delegate_custody as custody
    from ouroboros import delegate_custody_current as current

    ended = SimpleNamespace(run_id="run-7", invocation_id="inv-here", engine_ref=dict(REF), settled=True)
    monkeypatch.setattr(current, "held_runs", lambda *_a, **_k: {})
    monkeypatch.setattr(current, "run", lambda _root, run_id: ended if run_id == "run-7" else None)
    monkeypatch.setattr(custody, "pending_invocations", lambda _root: [
        {"invocation_id": "inv-start", "engine_ref": dict(REF), "remote_start_phase": "posting"}])
    _record("inv-here", "run-7")
    _record("inv-there", "run-7", ref=OTHER)  # another engine numbered its own run the same
    _record("inv-start", "", ref=OTHER, state="terminal", ended="completed")  # not this start's: another store's
    sessions = {row["invocation_id"]: row for row in deadline.current_sessions()}
    assert sessions["inv-here"]["settled"] and not deadline.maybe_running(sessions["inv-here"])
    assert sessions["inv-there"]["uncustodied"] and deadline.maybe_running(sessions["inv-there"])
    assert sessions["inv-start"]["unreadable"] and deadline.maybe_running(sessions["inv-start"])


def test_a_permission_gone_or_torn_meanwhile_is_unknown_never_its_older_copy(_own_records):
    engine = Engine()
    engine.hold("run-1", time.time() + 880)  # an older copy would keep this deadline and save itself back
    _record()
    path = _own_records / "inv-1.json"
    assert deadline.renew_due(gateway_for=lambda _r: path.unlink() or engine) == {"inv-1": "record_busy"}
    assert engine.calls == [] and not path.exists(), "nothing is read there and nothing written back here"
    engine.hold("run-2", time.time() + 600)
    _record("inv-2", "run-2")
    gone = _own_records / "inv-2.json"
    with pytest.raises(deadline.RecordUnwritten):  # gone meanwhile: whether this press left is not known here
        deadline.change_policy("inv-2", deadline.POLICY_FINISH, finish_until=time.time() + 3000,
                               gateway_for=lambda _r: gone.unlink() or engine)
    assert engine.sets() == [] and not gone.exists()
    _record("inv-3", "run-3")
    (_own_records / "inv-3.json").write_text("{torn", encoding="utf-8")
    with pytest.raises(deadline.RecordUnwritten, match="unreadable"):
        deadline.change_policy("inv-3", deadline.POLICY_STOP, gateway_for=lambda _r: pytest.fail("never asked"))


def test_a_verified_stop_keeps_what_this_mac_kept_what_the_engine_accepted_and_what_ended_apart(monkeypatch):
    """The ordinary cancel's reader keeps three facts apart: the stop this Mac kept (none where no permission of the
    run is recorded here), the engine's own acceptance, and an end only a terminal read-back proves."""
    from ouroboros import config, remote_engines
    from ouroboros import delegate_custody as custody
    from ouroboros import delegate_custody_current as current
    from ouroboros.delegate_custody_reconcile import _reconcile_one
    from ouroboros.gateways.claudexor import ClaudexorGateway

    data = config.DATA_DIR
    data.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(ClaudexorGateway, "cancel_run", lambda self, run_id, *, reason="": (
        {"accepted": True, "status": "accepted"} if run_id == "run-1" else {}))  # run-2: an empty verdict
    monkeypatch.setattr(ClaudexorGateway, "get_run", lambda self, run_id, **_kw: {"summary": {"state": "running"}})
    adapter = object.__new__(remote_engines.RemoteEngineGateway)  # the adapter alone, never connected
    adapter.engine_ref, adapter.permission_root = dict(REF), None
    for n in (1, 2):
        assert custody.record_started(data, custody.RunCustody(
            run_id=f"run-{n}", task_id="task-1", invocation_id=f"inv-{n}", route_id="codex", model="m",
            access="full", mode="agent", ledger_root=str(data), engine_ref=dict(REF), daemon_store_id="store-1"))
    _record()  # run-1's permission is kept here; none of run-2 is
    one, two = [_reconcile_one(data, adapter, current.run(data, f"run-{n}"), deliberate_terminal="cancelled")
                for n in (1, 2)]
    assert (one["outcome"], one["cancel_accepted"], one["stop_intent"]) == (custody.CANCEL_REQUESTED, True, "recorded")
    assert (two["outcome"], two["cancel_accepted"], two["stop_intent"]) == (
        custody.CANCEL_FAILED, False, "no_permission"), "no record here is no kept stop, nor an empty answer a yes"


class _ProbeEngine:
    """Settings' connection test's engine (``engine_connections.test_session``): its start writes its phase where its
    client's custody root points, as ``RemoteEngineGateway._record_phase`` does, then is accepted (``refuse``: answered
    with that error instead); each status read answers the next of ``reads``. No process, socket, SSH or host."""
    stages_workspace, store_identity = True, "store-1"

    def __init__(self, reads=(), *, refuse=None):
        self.engine_ref, self.tunnel, self.custody_root = dict(REF), {"connection": "vps"}, None
        self.reads, self.refuse, self.key = list(reads), refuse, ""

    def start_run(self, request, *, idempotency_key=""):
        from ouroboros import delegate_custody as custody

        self.key = idempotency_key
        assert custody.emit(self.custody_root, custody.REMOTE_START_PHASE, {
            "run_id": "", "invocation_id": idempotency_key, "phase": "staging", "connection": "vps"})
        if getattr(self.refuse, "unsent", False):  # refused before its POST: no phase past staging
            raise self.refuse
        assert custody.emit(self.custody_root, custody.REMOTE_START_PHASE, {
            "run_id": "", "invocation_id": idempotency_key, "phase": "posting", "expected_phase": "staging",
            "connection": "vps"})
        if self.refuse is not None:
            raise self.refuse
        return {"runId": "run-probe", "state": "queued"}

    def get_run(self, run_id):
        answer = self.reads.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    def close(self):
        pass


def _probe(monkeypatch, engine, *, wait_sec=20):
    """``test_session`` against ``engine`` in this test's own data root; git and the host copy are inert here."""
    import subprocess

    from ouroboros import config, remote_engines
    from ouroboros.gateway import engine_connections

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    ended = []
    monkeypatch.setattr(remote_engines, "gateway", lambda *_a, **_k: engine)
    monkeypatch.setattr(subprocess, "run", lambda argv, **_k: None if argv[0] == "git" else pytest.fail(f"{argv}"))
    monkeypatch.setattr(engine_connections, "_host_copy", lambda *_a, **_k: {"host_copy": "none"})
    monkeypatch.setattr(deadline, "end", lambda invocation, why, **_k: ended.append((invocation, why)))
    return engine_connections.test_session("vps", "codex", store="store-1", wait_sec=wait_sec), ended


def test_a_connection_test_whose_status_read_fails_stays_an_open_run_its_sweep_and_panic_read(tmp_path, monkeypatch):
    """Accepted, then the status read fails, its error even marked unsent by its transport: the run stays open in the
    installation's custody, bound to its engine and store with no task owning it, and no end is said. The maintenance
    sweep takes it whoever is live, leaves it live while it runs (no verdict is invented) and settles it, its money
    included, once it ended; Panic owes it a stop."""
    from ouroboros import config, delegate_collection, remote_stops
    from ouroboros import delegate_custody as custody
    from ouroboros import delegate_custody_current as current
    from ouroboros import delegate_custody_reconcile as reconcile

    failed = ClaudexorUnavailable("remote_engine_offline", "the status read failed", status_code=0)
    failed.unsent = True  # a transport's mark on the READ after acceptance: never a start that did not leave
    engine = _ProbeEngine([failed])
    answer, ended = _probe(monkeypatch, engine)
    data = config.DATA_DIR
    assert (answer["ok"], answer["code"], ended) == (False, "remote_engine_offline", [])
    run = current.run(data, "run-probe")
    assert run is not None and not run.settled and (run.task_id, run.invocation_id) == (engine.key, engine.key)
    assert remote_stops.maintained(run) and run.engine_ref["store"] == "store-1" and run.max_seconds == 120
    assert not [row for row in custody.pending_invocations(data) if row["invocation_id"] == engine.key]
    seen = []
    monkeypatch.setattr(reconcile, "_reconcile_each", lambda *args, **kwargs: seen.append(args) or [])
    for live in (set(), {"task-1"}):  # no task owns it: the sweep does, whatever runs now
        reconcile.reconcile_orphaned_runs(data, running_task_ids=live, gateway_factory=lambda: None)
    assert [[c.run_id for c in args[1]] for args in seen] == [["run-probe"], ["run-probe"]]
    reader = SimpleNamespace(engine_ref=dict(REF), store_identity="store-1",
                             get_run=lambda run_id: {"runId": run_id, "summary": {"state": "running"}})
    assert reconcile._reconcile_one(data, reader, current.run(data, "run-probe"))["action"] == "left_live"
    money = []
    monkeypatch.setattr(delegate_collection, "record_terminal_money",
                        lambda _root, settled, _detail: money.append(settled.run_id) or {})
    reader.get_run = lambda run_id: {"runId": run_id, "summary": {"state": "succeeded"}}
    assert reconcile._reconcile_one(data, reader, current.run(data, "run-probe"))["action"] == "settle_attempted"
    assert money == ["run-probe"], "its spend goes through the ordinary settlement"
    assert current.run(data, "run-probe").terminal_state == "succeeded", "its terminal source is retained, no task"
    assert remote_stops.record_owed_stops(data) == {"runs": 1, "starts": 0}
    assert remote_stops.owed(current.run(data, "run-probe"))


def test_a_connection_tests_start_whose_answer_was_lost_stays_pending_for_the_sweeps_lookup_and_panic(tmp_path,
                                                                                                       monkeypatch):
    """The POST may have left and its answer was lost, so no run id is known: the start stays pending on its own
    invocation, engine and store, its phase written beside it; the sweep looks for it there and Panic owes it a stop."""
    from ouroboros import config, delegate_pending, remote_stops
    from ouroboros import delegate_custody as custody
    from ouroboros import delegate_custody_reconcile as reconcile

    engine = _ProbeEngine(refuse=ClaudexorUnavailable("daemon_unreachable", "its answer was lost", status_code=0))
    answer, ended = _probe(monkeypatch, engine)
    data = config.DATA_DIR
    assert (answer["code"], ended) == ("daemon_unreachable", [])
    [pending] = [row for row in custody.pending_invocations(data) if row["invocation_id"] == engine.key]
    assert pending["remote_start_phase"] == "posting" and pending["task_id"] == engine.key
    assert remote_stops.maintained(pending)
    assert pending["engine_ref"]["store"] == "store-1"
    assert delegate_pending.request_body(data, pending)["maxSeconds"] == 120
    seen = []
    monkeypatch.setattr(reconcile, "_reconcile_each", lambda *args, **kwargs: seen.append(kwargs) or [])
    reconcile.reconcile_orphaned_runs(data, running_task_ids=set(), gateway_factory=lambda: None,
                                      observe_pending=lambda: True, replay_pending=lambda: True)
    assert not seen[0]["pending"], "never a stray: no recovery may close it while its caller may still be sending"
    assert [row["invocation_id"] for row in seen[0]["watched"]] == [engine.key], "watched: read and bound only"
    assert remote_stops.record_owed_stops(data) == {"runs": 0, "starts": 1}
    [owed] = [row for row in custody.pending_invocations(data) if row["invocation_id"] == engine.key]
    assert remote_stops.owed(owed)


def test_a_connection_test_is_closed_only_by_a_start_that_never_left_or_its_engines_terminal(tmp_path, monkeypatch):
    from ouroboros import config, delegate_collection
    from ouroboros import delegate_custody as custody
    from ouroboros import delegate_custody_current as current

    unsent = ClaudexorUnavailable("remote_engine_cannot_keep_deadline", "an engine before the opt-in", status_code=0)
    unsent.unsent = True
    engine = _ProbeEngine(refuse=unsent)
    answer, ended = _probe(monkeypatch, engine)
    data = config.DATA_DIR
    assert answer["code"] == "remote_engine_cannot_keep_deadline" and ended == [(engine.key, "test_session")]
    assert not [row for row in custody.pending_invocations(data) if row["invocation_id"] == engine.key]
    money = []
    monkeypatch.setattr(delegate_collection, "record_terminal_money",
                        lambda _root, settled, _detail: money.append(settled.run_id) or {})
    engine = _ProbeEngine([{"runId": "run-probe", "summary": {"state": "succeeded"}, "primaryOutput": {"text": "READY"}}])
    answer, ended = _probe(monkeypatch, engine)
    assert answer["ok"] is True and answer["answer"] == "READY" and ended == [(engine.key, "test_session")]
    held = current.run(data, "run-probe")
    assert money == ["run-probe"] and (held.invocation_id, held.task_id) == (engine.key, engine.key)
    assert held.terminal_state == "succeeded" and held.terminal_source.get("sha256"), "a durable terminal, no task"


def test_a_probe_still_staging_is_watched_by_the_sweep_never_closed_as_unsent(tmp_path, monkeypatch):
    """A Settings probe whose caller is still staging its copy: the sweep puts its start in the watched lane (read and
    bound only), never with the strays whose recovery closes a staging start as unsent; that read finds nothing and
    leaves it pending and staging. Inert: a fake engine read, no process, socket or SSH."""
    from ouroboros import config, remote_identity, remote_stops
    from ouroboros import delegate_custody as custody
    from ouroboros import delegate_custody_reconcile as reconcile
    from ouroboros.usage_accounting import UsageScope, usage_scope

    data = config.DATA_DIR
    data.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(remote_identity, "installation_id", lambda: "inst-test")
    key = "test-staging01"
    with usage_scope(UsageScope(task_id=key, root_task_id=key, category="connection_test", non_task_operation=True,
                                source=remote_stops.SWEEP_OWNED_SOURCE)):
        assert custody.record_start_requested(
            data, run_id="", task_id=key, root_task_id=key, invocation_id=key, idempotency_key=key, route="codex",
            request={"prompt": "p", "scope": {"kind": "project", "root": "/x"}}, engine_ref=dict(REF),
            project_id="", project_owned=False, source=remote_stops.SWEEP_OWNED_SOURCE)
    assert custody.emit(data, custody.REMOTE_START_PHASE, {"run_id": "", "invocation_id": key, "phase": "staging",
                                                           "connection": "vps"})
    seen = []
    monkeypatch.setattr(reconcile, "_reconcile_each", lambda *args, **kwargs: seen.append(kwargs) or [])
    reconcile.reconcile_orphaned_runs(data, running_task_ids=set(), gateway_factory=lambda: None,
                                      observe_pending=lambda: True, replay_pending=lambda: True)
    assert not seen[0]["pending"] and [row["invocation_id"] for row in seen[0]["watched"]] == [key]
    [record] = [row for row in custody.pending_invocations(data) if row["invocation_id"] == key]
    reader = SimpleNamespace(stages_workspace=True, store_identity="store-1", engine_ref=dict(REF),
                             serves=lambda *_route: True, list_runs=lambda **_k: [],
                             task_group_members=lambda _group, **_k: ([], {"complete": True}))
    receipt = reconcile._observe_pending_invocation(data, reader, record)
    assert (receipt["action"], receipt["lookup"]) == ("invocation_retained", "not_found")
    [after] = [row for row in custody.pending_invocations(data) if row["invocation_id"] == key]
    assert after["remote_start_phase"] == "staging", "still its caller's: nothing closed it"


@pytest.mark.parametrize("sweep_at_registration", [False, True])
def test_a_claimed_probe_is_only_observed_until_its_exact_sender_returns(monkeypatch, sweep_at_registration):
    from ouroboros import config, delegate_engine_claims, remote_stops, review_operation, store
    from ouroboros import delegate_custody as custody
    from ouroboros.gateways.claudexor_start_claims import ROUTES, routed
    from ouroboros.usage_accounting import current_usage_scope

    data = config.DATA_DIR
    identity = {"pid": 123, "session": "serving", "kernel_birth": "fixture"}
    monkeypatch.setattr(review_operation, "controller_identity", lambda: identity)
    monkeypatch.setattr(review_operation, "controller_state", lambda *_a, **_k: "alive")
    monkeypatch.setattr(remote_stops, "_LOOKED_UP", {})
    claim_id = "sc-" + "d" * 32
    now = "2026-12-14T00:00:00Z"
    settle_bodies, creates = [], []

    class ClaimProbe(_ProbeEngine):
        def operations(self):
            return [{"method": method, "path": path} for method, path in ROUTES]

        def start_run(self, request, *, idempotency_key):
            self.key = idempotency_key
            assert self.consent == ("store-1", "")
            assert current_usage_scope().non_task_operation is True
            send = routed(idempotency_key)
            assert send, "a compatible probe must not use the plain start"
            return send(self, "run.create", None, request)

        def handshake(self):
            return {"storeId": self.store_identity}

        def _request(self, method, path, *, json_body, headers, **_kw):
            assert method == "POST" and headers["Idempotency-Key"] == self.key
            echo = {"claimId": claim_id, "storeId": self.store_identity, "operation": "run.create", "threadId": None,
                    "requestDigest": "sha256:" + "a" * 64}
            if path == "/v2/start-claims/runs":
                return {**echo, "state": "open", "issuedAt": now}
            if path == f"/v2/start-claims/{claim_id}/runs":
                creates.append(json_body)
                _sweep_local_probe(data, self, monkeypatch)
                raise ClaudexorUnavailable("daemon_unreachable", "create answer lost")
            assert path == f"/v2/start-claims/{claim_id}/settle"
            settle_bodies.append(dict(json_body))
            if len(settle_bodies) < 3:
                raise ClaudexorUnavailable("start_claim_pending", "decision unavailable")
            return {**echo, "status": "refused", "decidedAt": now}

    engine = ClaimProbe()
    if sweep_at_registration:
        register = custody.record_start_requested

        def race(root, **kwargs):
            assert register(root, **kwargs)
            key = kwargs["invocation_id"]
            _sweep_local_probe(data, engine, monkeypatch)  # same server, no task row and no claim yet
            assert custody.invocation_record(data, key)["state"] == "pending"
            monkeypatch.setattr(remote_stops, "_LOOKED_UP", {})  # exercise the independent in-create read too
            return True

        monkeypatch.setattr(custody, "record_start_requested", race)
    answer, ended = _probe(monkeypatch, engine)
    assert answer["ok"] is False and ended == []
    assert len(creates) == 1 and creates[0]["authPreference"] == "subscription"
    assert [row.get("observeOnly") for row in settle_bodies] == [True, None]
    assert custody.invocation_record(data, engine.key)["state"] == "pending"
    monkeypatch.setattr(remote_stops, "_LOOKED_UP", {})
    observed = _sweep_local_probe(data, engine, monkeypatch)
    assert any(row["action"] == "invocation_closed" for row in observed)
    assert len(creates) == 1 and [row.get("observeOnly") for row in settle_bodies] == [True, None, None]
    with store.open_store(data, write=False) as txn:
        refusal = txn.get_row("custody_refused", engine.key)
        assert refusal["failure"][delegate_engine_claims.RECEIPT]["status"] == "refused"
        assert refusal["request"]["billing_group"] == {"billing_group_id": engine.key, "billing_group_limit_usd": None}
    assert not list((data / "state" / "remote_engines" / "vps" / "test-session").glob("test-*"))


def _sweep_local_probe(data, engine, monkeypatch):
    from ouroboros import delegate_custody as custody, execution_domain

    monkeypatch.setattr(execution_domain, "engine_factory", lambda *_a, **_k: lambda: engine)
    return custody.reconcile_orphaned_runs(data, set(), gateway_factory=lambda: engine,
        observe_pending=lambda: True, replay_pending=lambda: True, attach_remote=False)


@pytest.mark.parametrize('status', ['refused', 'turn_sealed'])
def test_runless_claim_retirement_survives_keep_permission_and_ssh_failures(status, monkeypatch):
    from contextlib import nullcontext

    from ouroboros import config, delegate_invocation as inv, owner_keep, remote_identity, remote_retirement as retire, store
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_custody_current import fold
    from ouroboros.gateways import claudexor_start_claims as wire

    data, key = config.DATA_DIR, 'inv-runless'
    task, now = 'task-1', '2026-12-14T00:00:00Z'
    payload = {'invocation_id': key, 'task_id': task, 'run_id': ''}
    claim = {'claim_id': 'sc-' + 'b' * 32, 'store_id': REF['store'],
        'operation': wire.RUN if status == 'refused' else wire.TURN,
        'thread_id': None if status == 'refused' else 'thread-1', 'request_digest': 'sha256:' + 'a' * 64}
    receipt = {**claim, 'status': status, 'decided_at': now}
    if status == 'turn_sealed':
        receipt.update(turn_id='turn-1', sealed_at=now)
    assert custody.emit(data, custody.START_REQUESTED, {**payload, inv.MODE: True, 'engine_ref': dict(REF),
        'daemon_store_id': REF['store'], 'request': {'prompt': 'p'}, 'root_task_id': task})
    for phase in ('staging', 'posting'):
        assert custody.emit(data, custody.REMOTE_START_PHASE, {**payload, 'phase': phase, 'connection': 'vps'})
    assert custody.emit(data, custody.ENGINE_CLAIM, {**payload, inv.CLAIM: claim})
    assert not custody.emit(data, custody.START_FAILED, {**payload, 'definite': True,
        inv.RECEIPT: {**receipt, 'store_id': 'other'}})
    assert custody.emit(data, custody.START_FAILED, {**payload, 'definite': True, inv.RECEIPT: receipt})
    assert custody.invocation_record(data, key)['state'] == 'failed_definite'
    with store.open_store(data, write=False) as txn:
        duty = txn.get_row(retire.RUNLESS_DUTIES, key)
        assert duty['staged'] is True
    assert fold(custody.custody_rows(data))['runless'][key] == duty

    original = deadline._write
    monkeypatch.setattr(remote_identity, 'installation_id', lambda: 'fixture-install')
    with deadline._held():
        deadline._write({**payload, 'state': 'unconfirmed', 'engine_ref': dict(REF), 'installation_id': 'fixture-install'})
    physical = []
    monkeypatch.setattr(retire, '_RETIRE_DUE', {})
    monkeypatch.setattr(retire, 'retire_staged', lambda ref, iid, *, runless, admitted:
                        physical.append((ref, iid, runless, admitted())) or len(physical) > 1)
    for held in ('busy', 'owner_keep'):
        monkeypatch.setattr(owner_keep, 'gate', lambda *_a: nullcontext(held))
        assert retire.retire_runless(data, lambda: True) == []
    assert deadline.read(key)['state'] == 'unconfirmed' and not physical
    monkeypatch.setattr(owner_keep, 'gate', lambda *_a: nullcontext(''))
    monkeypatch.setattr(deadline, '_write', lambda *_a, **_k: (_ for _ in ()).throw(deadline.RecordUnwritten('busy')))
    assert retire.retire_runless(data, lambda: True) == []
    assert deadline.read(key)['state'] == 'unconfirmed' and not physical
    monkeypatch.setattr(deadline, '_write', original)
    retire._RETIRE_DUE.clear()
    with deadline._held():
        deadline._write({**deadline.read(key), 'engine_ref': OTHER})
    assert retire.retire_runless(data, lambda: True) == [] and not physical
    with deadline._held():
        deadline._write({**deadline.read(key), 'engine_ref': dict(REF)})
    retire._RETIRE_DUE.clear()
    result = retire.retire_runless(data, lambda: True)
    assert deadline.read(key)['state'] == 'terminal'
    if status == 'refused':
        assert not result and physical == [(REF, key, True, True)]
        assert retire.retire_runless(data, lambda: True) == [] and len(physical) == 1  # paced, not forgotten
        retire._RETIRE_DUE.clear()  # next admitted pass after expiry (a fresh process also starts here)
        result = retire.retire_runless(data, lambda: True)
    assert [row['action'] for row in result] == [retire.RUNLESS_RETIRED]
    assert len(physical) == (2 if status == 'refused' else 0)
    with store.open_store(data, write=False) as txn:
        assert txn.get_row(retire.RUNLESS_DUTIES, key) is None
        assert txn.get_row('custody_refused', key)['failure'][inv.RECEIPT] == receipt
    # Offline repair would replay the same obligation closure without losing its refusal evidence.
    assert fold(custody.custody_rows(data))['runless'].get(key) is None


def test_an_owed_stop_whose_row_did_not_land_keeps_the_boots_input_and_its_retry_writes_the_rest(tmp_path, monkeypatch):
    from ouroboros import config, remote_stops
    from ouroboros import delegate_custody as custody
    from ouroboros import delegate_custody_current as current

    data = config.DATA_DIR
    data.mkdir(parents=True, exist_ok=True)
    for run_id in ("run-a", "run-b"):
        assert custody.record_started(data, custody.RunCustody(
            run_id=run_id, task_id="task-1", invocation_id=f"inv-{run_id}", route_id="codex", model="m",
            access="full", mode="agent", ledger_root=str(data), engine_ref=dict(REF), daemon_store_id="store-1"))
    assert custody.record_start_requested(
        data, run_id="", task_id="task-1", invocation_id="inv-s", idempotency_key="inv-s",
        request={"prompt": "p", "scope": {"kind": "project", "root": "/x"}}, route="codex", engine_ref=dict(REF))
    real, refused = custody.emit, {"run-b", "inv-s"}

    def emit(root, kind, payload, **kwargs):  # the store does not take these two rows now
        if kind == custody.CONTAINMENT_FAULT and (payload.get("run_id") or payload.get("invocation_id")) in refused:
            return False
        return real(root, kind, payload, **kwargs)

    def start():
        return next(row for row in custody.pending_invocations(data) if row["invocation_id"] == "inv-s")

    monkeypatch.setattr(custody, "emit", emit)
    with pytest.raises(TimeoutError, match="run run-b, start inv-s"):  # a boot keeps its Panic input on it
        remote_stops.record_owed_stops(data)
    assert remote_stops.owed(current.run(data, "run-a")) and not remote_stops.owed(current.run(data, "run-b"))
    assert not remote_stops.owed(start())
    refused.clear()
    assert remote_stops.record_owed_stops(data) == {"runs": 2, "starts": 1}
    assert remote_stops.owed(current.run(data, "run-b")) and remote_stops.owed(start())


def test_a_listing_says_whether_the_stop_ledger_was_read(monkeypatch):
    """An unreadable stop ledger lists no removed computer: the listing says it was not read, so a page never takes it
    for "no stop owed" (R21: a transient custody failure once cleared a known Emergency Stop line and its poll)."""
    from ouroboros import remote_stops
    from ouroboros.gateway import engine_connections

    monkeypatch.setenv("OUROBOROS_ENGINE_CONNECTIONS", "[]")
    monkeypatch.setattr(engine_connections, "_live_records", lambda: [])
    monkeypatch.setattr(remote_stops, "owed_stop_counts", lambda _root: {"gone-box": {"runs": 0, "starts": 1}})
    read = engine_connections._listing()
    assert read["stop_ledger_read"] is True
    assert [row["name"] for row in read["connections"] if row.get("removed")] == ["gone-box"]

    def unreadable(_root):
        raise OSError("custody locked")
    monkeypatch.setattr(remote_stops, "owed_stop_counts", unreadable)
    unread = engine_connections._listing()
    assert unread["stop_ledger_read"] is False and unread["connections"] == [], unread

"""The permission a remote session works under (``ouroboros.remote_deadline``), on the remote engine stand: the
engine keeps one absolute deadline from acceptance (contract ``run-deadline/1``), Ouroboros renews it while it is
here and stops renewing after Panic."""

from __future__ import annotations

import pathlib
import subprocess
import time

import pytest

from ouroboros import execution_domain as domain
from ouroboros import remote_deadline as deadline
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from tests._remote_engine_stand import PRINCIPAL, STORE

pytest_plugins = ("tests._remote_engine_stand",)


@pytest.fixture(autouse=True)
def _own_records(tmp_path, monkeypatch):
    """Each test keeps its own permission records and Panic flag; the second look at a capability waits no time."""
    from ouroboros import config

    folder = tmp_path / "permissions"
    monkeypatch.setattr(deadline, "_dir", lambda root=None: folder)
    monkeypatch.setattr(deadline, "_panicked", lambda root=None: (tmp_path / "panic_stop.flag").exists())
    monkeypatch.setattr(deadline, "RECHECK_SEC", 0.0)
    # The installation's own data root too: a connection test's run is custody there, so one test's
    # run must not reach the next one's Panic screen.
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")


def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def _copy(tmp_path):
    copy = tmp_path / "local" / "copy"
    copy.mkdir(parents=True)
    _git(copy.parent, "init", "-q", str(copy))
    (copy / "a.txt").write_text("alpha\n")
    _git(copy, "add", "-A")
    _git(copy, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "base")
    return copy


def _start(tmp_path, key="inv-d", **extra):
    gateway = domain.native_gateway(engine="vps")
    try:
        handle = gateway.start_run({"prompt": "p", "instructions": "i", "harnesses": ["codex"],
                                    "scope": {"kind": "project", "root": str(_copy(tmp_path))}, **extra},
                                   idempotency_key=key)
        return gateway, handle
    finally:
        gateway.close()


def _posts(host):
    return [call for call in host.state["calls"] if call["path"] == "/v2/runs" and call["method"] == "POST"]


def test_a_start_carries_one_absolute_deadline_never_past_its_earliest_bound_in_server_time(host, tmp_path):
    host.state["clock_skew"] = 3600.0  # the server's clock runs an hour ahead
    before = time.time()
    _gateway, handle = _start(tmp_path, maxSeconds=120)
    [post] = _posts(host)
    at = deadline._epoch(post["body"]["deadline"]["at"])
    record = deadline.read("inv-d")
    # The task bound (120 s from the start, not from `before`) is earlier than a period: the deadline is at most that,
    # said in the server's time.
    assert at <= record["bound_at"] + 3600.0 and at >= before + 3600.0 + 120 - 30
    assert record["run_id"] == handle["runId"] and record["installation_id"] == "inst-test"
    assert record["confirmed"]["revision"] == 0 and record["state"] == "confirmed"
    # "Stops no later than" = deadline.at + stopGraceSec (5 s on the stand), in this Mac's time: never past B.
    shown = deadline.view(record)["ends_at"]
    assert before + 100 < shown <= record["bound_at"] and record["grace"] == 5.0
    sent = deadline.view(record)["sent"]  # what this Mac staged for it: the card's Sent
    assert sent["files"] == 1 and sent["bytes"] == len("alpha\n") and sent["inputs"] == 0
    assert sent["instructions_bytes"] > len("i") and before <= sent["at"] <= time.time()
    assert at + 5 <= record["bound_at"] + 3600.0  # in server time too (B counts from the start, not from `before`)


@pytest.mark.parametrize("engine,code,update", [
    ({"no_deadline": True}, "remote_engine_cannot_keep_deadline", True),  # an engine before the opt-in
    ({"stop_grace": 31}, "remote_engine_deadline_contract_mismatch", True),  # declared outside its contract
    ({"stop_grace": None}, "remote_engine_deadline_contract_mismatch", True),
    ({"platform": "darwin"}, "remote_engine_platform_unsupported", False),  # updating would not help
])
def test_an_engine_that_cannot_keep_a_deadline_gets_no_remote_session(host, tmp_path, engine, code, update):
    host.state.update(engine)
    with pytest.raises(ClaudexorUnavailable) as caught:
        _start(tmp_path, key="inv-old")
    assert caught.value.code == code and getattr(caught.value, "unsent", False)
    assert ("claudexor update" in str(caught.value)) is update
    assert not _posts(host) and deadline.read("inv-old") is None
    assert not (host.remote_root / "inv-old").exists()  # nothing was staged either


def test_what_an_engine_stops_at_a_deadline_is_read_tolerantly_and_only_cgroup_takes_sessions(host, tmp_path):
    from ouroboros import remote_engines

    declared = {"name": deadline.CAPABILITY, "stopGraceSec": 15}
    assert deadline.boundary({"capabilities": [declared]}) == "marker"  # absent: the weaker promise
    assert deadline.boundary({"capabilities": [{**declared, "boundary": "cgroup"}]}) == "cgroup"
    assert deadline.boundary({"capabilities": [{**declared, "boundary": "jail"}]}) == "marker"
    assert remote_engines.check("vps")["deadline_boundary"] == "cgroup"
    remote_engines.retire("vps")
    for said in ("marker", None):  # a marker boundary, or one the engine does not name, leaves other work running
        host.state["boundary"] = said
        checked = remote_engines.check("vps")
        assert checked["deadline_boundary"] == "marker" and checked["deadline_code"] == "remote_engine_boundary_weak"
        assert "docker" in checked["deadline_message"] and "Nothing was sent" in checked["deadline_message"]
        remote_engines.retire("vps")
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    with pytest.raises(ClaudexorUnavailable) as refused:
        _start(tmp_path, key="inv-weak")
    assert refused.value.code == "remote_engine_boundary_weak" and getattr(refused.value, "unsent", False)
    assert not _posts(host) and deadline.read("inv-weak") is None


def test_a_receipt_without_its_deadline_is_read_once_and_a_404_leaves_the_own_record(host, tmp_path):
    host.state["start_without_deadline"] = True
    _gateway, handle = _start(tmp_path, key="inv-g")
    record = deadline.read("inv-g")
    assert record["state"] == "confirmed" and record["confirmed"]["revision"] == 0  # read from GET .../deadline
    assert [c for c in host.state["calls"] if c["method"] == "GET" and c["path"].endswith("/deadline")]
    host.state["deadline_absent"] = True  # a 404 there: the start stands on this record's own deadline
    _gateway, handle = _start(tmp_path / "second", key="inv-h")
    record = deadline.read("inv-h")
    assert record["run_id"] == handle["runId"] and record["confirmed"] is None and record["state"] == "unconfirmed"
    assert record["requested_at"] and deadline.view(record)["ends_at"] is None  # the card: "not confirmed yet"


@pytest.mark.parametrize("absent", ["PATCH", True])
def test_a_finished_run_without_a_deadline_is_nothing_to_renew_not_a_lost_connection(host, tmp_path, absent):
    _start(tmp_path, key="inv-a")
    host.state["deadline_absent"] = absent  # 404 run_deadline_absent on the set, or on the read as well
    assert deadline.renew_due(now=time.time() + 400, gateway_for=_gateway_for) == {"inv-a": "terminal"}
    record = deadline.read("inv-a")
    assert record["state"] == "terminal" and record["ended"] == "closed" and not record.get("unreachable")


def test_a_queued_start_is_kept_as_the_engine_holds_it_never_cancelled_or_sent_again(host, tmp_path):
    host.state["start_state"] = "queued"
    _gateway, handle = _start(tmp_path, key="inv-q")
    assert handle["runId"] and not host.state.get("cancels")
    assert len(_posts(host)) == 1 and deadline.read("inv-q")["run_id"] == handle["runId"]


def _gateway_for(_record):
    return domain.native_gateway(engine="vps")


def test_renewal_sets_absolutely_with_the_read_revision_and_a_long_limit_needs_the_owners_choice(host, tmp_path):
    _gateway, handle = _start(tmp_path, key="inv-r")
    run_id = handle["runId"]
    first = deadline.read("inv-r")["confirmed"]["local"]
    # A period or more is left and it is no later than the policy's bound: nothing is set.
    within = first + 5.0 - deadline.PERIOD_SEC - 30  # its end (+ the stand's 5 s grace) is 30 s past one period
    assert deadline.renew_due(now=within, gateway_for=_gateway_for) == {"inv-r": "kept"}
    assert not host.state.get("deadline_sets")
    later = time.time() + 400  # less than a period left now: one set, one period from then, with revision 0
    assert deadline.renew_due(now=later, gateway_for=_gateway_for) == {"inv-r": "set"}
    [sent] = host.state["deadline_sets"]
    assert sent["run"] == run_id and sent["revision"] == 1
    assert deadline._epoch(sent["at"]) > first
    # Someone set a far later deadline there: no choice of the owner names it, so the next pass brings it back to
    # one period (a long limit only by the owner's explicit will).
    host.state["deadlines"][run_id].update(at=deadline._iso(time.time() + 10 * deadline.PERIOD_SEC), revision=7)
    assert deadline.renew_due(now=later + 300, gateway_for=_gateway_for) == {"inv-r": "set"}
    back = host.state["deadline_sets"][-1]
    assert back["revision"] == 8 and deadline._epoch(back["at"]) < time.time() + 3 * deadline.PERIOD_SEC


def test_a_revision_conflict_rereads_and_recomputes(host, tmp_path, monkeypatch):
    _gateway, handle = _start(tmp_path, key="inv-c")
    run_id = handle["runId"]
    real = deadline.read_remote
    calls = []

    def racing(gateway, rid):
        answer = real(gateway, rid)
        if not calls:  # another writer moves the revision between our read and our set
            host.state["deadlines"][rid]["revision"] += 1
        calls.append(rid)
        return answer

    monkeypatch.setattr(deadline, "read_remote", racing)
    assert deadline.renew_due(now=time.time() + 400, gateway_for=_gateway_for) == {"inv-c": "set"}
    assert len(calls) == 2 and host.state["deadline_sets"][-1]["revision"] == 2


def test_finish_until_sets_that_time_and_stop_after_a_period_takes_it_back(host, tmp_path):
    _gateway, handle = _start(tmp_path, key="inv-f", maxSeconds=7200)
    until = time.time() + 3000
    outcome = deadline.change_policy("inv-f", deadline.POLICY_FINISH, finish_until=until, gateway_for=_gateway_for)
    assert outcome["outcome"] == "set" and outcome["view"]["policy"] == deadline.POLICY_FINISH
    assert abs(outcome["view"]["ends_at"] - until) < 30
    # The periodic rhythm keeps a finish time as it is.
    assert deadline.renew_due(now=time.time() + 400, gateway_for=_gateway_for) == {"inv-f": "kept"}
    back = deadline.change_policy("inv-f", deadline.POLICY_STOP, gateway_for=_gateway_for)
    assert back["outcome"] == "set" and back["view"]["ends_at"] < until - 1000  # explicit: it may shorten
    # A finish time past the session's own bound is clamped to that bound.
    far = deadline.change_policy("inv-f", deadline.POLICY_FINISH, finish_until=time.time() + 10 * 86400,
                                 gateway_for=_gateway_for)
    assert far["view"]["ends_at"] <= deadline.read("inv-f")["bound_at"] + 1


def test_after_panic_nothing_is_renewed_and_the_screen_names_what_is_unconfirmed(host, tmp_path):
    _gateway, _handle = _start(tmp_path, key="inv-p")
    deadline.change_policy("inv-p", deadline.POLICY_FINISH, finish_until=time.time() + 3000, gateway_for=_gateway_for)
    assert deadline.mark_owed() == 1
    (tmp_path / "panic_stop.flag").write_text("panic")
    sets = len(host.state.get("deadline_sets", []))
    assert deadline.renew_due(now=time.time() + 400, gateway_for=_gateway_for) == {}
    assert len(host.state.get("deadline_sets", [])) == sets
    [summary] = deadline.panic_summary()
    assert summary["computer"] == "vps" and summary["unconfirmed"] == 1 and summary["finishing"] == 1
    with pytest.raises(ValueError):
        deadline.change_policy("inv-p", deadline.POLICY_STOP, gateway_for=_gateway_for)


def test_an_unreachable_or_stopped_engine_leaves_its_deadline_and_is_said_so(host, tmp_path):
    _gateway, _handle = _start(tmp_path, key="inv-u")

    def gone(_record):
        raise ClaudexorUnavailable("remote_engine_not_running", "no engine")

    assert deadline.renew_due(now=time.time() + 400, gateway_for=gone) == {"inv-u": "remote_engine_not_running"}
    view = deadline.view(deadline.read("inv-u"))
    assert view["engine_not_running"] and view["unreachable_since"] and view["confirmed"]


def test_a_renewal_pass_reuses_only_the_exact_failed_binding(tmp_path, monkeypatch):
    ref = {"kind": "remote", "connection": "linux", "ssh_host": "owner@test.invalid",
           "engine_home": "/test/engine", "store": "one", "principal": PRINCIPAL}
    rows = [{"invocation_id": iid, "run_id": iid, "engine_ref": target} for iid, target in (
        ("a", ref), ("b", dict(ref)), ("c", {**ref, "store": "two"}),
        ("d", {**ref, "ssh_host": "owner@other.invalid"}))]
    monkeypatch.setattr(deadline, "live_records", lambda *_: rows)
    monkeypatch.setattr(deadline, "stop_wanted", lambda *_: False)
    monkeypatch.setattr(deadline, "_note", lambda *_a, **_kw: None)
    binds = []

    def unavailable(record):
        binds.append(record["invocation_id"])
        raise ClaudexorUnavailable("not_answering", "synthetic refusal")

    for _ in range(2):
        assert deadline.renew_due(tmp_path, gateway_for=unavailable) == dict.fromkeys("abcd", "not_answering")
    assert binds == list("acdacd")


def test_an_untrusted_computer_takes_no_new_session(host, tmp_path):
    host.set_rows([{**host.rows[0], "trusted": False}])
    with pytest.raises(ClaudexorUnavailable) as caught:
        _start(tmp_path, key="inv-t")
    assert caught.value.code == "remote_engine_untrusted" and not _posts(host)


def test_an_ignored_output_comes_home_before_the_host_copy_may_go_and_a_large_one_holds_it(host, tmp_path):
    from types import SimpleNamespace

    from ouroboros import remote_returns, remote_workspace

    copy = _copy(tmp_path)
    (copy / ".gitignore").write_text("build/\n.env\nnode_modules/\n")
    _git(copy, "add", "-A")
    _git(copy, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "ignore")
    gateway = domain.native_gateway(engine="vps")
    try:
        gateway.start_run({"prompt": "p", "instructions": "i", "harnesses": ["codex"],
                           "scope": {"kind": "project", "root": str(copy)}}, idempotency_key="inv-out")
    finally:
        gateway.close()
    work = host.remote_root / "inv-out" / "work"
    (work / "build").mkdir()
    (work / "build" / "report.html").write_text("<p>the result</p>")
    (work / "build" / "huge.bin").write_bytes(b"\0" * (remote_returns.IGNORED_FILE_MAX + 1))
    (work / ".env").write_text("TOKEN=never-home\n")
    (work / "node_modules" / "pkg").mkdir(parents=True)
    (work / "node_modules" / "pkg" / "index.js").write_text("cache")
    ref = {"kind": "remote", "connection": "vps", "ssh_host": "ouroboros@vds", "engine_home": str(host.engine_home),
           "store": "store-remote-1", "principal": PRINCIPAL, "remote_root": str(host.remote_root.parent)}
    entry = SimpleNamespace(execution_root=str(copy), invocation_id="inv-out")
    (work / "a.txt").write_text("alpha, changed there\n")  # one tracked change comes home in the patch
    result = remote_workspace.mirror_result(entry, ref, tmp_path / "capture-out")
    assert result["state"] == "applied", result
    returned = remote_returns.card_return_receipt(tmp_path / "capture-out")  # the card's Still to come
    assert returned["state"] == "applied" and returned["changed_files"] == 1 and returned["ignored"] == 1
    kept = tmp_path / "capture-out" / remote_returns.RETURNED_DIRNAME  # its readers find it there, never in the copy
    assert (kept / "build" / "report.html").read_text() == "<p>the result</p>"
    assert not (copy / "build" / "report.html").exists()
    assert not (copy / "build" / "huge.bin").exists() and not (copy / ".env").exists()
    assert not (copy / "node_modules").exists()
    assert result["ignored_returned"] == ["build/report.html"]
    assert [item["path"] for item in result["unreturned"]] == ["build/huge.bin"]
    assert {"build/huge.bin", ".env", "node_modules/"} <= set(result["ignored_not_retained"])
    # The host copy waits for the file that did not come back, until the owner lets it go.
    assert remote_returns.hold("inv-out") == "files_not_returned"
    row = SimpleNamespace(settled=True, snapshot_id="", patch_disposed=True, superseded_by="", patch_captured=True,
                          invocation_id="inv-out")
    assert remote_workspace._row_hold(row) == "files_not_returned"
    assert remote_returns.release("inv-out") == 1 and remote_workspace._row_hold(row) == ""


def test_a_queued_session_is_renewed_too_and_expires_unstarted_without_renewals(host, tmp_path):
    host.state["run_states"] = {}
    _gateway, handle = _start(tmp_path, key="inv-wait")
    run_id = handle["runId"]
    host.state["run_states"][run_id] = "queued"
    # The Mac keeps renewing while the run waits in the engine's queue: its deadline moves on.
    for step in (1, 2, 3):
        host.state["clock_skew"] = 400.0 * step
        assert deadline.renew_due(now=time.time() + 400.0 * step, gateway_for=_gateway_for) == {"inv-wait": "set"}
    assert len(host.state["deadline_sets"]) == 3
    # Silent Mac: past its deadline the queued run expires without its executor ever starting.
    host.state["clock_skew"] += 4 * deadline.PERIOD_SEC
    assert deadline.renew_due(gateway_for=_gateway_for) == {"inv-wait": "terminal"}
    assert deadline.read("inv-wait")["ended"] == "expired"
    host.state["run_states"][run_id] = "cancelled"
    with pytest.raises(ClaudexorUnavailable) as refused:  # an expired deadline is never set again
        deadline.set_remote(domain.native_gateway(engine="vps"), run_id, deadline._iso(time.time() + 60), 3)
    assert refused.value.code == "run_deadline_expired"
    assert deadline.snapshot(refused.value)["state"] == "expired", "the refusal carries the durable deadline"


def test_a_bound_already_reached_in_server_time_is_refused_before_anything_is_staged(host, tmp_path):
    with pytest.raises(ClaudexorUnavailable) as refused:
        _start(tmp_path, key="inv-late", maxSeconds=3)  # 3 s < half the round trip + 2 s + the 5 s stop grace
    assert refused.value.code == "remote_deadline_already_reached" and getattr(refused.value, "unsent", False)
    assert not _posts(host) and not (host.remote_root / "inv-late").exists()


def test_a_computer_added_with_its_host_alone_keeps_session_copies_in_that_users_home(host, tmp_path, monkeypatch):
    from ouroboros.gateway.engine_connections import test_session

    home = tmp_path / "ssh-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))  # the stand-in ssh runs the host's shell with this $HOME
    host.set_rows([{key: value for key, value in host.rows[0].items() if key != "remote_root"}])
    host.state["run_state"] = "succeeded"  # the engine's own terminal word
    # Add engine asks the Host alone
    assert test_session("vps", "codex", store=STORE, principal=PRINCIPAL, wait_sec=20)["ok"] is True
    [post] = _posts(host)
    assert post["body"]["scope"]["root"].startswith(f"{home}/ouroboros-runs/")


def test_add_computers_test_session_runs_one_tiny_session_and_says_its_answer(host, tmp_path):
    from ouroboros.gateway.engine_connections import TEST_PROMPT, test_session

    host.set_rows([{**host.rows[0], "trusted": False}])  # Add engine saved it untrusted: the trust is the request's
    host.set_trust({})
    host.state["run_state"] = "succeeded"  # the engine's own terminal words (delegate_custody.TERMINAL_STATES)
    other = test_session("vps", "codex", store="store-someone-else", principal=PRINCIPAL, wait_sec=20)  # another store
    assert other["ok"] is False and other["code"] == "remote_engine_identity_changed" and not _posts(host)
    answer = test_session("vps", "codex", store=STORE, principal=PRINCIPAL, wait_sec=20)
    assert answer == {**answer, "name": "vps", "harness": "codex", "ok": True, "state": "succeeded", "answer": "READY",
                      "host_copy": "removed"}
    [post] = _posts(host)
    assert post["body"]["prompt"] == TEST_PROMPT and post["body"]["harnesses"] == ["codex"]
    assert post["body"]["authPreference"] == "subscription"
    assert post["body"]["access"] == "readonly" and "deadline" in post["body"]  # the ordinary remote start
    assert not (host.remote_root / post["key"]).exists(), "its copy on the host goes once it ended there"
    [record] = deadline.records()
    assert record["state"] == "terminal" and record["ended"] == "test_session"  # nothing renews it afterwards
    from ouroboros import config

    folder = config.DATA_DIR / "state" / "remote_engines" / "vps" / "test-session"
    assert not list(folder.glob("test-*")), "its one-file copy goes once it returned"
    host.state["primary_output"], host.state["run_state"] = {"text": "", "truncated": False}, "failed"
    refused = test_session("vps", "codex", store=STORE, principal=PRINCIPAL, wait_sec=20)
    assert refused["ok"] is False and refused["code"] == "test_session_no_answer" and refused["state"] == "failed"
    assert refused["host_copy"] == "removed"
    host.state["run_state"] = "running"  # no answer in time: it may still run there, so its copy stays, named
    waiting = test_session("vps", "codex", store=STORE, principal=PRINCIPAL, wait_sec=1)
    assert waiting["code"] == "test_session_timeout" and waiting["host_copy"] == "kept"
    assert waiting["host_copy_path"].startswith(str(host.remote_root)) and pathlib.Path(waiting["host_copy_path"]).is_dir()
    host.state["no_deadline"] = True
    old = test_session("vps", "codex", store=STORE, principal=PRINCIPAL, wait_sec=20)
    assert old["ok"] is False and old["code"] == "remote_engine_cannot_keep_deadline"


def test_a_deadline_is_changed_only_while_armed_and_an_unknown_state_is_said_never_guessed(host, tmp_path):
    _gateway, handle = _start(tmp_path, key="inv-arm")
    run_id = handle["runId"]
    host.state["deadline_states"] = {run_id: "enforcing"}  # the engine is stopping it: nothing to renew
    assert deadline.renew_due(now=time.time() + 400, gateway_for=_gateway_for) == {"inv-arm": "enforcing"}
    view = deadline.view(deadline.read("inv-arm"))
    assert view["deadline_state"] == "enforcing" and not view["ended"] and not host.state.get("deadline_sets")
    host.state["deadline_states"] = {run_id: "paused"}  # a word outside the contract
    assert deadline.renew_due(now=time.time() + 400, gateway_for=_gateway_for) == {"inv-arm": "unknown"}
    view = deadline.view(deadline.read("inv-arm"))
    assert (view["deadline_state"], view["deadline_word"]) == ("unknown", "paused") and not host.state.get("deadline_sets")
    host.state["deadline_states"] = {run_id: "expired"}
    host.state["enforcement"] = {run_id: {"result": "unresolved", "reason": "a process of another user"}}
    assert deadline.renew_due(now=time.time() + 400, gateway_for=_gateway_for) == {"inv-arm": "terminal"}
    view = deadline.view(deadline.read("inv-arm"))
    assert (view["ended"], view["deadline_state"]) == ("expired", "expired")
    assert view["enforcement"] == {"result": "unresolved", "reason": "a process of another user"}


def test_a_change_the_deadline_refuses_keeps_what_its_snapshot_says(host, tmp_path, monkeypatch):
    _gateway, handle = _start(tmp_path, key="inv-race")
    run_id = handle["runId"]
    armed = deadline.read_remote

    def read_armed(gateway, rid):  # the read saw it armed; by the set the engine had begun to stop it
        answer = armed(gateway, rid)
        host.state["deadline_states"] = {rid: "enforcing"}
        return answer

    monkeypatch.setattr(deadline, "read_remote", read_armed)
    assert deadline.renew_due(now=time.time() + 400, gateway_for=_gateway_for) == {"inv-race": "enforcing"}
    record = deadline.read("inv-race")
    assert record["deadline_state"] == "enforcing" and record["state"] != "terminal" and record["confirmed"]["revision"] == 0
    monkeypatch.setattr(deadline, "read_remote", armed)
    host.state["deadline_states"] = {}
    host.state["record_unavailable"] = "PATCH"  # the engine could not save the record: nothing changed, ask again
    assert deadline.renew_due(now=time.time() + 400, gateway_for=_gateway_for) == {"inv-race": "record_unavailable"}
    record = deadline.read("inv-race")
    assert record["record_unavailable"] and not record.get("unreachable_since") and not host.state.get("deadline_sets")
    host.state["record_unavailable"] = False
    assert deadline.renew_due(now=time.time() + 400, gateway_for=_gateway_for) == {"inv-race": "set"}
    assert "record_unavailable" not in deadline.read("inv-race")


@pytest.mark.parametrize("refusal,code,words", [
    ({"post_unsupported": True}, "run_deadline_unsupported", "Updating it does not help"),
    ({"refuse_start": (409, "run_deadline_passed")}, "run_deadline_passed", "A new start gets a new deadline"),
])
def test_a_start_its_engine_accepted_nothing_for_is_definite_and_leaves_no_copy(host, tmp_path, refusal, code, words):
    host.state.update(refusal)
    with pytest.raises(ClaudexorUnavailable) as refused:
        _start(tmp_path, key="inv-no")
    assert refused.value.code == code and getattr(refused.value, "definite_refusal", False)
    assert not getattr(refused.value, "unsent", False), "its POST did leave; the engine accepted nothing"
    assert words in str(refused.value) and ("claudexor update" in str(refused.value)) is False
    record = deadline.read("inv-no")
    assert (record["state"], record["ended"]) == ("terminal", code), "nothing renews a start that never ran"
    assert not (host.remote_root / "inv-no").exists(), "the copy staged for it goes"
    assert deadline.panic_summary() == [], "the Panic screen names no session there"


@pytest.mark.parametrize("refusal,code", [({"record_unavailable": "POST"}, "run_deadline_record_unavailable"),
                                          ({"refuse_start": (409, "run_deadline_expired")}, "run_deadline_expired")])
def test_a_start_refusal_naming_no_job_of_its_store_keeps_it_unknown_with_its_copy(host, tmp_path, refusal, code):
    """A 503 record refusal may answer a start already accepted (its receipt could not read the deadline), and a bare
    409 expiry names no job of its store: neither closes the start, lets its copy go, ends its record or says a stage;
    its key is never sent again."""
    host.state.update(refusal)
    with pytest.raises(ClaudexorUnavailable) as refused:
        _start(tmp_path, key="inv-unsure")
    words = str(refused.value)
    assert refused.value.code == code and "is not confirmed" in words, words
    assert "nothing ran" not in words and "before a run" not in words, "no stage and no acceptance are claimed"
    assert not getattr(refused.value, "definite_refusal", False) and not getattr(refused.value, "unsent", False)
    assert deadline.read("inv-unsure")["state"] != "terminal"
    assert (host.remote_root / "inv-unsure").exists(), "a copy an accepted start may use stays"
    assert len(_posts(host)) == 1


_POSTED_REF = {"kind": "remote", "connection": "vps", "ssh_host": "vps", "engine_home": "/srv/claudexor",
               "store": STORE, "principal": PRINCIPAL}
_POSTED_AT = "2026-11-26T00:00:00Z"


def _posted(key):
    """A remote start's permission as it stands once its POST left (``start_deadline``, ``note_posting``)."""
    deadline._dir().mkdir(parents=True, exist_ok=True)
    with deadline._held():
        deadline._write({"invocation_id": key, "run_id": "", "connection": "vps", "engine_ref": dict(_POSTED_REF),
                         "policy": deadline.POLICY_STOP, "finish_until": None, "state": "unconfirmed",
                         "confirmed": None, "posted": time.time(), "requested_at": _POSTED_AT})


def _answer(status, code, **body):
    refusal = ClaudexorUnavailable(code, f"the engine refused this start ({code})", status_code=status)
    refusal.problem = {"code": code, "message": "refused", **body}
    return refusal


def test_only_a_job_its_own_store_names_makes_a_refused_start_accepted():
    """A 409 expiry naming a job of the engine's own store says it was accepted and ends its record as that job did;
    a job with no store named, with this store unknown, of another store, or no job at all says nothing is confirmed;
    one of its own store still live says it was accepted, with no end. None of these ends the record. A refusal before acceptance stays definite; one naming a job never is."""
    definite = deadline.start_proven_unrun

    def relation(context, store=STORE):
        return deadline.accepted_job(_answer(409, "run_deadline_expired", context=context), store)

    ours = {"jobId": "job-7", "state": "cancelled", "storeId": STORE}
    assert relation(ours) == ("job-7", "cancelled", "ours")
    assert relation(ours, store="")[2] == "unconfirmed", "this engine's store unknown: not confirmed"
    assert relation({"jobId": "job-7", "state": "cancelled"})[2] == "unconfirmed", "no store named: not confirmed"
    assert relation({**ours, "storeId": "another-store"})[2] == "foreign"
    assert relation({}) == ("", "", "")

    _posted("inv-acc")
    accepted = _answer(409, "run_deadline_expired", context=ours)
    assert deadline.start_refusal("inv-acc", accepted, store=STORE) is False and not definite(accepted)
    assert "accepted this session, and its deadline ended it there before a run was bound" in str(accepted)
    record = deadline.read("inv-acc")
    assert (record["state"], record["ended"], record["end_cause"], record["accepted_job"]) == (
        "terminal", "cancelled", "deadline_before_run", "job-7")
    assert record["run_id"] == "", "custody binds the job through its store's read, never from this answer"
    for key, body, store in (("inv-nostore", {"context": ours}, ""),
                             ("inv-unnamed", {"context": {"jobId": "job-8", "state": "cancelled"}}, STORE),
                             ("inv-other", {"context": {**ours, "storeId": "another-store"}}, STORE),
                             ("inv-bare", {}, STORE)):
        _posted(key)
        unproven = _answer(409, "run_deadline_expired", **body)
        assert deadline.start_refusal(key, unproven, store=store) is False and not definite(unproven), key
        assert "is not confirmed" in str(unproven) and "before a run" not in str(unproven), key
        assert deadline.read(key)["state"] != "terminal", key
    _posted("inv-live")
    live = _answer(409, "run_deadline_expired", context={**ours, "state": "queued"})
    assert deadline.start_refusal("inv-live", live, store=STORE) is False and not definite(live)
    assert deadline.read("inv-live")["state"] != "terminal", "a job not yet ended ends no record"
    assert "accepted this session" in str(live) and "before a run" not in str(live), "no end its job does not show"
    assert deadline.read("inv-live")["accepted_job"] == "job-7", "kept for its store's next read"
    _posted("inv-passed")
    passed = _answer(409, "run_deadline_passed")
    assert deadline.start_refusal("inv-passed", passed, store=STORE, engine_ref=_POSTED_REF, at=_POSTED_AT) is True
    assert definite(passed)
    assert deadline.read("inv-passed")["ended"] == "run_deadline_passed"
    _posted("inv-named")
    named = _answer(409, "run_deadline_passed", context={"jobId": "job-10", "state": "cancelled"})
    assert deadline.start_refusal("inv-named", named, store=STORE) is False and "is not confirmed" in str(named)
    named.definite_refusal = True  # whoever set it: a named job is read on its store, never closed as unsent
    assert not definite(named) and deadline.read("inv-named")["state"] != "terminal"


class _Engine:
    """A remote engine's store as its task group lists it (``remote_stops.find_started_runs``), nothing more."""
    stages_workspace, store_identity = True, STORE
    engine_ref = {"kind": "remote", "store": STORE, "workspace": "ws"}

    def __init__(self, members, job_runs=None):
        self.members, self.job_runs = members, dict(job_runs or {})

    def serves(self, *_route):
        return True

    def task_group_members(self, _group, *, expected_store=""):
        return list(self.members), {"complete": True, **({"job_runs": self.job_runs} if self.job_runs else {})}


def test_the_job_a_refused_start_named_is_bound_only_once_its_own_store_lists_it(monkeypatch, tmp_path):
    from ouroboros import remote_stops
    from ouroboros.delegate_accepted import accepted_after_refusal

    monkeypatch.setattr(remote_stops, "task_group_id", lambda invocation: f"group-{invocation}")
    record = {"invocation_id": "inv-g", "daemon_store_id": STORE, "engine_ref": dict(_Engine.engine_ref)}
    named = {**record, "accepted_job": "job-7"}
    assert remote_stops.locate_started(_Engine(["job-1", "job-7"]), named)[:3] == ("found", STORE, "job-7")
    missing = remote_stops.locate_started(_Engine(["job-1"]), named)
    assert (missing.outcome, missing.run_id) == ("unavailable", ""), "never the group's first job in its place"
    storeless = {**named, "daemon_store_id": "", "engine_ref": {"kind": "remote", "workspace": "ws"}}
    assert remote_stops.locate_started(_Engine(["job-7"]), storeless).outcome == "unavailable", "no store: unconfirmed"
    assert remote_stops.locate_started(_Engine(["job-1", "job-7"]), record).run_id == "job-1", "a lost answer's rule"
    other = _answer(409, "run_deadline_expired", context={"jobId": "job-7", "state": "cancelled",
                                                          "storeId": "another-store"})
    held, read = accepted_after_refusal(tmp_path, _Engine(["job-7"]), "inv-g", other)
    assert held is None and read["reason"] == "accepted_start_store_mismatch", "another store's job is not read here"
    # Once a run is bound to that job its store lists it by the run: the same member, found by its pair.
    paired = remote_stops.locate_started(_Engine(["job-1", "run-7"], {"job-7": "run-7"}), named)
    assert paired[:3] == ("found", STORE, "run-7"), "the named job, by the run its store bound to it"
    assert remote_stops.locate_started(_Engine(["job-1", "run-7"]), named).outcome == "unavailable", "no pair named"
    # The next ordinary read carries no answer: the job its 409 named, still queued, is kept on its permission.
    whole = {"kind": "remote", "connection": "vps", "ssh_host": "vps", "engine_home": "/srv/claudexor", "store": STORE,
             "workspace": "ws", "principal": PRINCIPAL}
    deadline._dir().mkdir(parents=True, exist_ok=True)
    with deadline._held():
        deadline._write({"invocation_id": "inv-g", "run_id": "", "connection": "vps", "engine_ref": whole,
                         "policy": deadline.POLICY_STOP, "finish_until": None, "state": "unconfirmed",
                         "confirmed": None, "posted": time.time()})
    queued = _answer(409, "run_deadline_expired", context={"jobId": "job-7", "state": "queued", "storeId": STORE})
    assert deadline.start_refusal("inv-g", queued, store=STORE) is False and deadline.read("inv-g")["state"] != "terminal"
    plain = {**record, "engine_ref": whole}
    assert remote_stops.locate_started(_Engine(["job-1", "job-7"]), plain).run_id == "job-7", "never the group's first"
    assert remote_stops.locate_started(_Engine(["job-1"]), plain).outcome == "unavailable", "unlisted: not confirmed"


def test_every_reader_takes_the_same_named_job_from_the_installations_permission():
    """``_named_run``, shared by the accepted-start read and Emergency Stop's: the job a refused start named, this
    read's or kept on its permission in the data root (no custody drive is asked), and the name its store lists it by;
    another store's permission names nothing. Data only: no engine, no custody."""
    from ouroboros import remote_stops

    whole = {"kind": "remote", "connection": "vps", "ssh_host": "vps", "engine_home": "/srv/claudexor", "store": STORE,
             "workspace": "ws", "principal": PRINCIPAL}
    assert remote_stops._named_run({"invocation_id": "inv-n", "accepted_job": "job-7"}, whole,
                                   {"job_runs": {"job-7": "run-7"}}) == ("job-7", "run-7"), "by its run once bound"
    assert remote_stops._named_run({"invocation_id": "inv-n"}, whole, {}) == ("", ""), "nothing kept: nothing named"
    deadline._dir().mkdir(parents=True, exist_ok=True)
    with deadline._held():
        deadline._write({"invocation_id": "inv-n", "run_id": "", "connection": "vps", "engine_ref": whole,
                         "policy": deadline.POLICY_STOP, "finish_until": None, "state": "unconfirmed",
                         "confirmed": None, "posted": time.time(), "accepted_job": "job-7"})
    assert remote_stops._named_run({"invocation_id": "inv-n"}, whole, {}) == ("job-7", "job-7"), "kept for any reader"
    assert remote_stops._named_run({"invocation_id": "inv-n"}, {**whole, "store": "another-store"}, {}) == ("", "")


def test_a_remote_start_is_never_sent_again_under_its_key_and_a_continuation_carries_its_own_deadline(host, tmp_path):
    _gateway, handle = _start(tmp_path, key="inv-once")
    with pytest.raises(ClaudexorUnavailable) as again:
        _start(tmp_path / "again", key="inv-once")
    assert again.value.code == "remote_start_not_replayed" and len(_posts(host)) == 1
    assert not getattr(again.value, "unsent", False) and not getattr(again.value, "definite_refusal", False)
    _start(tmp_path / "next", key="inv-next", continueFrom=handle["runId"])
    post = _posts(host)[-1]
    assert post["body"]["continueFrom"] == handle["runId"] and post["body"]["deadline"]["at"], \
        "a continuation never leans on its predecessor's deadline"


def test_the_runs_detail_says_whether_its_deadline_stopped_it_or_it_never_began(host, tmp_path):
    _gateway, first = _start(tmp_path, key="inv-q1")
    _gateway, second = _start(tmp_path / "two", key="inv-q2")
    host.state["run_states"] = {first["runId"]: "cancelled", second["runId"]: "cancelled"}
    expired = {"reason": "run_deadline_expired"}
    # Round 4: a run its deadline ended in the queue says it twice (errorCode and outcomeFacts); one it stopped once.
    host.state["run_details"] = {first["runId"]: {"errorCode": "run_deadline_expired", "errorStatus": 409,
                                                  "outcomeFacts": expired},
                                 second["runId"]: {"outcomeFacts": expired, "startedAt": "2026-11-22T10:00:00Z"}}
    gateway = domain.native_gateway(engine="vps")
    try:
        gateway.get_run(first["runId"])
        gateway.get_run(second["runId"])
    finally:
        gateway.close()
    one, two = (deadline.view(deadline.read(key)) for key in ("inv-q1", "inv-q2"))
    # The job's own code says its deadline ended it before any run; no stage is guessed from a missing start time.
    assert (one["ended"], one["end_cause"]) == ("cancelled", "deadline_before_run")
    # The reason alone, beside an optional start time: the deadline ended it, at a stage the answer does not prove.
    assert (two["ended"], two["end_cause"]) == ("cancelled", "deadline_ended")
    started = {"errorCode": "run_deadline_expired", "startedAt": "2026-11-22T10:00:00Z", "outcomeFacts": expired}
    assert deadline.end_cause(started) == "deadline_before_run", "a start time is no stage"
    assert deadline.end_cause({"outcomeFacts": {"reason": "input_required"}}) == ""


def test_only_the_engines_typed_stage_says_a_deadline_ended_a_job_in_its_queue():
    expired = {"reason": "run_deadline_expired"}
    queued = {"state": "cancelled", "errorCode": "run_deadline_expired", "outcomeFacts": expired,
              "failure": {"category": "cancelled", "phase": "queued", "code": None}}
    assert deadline.end_cause(queued) == "deadline_queued"
    assert deadline.end_cause({**queued, "startedAt": "2026-11-22T10:00:00Z"}) == "deadline_queued", (
        "the typed stage decides, never an optional start time")
    preparing = {**queued, "failure": {**queued["failure"], "phase": "preparing"}}
    assert deadline.end_cause(preparing) == "deadline_before_run", "its preparation had begun: not 'nothing ran'"
    ran = {"state": "cancelled", "outcomeFacts": expired,
           "failure": {"category": "cancelled", "phase": "harness", "code": "run_deadline_expired"}}
    assert deadline.end_cause(ran) == "deadline", "a run's own failure: its deadline stopped that run"
    stopped = {"state": "cancelled", "outcomeFacts": {"reason": "user_cancelled"},
               "failure": {"category": "cancelled", "phase": "queued", "code": None}}
    assert deadline.end_cause(stopped) == "", "an ordinary Stop of a queued job is no deadline"
    assert deadline.end_cause({"state": "cancelled", "outcomeFacts": expired}) == "deadline_ended", (
        "an earlier engine's answer: the cause, no stage")
    record = {"ended": "cancelled", "end_cause": "deadline_before_run"}
    assert deadline._end_as(record, "cancelled", "deadline_ended") is False, "a vaguer read keeps the known cause"
    assert deadline._end_as(record, "cancelled", "deadline_queued") is None and record["end_cause"] == "deadline_queued"


def _armed_and_due(tmp_path, key):
    _gateway, handle = _start(tmp_path, key=key)
    return handle["runId"], deadline.read(key)["confirmed"]


def test_a_renewal_its_runs_terminal_raced_ends_closed_and_a_refused_one_keeps_the_enforced_at(host, tmp_path):
    first, _ = _armed_and_due(tmp_path, "inv-r1")
    host.state["patch_race"] = {first: "terminal_first"}  # the terminal came before the decision: 409 closed
    assert deadline.renew_due(now=time.time() + 400, gateway_for=_gateway_for) == {"inv-r1": "terminal"}
    record = deadline.read("inv-r1")
    assert (record["ended"], record["deadline_state"], record["confirmed"]["revision"]) == ("closed", "closed", 0)
    second, _ = _armed_and_due(tmp_path / "two", "inv-r2")
    host.state["patch_race"] = {second: "published_first"}  # the set landed, then the terminal: 200, state closed
    assert deadline.renew_due(now=time.time() + 400, gateway_for=_gateway_for) == {"inv-r2": "terminal"}
    record = deadline.read("inv-r2")
    assert (record["ended"], record["confirmed"]["revision"]) == ("closed", 1)
    third, before = _armed_and_due(tmp_path / "three", "inv-r3")
    host.state["patch_race"] = {third: "restore_failed"}  # reached while published: a newer revision, the old at
    assert deadline.renew_due(now=time.time() + 400, gateway_for=_gateway_for) == {"inv-r3": "enforcing"}
    record = deadline.read("inv-r3")
    assert record["state"] != "terminal" and record["deadline_state"] == "enforcing"
    assert (record["confirmed"]["at"], record["confirmed"]["revision"]) == (before["at"], 1), "at is what is enforced"
    sets = len(host.state.get("deadline_sets", []))
    assert deadline.renew_due(now=time.time() + 400, gateway_for=_gateway_for) == {"inv-r3": "enforcing"}
    assert len(host.state.get("deadline_sets", [])) == sets, "nothing is set while the engine enforces it"


def test_a_renewal_refused_by_a_code_without_a_rule_is_said_by_that_code_never_as_an_outage(host, tmp_path):
    run_id, _ = _armed_and_due(tmp_path, "inv-u")
    host.state["patch_refusal"] = (409, "run_deadline_frozen")  # a code this client has no rule for
    assert deadline.renew_due(now=time.time() + 400, gateway_for=_gateway_for) == {"inv-u": "run_deadline_frozen"}
    view = deadline.view(deadline.read("inv-u"))
    assert view["refused_code"] == "run_deadline_frozen" and view["unreachable_since"] is None and not view["ended"]
    assert view["confirmed"], "the deadline it last confirmed still holds"
    host.state["patch_refusal"] = None
    assert deadline.renew_due(now=time.time() + 400, gateway_for=_gateway_for) == {"inv-u": "set"}
    assert deadline.view(deadline.read("inv-u"))["refused_code"] == ""


def test_a_normal_terminals_unresolved_remainder_is_the_wardens_detail_not_a_failed_stop(host, tmp_path):
    run_id, _ = _armed_and_due(tmp_path, "inv-w")
    detail = "left after the run's normal terminal: pid 4242 of another user not ruled out"
    host.state["deadline_states"] = {run_id: "closed"}
    host.state["enforcement"] = {run_id: {"result": "unresolved", "detail": detail}}
    assert deadline.renew_due(now=time.time() + 400, gateway_for=_gateway_for) == {"inv-w": "terminal"}
    view = deadline.view(deadline.read("inv-w"))
    assert (view["ended"], view["deadline_state"]) == ("closed", "closed")
    assert view["enforcement"] == {"result": "unresolved", "reason": detail}


def test_a_receipt_says_whose_deadline_is_enforced_a_continuations_own_or_an_inherited_one(host, tmp_path):
    first, _ = _armed_and_due(tmp_path, "inv-own")
    assert deadline.read("inv-own")["deadline_origin"] == "own"
    calls = len(host.state["calls"])
    _start(tmp_path / "next", key="inv-succ", continueFrom=first)
    record = deadline.read("inv-succ")
    assert record["deadline_origin"] == "successor" and record["confirmed"]["at"]
    assert not [call for call in host.state["calls"][calls:] if call["path"].endswith("/deadline")], \
        "a continuation's receipt carries its deadline: nothing more is read"
    parent_at = deadline._iso(time.time() + 200)  # a parent's deadline, earlier than this start asked for
    host.state["inherit"] = {"from": "run-parent-1", "at": parent_at}
    _start(tmp_path / "child", key="inv-inh")
    record = deadline.read("inv-inh")
    assert record["deadline_origin"] == "inherited" and record["confirmed"]["at"] == parent_at
    assert deadline.view(record)["ends_at"] < record["requested_local"], "the card says the enforced, earlier end"


def test_no_rerun_or_exact_retry_reaches_a_remote_engine_and_its_replay_refusal_is_typed(host, tmp_path):
    run_id, _ = _armed_and_due(tmp_path, "inv-rr")
    gateway = domain.native_gateway(engine="vps")
    try:
        calls = len(host.state["calls"])
        with pytest.raises(ClaudexorUnavailable) as refused:
            gateway.decide_run(run_id, {"action": "rerun"}, idempotency_key="rerun-1")
        assert refused.value.code == "remote_rerun_unsupported" and len(host.state["calls"]) == calls
        with pytest.raises(ClaudexorUnavailable) as engine:  # the engine's own answer, were one ever sent
            gateway._request("POST", f"/v2/runs/{run_id}/retry", json_body={}, headers={"Idempotency-Key": "r-2"})
        assert (engine.value.code, engine.value.status_code) == ("run_deadline_replay_refused", 409)
        assert engine.value.required_actions == ("start a new run with deadline.at",)
    finally:
        gateway.close()
    root = pathlib.Path(__file__).resolve().parents[1] / "ouroboros"
    builders = [path for path in root.rglob("*.py") if "/retry" in path.read_text(encoding="utf-8")
                and "/v2/runs" in path.read_text(encoding="utf-8")]
    assert builders == [], "no client path builds Claudexor's Exact Retry route"


def test_an_engine_just_started_is_looked_at_once_more_before_it_is_called_not_linux(host, tmp_path):
    host.state["platforms"] = ["darwin", "linux"]  # its startup check finished between the two handshakes
    _gateway, handle = _start(tmp_path, key="inv-late-cap")
    assert handle["runId"] and len(_posts(host)) == 1
    handshakes = [call for call in host.state["calls"] if call["path"] == "/v2/handshake"]
    assert len(handshakes) >= 2

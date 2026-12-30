"""Preflight and the real restart decision agree over exact pins; no daemon starts."""

import asyncio
import json
import pathlib
import platform
import sqlite3
import threading

import pytest

from ouroboros import claudexor_daemon, server_restart, store, store_switch, update_impact, update_qualification
from ouroboros.gateway import control
from supervisor import git_ops, update_merge
from tests.test_git_lock_owners import _commit, _repo


@pytest.fixture
def scene(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    pin = json.loads((pathlib.Path(__file__).resolve().parents[1] / "ouroboros/claudexor_runtime_pin.json").read_text(encoding="utf-8"))
    pin["release"].update(version="4.6.0", build_sha="a" * 40)
    target = _commit(repo, "update", {
        "ouroboros/claudexor_runtime_pin.json": json.dumps(pin),
        "README.md": "Desktop downloads bundle CPython 3.10.22 and SQLite 3.53.1.\n",
    })
    plan = {"target_sha": target, "merge_commit": target, "base_sha": "b" * 40, "kind": "clean"}
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    monkeypatch.setattr(server_restart, "_OWNER_STOP_BEGAN", threading.Event())
    monkeypatch.setattr(claudexor_daemon, "owned_daemon_provisioned", lambda **_kw: True)
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda **kw: pytest.fail("preflight cannot start an engine"))
    monkeypatch.setattr(update_merge, "plan_managed_update_merge", lambda **kw: plan)
    monkeypatch.setattr(update_qualification, "preflight_description",
                        lambda p, **kw: {"letter": None, "qualification": None})
    monkeypatch.setattr(server_restart, "_next_generation_pin", lambda: store_switch.next_engine_pin(repo, plan["merge_commit"]))
    stops = []
    monkeypatch.setattr(server_restart, "_stop_owned_daemon", lambda label: stops.append(label))
    return repo, plan, stops


class Gateway:
    def __init__(self, serving, active=None):
        self.engine_version, self.engine_build_sha = serving
        self.active = {"model": 2, "non_model": 3} if active is None else active
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.closed = True

    def daemon_status(self, **_kw):
        if isinstance(self.active, Exception):
            raise self.active
        return {"admission": {"active": self.active}}


@pytest.mark.parametrize("serving,action,direction", [
    (("4.6.0", "a" * 40), "keep", "unchanged"),
    (("4.5.0", "b" * 40), "replace", "forward"),
    (None, "unknown", "unknown"),
])
def test_preflight_and_restart_pin_decision_matrix(scene, monkeypatch, serving, action, direction):
    _repo, plan, stops = scene
    gateway = Gateway(serving) if serving else None

    def attach():
        if gateway is None:
            raise RuntimeError("engine unreachable")
        return gateway

    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", attach)
    response = asyncio.run(control.api_update_preflight(None))
    assert response.status_code == 200
    effects = json.loads(response.body)["effects"]
    assert effects["target_sha"] == plan["target_sha"]
    assert effects["engine"]["action"] == action and effects["engine"]["direction"] == direction
    assert effects["engine"]["data_direction"] == "forward_only"
    assert effects["active_work"]["total"] == (5 if serving else None)
    assert effects["runtime"]["installed"]["python"] == platform.python_version()
    assert effects["runtime"]["installed"]["sqlite"] == sqlite3.sqlite_version
    assert effects["runtime"]["bundle"]["sqlite"] == "3.53.1"
    assert effects["runtime"]["changed_by_apply"] is False
    assert stops == [] and (gateway is None or gateway.closed)
    server_restart._stop_owned_daemon_for_new_pin()
    assert bool(stops) is (action == "replace")


@pytest.mark.parametrize("active", [RuntimeError("cannot read"), {}, {"model": True, "non_model": 0}])
def test_unreadable_work_stays_unknown_without_hiding_the_pin(scene, monkeypatch, active):
    _repo, plan, _stops = scene
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda: Gateway(("4.5.0", "b" * 40), active))
    effects = update_impact.update_effects(plan)
    assert effects["engine"]["action"] == "replace"
    assert effects["active_work"]["status"] == "unknown" and effects["active_work"]["total"] is None


def test_confirmed_empty_work_is_zero(scene, monkeypatch):
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda: Gateway(("4.5.0", "b" * 40), {"model": 0, "non_model": 0}))
    effects = update_impact.update_effects(scene[1])
    assert effects["active_work"] == {"status": "known", "total": 0, "model": 0, "non_model": 0}


@pytest.mark.parametrize("pin", ['{"schema_version":1,"release":null}', "not JSON"])
def test_unknown_target_pin_preserves_the_restart_handoff(scene, monkeypatch, pin):
    repo, plan, stops = scene
    plan["merge_commit"] = plan["target_sha"] = _commit(repo, "unknown pin", {"ouroboros/claudexor_runtime_pin.json": pin})
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda: Gateway(("4.5.0", "b" * 40)))
    assert update_impact.update_effects(plan)["engine"]["action"] == "unknown"
    server_restart._stop_owned_daemon_for_new_pin()
    assert stops == []


def test_merge_and_replacement_disclose_their_own_pin(scene, monkeypatch):
    repo, plan, _stops = scene
    pin = json.loads((repo / "ouroboros/claudexor_runtime_pin.json").read_text(encoding="utf-8"))
    pin["release"]["version"] = "4.4.0"
    plan["merge_commit"] = _commit(repo, "local pin", {"ouroboros/claudexor_runtime_pin.json": json.dumps(pin)})
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda: Gateway(("4.5.0", "b" * 40)))
    monkeypatch.setattr(update_impact, "main_on_owned_engine", lambda: None)
    effects = update_impact.update_effects(plan)
    assert effects["engine"]["action"] == "keep" and effects["replacement_engine"]["action"] == "replace"
    # One sentence, one place: Apply's lower pin carries the rule's own lines, the words Restore says (Opus C9).
    from ouroboros.engine_pin_policy import engine_pin_lines

    assert effects["engine"]["lines"] == engine_pin_lines(effects["engine"]) and effects["engine"]["lines"]
    assert effects["replacement_engine"]["lines"] == [], "a forward pin says nothing here"


def test_the_live_pin_read_keeps_stop_aware_git(scene, monkeypatch):
    """Astra C10: Apply's and Restore's pin read runs through the tracked Git runner (Stop refuses or ends it), parsed
    by the one parser; a refused admission leaves the pin unknown, never invented."""
    from ouroboros import config
    from ouroboros.gateway import engine_connections

    repo, plan, _stops = scene
    monkeypatch.setattr(config, "REPO_DIR", repo)
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    monkeypatch.delenv("GIT_NO_LAZY_FETCH", raising=False)
    real, ran = git_ops._run_git_process_bounded, []

    def tracked(cmd, **kw):
        env = kw["env"]
        ran.append((cmd[1:3], env.get("GIT_NO_LAZY_FETCH"), env.get("GIT_ALLOW_PROTOCOL")))
        return real(cmd, **kw)

    monkeypatch.setattr(git_ops, "_run_git_process_bounded", tracked)
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: Gateway(("4.5.0", "b" * 40)))
    restore = engine_connections._remote_impact("HEAD", engine=True)
    assert restore["target"] == plan["target_sha"] and restore["engine"]["target"]["version"] == "4.6.0"
    assert (["rev-parse", "--verify"], "1", "") in ran
    assert (["cat-file", "-p"], "1", "") in ran
    ran.clear()
    assert update_impact.update_effects(plan)["engine"]["target"]["version"] == "4.6.0"
    assert (["cat-file", "-p"], None, "file") in ran, "Apply keeps its own transport"
    monkeypatch.setattr(git_ops, "_run_git_process_bounded", lambda *_a, **_kw: (127, b"", "admission closed by Stop"))
    impact = update_impact.engine_impact(repo, plan["target_sha"])
    assert impact["target"] is None and impact["action"] == "unknown" and impact["lines"]
    effects = update_impact.update_effects(plan)
    assert effects["engine"]["target"] is None and effects["engine"]["action"] == "unknown"


def test_bundle_unknown_is_not_filled_from_the_running_install(scene):
    repo, plan, _stops = scene
    target = _commit(repo, "no runtime claim", {"README.md": "No bundle metadata.\n"})
    assert update_impact._bundle_runtime(target)["sqlite"] is None
    assert update_impact._bundle_runtime(plan["target_sha"])["sqlite"] == "3.53.1"


def test_preflight_carries_its_exact_range_description_and_survives_its_failure(scene, monkeypatch):
    _repo, plan, _stops = scene
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda: Gateway(("4.6.0", "a" * 40)))
    seen = []

    def described(p, **_kw):
        seen.append((p["base_sha"], p["target_sha"]))
        return {"letter": {"text": "range letter"}, "qualification": {"base_sha": p["base_sha"], "target_sha": p["target_sha"]}}

    monkeypatch.setattr(update_qualification, "preflight_description", described)
    body = json.loads(asyncio.run(control.api_update_preflight(None)).body)
    assert seen == [(plan["base_sha"], plan["target_sha"])]
    assert body["qualification"] == {"base_sha": plan["base_sha"], "target_sha": plan["target_sha"]}
    assert body["letter"] == {"text": "range letter"} and body["effects"]["target_sha"] == plan["target_sha"]

    def unavailable(_p, **_kw):
        raise OSError("letter store unreadable")

    monkeypatch.setattr(update_qualification, "preflight_description", unavailable)
    response = asyncio.run(control.api_update_preflight(None))
    body = json.loads(response.body)
    assert response.status_code == 200 and body["merge_plan"] == plan
    assert body["letter"] is None and body["qualification"] is None, "unknown, never a refusal or a stale range"


# ---- Going back (item 28, owner option A 07.12.2026: warn loudly and concretely, never forbid) ----------------------

def _pin(version, sha="c" * 40):
    from types import SimpleNamespace

    return SimpleNamespace(version=version, build_sha=sha)


@pytest.mark.parametrize("main,clause", [
    (True, "Main runs on this engine, so Main does not answer while it cannot start."),
    (False, "Main runs on another route and keeps answering."),
    (None, None),
], ids=["main on this engine", "main elsewhere", "main unknown"])
def test_a_lower_pin_beside_a_newer_engine_says_both_versions_what_stops_it_and_the_way_out(main, clause):
    from ouroboros.engine_pin_policy import engine_pin_lines, engine_pin_transition

    lines = engine_pin_lines(engine_pin_transition(_pin("6.6.3"), ("6.6.4", "d" * 40)), main=main)
    assert lines[0] == "Claudexor 6.6.4 is serving now. The selected version pins the older 6.6.3, so 6.6.4 keeps serving."
    assert lines[1] == ("Once it stops (Quit, Restart Claudexor, Panic, or an engine exit such as a computer or container "
                        "restart; an Ouroboros crash does not stop it), 6.6.3 cannot start with the data 6.6.4 used; what "
                        "starts then is up to the selected version's own code: one that keeps a copy of 6.6.4 starts "
                        "that copy again, off its pin; an older one runs nothing on this engine until an update to a "
                        "version that pins 6.6.4 or newer.")
    assert lines[2:] == ([clause] if clause else [])


def test_an_explicit_engine_binary_qualifies_the_cold_start(monkeypatch, tmp_path):
    """Astra C8, N2: while OUROBOROS_CLAUDEXOR_BIN names the engine binary (the runtime's own override), a cold start
    runs that binary instead of the pin: "nothing runs until an update" is said of the pin alone and the binary gets
    its own conditional sentence; without it, the categorical sentence stands and nothing is added."""
    from ouroboros.engine_pin_policy import engine_pin_lines, engine_pin_transition

    binary = tmp_path / "claudexord"
    binary.write_text("", encoding="utf-8")
    kept = engine_pin_transition(_pin("6.6.3"), ("6.6.4", "d" * 40))
    monkeypatch.setenv("OUROBOROS_CLAUDEXOR_BIN", str(binary))
    assert engine_pin_lines(kept)[1].endswith(
        "6.6.3 cannot start with the data 6.6.4 used: on the pin alone, nothing runs on this engine until an update to "
        "a version that pins 6.6.4 or newer. A cold start here runs the binary OUROBOROS_CLAUDEXOR_BIN names instead, "
        "which starts only if it is 6.6.4 or newer.")
    said = " OUROBOROS_CLAUDEXOR_BIN overrides the pin here: a cold start runs the binary it names."
    assert engine_pin_lines(engine_pin_transition(_pin("6.6.3"), None), current_pin=_pin("6.6.4"))[0].endswith(said)
    monkeypatch.delenv("OUROBOROS_CLAUDEXOR_BIN")
    assert not any("OUROBOROS_CLAUDEXOR_BIN" in line for line in engine_pin_lines(kept))
    assert engine_pin_lines(kept)[1].endswith(
        "; an older one runs nothing on this engine until an update to a version that pins 6.6.4 or newer.")


@pytest.mark.parametrize("serving", [("6.6.3", "c" * 40), ("6.6.2", "d" * 40), ("6.6.3", "d" * 40), ("v6.6.4", "d" * 40)],
                         ids=["unchanged", "forward", "same release", "unordered"])
def test_an_unchanged_forward_or_unordered_pin_says_nothing(serving):
    from ouroboros.engine_pin_policy import engine_pin_lines, engine_pin_transition

    assert engine_pin_lines(engine_pin_transition(_pin("6.6.3"), serving), current_pin=_pin("6.6.4"), main=True) == []


def test_an_engine_that_did_not_answer_is_said_from_the_pins_alone():
    from ouroboros.engine_pin_policy import engine_pin_lines, engine_pin_transition

    silent = engine_pin_transition(_pin("6.6.3"), None)
    assert engine_pin_lines(silent, current_pin=_pin("6.6.4")) == [
        "Current code pins 6.6.4. The selected version pins 6.6.3. The engine's data minimum could not be checked. "
        "If 6.6.4 has opened this data, 6.6.3 cannot start with it."]
    for current in (_pin("6.6.3"), _pin("6.6.2"), None):  # not lower than this process's pin, or none: nothing
        assert engine_pin_lines(silent, current_pin=current, main=True) == []
    assert engine_pin_lines(engine_pin_transition(None, None), current_pin=_pin("6.6.4"), main=True) == []
    assert not any("stopped" in line for line in engine_pin_lines(silent, current_pin=_pin("6.6.4"), main=True))


def test_restore_reads_the_target_pin_against_one_attach_only_handshake(scene, monkeypatch):
    """The engine effect a Restore or vcs_rollback shows before its press: the target's pin (the one parser, read
    through the tracked Git runner) against the serving engine; an unanswered engine is said from the pins alone."""
    from types import SimpleNamespace

    from ouroboros import claudexor_runtime
    from ouroboros.gateways.claudexor import SHORT_POLL_TIMEOUT_SEC

    repo, plan, stops = scene  # the target pins 4.6.0
    monkeypatch.setattr(update_impact, "main_on_owned_engine", lambda: True)
    bounds = []
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway",
                        lambda **kw: bounds.append(kw) or Gateway(("4.7.0", "b" * 40)))
    impact = update_impact.engine_impact(repo, plan["target_sha"])
    assert bounds == [{"timeout_sec": SHORT_POLL_TIMEOUT_SEC}], "a dialog never waits a full read on a wedged engine"
    assert (impact["action"], impact["direction"], impact["source_sha"]) == ("keep", "backward", plan["target_sha"])
    assert impact["target"] == {"version": "4.6.0", "build_sha": "a" * 40} and impact["error"] == ""
    assert impact["lines"][0] == "Claudexor 4.7.0 is serving now. The selected version pins the older 4.6.0, so 4.7.0 keeps serving."
    assert impact["lines"][-1] == "Main runs on this engine, so Main does not answer while it cannot start."
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: Gateway(("4.6.0", "a" * 40)))
    assert update_impact.engine_impact(repo, plan["target_sha"])["lines"] == []  # the same pin: no alarm

    def unanswered(**_kw):
        raise RuntimeError("engine unreachable")

    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", unanswered)
    for current, said in (("4.7.0", True), ("4.6.0", False)):
        monkeypatch.setattr(claudexor_runtime, "get_runtime_manager", lambda current=current: SimpleNamespace(pin=_pin(current)))
        impact = update_impact.engine_impact(repo, plan["target_sha"])
        assert impact["serving"] is None and "engine unreachable" in impact["error"]
        assert bool(impact["lines"]) is said and (not said or impact["lines"][0].startswith("Current code pins 4.7.0."))
    monkeypatch.setattr(claudexor_daemon, "owned_daemon_provisioned", lambda **_kw: False)
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: pytest.fail("an unprovisioned home is never read"))
    assert update_impact.engine_impact(repo, plan["target_sha"])["lines"] == []  # no engine data here to be refused
    assert stops == []


@pytest.mark.parametrize("mode", ["recovery_only", "normal"])
def test_an_engine_in_journal_recovery_is_never_said_to_be_serving(scene, monkeypatch, mode):
    """Astra rv6 R2: a handshake in ``recovery_only`` mode proves a reachable engine that admits no work yet; the real
    read seam (``read_owned_gateway``) keeps that mode on the gateway, and the preview says what the pins show, never
    "is serving now". A normal handshake is the serving engine's."""
    from types import SimpleNamespace

    from ouroboros import claudexor_runtime
    from ouroboros.gateways import claudexor as wire

    repo, plan, _stops = scene  # the target pins 4.6.0

    class Answering(Gateway):  # the wire client, answering one handshake in ``mode``
        def __init__(self, _endpoint):
            super().__init__(("4.7.0", "b" * 40))

        def handshake(self, **_kw):
            return {"compatible": True, "protocolMajor": 3, "servingMode": mode,
                    "engine": {"version": "4.7.0", "sha": "b" * 40}}

        def close(self):
            self.closed = True

    monkeypatch.setattr(claudexor_daemon, "attach_home", lambda: None)
    monkeypatch.setattr(wire, "discover_daemon_at", lambda _home: SimpleNamespace(host="127.0.0.1", port=9))
    monkeypatch.setattr(wire, "ClaudexorGateway", Answering)
    monkeypatch.setattr("ouroboros.harness_program_facts.engine_ready", lambda _gateway: None)
    monkeypatch.setattr(claudexor_daemon, "get_owned_daemon",
                        lambda: SimpleNamespace(_remember_stop_targets=lambda _endpoint: None))
    monkeypatch.setattr(claudexor_runtime, "get_runtime_manager", lambda: SimpleNamespace(pin=_pin("4.7.0")))
    monkeypatch.setattr(update_impact, "main_on_owned_engine", lambda: None)
    impact = update_impact.engine_impact(repo, plan["target_sha"])
    assert ("is serving now" in " ".join(impact["lines"])) is (mode == "normal")
    if mode == "normal":
        assert impact["serving"] == {"version": "4.7.0", "build_sha": "b" * 40} and impact["error"] == ""
    else:
        assert impact["serving"] is None and "recovery_only" in impact["error"]
        assert impact["lines"] == ["Current code pins 4.7.0. The selected version pins 4.6.0. The engine's data "
                                   "minimum could not be checked. If 4.7.0 has opened this data, 4.6.0 cannot start "
                                   "with it."]


@pytest.mark.parametrize("remote_lines", [[], ["build-box: running sessions stop at the restart"]],
                         ids=["computers kept", "computers affected"])
def test_remote_impact_carries_the_engine_apart_from_connected_computers(scene, monkeypatch, remote_lines):
    from types import SimpleNamespace

    from ouroboros import config, maintenance_jobs, remote_engines
    from ouroboros.gateway import engine_connections

    repo, plan, _stops = scene
    monkeypatch.setattr(config, "REPO_DIR", repo)
    monkeypatch.setattr(remote_engines, "target_kinds", lambda repo_dir, sha: frozenset(remote_engines.BINDING_KINDS))
    monkeypatch.setattr(remote_engines, "downgrade_report", lambda kinds, **_kw: {"lines": list(remote_lines)})
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: Gateway(("4.7.0", "b" * 40)))
    monkeypatch.setattr(update_impact, "main_on_owned_engine", lambda: False)
    request = SimpleNamespace(query_params={"target": plan["target_sha"], "engine": "1"})
    answer = json.loads(asyncio.run(engine_connections.api_update_remote_impact(request)).body)
    # The connected computers' fields are exactly what they were; the engine is its own field beside them.
    assert (answer["target"], answer["supported"], answer["lines"]) == (plan["target_sha"], not remote_lines, remote_lines)
    assert answer["engine"]["direction"] == "backward" and answer["engine"]["source_sha"] == plan["target_sha"]
    assert answer["engine"]["lines"][0].startswith("Claudexor 4.7.0 is serving now.")
    assert answer["engine"]["lines"][-1] == "Main runs on another route and keeps answering."
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: Gateway(("4.5.0", "b" * 40)))
    assert engine_connections._remote_impact(plan["target_sha"], engine=True)["engine"]["lines"] == []  # forward: silent
    unresolved = engine_connections._remote_impact("no-such-ref", engine=True)["engine"]  # said, never silent (B3)
    assert unresolved["source_sha"] == "" and "no-such-ref did not resolve to a commit" in unresolved["error"]
    assert unresolved["lines"][0].startswith("The engine effect of this change could not be checked: the selected "
                                             "version could not be resolved.")
    # The saved calls a version from before their dense form cannot read, once there are any: said with their number.
    impact = lambda sha: engine_connections._remote_impact(sha, engine=True)["records"]["lines"]  # noqa: E731
    with store.open_store(config.DATA_DIR, write=True) as txn:
        maintenance_jobs.forget_in(txn, "call_records", "began", "totals")
    assert impact(plan["target_sha"]) == []
    maintenance_jobs.record(config.DATA_DIR, "call_records", began="2026-12-30T00:00:00Z")  # a walk that died before it counted
    assert ["saved model and tool calls of finished tasks until" in line for line in impact(plan["target_sha"])] == [True]
    maintenance_jobs.record(config.DATA_DIR, "call_records", totals={"calls": {"compressed": 4100, "saved_bytes": 7}})
    assert ["4,100 finished tasks" in line for line in impact(plan["target_sha"])] == [True]
    assert ["could not be checked" in line for line in impact("no-such-ref")] == [True]
    assert impact(_commit(repo, "knows the dense form", {"ouroboros/task_source_dense.py": "SCHEMA_VERSION = 2\n"})) == []
    # Update and Replace say the engine from their own preflight: without engine=1 no handshake and no field (C9).
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: pytest.fail("Update pays no handshake"))
    request = SimpleNamespace(query_params={"target": plan["target_sha"]})
    answer = json.loads(asyncio.run(engine_connections.api_update_remote_impact(request)).body)
    assert "engine" not in answer and (answer["supported"], answer["lines"]) == (not remote_lines, remote_lines)
    assert "4,100 finished tasks" in answer["records"]["lines"][0], "Replace lands on that version exactly and says it"


def test_an_inspection_tells_a_fresh_home_from_one_that_could_not_be_examined(tmp_path, monkeypatch):
    """Astra B3 and rv6 R2, at the production seams: the real provisioning helper over a descriptor whose stat fails
    (denied, or a file standing where its directory belongs) says the effect could not be checked, never "no engine
    data"; a fresh home stays quiet; the HTTP endpoint says a named target whose rev-parse fails. Each answer is lines
    only: Restore and the tool go on."""
    from types import SimpleNamespace

    from ouroboros import config, remote_engines
    from ouroboros.gateway import engine_connections

    repo = _repo(tmp_path)
    pin_file = pathlib.Path(__file__).resolve().parents[1] / "ouroboros/claudexor_runtime_pin.json"
    pin = json.loads(pin_file.read_text(encoding="utf-8"))
    pin["release"].update(version="3.10.0", build_sha="a" * 40)
    older = _commit(repo, "older", {"ouroboros/claudexor_runtime_pin.json": json.dumps(pin)})
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")  # the real home: DATA_DIR/claudexor
    (tmp_path / "data" / "claudexor").mkdir(parents=True)  # a spawn made it: no descriptor yet
    monkeypatch.delenv("OUROBOROS_CLAUDEXOR_ATTACH_HOME", raising=False)
    monkeypatch.setattr(config, "REPO_DIR", repo)
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    monkeypatch.setattr(update_impact, "main_on_owned_engine", lambda: None)
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: pytest.fail("no engine answers here"))
    monkeypatch.setattr(remote_engines, "downgrade_report", lambda kinds, **_kw: {"lines": []})
    assert update_impact.engine_impact(repo, older)["lines"] == [], "a fresh home: nothing to be refused"
    descriptor = claudexor_daemon.owned_descriptor_path()
    real_stat = pathlib.Path.stat

    def failing(error):
        def stat(self, *args, **kwargs):
            if self == descriptor:
                raise error
            return real_stat(self, *args, **kwargs)
        return stat

    for error in (PermissionError("the descriptor could not be examined"),
                  NotADirectoryError("a file stands where the descriptor's directory belongs")):
        with monkeypatch.context() as patch:
            patch.setattr(pathlib.Path, "stat", failing(error))
            impact = update_impact.engine_impact(repo, older)
        assert impact["lines"][0].startswith("The engine effect of this change could not be checked: this computer's "
                                             "engine could not be read.") and str(error) in impact["error"]
    assert not descriptor.exists()
    descriptor.parent.mkdir(parents=True, exist_ok=True)
    descriptor.write_text("{}", encoding="utf-8")  # provisioned now; still no pin to compare, so no handshake
    monkeypatch.setattr(git_ops, "git_capture", lambda *_a, **_k: (128, "", "fatal: a temporary Git read failure"))
    answer = json.loads(asyncio.run(engine_connections.api_update_remote_impact(
        SimpleNamespace(query_params={"target": older, "engine": "1"}))).body)["engine"]
    assert answer["source_sha"] == "" and "temporary Git read failure" in answer["error"]
    assert answer["lines"][0].startswith("The engine effect of this change could not be checked: the selected "
                                         "version could not be resolved.")


def test_an_engine_effect_that_could_not_be_checked_is_said_and_never_blocks(scene, monkeypatch):
    """Item 28 (Astra C4, Neon SHOULD-FIX 2, Fable C-1): a read that leaves the effect unknown is said as such in the
    answer's own lines (an HTTP 200 the dialog and the tool show), never an empty paragraph and never a refusal; no
    handshake without a target pin to compare; every read stays inside the never-raises guard."""
    from types import SimpleNamespace

    from ouroboros import claudexor_runtime, config, remote_engines
    from ouroboros.gateway import engine_connections

    repo, plan, _stops = scene
    monkeypatch.setattr(config, "REPO_DIR", repo)
    monkeypatch.setattr(remote_engines, "target_kinds", lambda repo_dir, sha: frozenset(remote_engines.BINDING_KINDS))
    monkeypatch.setattr(remote_engines, "downgrade_report", lambda kinds, **_kw: {"lines": []})
    monkeypatch.setattr(update_impact, "main_on_owned_engine", lambda: True)
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: pytest.fail("no pin, no handshake"))
    unreadable = _commit(repo, "a pin this reader refuses", {"ouroboros/claudexor_runtime_pin.json": "not JSON"})
    absent = _commit(repo, "no pin file", delete=["ouroboros/claudexor_runtime_pin.json"])
    for sha in (unreadable, absent):
        impact = engine_connections._remote_impact(sha, engine=True)["engine"]
        assert impact["target"] is None and impact["action"] == "unknown"
        assert impact["lines"] == [
            "The engine effect of this change could not be checked: the selected version's Claudexor pin could not be "
            "read. Engine data cannot be downgraded: if the selected version pins an older Claudexor than the one that "
            "used this data, its engine cannot start here.",
            "Main runs on this engine, so Main does not answer while it cannot start."]
    assert "managed runtime pin is unreadable" in update_impact.engine_impact(repo, unreadable)["error"]

    def raising(*_a, **_k):
        raise OSError("fixture: unreadable")

    monkeypatch.setattr(claudexor_daemon, "owned_daemon_provisioned", raising)  # the home itself: unknown, not empty
    impact = update_impact.engine_impact(repo, plan["target_sha"])
    assert impact["lines"][0].startswith("The engine effect of this change could not be checked: this computer's "
                                         "engine could not be read.") and "fixture: unreadable" in impact["error"]
    monkeypatch.setattr(claudexor_daemon, "owned_daemon_provisioned", lambda **_kw: True)
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", raising)  # silent engine, and this pin unreadable too
    monkeypatch.setattr(claudexor_runtime, "get_runtime_manager", raising)
    assert update_impact.engine_impact(repo, plan["target_sha"])["lines"][0].startswith(
        "The engine effect of this change could not be checked: the engine did not answer and this version's own "
        "Claudexor pin could not be read.")
    # A pin that reads and is not below this process's own stays quiet; an unprovisioned home has nothing to refuse.
    monkeypatch.setattr(claudexor_runtime, "get_runtime_manager", lambda: SimpleNamespace(pin=_pin("4.6.0")))
    assert update_impact.engine_impact(repo, plan["target_sha"])["lines"] == []
    monkeypatch.setattr(claudexor_daemon, "owned_daemon_provisioned", lambda **_kw: False)
    assert update_impact.engine_impact(repo, unreadable)["lines"] == []


_ENGINE, _CLOUD = "claudexor::codex=gpt-6.2-sol", "openai/gpt-6.2"


@pytest.mark.parametrize("chat,role,expected", [
    (None, (_ENGINE, False), True),
    (None, (_CLOUD, False), False),
    ((_ENGINE, False), (_CLOUD, False), True),
    ((_CLOUD, False), (_ENGINE, False), False),
    (None, ("claudexor@default::codex=gpt-6.2-sol", False), True),
    (None, ("claudexor@build-box::codex=gpt-6.2-sol", False), False),
    ((_ENGINE, True), (_ENGINE, False), False),
], ids=["chat follows a role on this engine", "chat follows a cloud role", "chat chose this engine under a cloud role",
        "chat chose a cloud model under a role on this engine", "owned engine by name", "remote engine", "local lane"])
def test_the_main_chat_depends_on_this_engine_through_the_route_its_work_runs_on(monkeypatch, chat, role, expected):
    """Item 28 (Astra C2): the composer's choice for the Main chat routes its new work as admission binds it
    (``route_choice.capture_lead``), else Main's followed role; read by the one route grammar."""
    from ouroboros import composer_cognition, engine_pin_policy, route_choice

    choice = {"kind": "model", "model": chat[0], "use_local": chat[1]} if chat else {"kind": "main"}
    follow = route_choice.following_route  # the settings loader itself follows other roles' routes

    def main_follows(answer):
        return lambda role_name, *a, **k: answer(role_name) if role_name == "main" else follow(role_name, *a, **k)

    monkeypatch.setattr(composer_cognition, "main_chat_choice", lambda *_a, **_k: {"model_choice": choice})
    monkeypatch.setattr(route_choice, "following_route", main_follows(lambda _main: role))
    assert engine_pin_policy.main_on_owned_engine() is expected

    def unreadable(*_a, **_k):
        raise OSError("settings unreadable")

    for name, module, broken in (("main_chat_choice", composer_cognition, unreadable),
                                 ("following_route", route_choice, main_follows(unreadable))):
        with monkeypatch.context() as patch:
            patch.setattr(module, name, broken)
            if chat and name == "following_route":
                continue  # a chat with its own model never asks the role
            assert engine_pin_policy.main_on_owned_engine() is None, f"unreadable {name}: unknown, never a guess"


def test_the_before_the_move_sentence_leaves_what_starts_after_a_stop_to_the_targets_own_code():
    """Item 28, PR D: the outgoing code cannot know whether the target keeps the newer build's copy, so the one clause
    says both outcomes and inspects nothing; a forward pin says nothing at all. With the record standing in for a
    silent engine, the newer side is what served this data, never what serves now."""
    from ouroboros.engine_pin_policy import engine_pin_lines, engine_pin_transition

    backward = engine_pin_transition(_pin("6.6.3"), ("6.6.4", "d" * 40))
    clause = "what starts then is up to the selected version's own code: one that keeps a copy of 6.6.4 starts that copy"
    assert clause in engine_pin_lines(backward)[1] and "6.6.3 cannot start with the data 6.6.4 used" in engine_pin_lines(
        backward)[1]
    assert engine_pin_lines(engine_pin_transition(_pin("6.6.5"), ("6.6.4", "d" * 40)), main=True) == []
    recorded = engine_pin_lines(backward, served_at="2026-12-08T10:00:00+00:00", subject="This version")
    assert recorded[0] == ("Claudexor 6.6.4 served this computer's engine data (recorded 2026-12-08 10:00 UTC). "
                           "This version pins the older 6.6.3.")
    assert "is serving now" not in " ".join(recorded) and "this version's own code" in recorded[1]


def _served_record(root, version="4.7.0", build="b" * 40):
    home = root / "claudexor"
    home.mkdir(parents=True, exist_ok=True)
    (home / "ouroboros-served-engine.json").write_text(json.dumps({
        "_schema_version": 1, "version": version, "build_sha": build, "protocol_major": 3,
        "recorded_at": "2026-12-08T10:00:00+00:00"}), encoding="utf-8")
    return home / "ouroboros-served-engine.json"


@pytest.mark.parametrize("provisioned", [True, False], ids=["silent engine", "no descriptor"])
def test_a_silent_engine_with_a_record_is_said_from_the_record_never_as_a_fresh_home(scene, monkeypatch, tmp_path,
                                                                                    provisioned):
    """Restore's preview when the engine does not answer: the record of the release that served this data stands in
    (said as having served it, never as serving now, and ``serving`` stays the handshake's); without a descriptor the
    home is fresh only when no record names a release either."""
    from ouroboros import config

    repo, plan, _stops = scene  # the target pins 4.6.0
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(claudexor_daemon, "owned_daemon_provisioned", lambda **_kw: provisioned)
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway",
                        lambda **_kw: (_ for _ in ()).throw(RuntimeError("engine unreachable")))
    monkeypatch.setattr(update_impact, "main_on_owned_engine", lambda: None)
    _served_record(tmp_path / "data")
    impact = update_impact.engine_impact(repo, plan["target_sha"])
    assert impact["serving"] is None and impact["direction"] == "unknown"
    assert impact["lines"][0] == ("Claudexor 4.7.0 served this computer's engine data (recorded "
                                  "2026-12-08 10:00 UTC). The selected version pins the older 4.6.0.")
    assert "4.6.0 cannot start with the data 4.7.0 used" in impact["lines"][1]
    _served_record(tmp_path / "data", version="4.6.0", build="a" * 40)
    assert update_impact.engine_impact(repo, plan["target_sha"])["lines"] == [], "the target pins what served: no alarm"


def test_an_unreadable_record_behind_a_silent_engine_is_unchecked_and_a_resolution_failure_stays_said(
        scene, monkeypatch, tmp_path):
    from ouroboros import config

    repo, plan, _stops = scene
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(claudexor_daemon, "owned_daemon_provisioned", lambda **_kw: False)
    monkeypatch.setattr(update_impact, "main_on_owned_engine", lambda: None)
    record = _served_record(tmp_path / "data")
    record.unlink()
    record.mkdir()  # a record that exists but cannot be read: unknown, never a fresh home
    impact = update_impact.engine_impact(repo, plan["target_sha"])
    assert impact["lines"] == [
        "The engine effect of this change could not be checked: the record of the engine that served this data could "
        "not be read. Engine data cannot be downgraded: if the selected version pins an older Claudexor than the one "
        "that used this data, its engine cannot start here."]
    record.rmdir()
    _served_record(tmp_path / "data")
    unresolved = update_impact.engine_impact(repo, "", unresolved="no commit named v9")
    assert unresolved["lines"][0].startswith("The engine effect of this change could not be checked: the selected "
                                             "version could not be resolved.")
    assert "no commit named v9" in unresolved["error"]


@pytest.mark.parametrize("engine", ["no descriptor", "silent", "recovery_only"])
def test_apply_and_replace_stand_in_for_a_stopped_or_recovering_engine_as_restore_does(scene, monkeypatch, tmp_path,
                                                                                        engine):
    """Apply and Replace say a lower target pin's cost from the one stand-in Restore uses: a
    normal-mode handshake, else the record of what served this data (said as having served it), else this process's
    pin, conditionally; a fresh home (no descriptor, no record) says nothing on any door."""
    from ouroboros import config

    repo, plan, _stops = scene  # the target pins 4.6.0

    class Recovering(Gateway):
        serving_mode = "recovery_only"

    def attach(**_kw):
        if engine == "recovery_only":
            return Recovering(("4.7.0", "b" * 40))
        raise RuntimeError("engine unreachable")

    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(claudexor_daemon, "owned_daemon_provisioned", lambda **_kw: engine != "no descriptor")
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", attach)
    monkeypatch.setattr(update_impact, "main_on_owned_engine", lambda: None)
    record = _served_record(tmp_path / "data")  # 4.7.0 served this data
    effects = update_impact.update_effects(plan)
    restore = update_impact.engine_impact(repo, plan["target_sha"])
    assert restore["lines"][0] == ("Claudexor 4.7.0 served this computer's engine data (recorded "
                                   "2026-12-08 10:00 UTC). The selected version pins the older 4.6.0.")
    assert effects["engine"]["lines"] == effects["replacement_engine"]["lines"] == restore["lines"]
    record.unlink()
    effects = update_impact.update_effects(plan)
    restore = update_impact.engine_impact(repo, plan["target_sha"])
    assert effects["engine"]["lines"] == effects["replacement_engine"]["lines"] == restore["lines"]
    if engine == "no descriptor":
        assert restore["lines"] == [], "a fresh home: no engine data here to be refused"
    else:  # this process's pin, conditionally
        said = restore["lines"][0]
        assert said.startswith("Current code pins ") and "The selected version pins 4.6.0." in said, said

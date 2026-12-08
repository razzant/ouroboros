"""Preflight and the real restart decision agree over exact pins; no daemon starts."""

import asyncio
import json
import pathlib
import platform
import sqlite3
import threading

import pytest

from ouroboros import claudexor_daemon, server_restart, store_switch, update_impact, update_qualification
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
    monkeypatch.setattr(claudexor_daemon, "owned_daemon_provisioned", lambda: True)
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
    effects = update_impact.update_effects(plan)
    assert effects["engine"]["action"] == "keep" and effects["replacement_engine"]["action"] == "replace"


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
                        "restart; an Ouroboros crash does not stop it), 6.6.3 cannot start with the data 6.6.4 used, and "
                        "nothing runs on this engine until an update to a version that pins 6.6.4 or newer.")
    assert lines[2:] == ([clause] if clause else [])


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
    """The engine effect a Restore or vcs_rollback shows before its press: the target's pin (one reader,
    ``store_switch.next_engine_pin``) against the serving engine; an unanswered engine is said from the pins alone."""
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
    monkeypatch.setattr(claudexor_daemon, "owned_daemon_provisioned", lambda: False)
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: pytest.fail("an unprovisioned home is never read"))
    assert update_impact.engine_impact(repo, plan["target_sha"])["lines"] == []  # no engine data here to be refused
    assert stops == []


@pytest.mark.parametrize("remote_lines", [[], ["build-box: running sessions stop at the restart"]],
                         ids=["computers kept", "computers affected"])
def test_remote_impact_carries_the_engine_apart_from_connected_computers(scene, monkeypatch, remote_lines):
    from types import SimpleNamespace

    from ouroboros import config, remote_engines
    from ouroboros.gateway import engine_connections

    repo, plan, _stops = scene
    monkeypatch.setattr(config, "REPO_DIR", repo)
    monkeypatch.setattr(remote_engines, "target_kinds", lambda repo_dir, sha: frozenset(remote_engines.BINDING_KINDS))
    monkeypatch.setattr(remote_engines, "downgrade_report", lambda kinds, **_kw: {"lines": list(remote_lines)})
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: Gateway(("4.7.0", "b" * 40)))
    monkeypatch.setattr(update_impact, "main_on_owned_engine", lambda: False)
    request = SimpleNamespace(query_params={"target": plan["target_sha"]})
    answer = json.loads(asyncio.run(engine_connections.api_update_remote_impact(request)).body)
    # The connected computers' fields are exactly what they were; the engine is its own field beside them.
    assert (answer["target"], answer["supported"], answer["lines"]) == (plan["target_sha"], not remote_lines, remote_lines)
    assert answer["engine"]["direction"] == "backward" and answer["engine"]["source_sha"] == plan["target_sha"]
    assert answer["engine"]["lines"][0].startswith("Claudexor 4.7.0 is serving now.")
    assert answer["engine"]["lines"][-1] == "Main runs on another route and keeps answering."
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: Gateway(("4.5.0", "b" * 40)))
    assert engine_connections._remote_impact(plan["target_sha"])["engine"]["lines"] == []  # a forward pin: silent
    assert engine_connections._remote_impact("no-such-ref")["engine"]["lines"] == []  # unresolvable: no version read


@pytest.mark.parametrize("model,local,expected", [
    ("claudexor::codex=gpt-6.2-sol", False, True),
    ("claudexor@default::codex=gpt-6.2-sol", False, True),
    ("claudexor@build-box::codex=gpt-6.2-sol", False, False),
    ("openai/gpt-6.2", False, False),
    ("claudexor::codex=gpt-6.2-sol", True, False),
], ids=["owned engine", "owned engine by name", "remote engine", "network model", "local lane"])
def test_main_depends_on_this_engine_only_through_its_own_route(monkeypatch, model, local, expected):
    from ouroboros import engine_pin_policy, route_choice

    monkeypatch.setattr(route_choice, "following_route", lambda role, *_a, **_k: (model, local) if role == "main" else None)
    assert engine_pin_policy.main_on_owned_engine() is expected

    def unreadable(*_a, **_k):
        raise OSError("settings unreadable")

    monkeypatch.setattr(route_choice, "following_route", unreadable)
    assert engine_pin_policy.main_on_owned_engine() is None

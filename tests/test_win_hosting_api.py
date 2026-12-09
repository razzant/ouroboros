"""Windows hosting: the owner routes under /api/windows-hosting/ and the operations behind them.

Every route is mounted on every platform; off Windows the status says ``supported: false`` and every POST is 501.
Setup and Undo answer 202 at once and run one elevated launch in a worker thread; the medium-integrity process reads
the result back, keeps the receipt in its own owner-only state file and re-observes the computer. Detection and the
elevated launch are replaced by fakes here, so nothing touches the operating system.
"""

from __future__ import annotations

import base64
import copy
import json
import os
import pathlib
import stat
import threading
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from ouroboros import (
    desktop_autostart,
    packaged_cli,
    packaged_cli_install,
    peer_door,
    server_auth,
    win_hosting,
    win_hosting_script,
)
from ouroboros import win_hosting_setup as hosting_setup
from ouroboros.gateway import win_hosting as routes

FIXTURES = pathlib.Path(__file__).parent / "fixtures" / "win_hosting"
KEYS = [line for line in (FIXTURES / "client_keys.pub").read_text(encoding="ascii").splitlines() if line]
USER_SID = "S-1-5-21-1004336348-1177238915-682003330-1001"
PREFIX = "/api/windows-hosting"
TOKENS = [f"GET {PREFIX}/status", f"POST {PREFIX}/enable", f"POST {PREFIX}/setup", f"POST {PREFIX}/undo",
          f"POST {PREFIX}/authorize-key", f"POST {PREFIX}/commands"]
BODIES = {"enable": {"enabled": True}, "setup": {}, "undo": {}, "authorize-key": {"key": KEYS[0]}, "commands": {}}


def _view(*missing, admin=True, ownership="ours", own_install=True, cli="ready"):
    items = [{"id": name, "state": "missing", "code": "x"} for name in missing]
    items.append({"id": "cli_installed", "state": cli, "code": "installed" if cli == "ready" else "not_installed"})
    return {"supported": True, "items": items, "hosting": False, "receipt_present": False, "first_connect": None,
            "account": {"sid": USER_SID, "name": "anton", "is_admin_target": admin, "uac_admin": admin,
                        "elevation_type": 3 if admin else 1},
            "server": {"ownership": ownership, "own_install": own_install}}


@pytest.fixture
def host(tmp_path, monkeypatch):
    from ouroboros import config as cfg

    monkeypatch.setattr(cfg, "DATA_DIR", tmp_path, raising=True)
    monkeypatch.setattr(cfg, "SETTINGS_PATH", tmp_path / "settings.json", raising=True)
    cfg.reset_runtime_mode_baseline_for_tests()
    monkeypatch.setattr(win_hosting, "supported", lambda: True)
    monkeypatch.setattr(hosting_setup, "_OPS", hosting_setup._Operations())
    monkeypatch.setattr(hosting_setup, "_result_custody_problem", lambda fd, user_sid: "")
    state = SimpleNamespace(root=tmp_path, launches=[], view=_view("service_running_auto", "firewall_rule",
                                                                    "key_authorized"),
                            after=None, detects=0)

    def detect(root, **_kwargs):
        state.detects += 1
        view = copy.deepcopy(state.after if (state.after is not None and state.launches) else state.view)
        stored = win_hosting.load_state(root)  # as the real detection reads them
        return {**view, "hosting": stored["hosting"], "receipt_present": stored["receipt"] is not None}

    monkeypatch.setattr(win_hosting, "detect", detect)
    monkeypatch.setattr(win_hosting, "read_account", lambda: {"sid": USER_SID, "name": "anton",
                                                              "profile": str(tmp_path / "profile"), "error": ""})
    monkeypatch.setattr(peer_door, "_HOSTING", set())
    yield state
    hosting_setup.wait_operation(10)
    cfg.reset_runtime_mode_baseline_for_tests()


def _client(root: pathlib.Path) -> TestClient:
    app = Starlette(routes=routes.win_hosting_routes())
    app.state.drive_root = root
    return TestClient(app)


def _launcher(state, *, error=0, exit_code=0, result=None, gate=None):
    def launch(stage: pathlib.Path, bootstrap: str) -> dict:
        state.launches.append({"stage": stage, "bootstrap": bootstrap,
                               "params": json.loads((stage / "params.json").read_bytes())})
        if gate is not None:
            gate.wait(10)
        if result is not None:
            data = result if isinstance(result, bytes) else json.dumps(result).encode("utf-8")
            (stage / "result.json").write_bytes(data)
        return {"error": error, "exit_code": exit_code}

    return launch


def _applied_result(**changes) -> dict:
    result = {"version": 1, "kind": "setup", "complete": True, "outcome": "applied", "error": "",
              "actions": {"service": "applied", "firewall": "applied", "admin_key": "applied"},
              "baseline": {"capability_installed_by_us": False, "service_existed": True, "start_type_before": "Manual",
                           "status_before": "Stopped", "rule_existed": True, "rule_enabled_before": True,
                           "rule_profile_before": ["Any"], "network_before": [], "group_added": False,
                           "own_install": False, "admin_keys_existed": False},
              "key_lines_added": [win_hosting.line_sha256(KEYS[0])], "config_lines_added": [],
              "sshd_config_sha256_before": "aa" * 32, "sshd_config_sha256_after": "aa" * 32, "sshd_T": ""}
    result.update(changes)
    return result


def _operation(client) -> dict:
    assert hosting_setup.wait_operation(10)
    return client.get(f"{PREFIX}/status").json()["operation"]


def _events(root: pathlib.Path) -> list[dict]:
    path = root / "logs" / "events.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def test_routes_mounted_and_indexed_on_every_platform(tmp_path):
    from ouroboros.gateway.endpoint_index import HTTP_ENDPOINTS, HTTP_SHAPES
    from ouroboros.gateway.router import collect_routes

    def tokens(table):
        return {f"{method} {route.path}" for route in table
                for method in (getattr(route, "methods", None) or ()) if method not in {"HEAD", "OPTIONS"}}

    assert tokens(routes.win_hosting_routes()) == set(TOKENS)
    assert set(TOKENS) <= tokens(collect_routes(data_dir=tmp_path))
    assert set(TOKENS) <= set(HTTP_ENDPOINTS) and set(TOKENS) <= set(HTTP_SHAPES)
    client = (pathlib.Path(__file__).parents[1] / "web" / "modules" / "api_client.js").read_text(encoding="utf-8")
    for name, tail in (("windowsHostingStatus", "status"), ("setWindowsHosting", "enable"),
                       ("windowsHostingSetup", "setup"), ("windowsHostingUndo", "undo"),
                       ("windowsHostingAuthorizeKey", "authorize-key"), ("windowsHostingCommands", "commands")):
        assert f"{name}: (" in client and f"'{PREFIX}/{tail}'" in client, name


def test_posts_off_windows_return_501_unsupported(tmp_path, monkeypatch):
    monkeypatch.setattr(win_hosting, "supported", lambda: False)
    launches = []
    monkeypatch.setattr(hosting_setup, "_launch_elevated", lambda stage, bootstrap: launches.append(stage))
    client = _client(tmp_path)
    response = client.get(f"{PREFIX}/status")
    assert response.status_code == 200 and response.json() == {"supported": False}
    assert response.headers.get("cache-control") == "no-store"
    for name, body in BODIES.items():
        refused = client.post(f"{PREFIX}/{name}", json=body)
        assert refused.status_code == 501 and refused.json()["code"] == "windows_hosting_unsupported", name
    assert launches == [] and not (tmp_path / "state").exists()


def _fake_enable(monkeypatch, state, *, foreign_cmd=False):
    calls = SimpleNamespace(plans=[], installs=[], sign_in=[], background=[], doors=[])
    monkeypatch.setattr(packaged_cli, "resolve_packaged_runtime", lambda: SimpleNamespace(bundle_root=state.root / "app"))

    def plan(bundle_root, *, force=False, **_kwargs):
        calls.plans.append((bundle_root, force))
        if foreign_cmd and not force:
            raise packaged_cli.PackagedCLIError("refusing to overwrite existing non-Ouroboros command")
        return SimpleNamespace(target=state.root / "bin" / "ouroboros.cmd", source=bundle_root / "bin" / "ouroboros.cmd",
                               action="replace" if force else "create")

    def install(plan_value, *, force=False):
        calls.installs.append((plan_value, force))
        state.view = _view(cli="ready")

    monkeypatch.setattr(packaged_cli_install, "plan_windows_install", plan)
    monkeypatch.setattr(packaged_cli_install, "install_windows", install)
    monkeypatch.setattr(desktop_autostart, "autostart_status",
                        lambda enabled=None: calls.sign_in.append(enabled) or {"state": "on"})
    monkeypatch.setattr(desktop_autostart, "background_status",
                        lambda enabled=None: calls.background.append(enabled) or {"state": "on"})
    monkeypatch.setattr(peer_door, "ensure_tls_door_running",
                        lambda root: calls.doors.append(root) or {"listening": True, "door_port": 50123})
    state.view = _view(cli="missing")
    return calls


def test_enable_installs_cli_turns_on_signin_keep_running_and_starts_tls_door(host, monkeypatch):
    calls = _fake_enable(monkeypatch, host)
    response = _client(host.root).post(f"{PREFIX}/enable", json={"enabled": True})
    assert response.status_code == 200, response.text
    body = response.json()
    assert calls.plans == [(host.root / "app", False)] and calls.installs[0][1] is False
    assert calls.sign_in == [True] and calls.background == [True] and calls.doors == [host.root]
    assert body["steps"]["cli"]["state"] == "installed"
    assert body["steps"]["starts_at_sign_in"] == {"state": "on"} and body["steps"]["keeps_running"] == {"state": "on"}
    assert body["steps"]["hosting"] == {"state": "on"}
    assert body["steps"]["door"] == {"state": "listening", "door_port": 50123}
    assert {item["id"]: item["state"] for item in body["items"]}["cli_installed"] == "ready"
    assert win_hosting.load_state(host.root)["hosting"] is True and body["hosting"] is True
    assert peer_door.tls_hosting(host.root) is True
    audit = [row for row in _events(host.root) if row.get("action") == "windows_hosting_enable"]
    assert audit and audit[-1]["enabled"] is True


def test_enable_reports_a_door_no_server_armed(host, monkeypatch):
    _fake_enable(monkeypatch, host)
    from ouroboros.peer_link_store import PeerLinkError

    def not_running(root):
        raise PeerLinkError("peer_door_not_running", "the TLS letters door is not available on this installation", 503)

    monkeypatch.setattr(peer_door, "ensure_tls_door_running", not_running)
    body = _client(host.root).post(f"{PREFIX}/enable", json={"enabled": True}).json()
    assert body["steps"]["door"] == {"state": "failed", "code": "peer_door_not_running",
                                     "error": "the TLS letters door is not available on this installation"}
    assert win_hosting.load_state(host.root)["hosting"] is True  # nothing is rolled back


def test_enable_refuses_foreign_ouroboros_cmd_without_force(host, monkeypatch):
    calls = _fake_enable(monkeypatch, host, foreign_cmd=True)
    client = _client(host.root)
    refused = client.post(f"{PREFIX}/enable", json={"enabled": True})
    assert refused.status_code == 409 and refused.json()["code"] == "cli_foreign"
    assert calls.installs == [] and calls.sign_in == [] and calls.background == [] and calls.doors == []
    assert win_hosting.load_state(host.root)["hosting"] is False
    forced = client.post(f"{PREFIX}/enable", json={"enabled": True, "force": True})
    assert forced.status_code == 200 and calls.installs[-1][1] is True
    for body in ({"enabled": "yes"}, {"enabled": True, "force": "yes"}, {"enabled": True, "extra": 1}, ["enabled"]):
        assert client.post(f"{PREFIX}/enable", json=body).status_code == 400


def test_disable_keeps_cli_autostart_and_server(host, monkeypatch):
    calls = _fake_enable(monkeypatch, host)
    win_hosting.set_hosting(host.root, True)
    peer_door.set_tls_hosting(host.root, True)
    response = _client(host.root).post(f"{PREFIX}/enable", json={"enabled": False})
    assert response.status_code == 200
    assert response.json()["steps"] == {"hosting": {"state": "off"}}
    assert calls.plans == calls.installs == calls.sign_in == calls.background == calls.doors == []
    assert win_hosting.load_state(host.root)["hosting"] is False
    assert peer_door.tls_hosting(host.root) is False
    assert host.launches == []


def test_hosting_switch_persists_and_tls_hosting_reads_it_after_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(win_hosting, "supported", lambda: True)
    monkeypatch.setattr(peer_door, "_HOSTING", set())
    assert win_hosting.hosting_enabled(tmp_path) is False and peer_door.tls_hosting(tmp_path) is False
    win_hosting.set_hosting(tmp_path, True)
    path = tmp_path / "state" / "win_hosting.json"
    assert json.loads(path.read_bytes()) == {"version": 1, "hosting": True, "receipt": None}
    if os.name != "nt":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert peer_door._HOSTING == set()  # a new server process: nothing in memory
    assert peer_door.tls_hosting(tmp_path) is True
    win_hosting.set_hosting(tmp_path, False)
    assert peer_door.tls_hosting(tmp_path) is False
    path.write_bytes(b"{not json")
    assert win_hosting.hosting_enabled(tmp_path) is False and peer_door.tls_hosting(tmp_path) is False
    assert win_hosting.load_state(tmp_path)["readable"] is False
    assert any(row.get("type") == "windows_hosting_state_unreadable" for row in _events(tmp_path))
    win_hosting.set_hosting(tmp_path, True)  # the owner's switch starts a fresh file; the unread one is kept aside
    assert [p.read_bytes() for p in (tmp_path / "state").glob("win_hosting.json.unreadable*")] == [b"{not json"]
    assert win_hosting.hosting_enabled(tmp_path) is True
    monkeypatch.setattr(win_hosting, "supported", lambda: False)
    assert win_hosting.hosting_enabled(tmp_path) is False  # elsewhere the switch does not exist


def _start(client, kind="setup", body=None):
    response = client.post(f"{PREFIX}/{kind}", json={} if body is None else body)
    assert response.status_code == 202, response.text
    assert set(response.json()) == ({"operation_id", "comment_dropped"} if kind == "setup" else {"operation_id"})
    return response.json()["operation_id"]


def test_setup_answer_says_when_a_key_label_was_dropped(host, monkeypatch):
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, error=1223))
    client = _client(host.root)
    bare = " ".join(KEYS[0].split()[:2])
    response = client.post(f"{PREFIX}/setup", json={"key": f"{bare} ноутбук"})
    assert response.status_code == 202 and response.json()["comment_dropped"] is True
    _operation(client)
    assert host.launches[0]["params"]["key_b64"] == base64.b64encode(bare.encode()).decode()


def test_setup_uac_cancelled_1223_maps_to_uac_cancelled(host, monkeypatch):
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, error=1223))
    client = _client(host.root)
    op_id = _start(client)
    operation = _operation(client)
    assert operation["id"] == op_id and operation["kind"] == "setup"
    assert operation["state"] == "failed" and operation["outcome"] == "uac_cancelled"
    assert win_hosting.load_state(host.root)["receipt"] is None
    stage_root = host.root / "state" / "win_hosting_stage"
    assert not stage_root.exists() or list(stage_root.iterdir()) == []


@pytest.mark.parametrize("code", [1260, 5, 740])
def test_setup_policy_codes_map_to_policy_blocked_and_commands_still_available(host, monkeypatch, code):
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, error=code))
    client = _client(host.root)
    _start(client, body={"key": KEYS[0]})
    operation = _operation(client)
    assert (operation["state"], operation["outcome"], operation["error_code"]) == ("failed", "policy_blocked", code)
    commands = client.post(f"{PREFIX}/commands", json={"key": KEYS[0]})
    assert commands.status_code == 200
    text = commands.json()["text"]
    assert "Set-Service" in text and "administrators_authorized_keys" in text and '"' not in text
    other = _launcher(host, error=2)
    monkeypatch.setattr(hosting_setup, "_launch_elevated", other)
    _start(client)
    assert _operation(client)["outcome"] == "elevation_failed"


def test_setup_capability_failure_maps_to_capability_install_failed(host, monkeypatch):
    host.view = _view("server_installed", "service_running_auto", "firewall_rule", ownership="absent", own_install=False)
    result = _applied_result(outcome="capability_install_failed", error="0x800f0950",
                             actions={"install_capability": "failed"})
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, exit_code=1, result=result))
    client = _client(host.root)
    _start(client)
    operation = _operation(client)
    assert operation["state"] == "failed" and operation["outcome"] == "capability_install_failed"
    assert host.launches[0]["params"]["actions"][0] == "install_capability"


def test_setup_single_flight_returns_setup_running(host, monkeypatch):
    gate = threading.Event()
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, error=1223, gate=gate))
    client = _client(host.root)
    _start(client)
    try:
        for name in ("setup", "undo", "authorize-key"):
            busy = client.post(f"{PREFIX}/{name}", json=BODIES[name])
            assert busy.status_code == 409 and busy.json()["code"] == "setup_running", name
        running = client.get(f"{PREFIX}/status").json()["operation"]
        assert running["state"] == "running" and running["kind"] == "setup"
    finally:
        gate.set()
    assert _operation(client)["outcome"] == "uac_cancelled"
    assert len(host.launches) == 1


def test_receipt_written_by_medium_process_owner_only_never_by_script(host, monkeypatch):
    host.after = _view()
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=_applied_result()))
    client = _client(host.root)
    _start(client, body={"key": KEYS[0]})
    operation = _operation(client)
    assert (operation["state"], operation["outcome"]) == ("done", "applied")
    assert operation["actions"] == [{"name": "service", "result": "applied"}, {"name": "firewall", "result": "applied"},
                                    {"name": "admin_key", "result": "applied"}]
    path = host.root / "state" / "win_hosting.json"
    receipt = json.loads(path.read_bytes())["receipt"]
    assert receipt["target_sid"] == USER_SID and receipt["own_install"] is False and receipt["server"] == "adopted"
    assert receipt["key_lines_added"] == {"admin": [win_hosting.line_sha256(KEYS[0])], "user": []}
    assert receipt["rule_name"] == win_hosting_script.RULE_NAME
    if os.name != "nt":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    for text in (win_hosting_script.SETUP_PS, win_hosting_script.UNDO_PS):
        assert "win_hosting.json" not in text and "receipt" not in text.lower()
    stage = host.launches[0]["stage"]
    assert stage.parent == host.root / "state" / "win_hosting_stage" and not stage.exists()
    assert client.get(f"{PREFIX}/status").json()["receipt_present"] is True
    # A second setup keeps the first baseline: Undo returns to the computer as it was before Ouroboros.
    second = _applied_result(baseline={**_applied_result()["baseline"], "start_type_before": "Automatic",
                                       "status_before": "Running", "admin_keys_existed": True},
                             key_lines_added=[win_hosting.line_sha256(KEYS[1])])
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=second))
    _start(client, body={"key": KEYS[1]})
    _operation(client)
    merged = win_hosting.load_state(host.root)["receipt"]
    assert merged["start_type_before"] == "Manual" and merged["status_before"] == "Stopped"
    assert merged["admin_keys_existed"] is False
    assert merged["key_lines_added"]["admin"] == [win_hosting.line_sha256(KEYS[0]), win_hosting.line_sha256(KEYS[1])]


@pytest.mark.parametrize("result,custody", [
    (None, ""),  # the script never wrote
    (b"{\"complete\": tr", ""),
    (_applied_result(complete=False), ""),
    (_applied_result(), "the result file is owned by another account"),
])
def test_partial_or_unreadable_result_is_unknown_not_applied(host, monkeypatch, result, custody):
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=result))
    monkeypatch.setattr(hosting_setup, "_result_custody_problem", lambda fd, user_sid: custody)
    client = _client(host.root)
    _start(client)
    operation = _operation(client)
    assert operation["outcome"] == "unknown" and operation["state"] == "failed"
    assert win_hosting.load_state(host.root)["receipt"] is None


def _with_receipt(root, **changes):
    receipt = {"version": 1, "op": "setup", "at": "2026-12-09T10:00:00Z", "target_sid": USER_SID, "server": "adopted",
               "own_install": False, "capability_installed_by_us": False, "service_existed": True,
               "start_type_before": "Manual", "status_before": "Stopped", "rule_name": win_hosting_script.RULE_NAME,
               "rule_existed": True, "rule_enabled_before": True, "rule_profile_before": ["Any"],
               "admin_keys_existed": False, "network_before": [], "group_added": False,
               "key_lines_added": {"admin": [win_hosting.line_sha256(KEYS[0])], "user": []},
               "config_lines_added": [], "sshd_config_sha256_before": "aa" * 32, "sshd_config_sha256_after": "aa" * 32}
    receipt.update(changes)
    win_hosting.save_state(root, hosting=True, receipt=receipt)
    return receipt


def test_undo_without_receipt_is_refused(host, monkeypatch):
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result={"complete": True}))
    client = _client(host.root)
    refused = client.post(f"{PREFIX}/undo", json={})
    assert refused.status_code == 409 and refused.json()["code"] == "receipt_missing"
    _with_receipt(host.root, rule_name="Remote Desktop - User Mode (TCP-In)")
    tampered = client.post(f"{PREFIX}/undo", json={})
    assert tampered.status_code == 409 and tampered.json()["code"] == "receipt_invalid"
    assert host.launches == []


def test_undo_clears_the_receipt_only_when_nothing_differs(host, monkeypatch):
    _with_receipt(host.root)
    client = _client(host.root)
    leftover = {"version": 1, "kind": "undo", "complete": True, "outcome": "undone", "actions": {"service": "applied"},
                "differences": {"rule_profile": {"expected": ["Any"], "observed": ["Domain", "Private"]}}}
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=leftover))
    _start(client, "undo")
    assert _operation(client)["outcome"] == "undo_incomplete"
    assert win_hosting.load_state(host.root)["receipt"] is not None
    params = host.launches[-1]["params"]
    assert params["kind"] == "undo" and params["key_sha_admin"] == [win_hosting.line_sha256(KEYS[0])]
    clean = {**leftover, "differences": {}}
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=clean))
    _start(client, "undo")
    assert _operation(client)["outcome"] == "undone"
    state = win_hosting.load_state(host.root)
    assert state["receipt"] is None and state["hosting"] is True  # Undo reverts the computer, not the switch
    assert client.post(f"{PREFIX}/undo", json={}).json()["code"] == "receipt_missing"


def test_authorize_key_writes_a_standard_accounts_own_file_unelevated(host, monkeypatch):
    host.view = _view("key_authorized", admin=False, ownership="adoptable", own_install=False)
    client = _client(host.root)
    bare = " ".join(KEYS[0].split()[:2])
    written = client.post(f"{PREFIX}/authorize-key", json={"key": f"{bare} ноутбук"})
    assert written.status_code == 200, written.text
    assert written.json()["written"] is True and written.json()["comment_dropped"] is True
    keys = host.root / "profile" / ".ssh" / "authorized_keys"
    assert keys.read_bytes() == f"{bare}\r\n".encode("ascii")
    again = client.post(f"{PREFIX}/authorize-key", json={"key": KEYS[0]})
    assert again.json()["written"] is False and keys.read_bytes() == f"{bare}\r\n".encode("ascii")
    assert host.launches == []
    invalid = client.post(f"{PREFIX}/authorize-key", json={"key": f'command="x" {bare}'})
    assert invalid.status_code == 400 and invalid.json() == {**invalid.json(), "code": "key_invalid",
                                                             "reason": "options_prefix"}


def test_authorize_key_for_an_administrator_is_one_elevated_step(host, monkeypatch):
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=_applied_result(
        actions={"admin_key": "applied"})))
    client = _client(host.root)
    response = client.post(f"{PREFIX}/authorize-key", json={"key": KEYS[2]})
    assert response.status_code == 202 and set(response.json()) == {"operation_id"}
    operation = _operation(client)
    assert operation["kind"] == "authorize_key" and host.launches[0]["params"]["actions"] == ["admin_key"]


def _owner_gate(root: pathlib.Path, monkeypatch, password: str = "secret") -> TestClient:
    monkeypatch.setattr(server_auth, "get_configured_network_password", lambda: password)
    app = Starlette(routes=routes.win_hosting_routes())
    app.state.drive_root = root
    return TestClient(server_auth.NetworkAuthGate(app))


def test_windows_hosting_routes_require_owner_and_are_not_peer_admitted(host, monkeypatch):
    for token in TOKENS:
        method, path = token.split(" ", 1)
        for door_only in (False, True):
            assert server_auth.is_peer_letter_route(method, path, door_only=door_only) is False, token
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, error=1223))
    with _owner_gate(host.root, monkeypatch) as client:  # a non-local caller without the network password
        assert client.get(f"{PREFIX}/status").status_code == 401
        for name, body in BODIES.items():
            assert client.post(f"{PREFIX}/{name}", json=body).status_code == 401, name
        for name, body in BODIES.items():
            peer = client.post(f"{PREFIX}/{name}", json=body, headers={"x-ouroboros-link": "lnk.secret"})
            assert peer.status_code in (401, 403) and peer.json().get("error") != "Authentication required.", name
    assert host.launches == [] and win_hosting.load_state(host.root)["hosting"] is False

    async def as_peer(scope, receive, send):  # a request some peer rule admitted reaches no hosting handler
        scope["ouroboros_caller"] = {"kind": "link", "link_id": "lnk", "place_id": "p"}
        await app(scope, receive, send)

    app = Starlette(routes=routes.win_hosting_routes())
    app.state.drive_root = host.root
    with TestClient(as_peer) as client:
        for token in TOKENS:
            method, path = token.split(" ", 1)
            name = path.rsplit("/", 1)[1]
            response = client.request(method, path, json=BODIES.get(name))
            assert response.status_code == 403 and response.json()["code"] == "peer_route_forbidden", token
    assert host.launches == []


def test_tls_door_does_not_serve_windows_hosting_routes(tmp_path):
    served = [route.path for route in peer_door.peer_door_routes()]
    assert served and not any(path.startswith(PREFIX) for path in served)
    app = peer_door.create_peer_door_app(tmp_path, door="uds_tls")
    with TestClient(app) as client:
        for token in TOKENS:
            method, path = token.split(" ", 1)
            response = client.request(method, path, headers={"x-ouroboros-link": "lnk.secret"})
            assert response.status_code in (401, 403), token
            assert response.json().get("refusal_code") in ("peer_route_forbidden", "link_unknown"), token
            plain = client.request(method, path)
            assert plain.status_code == 403 and plain.json()["refusal_code"] == "peer_route_forbidden", token

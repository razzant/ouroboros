"""Windows hosting: the owner routes under /api/windows-hosting/ and the operations behind them.

Every route is mounted on every platform; off Windows the status says ``supported: false`` and every POST is 501.
Setup and Undo answer 202 at once and run one elevated launch in a worker thread; the medium-integrity process reads
the result back, keeps the receipt in its own owner-only state file and re-observes the computer. Detection and the
elevated launch are replaced by fakes here, so nothing touches the operating system.
"""

from __future__ import annotations

import base64
import copy
import hashlib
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


def _view(*missing, admin=True, ownership="ours", own_install=True, cli="ready", key_file=None):
    items = [{"id": name, "state": "missing", "code": "x"} for name in missing]
    items.append({"id": "cli_installed", "state": cli, "code": "installed" if cli == "ready" else "not_installed"})
    return {"supported": True, "items": items, "hosting": False, "receipt_present": False, "first_connect": None,
            "account": {"sid": USER_SID, "name": "anton", "is_admin_target": admin, "uac_admin": admin,
                        "elevation_type": 3 if admin else 1,
                        "key_file": key_file or ("administrators" if admin else "own"),
                        "key_file_value": "C:/keys/%u" if key_file == "custom" else ""},
            "server": {"ownership": ownership, "own_install": own_install, "service_exists": ownership != "absent",
                       "config_sha256": "" if ownership == "absent" else "ab" * 32}}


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
        if result is not None:  # as the elevated script answers: bound to the params it ran with
            bound = {"params_sha256": hashlib.sha256((stage / "params.json").read_bytes()).hexdigest(), **result} \
                if isinstance(result, dict) else result
            data = bound if isinstance(bound, bytes) else json.dumps(bound).encode("utf-8")
            (stage / "result.json").write_bytes(data)
        return {"error": error, "exit_code": exit_code}

    return launch


def _applied_result(**changes) -> dict:
    """A setup result in the shape SETUP_PS answers (receipt version 2): ``changes`` holds the earlier values of
    what the run changed."""
    result = {"version": 2, "kind": "setup", "complete": True, "outcome": "applied", "error": "", "errors": {},
              "actions": {"service": "applied", "firewall": "applied", "admin_key": "applied"},
              "changes": {"installed": False, "service_before": {"start_type": "Manual", "status": "Stopped"},
                          "rule_created": False, "rule_before": {"enabled": True, "profile": ["Any"]},
                          "network_before": [], "group_added": False, "admin_keys_existed": False},
              "key_lines_added": [win_hosting.line_sha256(KEYS[0])], "config_lines_added": [],
              "sshd_config_sha256_before": "aa" * 32, "sshd_config_sha256_after": "aa" * 32, "sshd_T": ""}
    result.update(changes)
    return result


_NO_CHANGES = {"installed": False, "service_before": None, "rule_created": False, "rule_before": None,
               "network_before": [], "group_added": False, "admin_keys_existed": None}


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
                             actions={"install_capability": "failed"}, changes=_NO_CHANGES, key_lines_added=[])
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, exit_code=1, result=result))
    client = _client(host.root)
    _start(client)
    operation = _operation(client)
    assert operation["state"] == "failed" and operation["outcome"] == "capability_install_failed"
    assert host.launches[0]["params"]["actions"][0] == "install_capability"
    assert win_hosting.load_state(host.root)["receipt"] is None  # nothing changed, nothing recorded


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
    # A second setup keeps the first earlier values: Undo returns to the computer as it was before Ouroboros.
    second = _applied_result(changes={**_applied_result()["changes"], "admin_keys_existed": True,
                                      "service_before": {"start_type": "Automatic", "status": "Running"}},
                             key_lines_added=[win_hosting.line_sha256(KEYS[1])])
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=second))
    _start(client, body={"key": KEYS[1]})
    _operation(client)
    merged = win_hosting.load_state(host.root)["receipt"]
    assert merged["service_before"] == {"start_type": "Manual", "status": "Stopped"}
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
    receipt = {"version": 2, "op": "setup", "at": "2026-12-09T10:00:00Z", "target_sid": USER_SID, "server": "adopted",
               "own_install": False, "installed": False, "service_before": {"start_type": "Manual", "status": "Stopped"},
               "rule_name": win_hosting_script.RULE_NAME, "rule_created": False,
               "rule_before": {"enabled": True, "profile": ["Any"]}, "network_before": [], "group_added": False,
               "key_lines_added": {"admin": [win_hosting.line_sha256(KEYS[0])], "user": []},
               "admin_keys_existed": False, "keys_set_aside": [], "config_lines_added": [],
               "sshd_config_sha256_before": "aa" * 32, "sshd_config_sha256_after": "aa" * 32}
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
    assert response.status_code == 202 and set(response.json()) == {"operation_id", "comment_dropped"}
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


# --- fix round 1 (inbound review): custody, receipt v2, key order, key files ----------------------------------------

def _v2_result(**changes) -> dict:
    return _applied_result(**changes)


def _line(key: str) -> str:
    """The key line as validation keeps it (type, blob and a printable ASCII comment)."""
    return win_hosting.validate_key(key)["line"]


def test_a_result_bound_to_other_params_is_not_used(host, monkeypatch):
    """Astra A2, Neon N2: the result counts only when it names the SHA-256 of the params this run staged."""
    host.after = _view()
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=_v2_result()))
    client = _client(host.root)
    _start(client, body={"key": KEYS[0]})
    assert _operation(client)["outcome"] == "applied"  # bound to this run's params: recorded
    win_hosting.update_state(host.root, lambda state: {"receipt": None})
    other = {**_v2_result(), "params_sha256": "00" * 32}
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=other))
    _start(client, body={"key": KEYS[0]})
    operation = _operation(client)
    assert (operation["state"], operation["outcome"]) == ("failed", "unknown")
    assert win_hosting.load_state(host.root)["receipt"] is None


def test_exit_code_3_without_a_usable_result_is_script_tampered(host, monkeypatch):
    """Astra A2: the bootstrap ends with 3 when a staged file changed, is a link, or the result file already
    existed; then there is no result this account may read, and the outcome still names the refusal."""
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, exit_code=3))
    client = _client(host.root)
    _start(client, body={"key": KEYS[0]})
    operation = _operation(client)
    assert (operation["state"], operation["outcome"]) == ("failed", "script_tampered")
    assert win_hosting.load_state(host.root)["receipt"] is None


def test_a_computer_changed_since_the_check_is_left_alone(host, monkeypatch):
    """Astra A7: when the elevated re-check finds another service or sshd_config than readiness read, the script
    changes nothing and the run says so; nothing is recorded and no key is written."""
    host.view = _view("service_running_auto", "firewall_rule", "account_allowed", "key_authorized", admin=False,
                      ownership="adoptable", own_install=False)
    host.view["items"][2]["code"] = "not_in_openssh_users"
    result = _v2_result(outcome="changed_since_check", actions={}, changes=_NO_CHANGES, key_lines_added=[])
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=result))
    client = _client(host.root)
    _start(client, body={"key": KEYS[1]})
    operation = _operation(client)
    assert (operation["state"], operation["outcome"]) == ("failed", "changed_since_check")
    params = host.launches[0]["params"]
    assert params["expect"] == {"service_exists": True, "config_sha256": "ab" * 32}
    assert win_hosting.load_state(host.root)["receipt"] is None
    assert not (host.root / "profile" / ".ssh" / "authorized_keys").exists()


@pytest.mark.parametrize("error", [1223, 1260])
def test_a_standard_accounts_key_waits_for_the_elevated_result(host, monkeypatch, error):
    """Astra A13, Neon N6: with elevated steps, the account's own key is written only after their result was
    recorded; a cancelled or blocked prompt writes nothing."""
    host.view = _view("service_running_auto", "firewall_rule", "key_authorized", admin=False, ownership="adoptable",
                      own_install=False)
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, error=error))
    client = _client(host.root)
    _start(client, body={"key": KEYS[1]})
    assert _operation(client)["state"] == "failed"
    assert not (host.root / "profile" / ".ssh" / "authorized_keys").exists()
    assert win_hosting.load_state(host.root)["receipt"] is None
    result = _v2_result(actions={"service": "applied", "firewall": "applied"}, key_lines_added=[])
    written = []
    real = hosting_setup._write_user_key

    def write(account, line):
        written.append(win_hosting.load_state(host.root)["receipt"] is not None)
        return real(account, line)

    monkeypatch.setattr(hosting_setup, "_write_user_key", write)
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=result))
    host.launches.clear()  # the second press plans from the same view; ``after`` is what it observes afterwards
    host.after = _view()
    _start(client, body={"key": KEYS[1]})
    operation = _operation(client)
    assert (operation["state"], operation["outcome"]) == ("done", "applied"), operation
    assert written == [True]  # the elevated result was in the receipt before the key file changed
    receipt = win_hosting.load_state(host.root)["receipt"]
    assert receipt["key_lines_added"]["user"] == [win_hosting.line_sha256(_line(KEYS[1]))]


def test_a_key_only_setup_records_a_receipt_that_adopts_no_server(host, monkeypatch):
    """Astra A13, Neon N3: a key written without elevation is recorded too, the server stays untouched in the
    record, and Undo removes that one line without any prompt."""
    host.view = _view("key_authorized", admin=False, ownership="adoptable", own_install=False)
    client = _client(host.root)
    _start(client, body={"key": KEYS[1]})
    operation = _operation(client)
    assert (operation["state"], operation["outcome"]) == ("done", "applied"), operation
    receipt = win_hosting.load_state(host.root)["receipt"]
    assert receipt["version"] == 2 and receipt["server"] == "untouched" and receipt["service_before"] is None
    assert receipt["key_lines_added"]["user"] and host.launches == []
    keys = host.root / "profile" / ".ssh" / "authorized_keys"
    keys.write_bytes(keys.read_bytes() + (KEYS[2] + "\r\n").encode("ascii"))
    _start(client, "undo")
    undone = _operation(client)
    assert (undone["state"], undone["outcome"]) == ("done", "undone"), undone
    assert host.launches == [] and keys.read_bytes() == (KEYS[2] + "\r\n").encode("ascii")
    assert win_hosting.load_state(host.root)["receipt"] is None


def test_admin_key_only_on_an_adoptable_server_undoes_only_the_key(host, monkeypatch):
    """Neon N3: an administrator key on a server Ouroboros did not set up adopts nothing. After the owner starts
    sshd and adds the rule, Undo removes only the key line and leaves the service and the rule alone."""
    host.view = _view("key_authorized", ownership="adoptable", own_install=False)
    only_key = _v2_result(actions={"admin_key": "applied"},
                          changes={"installed": False, "service_before": None, "rule_created": False,
                                   "rule_before": None, "network_before": [], "group_added": False,
                                   "admin_keys_existed": False})
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=only_key))
    client = _client(host.root)
    response = client.post(f"{PREFIX}/authorize-key", json={"key": KEYS[0]})
    assert response.status_code == 202
    assert _operation(client)["outcome"] == "applied"
    receipt = win_hosting.load_state(host.root)["receipt"]
    assert receipt["server"] == "untouched" and receipt["service_before"] is None and receipt["rule_before"] is None
    clean = {"version": 2, "kind": "undo", "complete": True, "outcome": "undone", "error": "", "errors": {},
             "actions": {"admin_key": "applied"}, "differences": {}}
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=clean))
    _start(client, "undo")
    assert _operation(client)["outcome"] == "undone"
    params = host.launches[-1]["params"]
    assert params["key_sha_admin"] == [win_hosting.line_sha256(KEYS[0])]
    assert params["installed"] is False and params["service_before"] is None
    assert params["rule_created"] is False and params["rule_before"] is None and params["networks"] == []
    assert params["group_added"] is False and params["remove_config_block"] is False


@pytest.mark.parametrize("undo", [
    {"outcome": "error", "error": "Set-Service: access denied", "differences": {}},
    {"outcome": "undone", "error": "", "errors": {"service": "access denied"}, "differences": {}},
    {"outcome": "undone", "error": "", "differences": {"group": {"expected": "not_member", "observed": "member"}}},
    {"outcome": "undo_incomplete", "error": "", "differences": {}},
], ids=["script-error", "step-error", "difference", "incomplete"])
def test_undo_keeps_the_receipt_unless_everything_was_put_back(host, monkeypatch, undo):
    """Astra A12: the receipt goes only after an Undo that reports undone, no error and no difference."""
    _with_receipt(host.root)
    result = {"version": 2, "kind": "undo", "complete": True, "actions": {}, "errors": {}, **undo}
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=result))
    client = _client(host.root)
    _start(client, "undo")
    operation = _operation(client)
    assert operation["state"] == "failed" and operation["outcome"] in ("undo_incomplete", "error")
    assert win_hosting.load_state(host.root)["receipt"] is not None


def test_a_single_firewall_profile_merges_as_a_list(host, monkeypatch):
    """Astra A11: Windows PowerShell 5.1 serializes a one-element list built inside $() as a string; the receipt
    still records the rule's earlier profile as a list, and the record passes its own check."""
    single = _v2_result(changes={**_v2_result()["changes"], "rule_before": {"enabled": False, "profile": "Any"}})
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=single))
    host.after = _view()
    client = _client(host.root)
    _start(client, body={"key": KEYS[0]})
    assert _operation(client)["outcome"] == "applied"
    receipt = win_hosting.load_state(host.root)["receipt"]
    assert receipt["rule_before"] == {"enabled": False, "profile": ["Any"]}
    assert hosting_setup.undo_params(receipt, USER_SID)["rule_before"] == {"enabled": False, "profile": ["Any"]}


def test_ouroboros_installed_survives_undo_and_the_next_setup_turns_password_off(host, monkeypatch):
    """Carbon C4: Setup → Undo → Setup. The state remembers that this Ouroboros installed the server, Undo keeps
    that, and the next plan turns password login off again."""
    host.view = _view("server_installed", "service_running_auto", "firewall_rule", ownership="absent",
                      own_install=False)
    installed = _v2_result(actions={"install_capability": "applied", "service": "applied", "firewall": "applied",
                                    "password_off": "applied"},
                           changes={"installed": True, "service_before": None, "rule_created": True,
                                    "rule_before": None, "network_before": [], "group_added": False,
                                    "admin_keys_existed": None},
                           key_lines_added=[], config_lines_added=list(win_hosting_script.CONFIG_BLOCK),
                           sshd_config_sha256_before="", sshd_config_sha256_after="bb" * 32)
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=installed))
    host.after = _view()
    client = _client(host.root)
    _start(client)
    assert _operation(client)["outcome"] == "applied"
    state = win_hosting.load_state(host.root)
    assert state["installed_by_ouroboros"] is True
    assert state["receipt"]["server"] == "installed" and state["receipt"]["own_install"] is True
    clean = {"version": 2, "kind": "undo", "complete": True, "outcome": "undone", "error": "", "errors": {},
             "actions": {"service": "applied"}, "differences": {}}
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=clean))
    _start(client, "undo")
    assert _operation(client)["outcome"] == "undone"
    params = host.launches[-1]["params"]
    assert params["installed"] is True and params["rule_created"] is True and params["remove_config_block"] is True
    state = win_hosting.load_state(host.root)
    assert state["receipt"] is None and state["installed_by_ouroboros"] is True


def test_a_key_file_another_account_can_change_is_set_aside(host, monkeypatch):
    """Astra A4: a key file whose owner or access sshd would refuse is not copied line by line into the new file:
    its bytes go to an owner-only file beside it, the new file holds only the confirmed key, and the receipt and the
    answer name the set-aside file."""
    host.view = _view("key_authorized", admin=False, ownership="adoptable", own_install=False)
    folder = host.root / "profile" / ".ssh"
    folder.mkdir(parents=True)
    old = (KEYS[2] + "\r\n" + KEYS[3] + "\r\n").encode("ascii")
    (folder / "authorized_keys").write_bytes(old)
    real = win_hosting.read_user_keys
    monkeypatch.setattr(win_hosting, "read_user_keys",
                        lambda account: {**real(account), "problem": "another account may write the key file"})
    response = _client(host.root).post(f"{PREFIX}/authorize-key", json={"key": KEYS[1]})
    assert response.status_code == 200, response.text
    aside = response.json()["set_aside"]
    assert aside.startswith("authorized_keys.set-aside-") and (folder / aside).read_bytes() == old
    assert (folder / "authorized_keys").read_bytes() == f"{_line(KEYS[1])}\r\n".encode("ascii")
    if os.name != "nt":
        assert stat.S_IMODE((folder / aside).stat().st_mode) == 0o600
    receipt = win_hosting.load_state(host.root)["receipt"]
    assert receipt["keys_set_aside"] == [str(folder / aside)]


def test_concurrent_key_authorizations_lose_no_line(host, monkeypatch):
    """Astra A14, Neon RR1 N1: two authorize-key calls at once never lose a line. Read, change, replace and the
    receipt run one at a time; a call that arrives while another step holds the one slot is refused (409
    setup_running) before it changes anything. Every key written is in the file and in the receipt."""
    import time

    host.view = _view("key_authorized", admin=False, ownership="adoptable", own_install=False)
    real = win_hosting.read_user_keys

    def slow(account):
        found = real(account)
        time.sleep(0.2)
        return found

    monkeypatch.setattr(win_hosting, "read_user_keys", slow)
    answers = []

    def call(key):
        try:
            answers.append((key, *hosting_setup.authorize_key(host.root, key)))
        except win_hosting.HostingError as exc:
            answers.append((key, exc.status, {"code": exc.code}))

    threads = [threading.Thread(target=call, args=(key,)) for key in (KEYS[1], KEYS[2])]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert sorted(status for _key, status, _body in answers) in ([200, 200], [200, 409])
    assert all(body["code"] == "setup_running" for _key, status, body in answers if status == 409)
    written = [key for key, status, _body in answers if status == 200]
    lines = win_hosting.decode_key_lines((host.root / "profile" / ".ssh" / "authorized_keys").read_bytes())
    assert sorted(lines) == sorted(_line(key) for key in written)
    receipt = win_hosting.load_state(host.root)["receipt"]
    assert len(receipt["key_lines_added"]["user"]) == len(written)


def test_admin_authorize_key_reports_a_dropped_label(host, monkeypatch):
    """Neon N7: the administrator branch answers comment_dropped too."""
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, error=1223))
    bare = " ".join(KEYS[0].split()[:2])
    response = _client(host.root).post(f"{PREFIX}/authorize-key", json={"key": f"{bare} ноутбук"})
    assert response.status_code == 202 and response.json()["comment_dropped"] is True
    hosting_setup.wait_operation(10)


@pytest.mark.parametrize("key_file,code", [("custom", "custom_key_file"), ("unknown", "key_file_unknown")])
def test_a_key_file_setup_does_not_write_is_refused_with_its_reason(host, monkeypatch, key_file, code):
    """Astra A3: when sshd reads this account's keys from a file Ouroboros does not write (or that could not be
    read), the buttons refuse before any prompt and Copy commands say where the key goes."""
    host.view = _view("key_authorized", key_file=key_file)
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, error=1223))
    client = _client(host.root)
    for name in ("authorize-key", "setup"):
        refused = client.post(f"{PREFIX}/{name}", json={"key": KEYS[0]})
        assert refused.status_code == 409 and refused.json()["code"] == code, (name, refused.text)
    assert host.launches == []


def test_a_completed_earlier_result_is_recorded_before_it_is_cleaned(host, monkeypatch):
    """Astra A13: a result an earlier run left behind (the app stopped before recording it) is merged into the
    receipt when it passes the same custody and params checks; anything else in the stage folder is removed."""
    stage_root = host.root / "state" / "win_hosting_stage"
    earlier, junk = stage_root / "earlier", stage_root / "junk"
    earlier.mkdir(parents=True)
    junk.mkdir()
    params = {"version": 2, "kind": "setup", "operation": "earlier", "actions": ["service", "firewall"],
              "target_sid": USER_SID, "is_admin_target": True, "key_b64": "", "networks": [], "own_install": False,
              "expect": {"service_exists": True, "config_sha256": "ab" * 32}}
    params_bytes = json.dumps(params, sort_keys=True, separators=(",", ":")).encode("ascii")
    (earlier / "params.json").write_bytes(params_bytes)
    done = _v2_result(actions={"service": "applied", "firewall": "applied"}, key_lines_added=[],
                      params_sha256=hashlib.sha256(params_bytes).hexdigest())
    (earlier / "result.json").write_bytes(json.dumps(done).encode("utf-8"))
    (junk / "result.json").write_bytes(json.dumps({**done, "params_sha256": "00" * 32}).encode("utf-8"))
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, error=1223))
    client = _client(host.root)
    _start(client, body={"key": KEYS[0]})
    assert _operation(client)["outcome"] == "uac_cancelled"
    receipt = win_hosting.load_state(host.root)["receipt"]
    assert receipt is not None and receipt["server"] == "adopted"
    assert receipt["service_before"] == {"start_type": "Manual", "status": "Stopped"}
    assert not earlier.exists() and not junk.exists()


def test_two_steps_started_at_once_run_one_operation_and_keep_its_files(host, monkeypatch):
    """Neon RR1 N1: the one-step-at-a-time check and the start are one step taken before the computer is read and
    earlier stage folders are cleaned, so a second press while the first is still reading gets 409 setup_running;
    and no clean-up removes the folder of the step that is waiting for its prompt."""
    import time

    entered, release, gate = threading.Event(), threading.Event(), threading.Event()
    fake = win_hosting.detect

    def slow(root, **kwargs):
        if not entered.is_set():
            entered.set()
            release.wait(10)
        return fake(root, **kwargs)

    monkeypatch.setattr(win_hosting, "detect", slow)
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, error=1223, gate=gate))
    answers: list = []
    first = threading.Thread(target=lambda: answers.append(hosting_setup.start_setup(host.root)))
    first.start()
    try:
        assert entered.wait(10)
        for second in (lambda: hosting_setup.start_setup(host.root), lambda: hosting_setup.start_undo(host.root),
                       lambda: hosting_setup.authorize_key(host.root, KEYS[0])):
            with pytest.raises(win_hosting.HostingError) as busy:
                second()
            assert busy.value.code == "setup_running"
        release.set()
        first.join(10)
        assert len(answers) == 1
        for _ in range(200):
            if host.launches:
                break
            time.sleep(0.05)
        stage = host.launches[0]["stage"]
        hosting_setup._reconcile(host.root, USER_SID)  # another caller's clean-up while the prompt waits
        assert sorted(path.name for path in stage.iterdir()) == ["params.json", "script.ps1"]
    finally:
        release.set()
        gate.set()
    assert hosting_setup.wait_operation(10)
    assert hosting_setup.operation_view()["outcome"] == "uac_cancelled" and len(host.launches) == 1


def test_interfaces_hold_network_profile_ids(host, monkeypatch):
    """Carbon RR1 N2, Neon RR1 N3: the card sends the profile ids of the ticked networks as strings, as the contract
    says; anything else in ``interfaces`` is refused (400) naming the field, before any read or prompt."""
    view = _view("network_category")
    view["items"][0]["offer"] = [{"id": "{7}", "name": "Home", "alias": "Ethernet", "index": 7, "to": "Private"}]
    host.view = view
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, error=1223))
    client = _client(host.root)
    for name in ("setup", "commands"):
        for bad in ([7], ["{7}", 7], [None], ["x" * 65], ["{7}"] * 65):
            refused = client.post(f"{PREFIX}/{name}", json={"interfaces": bad})
            assert refused.status_code == 400 and refused.json()["code"] == "invalid_request", (name, bad)
            assert "interfaces" in refused.json()["error"]
    assert host.detects == 0 and host.launches == []
    commands = client.post(f"{PREFIX}/commands", json={"interfaces": ["{7}"]})
    assert commands.status_code == 200 and "InstanceID -ceq '{7}'" in commands.json()["text"]
    assert client.post(f"{PREFIX}/setup", json={"interfaces": ["{7}"]}).status_code == 202
    _operation(client)
    assert host.launches[0]["params"]["networks"] == [{"id": "{7}", "name": "Home"}]


def test_a_setup_with_nothing_to_change_says_so(host, monkeypatch):
    """Carbon RR1 N3: a Set up press that plans no step asks Windows nothing and ends as nothing_to_do, never as
    applied."""
    host.view = _view()
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, error=1223))
    client = _client(host.root)
    assert client.post(f"{PREFIX}/setup", json={}).status_code == 202
    operation = _operation(client)
    assert (operation["state"], operation["outcome"], operation["actions"]) == ("done", "nothing_to_do", [])
    assert host.launches == [] and win_hosting.load_state(host.root)["receipt"] is None

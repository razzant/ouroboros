"""Windows hosting: the owner routes under /api/windows-hosting/ and the operations behind them.

Every route is mounted on every platform; off Windows the status says ``supported: false`` and every POST is 501.
Setup and Undo answer 202 at once and run one elevated launch in a worker thread; the medium-integrity process reads
the result back, keeps the receipt in its own owner-only state file and re-observes the computer. Detection and the
elevated launch are replaced by fakes here; real file permissions are confined to temporary fixtures. Each change
goes as the owner on that PC sends it: previewed, approved through the desktop app's private channel, then pressed
with that approval (``_OwnerClient``); tests/test_win_hosting_consent.py covers the approval itself.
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
    win_hosting_consent,
    win_hosting_script,
)
from ouroboros import win_hosting_setup as hosting_setup
from ouroboros.gateway import win_hosting as routes

FIXTURES = pathlib.Path(__file__).parent / "fixtures" / "win_hosting"
KEYS = [line for line in (FIXTURES / "client_keys.pub").read_text(encoding="ascii").splitlines() if line]
# On Windows the product applies real owners and DACLs with this SID (QUAL-18: a made-up SID gave WinError 1307 on
# the key file and a stage folder this account could no longer remove), so there it is the runner's own account.
USER_SID = (os.name == "nt" and win_hosting.read_account()["sid"]) or "S-1-5-21-1004336348-1177238915-682003330-1001"
PREFIX = "/api/windows-hosting"
TOKENS = [f"GET {PREFIX}/status", f"POST {PREFIX}/enable", f"POST {PREFIX}/setup", f"POST {PREFIX}/undo",
          f"POST {PREFIX}/authorize-key", f"POST {PREFIX}/commands", f"POST {PREFIX}/preview",
          f"GET {PREFIX}/preview/{{preview_id}}", f"POST {PREFIX}/revoke-key", f"GET {PREFIX}/passkeys",
          *(f"POST {PREFIX}/passkeys/{tail}" for tail in ("register/begin", "register/finish", "add", "remove",
                                                         "approve/begin", "approve/finish"))]
BODIES = {"enable": {"enabled": True}, "setup": {}, "undo": {}, "authorize-key": {"key": KEYS[0]}, "commands": {},
          "preview": {"operation": "setup"}}
_CHANGES = {"enable": "enable", "setup": "setup", "undo": "undo", "authorize-key": "authorize_key"}


def _approved(subject: dict) -> None:
    """The ``consent`` of a direct core call in these tests: the owner approved it."""


def _view(*missing, admin=True, ownership="ours", own_install=True, cli="ready", key_file=None):
    items = [{"id": name, "state": "missing", "code": "x"} for name in missing]
    items.append({"id": "cli_installed", "state": cli, "code": "installed" if cli == "ready" else "not_installed"})
    return {"supported": True, "items": items, "hosting": False, "receipt_present": False, "first_connect": None,
            "account": {"sid": USER_SID, "name": "example", "is_admin_target": admin, "uac_admin": admin,
                        "elevation_type": 3 if admin else 1,
                        "key_file": key_file or ("administrators" if admin else "own"),
                        "key_file_value": "C:/keys/%u" if key_file == "custom" else ""},
            "server": {"ownership": ownership, "own_install": own_install, "service_exists": ownership != "absent",
                       "config_sha256": "" if ownership == "absent" else "ab" * 32}}


def _fixture_account(root: pathlib.Path) -> dict:
    return {"sid": USER_SID, "name": "example", "profile": str(root / "profile"), "error": ""}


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
    monkeypatch.setattr(win_hosting, "read_account", lambda: _fixture_account(tmp_path))
    monkeypatch.setattr(peer_door, "_HOSTING", set())
    yield state
    hosting_setup.wait_operation(10)
    cfg.reset_runtime_mode_baseline_for_tests()


class _OwnerClient(TestClient):
    """The owner on that PC: a change is previewed, approved through the desktop app's private channel
    (``receive_pipe_approval``) and pressed with that approval, as the Host computer card sends it. A preview the
    server refuses is that refusal: the press reads the same subject and refuses the same way."""

    def post(self, url, *args, json=None, **kwargs):
        name = str(url).rsplit("/", 1)[-1]
        if name in _CHANGES and isinstance(json, dict) and "approval" not in json:
            preview = super().post(f"{PREFIX}/preview", json={"operation": _CHANGES[name], **json})
            if preview.status_code != 200:
                return preview
            win_hosting_consent.receive_pipe_approval(preview.json()["preview_id"], preview.json()["basis"])
            json = {**json, "approval": preview.json()["preview_id"]}
        return super().post(url, *args, json=json, **kwargs)


def _client(root: pathlib.Path, *, owner: bool = True) -> TestClient:
    app = Starlette(routes=routes.win_hosting_routes())
    app.state.drive_root = root
    return (_OwnerClient if owner else TestClient)(app)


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
                       ("windowsHostingAuthorizeKey", "authorize-key"), ("windowsHostingCommands", "commands"),
                       ("windowsHostingPreview", "preview")):
        assert f"{name}: (" in client and f"'{PREFIX}/{tail}'" in client, name


def test_posts_off_windows_return_501_unsupported(tmp_path, monkeypatch):
    monkeypatch.setattr(win_hosting, "supported", lambda: False)
    launches = []
    monkeypatch.setattr(hosting_setup, "_launch_elevated", lambda stage, bootstrap: launches.append(stage))
    client = _client(tmp_path, owner=False)
    for path in (f"{PREFIX}/status", f"{PREFIX}/preview/{'ab' * 16}"):
        response = client.get(path)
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



@pytest.mark.parametrize("enabled", [True, False], ids=["on", "off"])
def test_the_switch_leaves_a_state_file_it_could_not_read_whole(host, monkeypatch, enabled):
    """The owner's switch never writes an empty state over a file it could not read (a passing Windows lock, its
    access): the receipt in it stays for Undo, the switch step fails and no door starts. A file read whose bytes are
    no state document is still set aside (test above)."""
    calls = _fake_enable(monkeypatch, host)
    receipt = _with_receipt(host.root)
    path = host.root / "state" / "win_hosting.json"
    before = path.read_bytes()
    read = win_hosting._read_private

    def locked(target):
        if pathlib.Path(target).name == "win_hosting.json":
            raise PermissionError(13, "the file is used by another process")
        return read(target)

    monkeypatch.setattr(win_hosting, "_read_private", locked)
    response = _client(host.root).post(f"{PREFIX}/enable", json={"enabled": enabled})
    assert response.status_code == 200, response.text
    steps = response.json()["steps"]
    assert steps["hosting"]["state"] == "failed" and "could not be read" in steps["hosting"]["error"]
    assert "door" not in steps and calls.doors == [] and peer_door.tls_hosting(host.root) is False
    assert path.read_bytes() == before
    assert list((host.root / "state").glob("win_hosting.json.unreadable*")) == []
    monkeypatch.setattr(win_hosting, "_read_private", read)
    assert win_hosting.load_state(host.root)["receipt"] == receipt
    response = _client(host.root).post(f"{PREFIX}/enable", json={"enabled": enabled})
    assert response.json()["steps"]["hosting"] == {"state": "on" if enabled else "off"}
    assert win_hosting.load_state(host.root) == {**win_hosting.load_state(host.root), "hosting": enabled,
                                                 "receipt": receipt}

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
    _with_receipt(host.root)  # a recorded setup, so the owner can approve its Undo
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
               "admin_keys_existed": False, "rule_scope_sha256": "", "config_lines_added": [],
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
    silent = {**leftover, "differences": {}}  # RR2 A12: steps it does not report (key, rule) are not put back
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=silent))
    _start(client, "undo")
    assert _operation(client)["outcome"] == "undo_incomplete"
    left = win_hosting.load_state(host.root)["receipt"]
    assert left["service_before"] is None and left["rule_before"] and left["key_lines_added"]["admin"]
    clean = {**silent, "actions": {"admin_key": "applied", "firewall": "applied", "service": "applied"}}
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
    assert params["expect"] == {"service_exists": True, "config_sha256": "ab" * 32, "admin_keys_exists": None}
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

    def write(account, line, **kw):
        written.append(win_hosting.load_state(host.root)["receipt"] is not None)
        return real(account, line, **kw)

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



def test_undo_leaves_an_untrusted_key_file_unchanged_and_keeps_the_receipt(host, monkeypatch):
    """RR2 A4: Undo applies the same trust rule as Setup. When another account may have changed the key file, the
    recorded line is not removed by rewriting that file into the account's own: the bytes stay, the operation
    reports what is left and the receipt is kept for a later Undo."""
    host.view = _view("key_authorized", admin=False, ownership="adoptable", own_install=False)
    client = _client(host.root)
    _start(client, body={"key": KEYS[1]})
    assert _operation(client)["outcome"] == "applied"
    keys = host.root / "profile" / ".ssh" / "authorized_keys"
    before = keys.read_bytes()
    receipt = win_hosting.load_state(host.root)["receipt"]
    real = win_hosting.read_user_keys
    monkeypatch.setattr(win_hosting, "read_user_keys",
                        lambda account: {**real(account), "problem": "another account may write the key file"})
    _start(client, "undo")
    undone = _operation(client)
    assert undone["outcome"] == "undo_incomplete", undone
    assert "another account may write the key file" in undone["error"] and host.launches == []
    assert keys.read_bytes() == before and win_hosting.load_state(host.root)["receipt"] == receipt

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



def test_an_undo_cut_off_by_an_error_takes_only_its_admin_key_edit_once(host, monkeypatch):
    """An Undo whose own catch ended it (here reading the rule back) after it wrote the administrators key file: the
    SHAs that write took out leave the record once, so a retry never takes an identical copy; every other part stays
    for the next Undo, which finds what is already back."""
    receipt = _with_receipt(host.root)
    cut = {"version": 2, "kind": "undo", "complete": True, "outcome": "error", "error": "Get-NetFirewallRule: busy",
           "actions": {"admin_key": "applied", "firewall": "applied", "service": "applied"}, "errors": {},
           "differences": {}}
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=cut))
    client = _client(host.root)
    _start(client, "undo")
    operation = _operation(client)
    assert operation["state"] == "failed" and operation["outcome"] == "error"
    left = win_hosting.load_state(host.root)["receipt"]
    assert left["key_lines_added"]["admin"] == [] and left["admin_keys_existed"] is None
    assert left == {**receipt, "key_lines_added": {"admin": [], "user": []}, "admin_keys_existed": None}
    step = win_hosting.load_state(host.root)["recorded_steps"]
    assert hosting_setup._record_result(host.root, USER_SID, step[-1], "undo", cut) == ("", False)
    assert win_hosting.load_state(host.root)["receipt"] == left  # recorded once
    for unknown in ({**cut, "actions": {"firewall": "applied"}}, {**cut, "errors": {"admin_key": "denied"}},
                    {**cut, "outcome": "script_tampered"}):
        assert hosting_setup._record_result(host.root, USER_SID, "op-other", "undo", unknown) == ("", False)
    assert win_hosting.load_state(host.root)["receipt"] == left
    retry = _start(client, "undo")
    assert _operation(client)["id"] == retry and len(host.launches) == 2
    params = host.launches[1]["params"]
    assert params["key_sha_admin"] == [] and params["rule_before"] == receipt["rule_before"]
    assert params["service_before"] == receipt["service_before"]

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
             "actions": {"service": "applied", "firewall": "applied", "password_off": "applied"}, "differences": {}}
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=clean))
    _start(client, "undo")
    assert _operation(client)["outcome"] == "undone"
    params = host.launches[-1]["params"]
    assert params["installed"] is True and params["rule_created"] is True and params["remove_config_block"] is True
    state = win_hosting.load_state(host.root)
    assert state["receipt"] is None and state["installed_by_ouroboros"] is True


@pytest.mark.parametrize("old", [b"", None], ids=["lines", "empty"])
def test_a_key_file_another_account_can_change_is_refused_and_kept_whole(host, monkeypatch, old):
    """Review of 4edd823d, finding 1: a phone or this app may only add a key. A key file whose owner or access the
    SSH server would refuse is neither set aside nor replaced: the key is refused (409 keys_file_custody) with what to
    do, before anything is recorded, and the file, its folder and the stored record stay byte for byte."""
    host.view = _view("key_authorized", admin=False, ownership="adoptable", own_install=False)
    folder = host.root / "profile" / ".ssh"
    folder.mkdir(parents=True)
    data = (KEYS[2] + "\r\n" + KEYS[3] + "\r\n").encode("ascii") if old is not None else b""
    (folder / "authorized_keys").write_bytes(data)
    receipt = _with_receipt(host.root)
    state = (host.root / "state" / "win_hosting.json").read_bytes()
    real = win_hosting.read_user_keys
    monkeypatch.setattr(win_hosting, "read_user_keys",
                        lambda account: {**real(account), "problem": "another account may write the key file"})
    response = _client(host.root).post(f"{PREFIX}/authorize-key", json={"key": KEYS[1]})
    assert response.status_code == 409 and response.json()["code"] == "keys_file_custody", response.text
    assert "stays as it is" in response.json()["error"] and "then add the key again" in response.json()["error"]
    assert (folder / "authorized_keys").read_bytes() == data
    assert sorted(os.listdir(folder)) == [".ouroboros-keys.lock", "authorized_keys"]
    assert (host.root / "state" / "win_hosting.json").read_bytes() == state
    assert win_hosting.load_state(host.root)["receipt"] == receipt


@pytest.mark.skipif(os.name != "nt", reason="requires a Windows DACL")
def test_untrusted_user_key_acl_is_refused(host):
    host.view = _view("key_authorized", admin=False, ownership="adoptable", own_install=False)
    account = _fixture_account(host.root)
    folder = pathlib.Path(account["profile"]) / ".ssh"
    keys = folder / "authorized_keys"
    data = (KEYS[2] + "\r\n").encode("ascii")
    # The Null SID is never assigned to an account; only its write-data ACE falls outside the trusted set.
    sid = account["sid"]
    with hosting_setup._keys_file_lock(account):  # Create the normal lock file before taking the snapshot.
        hosting_setup._write_new(keys, data, f"O:{sid}D:P(A;;FA;;;{sid})(A;;FA;;;SY)(A;;FA;;;BA)(A;;0x2;;;S-1-0-0)")
    expected = {"data": data, "problem": "another account may write the key file"}
    assert win_hosting.read_user_keys(account) == expected
    receipt = _with_receipt(host.root)
    state = host.root / "state" / "win_hosting.json"
    before = state.read_bytes()
    names = sorted(os.listdir(folder))

    response = _client(host.root).post(f"{PREFIX}/authorize-key", json={"key": KEYS[1]})

    assert response.status_code == 409 and response.json()["code"] == "keys_file_custody", response.text
    assert expected["problem"] in response.json()["error"]
    assert win_hosting.read_user_keys(account) == expected
    assert sorted(os.listdir(folder)) == names
    assert state.read_bytes() == before
    assert win_hosting.load_state(host.root)["receipt"] == receipt


def _seed_user_keys(host, data: bytes) -> pathlib.Path:
    """Give the fixture account the same file permissions as a real key write."""
    account = _fixture_account(host.root)
    hosting_setup._replace_user_keys(account, data)
    assert win_hosting.read_user_keys(account) == {"data": data, "problem": ""}
    return pathlib.Path(account["profile"]) / ".ssh" / "authorized_keys"


def test_a_key_write_that_is_not_an_addition_is_refused_before_any_record(host, monkeypatch):
    """Review of 4edd823d, finding 1: under the key file lock the edit must keep the current bytes as its start and
    remove nothing; an edit that would change a line already there is refused before the record or the file."""
    host.view = _view("key_authorized", admin=False, ownership="adoptable", own_install=False)
    old = (KEYS[2] + "\r\n").encode("ascii")
    keys = _seed_user_keys(host, old)
    real = win_hosting.normalise_keys

    def rewritten(data, **kwargs):
        answer = real(data, **kwargs)
        return {**answer, "data": b"#" + answer["data"]}

    monkeypatch.setattr(win_hosting, "normalise_keys", rewritten)
    response = _client(host.root).post(f"{PREFIX}/authorize-key", json={"key": KEYS[1]})
    assert response.status_code == 409 and response.json()["code"] == "keys_unpreservable", response.text
    assert keys.read_bytes() == old
    assert win_hosting.load_state(host.root)["receipt"] is None


@pytest.mark.parametrize("over", [0, 1], ids=["exactly-1MiB", "1MiB-plus-1"])
def test_a_key_file_is_written_only_while_the_result_can_still_be_read_and_undone(host, over):
    """Review of 4edd823d, finding 5: the writer sizes the whole result before it records or writes anything. A
    result of exactly 1 MiB (the reader's limit) is written, recorded and read back; one byte more is refused
    (409 keys_unpreservable) and the file and the stored state stay as they were."""
    host.view = _view("key_authorized", admin=False, ownership="adoptable", own_install=False)
    added = f"{_line(KEYS[1])}\r\n".encode("ascii")
    room = win_hosting._READ_LIMIT - len(added) + over
    filler = (b"#" + b"x" * 1022 + b"\n") * (room // 1024)
    old = filler + b"#" + b"y" * (room - len(filler) - 2) + b"\n"
    assert len(old) == room
    keys = _seed_user_keys(host, old)
    response = _client(host.root).post(f"{PREFIX}/authorize-key", json={"key": KEYS[1]})
    data = keys.read_bytes()
    if over:
        assert response.status_code == 409 and response.json()["code"] == "keys_unpreservable", response.text
        assert "would grow over 1 MiB" in response.json()["error"]
        assert data == old and win_hosting.load_state(host.root)["receipt"] is None
    else:
        assert response.status_code == 200 and response.json()["written"] is True, response.text
        assert len(data) == win_hosting._READ_LIMIT and data == old + added
        assert win_hosting.key_file_lines(data)[-1] == added
        assert win_hosting.load_state(host.root)["receipt"]["key_lines_added"]["user"] == [
            win_hosting.line_sha256(_line(KEYS[1]))]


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
            answers.append((key, *hosting_setup.authorize_key(host.root, key, consent=_approved)))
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
    first = threading.Thread(target=lambda: answers.append(hosting_setup.start_setup(host.root, consent=_approved)))
    first.start()
    try:
        assert entered.wait(10)
        for second in (lambda: hosting_setup.start_setup(host.root, consent=_approved),
                       lambda: hosting_setup.start_undo(host.root, consent=_approved),
                       lambda: hosting_setup.authorize_key(host.root, KEYS[0], consent=_approved)):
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


def test_a_stored_record_that_fails_its_checks_or_is_full_refuses_every_change(host, monkeypatch):
    """RR2 A13/A14: before any prompt or key write, a stored record that fails its checks is kept as it is
    (never replaced by a blank one), a full one refuses, and an unreadable state file refuses; nothing changes."""
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=_v2_result()))
    host.view = _view("key_authorized", admin=False, ownership="adoptable", own_install=False)
    client = _client(host.root)
    keys = host.root / "profile" / ".ssh" / "authorized_keys"
    state = host.root / "state" / "win_hosting.json"
    for receipt, code in (({"version": 3}, "receipt_invalid"),
                          (_with_receipt(host.root, key_lines_added={"admin": [], "user": ["ab" * 32] * 256},
                                         admin_keys_existed=None), "receipt_full")):
        win_hosting.save_state(host.root, hosting=True, receipt=receipt)
        before = state.read_bytes()
        for path, body in ((f"{PREFIX}/setup", {"key": KEYS[1]}), (f"{PREFIX}/authorize-key", {"key": KEYS[1]})):
            refused = client.post(path, json=body)
            assert refused.status_code == 409 and refused.json()["code"] == code, (path, refused.text)
            assert state.read_bytes() == before and not keys.exists() and host.launches == []
    state.write_bytes(b"{not json")
    refused = client.post(f"{PREFIX}/authorize-key", json={"key": KEYS[1]})
    assert refused.status_code == 503 and refused.json()["code"] == "state_unreadable"
    assert state.read_bytes() == b"{not json" and not keys.exists()


def test_a_key_line_is_recorded_before_it_is_written_and_a_failed_write_takes_the_record_back(host, monkeypatch):
    """RR2 A13: the receipt names the key line before the file changes; when the write fails, the record of that
    line is taken back and the key file and the stored state are as they were."""
    host.view = _view("key_authorized", admin=False, ownership="adoptable", own_install=False)
    client = _client(host.root)
    seen = []

    def fail(account, data):
        seen.append(win_hosting.load_state(host.root)["receipt"]["key_lines_added"]["user"])
        raise win_hosting.HostingError("keys_write_failed", "the key file could not be written: disk full", 409)

    monkeypatch.setattr(hosting_setup, "_replace_user_keys", fail)
    refused = client.post(f"{PREFIX}/authorize-key", json={"key": KEYS[1]})
    assert refused.status_code == 409 and refused.json()["code"] == "keys_write_failed"
    assert seen == [[win_hosting.line_sha256(_line(KEYS[1]))]]
    assert win_hosting.load_state(host.root)["receipt"] is None
    assert not (host.root / "profile" / ".ssh" / "authorized_keys").exists()


def test_an_unrecorded_elevated_result_keeps_its_stage_folder(host, monkeypatch):
    """RR2 A13: a Setup result that could not be recorded stays beside its params for a later attempt."""
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=_v2_result()))
    monkeypatch.setattr(hosting_setup, "_record_setup", lambda root, result, sid, step: "the stored record is full")
    client = _client(host.root)
    _start(client, body={"key": KEYS[0]})
    operation = _operation(client)
    assert operation["outcome"] == "unknown" and "could not be recorded" in operation["error"]
    stage = host.root / "state" / hosting_setup.STAGE_DIR
    assert [entry.name for entry in stage.iterdir()] == [operation["id"]]


_CLEAN_UNDO = {"version": 2, "kind": "undo", "complete": True, "outcome": "undone", "error": "", "errors": {},
               "actions": {"admin_key": "applied", "firewall": "applied", "service": "applied"}, "differences": {}}


@pytest.mark.parametrize("kind,why", [("setup", "custody"), ("undo", "custody"), ("undo", "state")])
def test_a_result_not_yet_read_or_recorded_stays_and_a_restart_settles_it_without_running_again(
        host, monkeypatch, kind, why):
    """Review of 4edd823d, finding 4: the staged result is the only record of what Windows did. While it cannot be
    read (here an access list the check does not read) or its record cannot be written, the folder stays, also
    through the next step's clean-up; after a restart, once it reads, the next clean-up records it (a Setup merged,
    an Undo taken from the receipt) without launching anything, and only then removes the folder."""
    receipt = _with_receipt(host.root) if kind == "undo" else None
    result = _CLEAN_UNDO if kind == "undo" else _v2_result()
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=result))
    unread = hosting_setup._CUSTODY_UNREAD[0]
    real_update = win_hosting.update_state
    if why == "custody":
        monkeypatch.setattr(hosting_setup, "_result_custody_problem", lambda fd, user_sid: unread)
    else:
        def full(*args, **kwargs):
            raise OSError(28, "No space left on device")
        monkeypatch.setattr(win_hosting, "update_state", full)
    client = _client(host.root)
    _start(client, kind, body={"key": KEYS[0]} if kind == "setup" else None)
    operation = _operation(client)
    assert (operation["state"], operation["outcome"]) == ("failed", "unknown"), operation
    assert (unread if why == "custody" else "could not be written") in operation["error"]
    stage = host.root / "state" / hosting_setup.STAGE_DIR
    assert [entry.name for entry in stage.iterdir()] == [operation["id"]]
    assert win_hosting.load_state(host.root)["receipt"] == receipt
    assert hosting_setup._reconcile(host.root, USER_SID) == (False, [operation["id"]])  # still unsettled: kept again
    assert [entry.name for entry in stage.iterdir()] == [operation["id"]]
    # Finding 2/4 of the review of c51edd09: no new elevated step runs over it, neither a retry of the same Undo
    # (which would take another copy of a key line) nor another Setup (whose change the late result would erase).
    for again in ("setup", "authorize-key", *(("undo",) if kind == "undo" else ())):
        refused = client.post(f"{PREFIX}/{again}", json={} if again == "undo" else {"key": KEYS[0]})
        assert refused.status_code == 409 and refused.json()["code"] == "earlier_result_pending", refused.json()
    assert len(host.launches) == 1 and win_hosting.load_state(host.root)["receipt"] == receipt
    monkeypatch.setattr(hosting_setup, "_OPS", hosting_setup._Operations())  # a restart: no operation in memory
    monkeypatch.setattr(hosting_setup, "_result_custody_problem", lambda fd, user_sid: "")
    monkeypatch.setattr(win_hosting, "update_state", real_update)
    assert hosting_setup._reconcile(host.root, USER_SID) == (True, [])
    assert len(host.launches) == 1 and list(stage.iterdir()) == []
    stored = win_hosting.load_state(host.root)["receipt"]
    if kind == "undo":
        assert stored is None  # everything was back and no own key line was left: Undo is complete
    else:
        assert stored["key_lines_added"]["admin"] == [win_hosting.line_sha256(KEYS[0])]


def test_a_stage_folder_whose_params_cannot_be_read_now_stays(host, monkeypatch):
    """Review of 4edd823d, finding 4: params that cannot be opened now (in use, a transient error) keep the folder;
    params read and binding nothing let it go."""
    from ouroboros import confined_files

    earlier = host.root / "state" / hosting_setup.STAGE_DIR / "earlier"
    earlier.mkdir(parents=True)
    (earlier / "params.json").write_bytes(b"{}")
    real = confined_files.open_regular_file

    def busy(folder, name, *args, **kwargs):
        if name == "params.json":
            raise PermissionError(13, "The process cannot access the file because it is being used by another process")
        return real(folder, name, *args, **kwargs)

    monkeypatch.setattr(confined_files, "open_regular_file", busy)
    assert hosting_setup._reconcile(host.root, USER_SID) == (False, ["earlier"]) and earlier.exists()
    monkeypatch.setattr(confined_files, "open_regular_file", real)
    assert hosting_setup._reconcile(host.root, USER_SID) == (False, []) and not earlier.exists()


def test_an_incomplete_undo_keeps_only_what_is_left_for_the_next_one(host, monkeypatch):
    """RR2 A12: an Undo that put back the network but found the firewall rule replaced keeps the rule's record and
    drops the network's, so the next Undo neither touches that network again nor forgets the rule."""
    _with_receipt(host.root, network_before=[{"id": "{7}", "name": "net7", "category": "Public"}])
    result = {"version": 2, "kind": "undo", "complete": True, "outcome": "undo_incomplete", "error": "", "errors": {},
              "actions": {"admin_key": "applied", "network_{7}": "applied", "firewall": "skipped:rule_changed",
                          "service": "applied"},
              "differences": {"rule_changed": {"expected": "the rule Setup left", "observed": {}}}}
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=result))
    client = _client(host.root)
    _start(client, "undo")
    assert _operation(client)["outcome"] == "undo_incomplete"
    assert host.launches[-1]["params"]["networks"] == [{"id": "{7}", "name": "net7", "category": "Public"}]
    left = win_hosting.load_state(host.root)["receipt"]
    assert left["network_before"] == [] and left["rule_before"] == {"enabled": True, "profile": ["Any"]}
    assert left["key_lines_added"]["admin"] == [] and left["service_before"] is None and left["server"] == "adopted"
    _start(client, "undo")
    _operation(client)
    params = host.launches[-1]["params"]
    assert params["networks"] == [] and params["rule_before"] == {"enabled": True, "profile": ["Any"]}
    assert params["key_sha_admin"] == [] and params["service_before"] is None


def test_an_incomplete_undo_still_takes_the_accounts_own_key_lines_back(host, monkeypatch):
    """#6659 defect 1: the preview also promised the account's own key lines. An Undo whose recorded elevated result
    found the firewall rule changed (undo_incomplete) goes on to the locked removal of the user's key: the outcome
    stays undo_incomplete, the rule's record stays for the next Undo, and a removal that fails is listed as
    user_key_lines beside the difference the elevated part reported."""
    host.view = _view("key_authorized", admin=False, ownership="adoptable", own_install=False)
    line = _line(KEYS[1])
    sha = win_hosting.line_sha256(line)
    keys = _seed_user_keys(host, f"{line}\r\n".encode("ascii"))
    _with_receipt(host.root, key_lines_added={"admin": [], "user": [sha]}, admin_keys_existed=None)
    result = {"version": 2, "kind": "undo", "complete": True, "outcome": "undo_incomplete", "error": "", "errors": {},
              "actions": {"firewall": "skipped:rule_changed"},
              "differences": {"rule_changed": {"expected": "the rule Setup left", "observed": {}}}}
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=result))
    client = _client(host.root)
    real_replace = hosting_setup._replace_user_keys
    monkeypatch.setattr(hosting_setup, "_replace_user_keys", _disk_full)
    _start(client, "undo")
    operation = _operation(client)
    assert operation["state"] == "failed" and operation["outcome"] == "undo_incomplete", operation
    assert operation["differences"] == ["rule_changed", "user_key_lines"], operation
    assert "disk full" in operation["error"], operation
    assert keys.read_bytes() == f"{line}\r\n".encode("ascii")  # the removal failed: the line stays and the record names it
    left = win_hosting.load_state(host.root)["receipt"]
    assert left["key_lines_added"]["user"] == [sha] and left["rule_before"] == {"enabled": True, "profile": ["Any"]}
    monkeypatch.setattr(hosting_setup, "_replace_user_keys", real_replace)
    _start(client, "undo")
    operation = _operation(client)
    assert operation["outcome"] == "undo_incomplete" and operation["differences"] == ["rule_changed"], operation
    assert {"name": "user_key", "result": "applied"} in operation["actions"], operation
    assert keys.read_bytes() == b""  # the key line the preview promised is gone
    left = win_hosting.load_state(host.root)["receipt"]
    assert left["key_lines_added"]["user"] == [] and left["rule_before"] is not None  # the rule's record stays for the next Undo


def test_an_undo_result_that_omits_a_step_keeps_that_step_in_the_receipt(host, monkeypatch):
    """RR2 A12 (fix 3): a part counts as put back only when the result reports its step applied or already and finds
    no difference; a partial result that names only the network keeps the key, the rule and the service records,
    and the operation is not done."""
    _with_receipt(host.root, network_before=[{"id": "{7}", "name": "net7", "category": "Public"}])
    partial = {"version": 2, "kind": "undo", "complete": True, "outcome": "undone", "error": "", "errors": {},
               "actions": {"network_{7}": "applied"}, "differences": {}}
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=partial))
    client = _client(host.root)
    _start(client, "undo")
    operation = _operation(client)
    assert operation["outcome"] == "undo_incomplete" and "does not report" in operation["error"]
    left = win_hosting.load_state(host.root)["receipt"]
    assert left["network_before"] == [] and left["key_lines_added"]["admin"] == [win_hosting.line_sha256(KEYS[0])]
    assert left["rule_before"] == {"enabled": True, "profile": ["Any"]} and left["service_before"] is not None


def test_a_key_file_it_could_not_keep_byte_for_byte_is_refused_before_any_record(host):
    """RR2 fix 3: an account's own key file in UTF-16 is neither re-encoded nor recorded: the key is refused with what
    to do, and the file and the state stay as they were."""
    host.view = _view("key_authorized", admin=False, ownership="adoptable", own_install=False)
    utf16 = b"\xff\xfe" + "ssh-ed25519 AAAA ключ\r\n".encode("utf-16-le")
    keys = _seed_user_keys(host, utf16)
    refused = _client(host.root).post(f"{PREFIX}/authorize-key", json={"key": KEYS[1]})
    assert refused.status_code == 409 and refused.json()["code"] == "keys_unpreservable"
    assert "save it as UTF-8" in refused.json()["error"]
    assert keys.read_bytes() == utf16 and win_hosting.load_state(host.root)["receipt"] is None


# --- review of c51edd09: no retry takes a second identical line ---------------------------------------------------------

def _duplicated_own_key(host):
    """A standard account whose own key file holds the recorded line and an identical copy, and a record that names
    only that line."""
    host.view = _view("key_authorized", admin=False, ownership="adoptable", own_install=False)
    line = _line(KEYS[1])
    ours, sha = f"{line}\r\n".encode("ascii"), win_hosting.line_sha256(line)
    keys = _seed_user_keys(host, b"# mine\n" + ours + ours)
    receipt = _with_receipt(host.root, server="untouched", service_before=None, rule_before=None,
                            key_lines_added={"admin": [], "user": [sha]}, admin_keys_existed=None)
    return keys, ours, sha, receipt


def _disk_full(*_args, **_kwargs):
    raise win_hosting.HostingError("keys_write_failed", "the key file could not be written: disk full", 409)


def test_remove_records_first_so_no_retry_takes_the_identical_copy(host, monkeypatch):
    """Finding 2, Remove: the record stops naming the line before the file changes. An unwritable state file removes
    nothing; a file that cannot be replaced keeps its bytes and the record comes back; the retry takes out one line,
    and the identical copy stays, no longer offered, so a third press cannot take it."""
    from ouroboros import win_hosting_keys

    keys, ours, sha, receipt = _duplicated_own_key(host)

    def revoke():
        return win_hosting_keys.revoke_key(host.root, sha, links=[], consent=lambda press: None)

    real_update, real_replace = win_hosting.update_state, hosting_setup._replace_user_keys
    monkeypatch.setattr(win_hosting, "update_state", lambda *args, **kwargs: (_ for _ in ()).throw(OSError(28, "full")))
    for failing in ("state", "file"):
        with pytest.raises(win_hosting.HostingError) as caught:
            revoke()
        assert caught.value.code == "keys_write_failed", failing
        assert keys.read_bytes() == b"# mine\n" + ours + ours
        assert win_hosting.load_state(host.root)["receipt"] == receipt
        monkeypatch.setattr(win_hosting, "update_state", real_update)
        monkeypatch.setattr(hosting_setup, "_replace_user_keys", _disk_full)
    monkeypatch.setattr(hosting_setup, "_replace_user_keys", real_replace)
    assert revoke()["keys"] == [] and keys.read_bytes() == b"# mine\n" + ours
    assert win_hosting.load_state(host.root)["receipt"] is None
    with pytest.raises(win_hosting.HostingError) as caught:
        revoke()
    assert caught.value.code == "key_not_managed" and keys.read_bytes() == b"# mine\n" + ours


def test_undo_of_own_key_lines_records_first_and_a_retry_takes_one_line(host, monkeypatch):
    """Finding 2, Undo of a standard account's own lines: an unwritable state file removes nothing; a file that cannot
    be replaced keeps its bytes and the record as it was; the retry takes out one line and ends the record, so no
    later Undo can take the copy."""
    keys, ours, _sha, receipt = _duplicated_own_key(host)
    client = _client(host.root)
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result={"complete": True}))
    real_update, real_replace = win_hosting.update_state, hosting_setup._replace_user_keys
    monkeypatch.setattr(win_hosting, "update_state", lambda *args, **kwargs: (_ for _ in ()).throw(OSError(28, "full")))
    for said in ("could not be written", "disk full"):
        _start(client, "undo")
        operation = _operation(client)
        assert operation["outcome"] == "undo_incomplete" and said in operation["error"], operation
        assert win_hosting.load_state(host.root)["receipt"] == receipt
        assert keys.read_bytes() == b"# mine\n" + ours + ours
        monkeypatch.setattr(win_hosting, "update_state", real_update)
        monkeypatch.setattr(hosting_setup, "_replace_user_keys", _disk_full)
    monkeypatch.setattr(hosting_setup, "_replace_user_keys", real_replace)
    _start(client, "undo")
    assert _operation(client)["outcome"] == "undone" and keys.read_bytes() == b"# mine\n" + ours
    assert client.post(f"{PREFIX}/undo", json={}).json()["code"] == "receipt_missing" and host.launches == []


@pytest.mark.parametrize("found", [
    {"expected": 0, "observed": 1},  # a line with the same text stays, as an earlier version's check said
    {"expected": "read back as written", "observed": "the file did not read back as written"}])  # replaced, unread
def test_a_second_elevated_undo_no_longer_names_a_line_the_first_took_out(host, monkeypatch, found):
    """Finding 2, the administrators' list: an Undo that took out one line per recorded SHA (``admin_key`` applied)
    drops those SHAs whatever else it left, also when a line with the same text stays or the replaced file could not
    be read back (UNDO_PS reports that as applied with a difference), so the next Undo, run for the rest, does not
    name that line again and the operation is not reported done."""
    _with_receipt(host.root)
    first = {**_CLEAN_UNDO, "outcome": "undo_incomplete", "errors": {"firewall": "access denied"},
             "actions": {"admin_key": "applied", "firewall": "failed", "service": "applied"},
             "differences": {"key_lines": found}}
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=first))
    client = _client(host.root)
    _start(client, "undo")
    assert _operation(client)["outcome"] == "undo_incomplete"
    left = win_hosting.load_state(host.root)["receipt"]
    assert left["key_lines_added"]["admin"] == [] and left["rule_before"] is not None
    _start(client, "undo")
    _operation(client)
    assert host.launches[-1]["params"]["key_sha_admin"] == []


# --- a retry or restart in the middle of a key removal ------------------------------------------------------------------

def test_an_elevated_undo_that_ran_without_a_final_result_is_never_counted_or_repeated(host, monkeypatch):
    """The bootstrap creates result.json before the script runs, so an empty one (the elevated Undo stopped part way)
    means an unknown part ran: its folder stays through a restart, the record keeps the administrators' key line, no
    second Undo runs over it (it could take an identical copy) and the refusal says how to check by hand."""
    receipt = _with_receipt(host.root)
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=b""))
    client = _client(host.root)
    operation_id = _start(client, "undo")
    operation = _operation(client)
    assert (operation["state"], operation["outcome"]) == ("failed", "unknown"), operation
    assert "left no final result" in operation["error"] and "key_sha_admin" in operation["error"]
    monkeypatch.setattr(hosting_setup, "_OPS", hosting_setup._Operations())  # a restart
    assert hosting_setup._reconcile(host.root, USER_SID) == (False, [operation_id])
    refused = client.post(f"{PREFIX}/undo", json={})
    assert refused.status_code == 409 and refused.json()["code"] == "earlier_result_pending"
    assert f"delete state/{hosting_setup.STAGE_DIR}/{operation_id}" in refused.json()["error"]
    assert len(host.launches) == 1 and win_hosting.load_state(host.root)["receipt"] == receipt


def test_a_stage_folder_whose_step_never_ran_lets_the_ordinary_undo_finish(host, monkeypatch):
    """The neighbouring path: params staged but no result.json (the app stopped before the prompt), so nothing ran;
    the folder goes and the ordinary Undo runs once and ends the record."""
    _with_receipt(host.root)
    earlier = host.root / "state" / hosting_setup.STAGE_DIR / "earlier"
    earlier.mkdir(parents=True)
    (earlier / "params.json").write_bytes(json.dumps({"version": 2, "kind": "undo", "target_sid": USER_SID}).encode())
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=_CLEAN_UNDO))
    client = _client(host.root)
    _start(client, "undo")
    assert _operation(client)["outcome"] == "undone" and not earlier.exists() and len(host.launches) == 1
    assert win_hosting.load_state(host.root)["receipt"] is None


class _Stopped(BaseException):
    """The app ends at this point (a kill, a crash): nothing after it runs."""


@pytest.mark.parametrize("where", ["record_written", "file_written", "file_changed_since"])
def test_a_key_removal_stopped_part_way_is_settled_from_the_key_file(host, monkeypatch, where):
    """Remove of a standard account's own key, stopped after the record forgot the line (the file as before: the line
    is listed again and the next removal takes it), after the file was written (the next step only confirms it: the
    identical copy stays), or with the file changed since (nothing is removed or counted; how to check is said)."""
    from ouroboros import win_hosting_keys

    keys, ours, sha, _receipt = _duplicated_own_key(host)

    def stop(*_args, **_kwargs):
        raise _Stopped()

    real_replace, real_drop = hosting_setup._replace_user_keys, hosting_setup._drop_note
    if where == "file_written":
        monkeypatch.setattr(hosting_setup, "_drop_note", stop)
    else:
        monkeypatch.setattr(hosting_setup, "_replace_user_keys", stop)
    with pytest.raises(_Stopped):
        win_hosting_keys.revoke_key(host.root, sha, links=[], consent=lambda press: None)
    monkeypatch.setattr(hosting_setup, "_replace_user_keys", real_replace)
    monkeypatch.setattr(hosting_setup, "_drop_note", real_drop)
    note = host.root / "state" / hosting_setup.STAGE_DIR / hosting_setup.REMOVAL_NOTE
    assert note.exists() and win_hosting.load_state(host.root)["receipt"] is None
    listed = win_hosting_keys.managed_keys(host.root, admin=False)
    if where == "record_written":
        assert [key["sha"] for key in listed["keys"]] == [sha] and keys.read_bytes() == b"# mine\n" + ours + ours
        win_hosting_keys.revoke_key(host.root, sha, links=[], consent=lambda press: None)
        assert keys.read_bytes() == b"# mine\n" + ours
    elif where == "file_written":
        assert listed["keys"] == [] and keys.read_bytes() == b"# mine\n" + ours
        hosting_setup._write_and_record(host.root, USER_SID, _line(KEYS[1]))  # settles first: adds nothing
        assert keys.read_bytes() == b"# mine\n" + ours and win_hosting.load_state(host.root)["receipt"] is None
    else:
        keys.write_bytes(keys.read_bytes() + b"# added by hand\r\n")
        before = keys.read_bytes()
        assert "cannot be told" in win_hosting_keys.managed_keys(host.root, admin=False)["error"]
        with pytest.raises(win_hosting.HostingError) as caught:
            hosting_setup._write_and_record(host.root, USER_SID, _line(KEYS[0]))
        assert sha in caught.value.message and keys.read_bytes() == before and note.exists()
        return
    assert not note.exists() and win_hosting.load_state(host.root)["receipt"] is None
    with pytest.raises(win_hosting.HostingError) as caught:
        win_hosting_keys.revoke_key(host.root, sha, links=[], consent=lambda press: None)
    assert caught.value.code == "key_not_managed" and keys.read_bytes() == b"# mine\n" + ours


# --- a recorded result changes the record once, also when its stage folder outlives its removal -------------------------

def _stage_folders_outlive_removal(monkeypatch):
    """Removing a stage folder fails (a file in use, access denied), as on Windows it can: the folder stays."""
    import shutil

    real = shutil.rmtree

    def kept(path, *args, **kwargs):
        if pathlib.Path(path).parent.name != hosting_setup.STAGE_DIR:
            return real(path, *args, **kwargs)
        if not kwargs.get("ignore_errors"):
            raise PermissionError(13, "The process cannot access the file because it is being used by another process")
        return None

    monkeypatch.setattr(shutil, "rmtree", kept)
    return lambda: monkeypatch.setattr(shutil, "rmtree", real)


@pytest.mark.parametrize("restart", [False, True])
def test_an_undo_whose_folder_outlived_its_removal_never_changes_a_newer_record(host, monkeypatch, restart):
    """Residual 4: an Undo result recorded on the normal path, whose folder could not be removed, is named in
    ``recorded_steps`` by the same write. The next Setup records the same administrators' line again; the later clean-up
    (also after a restart) only removes the old folder and leaves that newer record whole, so the next Undo still
    names the line."""
    sha = win_hosting.line_sha256(KEYS[0])
    _with_receipt(host.root)
    removable = _stage_folders_outlive_removal(monkeypatch)
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=_CLEAN_UNDO))
    client = _client(host.root)
    undo_id = _start(client, "undo")
    assert _operation(client)["outcome"] == "undone"
    state = win_hosting.load_state(host.root)
    assert state["receipt"] is None and state["recorded_steps"] == [undo_id]
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=_v2_result()))
    setup_id = _start(client, body={"key": KEYS[0]})  # its clean-up only tries to remove the Undo's folder again
    _operation(client)
    newer = win_hosting.load_state(host.root)
    assert newer["receipt"]["key_lines_added"]["admin"] == [sha]
    assert newer["recorded_steps"] == [undo_id, setup_id]
    stage = host.root / "state" / hosting_setup.STAGE_DIR
    assert sorted(entry.name for entry in stage.iterdir()) == sorted([undo_id, setup_id])
    if restart:
        monkeypatch.setattr(hosting_setup, "_OPS", hosting_setup._Operations())
    removable()
    assert hosting_setup._reconcile(host.root, USER_SID)[1] == [] and list(stage.iterdir()) == []
    assert win_hosting.load_state(host.root)["receipt"] == newer["receipt"]
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=_CLEAN_UNDO))
    last = _start(client, "undo")
    assert _operation(client)["outcome"] == "undone" and len(host.launches) == 3
    assert host.launches[-1]["params"]["key_sha_admin"] == [sha]
    state = win_hosting.load_state(host.root)
    assert state["receipt"] is None and state["recorded_steps"] == [last]  # no step whose folder went is kept


def test_a_setup_settled_after_a_restart_whose_folder_stayed_is_not_merged_again_after_undo(host, monkeypatch):
    """Residual 4, the restored path: a Setup result left unread is recorded by a later clean-up whose removal fails;
    the Undo that follows ends the record, and no later clean-up merges that Setup into it again."""
    unread = hosting_setup._CUSTODY_UNREAD[0]
    monkeypatch.setattr(hosting_setup, "_result_custody_problem", lambda fd, user_sid: unread)
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=_v2_result()))
    client = _client(host.root)
    setup_id = _start(client, body={"key": KEYS[0]})
    assert _operation(client)["outcome"] == "unknown" and win_hosting.load_state(host.root)["receipt"] is None
    monkeypatch.setattr(hosting_setup, "_OPS", hosting_setup._Operations())  # a restart
    monkeypatch.setattr(hosting_setup, "_result_custody_problem", lambda fd, user_sid: "")
    removable = _stage_folders_outlive_removal(monkeypatch)
    assert hosting_setup._reconcile(host.root, USER_SID) == (True, [])
    state = win_hosting.load_state(host.root)
    assert state["receipt"]["key_lines_added"]["admin"] == [win_hosting.line_sha256(KEYS[0])]
    assert state["recorded_steps"] == [setup_id] and (host.root / "state" / hosting_setup.STAGE_DIR / setup_id).is_dir()
    monkeypatch.setattr(hosting_setup, "_launch_elevated", _launcher(host, result=_CLEAN_UNDO))
    _start(client, "undo")
    assert _operation(client)["outcome"] == "undone" and win_hosting.load_state(host.root)["receipt"] is None
    monkeypatch.setattr(hosting_setup, "_OPS", hosting_setup._Operations())  # another restart
    removable()
    assert hosting_setup._reconcile(host.root, USER_SID)[1] == []
    assert win_hosting.load_state(host.root)["receipt"] is None
    assert list((host.root / "state" / hosting_setup.STAGE_DIR).iterdir()) == []
    assert len(host.launches) == 2


def test_a_full_recorded_steps_keeps_every_remaining_folder_and_holds_the_new_result(host, monkeypatch):
    """Residual 4, the bound: 256 recorded folders that outlived their removal, in a state file of the earlier shape.
    A new Setup or Undo result is not recorded (``_NO_ROOM``) rather than dropping the first step, whose folder
    stays and must never apply its result to the newer record; a folder that cannot be read is not taken as gone.
    Once one folder can go, the same result is recorded and the other steps stay named."""
    stage = hosting_setup._stage_parent(host.root)
    old = [f"old{i:03d}" for i in range(256)]
    for name in [*old, "new"]:
        (stage / name).mkdir()
    path = host.root / "state" / "win_hosting.json"
    win_hosting.write_owner_only_bytes(path, json.dumps(
        {"version": 1, "hosting": True, "receipt": None, "recorded_steps": old}).encode("utf-8"))
    for kind, result in (("setup", _v2_result()), ("undo", _CLEAN_UNDO)):
        assert hosting_setup._record_result(host.root, USER_SID, "new", kind, result) == (hosting_setup._NO_ROOM,
                                                                                          False)
        assert win_hosting.load_state(host.root)["recorded_steps"] == old
    (stage / old[1]).rmdir()  # this folder can be removed again; the first one cannot be read
    real_lstat = os.lstat

    def unreadable(target, *args, **kwargs):
        if pathlib.Path(target) == stage / old[0]:
            raise PermissionError(13, "Access is denied")
        return real_lstat(target, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", unreadable)
    assert hosting_setup._record_result(host.root, USER_SID, "new", "setup", _v2_result()) == ("", False)
    monkeypatch.setattr(os, "lstat", real_lstat)
    state = win_hosting.load_state(host.root)
    assert state["recorded_steps"] == [old[0], *old[2:], "new"] and state["receipt"] is not None
    receipt = state["receipt"]
    assert hosting_setup._record_result(host.root, USER_SID, old[0], "setup", _v2_result()) == ("", False)
    assert hosting_setup._record_result(host.root, USER_SID, "new", "setup", _v2_result()) == ("", False)
    assert win_hosting.load_state(host.root)["receipt"] == receipt  # neither applies twice


def test_a_state_file_with_a_malformed_recorded_steps_is_not_a_hosting_state(host):
    """``recorded_steps`` is read only as a short list of stage folder names; any other shape makes the file
    unreadable (hosting off, every change refused), as any other malformed field does, rather than forgetting what
    ran."""
    path = host.root / "state" / "win_hosting.json"
    for bad in ("x", ["../up"], [1], ["a"] * 257):
        document = {"version": 1, "hosting": True, "receipt": None, "recorded_steps": bad}
        win_hosting.write_owner_only_bytes(path, json.dumps(document).encode("utf-8"))
        state = win_hosting.load_state(host.root)
        assert not state["readable"] and state["error"] == "not a hosting state document", bad
    win_hosting.write_owner_only_bytes(path, json.dumps({**document, "recorded_steps": ["0123abcd"]}).encode("utf-8"))
    assert win_hosting.load_state(host.root)["recorded_steps"] == ["0123abcd"]

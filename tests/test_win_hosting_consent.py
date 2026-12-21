"""The owner's one-use approval of one exact Windows hosting change (win_hosting_consent, #4963).

A change runs only on a preview the server worded and a trusted origin approved: here the desktop app's private
launcher pipe (``receive_pipe_approval``), never a request field. The identities are fictitious and every effect is an
inert recorder, so nothing touches the operating system or the network.
"""

from __future__ import annotations

import io
import json
import threading
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from ouroboros import desktop_autostart, packaged_cli, peer_door, win_hosting, win_hosting_consent
from ouroboros import win_hosting_setup as hosting_setup
from ouroboros.gateway import win_hosting as routes

PREFIX = "/api/windows-hosting"
SID_A = "S-1-5-21-111111111-222222222-333333333-1001"  # fictitious
SID_B = "S-1-5-21-444444444-555555555-666666666-1002"  # fictitious
KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl test"
OFFER = [{"id": "{A1}", "name": "Example Net", "alias": "Wi-Fi", "index": 3, "to": "Private"}]


def _view(sid: str) -> dict:
    items = [{"id": "service_running_auto", "state": "missing", "code": "not_running"},
             {"id": "firewall_rule", "state": "missing", "code": "rule_absent"},
             {"id": "network_category", "state": "missing", "code": "public_network", "offer": OFFER},
             {"id": "key_authorized", "state": "missing", "code": "admin_keys_absent"}]
    return {"supported": True, "items": items, "hosting": False, "receipt_present": False, "first_connect": None,
            "account": {"sid": sid, "name": "example-user", "is_admin_target": True, "key_file": "administrators",
                        "key_file_value": ""},
            "server": {"ownership": "ours", "own_install": False, "service_exists": True, "config_sha256": "cd" * 32}}


@pytest.fixture
def host(tmp_path, monkeypatch):
    """A Windows-shaped host whose every effect is recorded, never performed."""
    monkeypatch.setattr(win_hosting_consent, "_PREVIEWS", {})
    monkeypatch.setattr(win_hosting_consent, "_EPOCH", 0)
    monkeypatch.setattr(win_hosting, "supported", lambda: True)
    monkeypatch.setattr(hosting_setup, "_OPS", hosting_setup._Operations())
    state = SimpleNamespace(root=tmp_path, sid=SID_A, launches=[], switches=[])
    monkeypatch.setattr(win_hosting, "detect", lambda root, **_kw: _view(state.sid))
    monkeypatch.setattr(win_hosting, "read_account", lambda: {"sid": state.sid, "name": "example-user", "error": ""})
    monkeypatch.setattr(hosting_setup, "_reconcile", lambda root, sid: (False, []))
    monkeypatch.setattr(hosting_setup, "_check_room", lambda root, sid, plan: None)
    monkeypatch.setattr(hosting_setup._OPS, "launch", lambda kind, view, work: state.launches.append(kind) or "op1")
    monkeypatch.setattr(win_hosting, "set_hosting", lambda root, on: state.switches.append(("hosting", on)))
    monkeypatch.setattr(peer_door, "set_tls_hosting", lambda root, on: state.switches.append(("door", on)))
    monkeypatch.setattr(packaged_cli, "resolve_packaged_runtime", lambda: (_ for _ in ()).throw(
        packaged_cli.PackagedCLIError("source install")))
    monkeypatch.setattr(desktop_autostart, "autostart_status", lambda on=None: state.switches.append(("sign_in", on)) or {})
    monkeypatch.setattr(desktop_autostart, "background_status", lambda on=None: state.switches.append(("keep", on)) or {})
    monkeypatch.setattr(peer_door, "ensure_tls_door_running", lambda root: state.switches.append(("listen", True)) or {})
    app = Starlette(routes=routes.win_hosting_routes())
    app.state.drive_root = tmp_path
    state.client = TestClient(app)
    return state


def _preview(host, operation: str, **fields) -> dict:
    response = host.client.post(f"{PREFIX}/preview", json={"operation": operation, **fields})
    assert response.status_code == 200, response.text
    assert response.headers.get("cache-control") == "no-store"
    return response.json()


def _desktop_approves(preview: dict) -> None:
    """The launcher's line, as the server reads it from its private stdin pipe."""
    line = f"hosting_approve {preview['preview_id']} {preview['basis']}\n".encode("ascii")
    from ouroboros.server_process import _consume_launcher_pipe

    panic = []
    assert _consume_launcher_pipe(io.BytesIO(line + b"quit\n"), panic.append,
                                  win_hosting_consent.receive_pipe_approval) == "launcher_quit"
    assert panic == []  # the post-Panic start is a different line


def test_the_preview_words_the_exact_change_and_changes_nothing(host):
    preview = _preview(host, "setup", key=KEY, interfaces=["{A1}"])
    text = "\n".join(preview["lines"])
    assert f"Windows account: example-user ({SID_A})" in text and str(host.root) in text
    assert win_hosting.fingerprint(KEY) in text and "“Example Net” ({A1})" in text
    assert "Let TCP port 22 in on home and work networks" in text and "every administrator account" in text
    assert preview["state"] == "pending" and len(preview["basis"]) == 32 and preview["title"]
    again = host.client.get(f"{PREFIX}/preview/{preview['preview_id']}").json()
    assert again["lines"] == preview["lines"] and again["state"] == "pending"
    assert host.launches == [] and host.switches == []


def test_an_approved_preview_runs_once(host):
    preview = _preview(host, "setup", key=KEY, interfaces=["{A1}"])
    _desktop_approves(preview)
    assert host.client.get(f"{PREFIX}/preview/{preview['preview_id']}").json()["state"] == "approved"
    body = {"key": KEY, "interfaces": ["{A1}"], "approval": preview["preview_id"]}
    first = host.client.post(f"{PREFIX}/setup", json=body)
    assert first.status_code == 202 and host.launches == ["setup"]
    again = host.client.post(f"{PREFIX}/setup", json=body)
    assert again.status_code == 403 and again.json()["code"] == "owner_approval_required"
    assert host.launches == ["setup"]
    assert host.client.get(f"{PREFIX}/preview/{preview['preview_id']}").status_code == 404


@pytest.mark.parametrize("operation, fields, route, press", [
    ("enable", {"enabled": True}, "enable", {"enabled": True}),
    ("enable", {"enabled": False}, "enable", {"enabled": False}),
    ("authorize_key", {"key": KEY}, "authorize-key", {"key": KEY}),
    ("setup", {}, "setup", {}),
])
def test_every_change_waits_for_the_owner(host, operation, fields, route, press):
    """Without an approval, with one still waiting (the owner cancelled the dialog: no line came) or with a request
    field claiming one, a change is refused before it reads or changes anything."""
    preview = _preview(host, operation, **fields)
    for body in (press, {**press, "approval": ""}, {**press, "approval": preview["preview_id"]},
                 {**press, "approval": preview["basis"]}):
        refused = host.client.post(f"{PREFIX}/{route}", json=body)
        assert refused.status_code == 403 and refused.json()["code"] == "owner_approval_required", body
    for extra in ({"approved": True}, {"owner": True}):
        assert host.client.post(f"{PREFIX}/{route}", json={**press, **extra,
                                                           "approval": preview["preview_id"]}).status_code == 400
    assert host.launches == [] and host.switches == []
    _desktop_approves(preview)
    done = host.client.post(f"{PREFIX}/{route}", json={**press, "approval": preview["preview_id"]})
    assert done.status_code in (200, 202), done.text
    assert host.launches or host.switches


def test_undo_waits_for_the_owner_too(host, monkeypatch):
    receipt = {"version": 2, "op": "setup", "at": "2026-12-10T10:00:00Z", "target_sid": SID_A, "server": "adopted",
               "own_install": False, "installed": False, "service_before": None, "rule_name": "x", "rule_created": True,
               "rule_before": None, "network_before": [], "group_added": True,
               "key_lines_added": {"admin": [], "user": []}, "admin_keys_existed": None,
               "rule_scope_sha256": "ab" * 32, "rule_after": {"enabled": True, "profile": ["Domain", "Private"]},
               "config_lines_added": [], "sshd_config_sha256_before": "", "sshd_config_sha256_after": ""}
    monkeypatch.setattr(win_hosting, "load_state", lambda root: {"readable": True, "receipt": receipt})
    monkeypatch.setattr(hosting_setup, "undo_params", lambda receipt, sid: {"target_sid": sid})
    preview = _preview(host, "undo")
    text = "\n".join(preview["lines"])
    assert "Remove the firewall rule it added" in text and "OpenSSH Users group" in text
    assert host.client.post(f"{PREFIX}/undo", json={}).status_code == 403
    _desktop_approves(preview)
    assert host.client.post(f"{PREFIX}/undo", json={"approval": preview["preview_id"]}).status_code == 202
    assert host.launches == ["undo"]


def test_a_change_of_the_computer_after_approval_makes_it_stale(host):
    """The press reads the subject again; the approval holds only for the state it was given in."""
    preview = _preview(host, "setup", key=KEY)
    _desktop_approves(preview)
    host.sid = SID_B  # another account now: the approved plan is not the one that would run
    stale = host.client.post(f"{PREFIX}/setup", json={"key": KEY, "approval": preview["preview_id"]})
    assert stale.status_code == 409 and stale.json()["code"] == "approval_stale"
    assert host.launches == []
    host.sid = SID_A  # back as it was: a used-up approval stays used up
    again = host.client.post(f"{PREFIX}/setup", json={"key": KEY, "approval": preview["preview_id"]})
    assert again.status_code == 403 and host.launches == []


def test_an_approval_covers_only_its_own_change(host):
    preview = _preview(host, "enable", enabled=True)
    _desktop_approves(preview)
    for route, body in (("enable", {"enabled": False}), ("enable", {"enabled": True, "force": True}),
                        ("setup", {}), ("authorize-key", {"key": KEY})):
        refused = host.client.post(f"{PREFIX}/{route}", json={**body, "approval": preview["preview_id"]})
        assert refused.status_code == 403 and refused.json()["code"] == "owner_approval_required", (route, body)
    assert host.launches == [] and host.switches == []
    assert host.client.post(f"{PREFIX}/enable", json={"enabled": True, "approval": preview["preview_id"]}).status_code \
        != 403


def test_a_used_approval_makes_every_other_one_stale(host):
    one, two = _preview(host, "enable", enabled=False), _preview(host, "setup")
    _desktop_approves(one)
    _desktop_approves(two)
    assert host.client.post(f"{PREFIX}/enable", json={"enabled": False, "approval": one["preview_id"]}).status_code \
        == 200
    late = host.client.post(f"{PREFIX}/setup", json={"approval": two["preview_id"]})
    assert late.status_code == 409 and late.json()["code"] == "approval_stale"
    assert host.launches == [] and host.switches == [("hosting", False), ("door", False)]
    # A preview opened before an approval was used cannot be approved afterwards either.
    three, four = _preview(host, "setup"), _preview(host, "setup")
    _desktop_approves(three)
    assert host.client.post(f"{PREFIX}/setup", json={"approval": three["preview_id"]}).status_code == 202
    assert win_hosting_consent.approve(four["preview_id"], four["basis"]) is False


def test_concurrent_presses_of_one_approval_run_once(host, monkeypatch):
    preview = _preview(host, "setup")
    _desktop_approves(preview)
    gate = threading.Barrier(2)
    real = win_hosting_consent.consume

    def lined_up(*args):
        gate.wait(5)
        return real(*args)

    monkeypatch.setattr(win_hosting_consent, "consume", lined_up)
    monkeypatch.setattr(hosting_setup._OPS, "claim", lambda: None)  # both reach the approval at once
    monkeypatch.setattr(hosting_setup._OPS, "release", lambda: None)
    answers = []

    def press():
        try:
            hosting_setup.start_setup(host.root, consent=win_hosting_consent.consumer(preview["preview_id"], "setup",
                                                                                       {"key": "", "interfaces": []}))
            answers.append("ran")
        except win_hosting.HostingError as exc:
            answers.append(exc.code)

    threads = [threading.Thread(target=press) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert sorted(answers) == ["owner_approval_required", "ran"] and host.launches == ["setup"]


@pytest.mark.parametrize("line", [
    b"hosting_approve zz 00\n",
    b"hosting_approve " + b"a" * 32 + b"\n",
    b"hosting_approve " + b"a" * 32 + b" " + b"b" * 32 + b" extra\n",
])
def test_a_malformed_or_unmatched_pipe_line_approves_nothing(host, line):
    preview = _preview(host, "setup")
    from ouroboros.server_process import _consume_launcher_pipe

    wrong = f"hosting_approve {preview['preview_id']} {'0' * 32}\n".encode("ascii")
    assert _consume_launcher_pipe(io.BytesIO(line + wrong + b"quit\n"), lambda basis: None,
                                  win_hosting_consent.receive_pipe_approval) == "launcher_quit"
    assert host.client.get(f"{PREFIX}/preview/{preview['preview_id']}").json()["state"] == "pending"
    assert win_hosting_consent.approve("f" * 32, preview["basis"]) is False


def test_an_expired_preview_is_stale_and_cannot_be_approved(host, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(win_hosting_consent, "_clock", lambda: now[0])
    preview = _preview(host, "setup")
    _desktop_approves(preview)
    now[0] += win_hosting_consent.TTL_SEC + 1
    assert host.client.get(f"{PREFIX}/preview/{preview['preview_id']}").json()["state"] == "stale"
    late = host.client.post(f"{PREFIX}/setup", json={"approval": preview["preview_id"]})
    assert late.status_code == 409 and late.json()["code"] == "approval_stale" and host.launches == []
    fresh = _preview(host, "setup")
    now[0] += win_hosting_consent.TTL_SEC + 1
    assert win_hosting_consent.approve(fresh["preview_id"], fresh["basis"]) is False


def test_previews_are_bounded_and_unknown_ones_are_404(host):
    for _ in range(win_hosting_consent.MAX_OPEN + 3):
        _preview(host, "setup")
    assert len(win_hosting_consent._PREVIEWS) == win_hosting_consent.MAX_OPEN
    missing = host.client.get(f"{PREFIX}/preview/{'e' * 32}")
    assert missing.status_code == 404 and missing.json()["code"] == "preview_unknown"
    for body in ({"operation": "format_disk"}, {"operation": "setup", "approval": "x"}, ["setup"],
                 {"operation": "setup", "interfaces": [7]}):
        assert host.client.post(f"{PREFIX}/preview", json=body).status_code == 400, body


def test_the_desktop_dialog_shows_the_servers_words_and_sends_only_on_yes(monkeypatch):
    preview_id, basis = "a" * 32, "b" * 32
    answer = {"preview_id": preview_id, "operation": "setup", "lines": ["Windows account: example-user", "- step"],
              "basis": basis, "state": "pending"}
    opened, asked, sent = [], [], []

    class _Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(win_hosting_consent.urllib.request, "urlopen",
                        lambda url, timeout: opened.append(url) or _Response(json.dumps(answer).encode()))
    for yes in (False, True):
        result = win_hosting_consent.request_desktop_approval(
            8765, preview_id, lambda title, message, yes=yes: asked.append((title, message)) or yes,
            lambda line: sent.append(line) or True)
        assert result == ({"submitted": True} if yes else {"submitted": False, "cancelled": True})
    assert opened == [f"http://127.0.0.1:8765/api/windows-hosting/preview/{preview_id}"] * 2
    assert asked[0] == ("Set up connections to this computer?", "Windows account: example-user\n- step")
    assert sent == [f"hosting_approve {preview_id} {basis}\n".encode("ascii")]
    # A preview no longer waiting, an id the server did not open, or no private channel: nothing is asked or sent.
    answer["state"] = "approved"
    assert win_hosting_consent.request_desktop_approval(8765, preview_id, lambda *a: True, sent.append)["submitted"] \
        is False
    assert win_hosting_consent.request_desktop_approval(8765, "../x", lambda *a: True, sent.append)["submitted"] is False
    bridge = win_hosting_consent.DesktopHostingApproval()
    assert bridge.request_windows_hosting_approval(preview_id)["submitted"] is False
    assert len(sent) == 1 and len(asked) == 2

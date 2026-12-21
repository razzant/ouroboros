"""Hermetic tests for ``ouroboros.peer_ssh_manager`` over two real ASGI peer doors and fake SSH."""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from typing import Any, Callable, Dict

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

import ouroboros.config as cfg
import ouroboros.peer_channel as peer_channel
import ouroboros.peer_door as peer_door
import ouroboros.peer_link_store as peer_link_store
import ouroboros.peer_links as peer_links
import ouroboros.peer_remote_cli as peer_remote_cli
import ouroboros.peer_replies as peer_replies
import ouroboros.peer_ssh as peer_ssh
import ouroboros.peer_ssh_manager as peer_ssh_manager
import ouroboros.peer_win_ssh as peer_win_ssh
from ouroboros import install_identity, places
from ouroboros.gateway.peer_letters_api import peer_owner_routes
from ouroboros.install_identity import acting_as
from ouroboros.peer_ssh_exec import (
    REASON_AUTH_REQUIRED,
    REASON_COMMAND_TIMEOUT,
    REASON_HOST_KEY_FAILED,
    REASON_HOST_UNREACHABLE,
    REASON_REMOTE_DOOR_UNREACHABLE,
    PeerSshCommandResult,
    derive_link16,
)
from ouroboros.platform_layer import pid_is_alive
from tests._peer_letters_shared import init_control_state
from tests.test_peer_door import _serve_door_in_thread
from tests.test_peer_ssh import _accept_until_stopped, _stoppable_accept_loop

_POSIX_ONLY = pytest.mark.skipif(os.name == "nt", reason="SSH Unix-socket channel tests are POSIX-only")

_FAKE_SSH_MANAGER_BODY = textwrap.dedent(
    """\
    import json, os, pathlib, shlex, signal, socket, subprocess, sys, threading, time

    STATE_FILE = pathlib.Path(os.environ["FAKE_MGR_SSH_STATE"])
    LOG_FILE = pathlib.Path(os.environ["FAKE_MGR_SSH_LOG"])

    def load_state():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))

    def record(kind, extra=None):
        row = {"ts": time.time(), "pid": os.getpid(), "kind": kind, "argv": sys.argv[1:]}
        if extra:
            row.update(extra)
        with LOG_FILE.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\\n")

    def parse_args(argv):
        opts, fw_l, fw_r, pos = [], [], [], []
        ctl_path = ctl_cmd = None
        no_cmd = False
        i = 0
        while i < len(argv):
            arg = argv[i]
            if arg == "--":
                pos.extend(argv[i + 1:])
                break
            if arg == "-N":
                no_cmd = True; i += 1
            elif arg in ("-o", "-S", "-F", "-O", "-L", "-R"):
                val = argv[i + 1]
                if arg == "-o":
                    opts.append(val)
                    if val.startswith("ControlPath="):
                        ctl_path = val.split("=", 1)[1]
                elif arg == "-S":
                    ctl_path = val
                elif arg == "-O":
                    ctl_cmd = val
                elif arg == "-L":
                    fw_l.append(val)
                elif arg == "-R":
                    fw_r.append(val)
                i += 2
            else:
                pos.append(arg); i += 1
        return {"opts": opts, "forwards_l": fw_l, "forwards_r": fw_r, "ctl_path": ctl_path,
                "ctl_cmd": ctl_cmd, "no_cmd": no_cmd, "positionals": pos}

    def relay(src, dst):
        try:
            while True:
                data = src.recv(8192)
                if not data:
                    break
                dst.sendall(data)
        except OSError:
            pass
        finally:
            try:
                dst.shutdown(socket.SHUT_WR)
            except OSError:
                pass

    def start_proxy(listen_path, target_path):
        p = pathlib.Path(listen_path)
        if p.exists() or p.is_symlink():
            p.unlink()
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(p))
        os.chmod(p, 0o600)
        srv.listen(32)

        def accept_loop():
            while True:
                try:
                    conn, _ = srv.accept()
                except OSError:
                    break
                try:
                    up = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    up.connect(target_path)
                except OSError:
                    conn.close()
                    continue
                threading.Thread(target=relay, args=(conn, up), daemon=True).start()
                threading.Thread(target=relay, args=(up, conn), daemon=True).start()

        threading.Thread(target=accept_loop, daemon=True).start()
        return srv

    def run_remote_shell(cmd_str):
        st = load_state()
        if st.get("remote_cmd_mode") == "fail":
            return int(st.get("remote_cmd_rc", 255)), "", st.get("remote_cmd_stderr", "Permission denied (publickey).")
        env = dict(os.environ)
        env["HOME"] = st["remote_home"]
        done = subprocess.run(["/bin/sh", "-c", cmd_str], capture_output=True, text=True, errors="replace", env=env)
        return done.returncode, done.stdout, done.stderr

    def run_master(parsed):
        st = load_state()
        record("master")
        if st.get("master_mode", "ok") != "ok":
            sys.stderr.write(st.get("master_stderr", "Permission denied (publickey).") + "\\n")
            sys.stderr.flush()
            sys.exit(int(st.get("master_rc", 255)))
        ctl_file = pathlib.Path(parsed["ctl_path"])
        if ctl_file.exists() or ctl_file.is_symlink():
            ctl_file.unlink()
        ctl_srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        ctl_srv.bind(str(ctl_file))
        os.chmod(ctl_file, 0o600)
        ctl_srv.listen(16)
        stop_ev = threading.Event()
        proxies = []

        def _sig(_s, _f):
            for srv in proxies:
                srv.close()
            ctl_srv.close()
            os._exit(255)

        signal.signal(signal.SIGTERM, _sig)
        signal.signal(signal.SIGINT, _sig)

        while not stop_ev.is_set():
            try:
                conn, _ = ctl_srv.accept()
            except OSError:
                break
            try:
                req = json.loads(conn.recv(16384).decode("utf-8", "replace") or "{}")
                act = req.get("action")
                if act == "check":
                    conn.sendall(json.dumps({"rc": 0, "stderr": f"Master running (pid={os.getpid()})\\n"}).encode("utf-8"))
                elif act == "exit":
                    conn.sendall(json.dumps({"rc": 0, "stderr": "Exit request sent.\\n"}).encode("utf-8"))
                    stop_ev.set(); ctl_srv.close()
                elif act == "forward":
                    for spec in req.get("forwards_l", []):
                        l_src, l_dst = spec.split(":", 1)
                        proxies.append(start_proxy(l_src, l_dst))
                    for spec in req.get("forwards_r", []):
                        r_src, r_dst = spec.split(":", 1)
                        proxies.append(start_proxy(r_src, r_dst))
                    conn.sendall(json.dumps({"rc": 0, "stderr": ""}).encode("utf-8"))
                elif act == "exec":
                    rc, out, err = run_remote_shell(req.get("cmd", ""))
                    conn.sendall(json.dumps({"rc": rc, "stdout": out, "stderr": err}).encode("utf-8"))
            finally:
                conn.close()
        for srv in proxies:
            srv.close()
        sys.exit(255)

    def send_mux(ctl_path, payload):
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.connect(ctl_path)
            sock.sendall(json.dumps(payload).encode("utf-8"))
            chunks = []
            while True:
                part = sock.recv(16384)
                if not part:
                    break
                chunks.append(part)
        except OSError as exc:
            sys.stderr.write(f"Control socket connect({ctl_path}): {exc}\\n")
            sys.exit(255)
        finally:
            sock.close()
        return json.loads(b"".join(chunks).decode("utf-8"))

    def main():
        parsed = parse_args(sys.argv[1:])
        opts_map = dict(item.split("=", 1) for item in parsed["opts"] if "=" in item)
        if opts_map.get("ControlMaster") == "yes" and parsed["no_cmd"]:
            run_master(parsed); return
        if parsed["ctl_cmd"] in ("check", "exit", "forward"):
            record(f"mux_{parsed['ctl_cmd']}")
            resp = send_mux(parsed["ctl_path"], {"action": parsed["ctl_cmd"], "forwards_l": parsed["forwards_l"], "forwards_r": parsed["forwards_r"]})
            if resp.get("stderr"): sys.stderr.write(resp["stderr"])
            sys.exit(int(resp.get("rc", 0)))
        cmd_str = " ".join(parsed["positionals"][1:])
        if parsed["ctl_path"] and parsed["ctl_path"] != "none":
            record("mux_exec", {"cmd": cmd_str})
            resp = send_mux(parsed["ctl_path"], {"action": "exec", "cmd": cmd_str})
            sys.stdout.write(resp.get("stdout", "")); sys.stderr.write(resp.get("stderr", ""))
            sys.exit(int(resp.get("rc", 0)))
        record("oneshot_exec", {"cmd": cmd_str})
        rc, out, err = run_remote_shell(cmd_str)
        sys.stdout.write(out); sys.stderr.write(err)
        sys.exit(rc)

    if __name__ == "__main__":
        main()
    """
)

_FAKE_REMOTE_OUROBOROS_CLI = textwrap.dedent(
    """\
    import json, os, pathlib, sys
    sys.path.insert(0, os.environ["FAKE_REPO_ROOT"])
    os.environ["OUROBOROS_DATA_DIR"] = os.environ["FAKE_REMOTE_DATA_DIR"]
    from ouroboros import peer_channel, peer_link_store, peer_links
    from ouroboros.install_identity import acting_as

    root = pathlib.Path(os.environ["FAKE_REMOTE_DATA_DIR"])
    dd = peer_channel.ensure_door_dir(root, create=False)
    if (dd / "door.sock").exists():
        peer_channel.register_door_status(root, listening=True, door_dir=str(dd), socket_path=str(dd / "door.sock"))
    args = sys.argv[1:]
    if len(args) < 2 or args[0] != "link":
        sys.stderr.write("unsupported command\\n"); sys.exit(1)
    sub = args[1]
    try:
        with acting_as(root):
            if sub == "invite":
                may_start = "--no-may-start" not in args
                remote = "--remote" in args
                label = ""
                for tok in args[2:]:
                    if tok.startswith("--label="):
                        label = tok.split("=", 1)[1]
                out = peer_links.create_invite(root, may_start=may_start, remote=remote, label=label)
                print(json.dumps(out))
            elif sub == "show":
                lid = args[2]
                row = peer_link_store.read_registry(root)["links"].get(lid)
                if not row:
                    print(json.dumps({"refusal_code": "link_unknown", "detail": "not found", "status": 401}))
                    sys.exit(1)
                print(json.dumps({"link": peer_links.link_view(root, lid)}))
            elif sub == "confirm":
                lid = args[2]
                print(json.dumps({"link": peer_links.confirm(root, lid)}))
            elif sub == "revoke":
                lid = args[2]
                print(json.dumps({"link": peer_links.revoke(root, lid)}))
            else:
                sys.stderr.write(f"unknown subcommand: {sub}\\n"); sys.exit(1)
    except peer_link_store.PeerLinkError as exc:
        print(json.dumps({"refusal_code": exc.code, "detail": str(exc), "status": exc.status}))
        sys.exit(1)
    """
)


def _wait_until(predicate: Callable[[], bool], timeout: float = 5.0, step: float = 0.03) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return predicate()


@pytest.fixture
def two_node_stand(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """Two isolated Ouroboros roots (Mac opener + Server receiver) with real peer_door UDS servers."""
    short_base = tempfile.TemporaryDirectory(prefix="d2m-", dir=("/tmp" if os.name != "nt" else None))
    short_root = pathlib.Path(short_base.name)
    os.chmod(short_root, 0o700)
    mac_root = short_root / "mac"
    srv_root = short_root / "srv"
    mac_root.mkdir(mode=0o700)
    srv_root.mkdir(mode=0o700)

    monkeypatch.setattr(cfg, "SETTINGS_PATH", mac_root / "settings.json")
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(mac_root))
    orig_ownership = install_identity._ownership
    base_resolved = short_root.resolve()

    def _multi_root_ownership(target, *, initialize=True):
        root = install_identity.layout_root(target)
        if base_resolved in root.parents and (root / install_identity.IDENTITY_PATH).is_file():
            with acting_as(root):
                return orig_ownership(target, initialize=False)
        return orig_ownership(target, initialize=initialize)

    monkeypatch.setattr(install_identity, "_ownership", _multi_root_ownership)
    init_control_state(mac_root, enabled=False)
    init_control_state(srv_root, enabled=False)
    repo_root = str(pathlib.Path(__file__).resolve().parents[1])

    remote_home = tmp_path / "remote-home"
    # _remote_cli_cmd searches this before system directories; never run an installed Ouroboros.
    remote_bin = remote_home / ".local" / "bin"
    remote_bin.mkdir(parents=True)
    remote_cli = remote_bin / "ouroboros"
    remote_cli.write_text(f"#!{sys.executable}\n{_FAKE_REMOTE_OUROBOROS_CLI}", encoding="utf-8")
    remote_cli.chmod(0o755)

    state_file = tmp_path / "mgr_ssh_state.json"
    log_file = tmp_path / "mgr_ssh_log.jsonl"
    state_file.write_text(json.dumps({"master_mode": "ok", "remote_home": str(remote_home)}), encoding="utf-8")
    log_file.write_text("", encoding="utf-8")

    fake_ssh = tmp_path / "fake_ssh"
    fake_ssh.write_text(f"#!{sys.executable}\n{_FAKE_SSH_MANAGER_BODY}", encoding="utf-8")
    fake_ssh.chmod(0o755)

    monkeypatch.setenv("FAKE_MGR_SSH_STATE", str(state_file))
    monkeypatch.setenv("FAKE_MGR_SSH_LOG", str(log_file))
    monkeypatch.setenv("FAKE_REPO_ROOT", repo_root)
    monkeypatch.setenv("FAKE_REMOTE_DATA_DIR", str(srv_root))
    monkeypatch.setattr(peer_ssh_manager, "_SSH_EXECUTABLE", str(fake_ssh))

    mac_owner_app = Starlette(routes=peer_owner_routes())
    mac_owner_app.state.drive_root = mac_root
    srv_owner_app = Starlette(routes=peer_owner_routes())
    srv_owner_app.state.drive_root = srv_root

    _, stop_mac_door = _serve_door_in_thread(mac_root)
    _, stop_srv_door = _serve_door_in_thread(srv_root)
    assert peer_channel.door_status(mac_root)["listening"]
    assert peer_channel.door_status(srv_root)["listening"]

    def set_state(**updates: Any) -> None:
        cur = json.loads(state_file.read_text(encoding="utf-8"))
        cur.update(updates)
        state_file.write_text(json.dumps(cur), encoding="utf-8")

    with TestClient(mac_owner_app) as mac_client, TestClient(srv_owner_app) as srv_client:
        yield {
            "mac_root": mac_root,
            "srv_root": srv_root,
            "mac_client": mac_client,
            "srv_client": srv_client,
            "mac_door_app": peer_door.create_peer_door_app(mac_root),
            "set_state": set_state,
            "fake_ssh": str(fake_ssh),
            "ssh_log": log_file,
        }

    peer_ssh_manager.stop_all_for_shutdown(timeout_sec=2.0)
    stop_mac_door()
    stop_srv_door()
    for root_dir in (mac_root, srv_root):
        dd = peer_channel.resolve_door_dir(root_dir)
        if str(dd).startswith("/tmp/ouroboros-peer-"):
            shutil.rmtree(dd, ignore_errors=True)
    short_base.cleanup()


@_POSIX_ONLY
def test_connect_ssh_and_confirm_remote_end_to_end(two_node_stand: Dict[str, Any]) -> None:
    mac_root, srv_root = two_node_stand["mac_root"], two_node_stand["srv_root"]
    mac = two_node_stand["mac_client"]

    resp = mac.post("/api/peer-links/connect-ssh", json={
        "ssh_alias": "box-dev",
        "may_start": True,
        "label": "Velm",
        "note": "Velm is my remote Ouroboros.",
    })
    assert resp.status_code == 200, resp.text
    body = resp.json()
    link = body["link"]
    link_id = link["link_id"]
    assert body["ssh_alias"] == "box-dev"
    assert body["remote_code"] == link["code"] and len(link["code"]) == 6
    assert link["transport"] == "channel" and link["channel_role"] == "opener"
    assert link["ssh_alias"] == "box-dev" and link["code_check"] == "pending"
    assert link["remote_may_start"] is True  # omitted override: Mac can ask the remote peer for work

    stored = peer_link_store.read_registry(mac_root)["links"][link_id]
    assert stored["ssh_alias"] == "box-dev"
    assert stored["remote_door_dir"] == str(peer_channel.ensure_door_dir(srv_root, create=False))

    confirmed = mac.post(f"/api/peer-links/{link_id}/confirm", json={"confirm_remote": True})
    assert confirmed.status_code == 200, confirmed.text
    assert confirmed.json()["code_check"] == "confirmed"
    srv_row = peer_link_store.read_registry(srv_root)["links"][link_id]
    assert srv_row["code_confirmed_at"]

    assert _wait_until(lambda: (peer_ssh_manager.channel_status_for_link(mac_root, link_id) or {}).get("state") == "up")

    view = peer_links.link_view(mac_root, link_id)
    card = peer_links.link_card(mac_root, link["place_id"])
    assert card is not None
    for public in (view, card):
        assert (public["transport"], public["channel_role"], public["ssh_alias"]) == ("channel", "opener", "box-dev")
        assert public["channel"]["state"] == "up"

    # Signed messages flow BOTH directions over the live SSH Unix-socket channel.
    from ouroboros.install_identity import acting_as
    mac_pid = link["place_id"]
    srv_pid = srv_row["place_id"]
    with acting_as(mac_root):
        m2s = peer_replies.send_peer_message(mac_root, mac_pid, letter_id="letter-m2s-1", text="hello from mac", origin={"kind": "tool", "task_id": "t-m2s"})
    assert m2s["state"] == "delivered", m2s
    with acting_as(srv_root):
        s2m = peer_replies.send_peer_message(srv_root, srv_pid, letter_id="letter-s2m-1", text="hello from server", origin={"kind": "tool", "task_id": "t-s2m"})
    assert s2m["state"] == "delivered", s2m


@_POSIX_ONLY
def test_reconnect_at_session_limit_does_not_wrap_or_forget_link(two_node_stand: Dict[str, Any]) -> None:
    mac_root, mac = two_node_stand["mac_root"], two_node_stand["mac_client"]
    paired = mac.post("/api/peer-links/connect-ssh", json={"ssh_alias": "box-dev", "may_start": False})
    assert paired.status_code == 200, paired.text
    lid = paired.json()["link"]["link_id"]
    assert mac.post(f"/api/peer-links/{lid}/confirm", json={"confirm_remote": True}).status_code == 200
    assert _wait_until(lambda: (peer_ssh_manager.channel_status_for_link(mac_root, lid) or {}).get("state") == "up")
    mgr = peer_ssh_manager.get_manager(mac_root)
    mgr.stop_all()
    peer_link_store.update_registry(mac_root, lambda doc: doc["links"][lid].update(channel_session="ffffffffffff"))
    reconnected = mac.post(f"/api/peer-links/{lid}/reconnect", json={})
    assert reconnected.status_code == 200, reconnected.text
    channel = reconnected.json()["link"]["channel"]
    assert (channel["state"], channel["subreason"], channel["next_retry_at"]) == ("failed", "channel_session_exhausted", None)
    stored = peer_link_store.read_registry(mac_root)["links"][lid]
    assert stored["channel_session"] == "ffffffffffff" and not stored.get("remote_unknown_at")


@_POSIX_ONLY
def test_connect_ssh_they_differ_revokes_both_and_tolerates_remote_unreachable(two_node_stand: Dict[str, Any]) -> None:
    mac_root, srv_root = two_node_stand["mac_root"], two_node_stand["srv_root"]
    mac = two_node_stand["mac_client"]

    # Case 1: remote reachable -> both sides revoked, sent as the code-check sheet's conditional removal.
    c1_resp = mac.post("/api/peer-links/connect-ssh", json={"ssh_alias": "box-dev", "may_start": False, "label": "Velm"})
    assert c1_resp.status_code == 200, c1_resp.text
    lid1 = c1_resp.json()["link"]["link_id"]
    rev1 = mac.post(f"/api/peer-links/{lid1}/revoke", json={"revoke_remote": True, "expect_pending": True})
    assert rev1.status_code == 200 and rev1.json()["revoked_at"]
    assert rev1.json().get("remote_revoked") is True
    assert peer_link_store.read_registry(srv_root)["links"][lid1]["revoked_at"]
    assert (peer_ssh_manager.channel_status_for_link(mac_root, lid1) or {}).get("state") == "stopped"

    # Case 2: remote unreachable on revoke -> local revoke STILL succeeds cleanly.
    c2_resp = mac.post("/api/peer-links/connect-ssh", json={"ssh_alias": "box-dev", "may_start": False, "label": "Velm2"})
    assert c2_resp.status_code == 200, c2_resp.text
    lid2 = c2_resp.json()["link"]["link_id"]
    two_node_stand["set_state"](remote_cmd_mode="fail", remote_cmd_rc=255, remote_cmd_stderr="ssh: connect to host box-dev: Operation timed out")
    rev2 = mac.post(f"/api/peer-links/{lid2}/revoke", json={"revoke_remote": True})
    assert rev2.status_code == 200 and rev2.json()["revoked_at"]
    assert rev2.json().get("remote_revoked") is False
    assert (peer_ssh_manager.channel_status_for_link(mac_root, lid2) or {}).get("state") == "stopped"


@_POSIX_ONLY
def test_pairing_holder_survives_reconcile_during_live_acceptance(two_node_stand, monkeypatch):
    mac_root = two_node_stand["mac_root"]
    mac, srv = two_node_stand["mac_client"], two_node_stand["srv_client"]
    invitation = srv.post("/api/peer-links/invite", json={"may_start": True, "remote": True}).json()
    link_id = invitation["link_id"]
    mgr = peer_ssh_manager.get_manager(mac_root)
    original = peer_links._post_introduce

    def reconcile_during_accept(*args, **kwargs):
        registry = peer_link_store.read_registry(mac_root)
        assert link_id not in registry["links"] and link_id in registry["accepting"]
        holder = mgr._holders[link_id].holder
        assert holder.status().state == "up"
        mgr.sync_all()
        assert mgr._holders.get(link_id) is not None, "reconcile retired an in-flight acceptance"
        assert mgr._holders[link_id].holder is holder and holder.status().state == "up"
        return original(*args, **kwargs)

    monkeypatch.setattr(peer_links, "_post_introduce", reconcile_during_accept)
    response = mac.post("/api/peer-links/accept", json={
        "invite": invitation["invite"], "ssh_alias": "box-dev", "may_start": False,
    })
    assert response.status_code == 200 and response.json()["link_id"] == link_id, response.text


@_POSIX_ONLY
def test_confirm_pending_shows_live_pairing_tunnel_without_enabling_place(two_node_stand):
    mac_root = two_node_stand["mac_root"]
    mac, srv = two_node_stand["mac_client"], two_node_stand["srv_client"]
    invitation = srv.post("/api/peer-links/invite", json={"may_start": True, "remote": True}).json()
    response = mac.post("/api/peer-links/accept", json={
        "invite": invitation["invite"], "ssh_alias": "box-dev", "may_start": True,
    })
    assert response.status_code == 200, response.text
    link = response.json()
    place = places.place_records(mac_root).places[link["place_id"]]
    status = peer_links.link_card(mac_root, place.place_id)
    assert place.state == "paused" and status["code_check"] == "pending"
    assert (status["channel"]["state"], status["channel"]["reason"]) == ("up", "code_check_pending")
    permissions = peer_links.place_permissions(mac_root, place, {"mine": True, "may_start": True})
    assert not permissions["messages"] and not permissions["assignments"]


def test_reconnect_broken_return_requests_replacement_not_same_session_announce(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from ouroboros import peer_channel

    manager = peer_ssh_manager._PeerSshManager(tmp_path)
    holder = Mock()
    holder.status.return_value = SimpleNamespace(subreason="return_check_verified", remote_code_check="confirmed")
    old_session = SimpleNamespace(link_id="fixture-link", session="000000000001")
    new_session = SimpleNamespace(link_id="fixture-link", session="000000000002")
    check = Mock(side_effect=[{"ok": True, "code_check": "confirmed", "return_check": "unavailable"},
                              {"ok": True, "code_check": "confirmed", "return_check": "verified"}])
    announce = Mock(return_value={"code_check": "confirmed"})
    monkeypatch.setattr(peer_channel, "check_channel", check)
    monkeypatch.setattr(peer_channel, "announce_channel", announce)

    failed = manager._make_on_up(holder)(old_session, False)
    assert failed.subreason == "channel_reverse_unavailable"
    announce.assert_not_called()
    holder.set_up_note.assert_not_called()
    assert manager._make_on_up(holder)(new_session, True) is None
    announce.assert_called_once_with(manager.root, new_session.link_id, new_session.session)
    holder.set_up_note.assert_called_once_with("return_check_verified", "", remote_code_check="confirmed")


@_POSIX_ONLY
def test_manual_v2_accept_with_ssh_alias_reuses_verified_holder(two_node_stand: Dict[str, Any]) -> None:
    mac_root = two_node_stand["mac_root"]
    mac, srv = two_node_stand["mac_client"], two_node_stand["srv_client"]

    inv = srv.post("/api/peer-links/invite", json={"may_start": True, "remote": True, "label": "Mac"}).json()
    preview = mac.post("/api/peer-links/accept", json={"invite": inv["invite"], "preview": True}).json()
    assert preview["remote"] is True and preview["transport"] == "channel" and preview["door_dir"]

    acc = mac.post("/api/peer-links/accept", json={"invite": inv["invite"], "ssh_alias": "box-dev", "may_start": False, "label": "Velm"})
    assert acc.status_code == 200, acc.text
    lid = acc.json()["link_id"]
    assert acc.json()["ssh_alias"] == "box-dev"

    assert srv.post(f"/api/peer-links/{lid}/confirm", json={}).status_code == 200
    assert mac.post(f"/api/peer-links/{lid}/confirm", json={}).status_code == 200
    rec = mac.post(f"/api/peer-links/{lid}/reconnect", json={})
    assert rec.status_code == 200 and rec.json()["link"]["channel"]["state"] == "up"
    assert rec.json()["link"]["channel"]["subreason"] == "return_check_verified"
    assert not peer_link_store.read_registry(mac_root)["links"][lid].get("remote_unknown_at")
    holder = peer_ssh_manager.get_manager(mac_root)._holders[lid].holder
    pid = holder.status().master_pid
    duplicate = mac.post("/api/peer-links/accept", json={"invite": inv["invite"], "ssh_alias": "box-dev", "may_start": False})
    assert duplicate.status_code == 409 and duplicate.json()["refusal_code"] == "invite_used"
    assert holder.status().master_pid == pid


@_POSIX_ONLY
def test_lifecycle_matrix_silent_paused_active_panic_disconnect_remote_unknown_shutdown(
    two_node_stand: Dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    mac_root, srv_root = two_node_stand["mac_root"], two_node_stand["srv_root"]
    mac = two_node_stand["mac_client"]

    c = mac.post("/api/peer-links/connect-ssh", json={"ssh_alias": "box-dev", "may_start": True, "label": "Velm"}).json()
    lid = c["link"]["link_id"]
    place_id = c["link"]["place_id"]
    assert mac.post(f"/api/peer-links/{lid}/confirm", json={"confirm_remote": True}).status_code == 200
    assert _wait_until(lambda: (peer_ssh_manager.channel_status_for_link(mac_root, lid) or {}).get("state") == "up")

    mgr = peer_ssh_manager.get_manager(mac_root)
    assert mgr is not None
    sess1 = mgr._holders[lid].holder.status().session
    pid1 = mgr._holders[lid].holder.status().master_pid
    assert pid1 and pid_is_alive(pid1)

    # Active -> Silent: holder stays UP (same master PID).
    places.edit_place(mac_root, place_id, "set_state", author="owner", state="silent")
    time.sleep(0.1)
    assert peer_ssh_manager.channel_status_for_link(mac_root, lid)["state"] == "up"
    assert mgr._holders[lid].holder.status().master_pid == pid1

    # Silent -> Paused: hold letters, keep the same master and session for Stop.
    places.edit_place(mac_root, place_id, "set_state", author="owner", state="paused")
    st_paused = peer_ssh_manager.channel_status_for_link(mac_root, lid)
    assert st_paused["state"] == "up" and mgr._holders[lid].holder.status().master_pid == pid1
    # Reconnect on Pause checks that same channel; the place stays Paused and no mark is left past the switch.
    kept = mac.post(f"/api/peer-links/{lid}/reconnect", json={})
    assert kept.status_code == 200 and kept.json()["link"]["channel"]["state"] == "up", kept.text
    assert places.place_records(mac_root).places[place_id].state == "paused" and lid not in mgr._owner_reconnected
    assert mgr._holders[lid].holder.status().master_pid == pid1

    # Paused -> Active releases letters without replacing the holder or advancing the session.
    places.edit_place(mac_root, place_id, "set_state", author="owner", state="active")
    resumed = mgr._holders[lid].holder.status()
    assert (resumed.state, resumed.master_pid, resumed.session) == ("up", pid1, sess1)

    # Active Panic in progress refuses 409; after restart (switch_state == "panic" only), sync_all does NOT auto-start,
    # while explicit owner Reconnect succeeds (200) and consciousness On / owner return restores holders.
    monkeypatch.setattr("ouroboros.place_projection.switch_state", lambda _r, **_kwargs: "panic")
    peer_ssh.panic_stop_peer_ssh(mac_root, request_only=False)
    peer_ssh_manager.sync_all(mac_root)
    ref_panic = mac.post(f"/api/peer-links/{lid}/reconnect", json={})
    assert ref_panic.status_code == 409 and ref_panic.json()["refusal_code"] == "panic_active"

    # Simulated post-Panic boot: _MODULE_PANIC_REQUESTED cleared, switch_state still "panic" -> still no auto-reconnect.
    monkeypatch.setattr(peer_ssh, "_MODULE_PANIC_REQUESTED", False)
    monkeypatch.setattr("ouroboros.place_projection.switch_state", lambda _r, **_kwargs: "unknown")
    peer_ssh_manager.sync_all(mac_root)
    assert lid not in mgr._holders
    rec_unknown = mac.post(f"/api/peer-links/{lid}/reconnect", json={})
    assert rec_unknown.status_code == 200
    state_unknown = rec_unknown.json()["link"]["channel"]["state"]
    peer_ssh_manager.sync_all(mac_root)
    assert peer_ssh_manager.channel_status_for_link(mac_root, lid)["state"] == state_unknown == "up"
    mgr._stop_entry(lid)
    monkeypatch.setattr("ouroboros.place_projection.switch_state", lambda _r, **_kwargs: "panic")
    peer_ssh_manager.sync_all(mac_root)
    st_panic = peer_ssh_manager.channel_status_for_link(mac_root, lid)
    assert st_panic["state"] == "stopped" and st_panic["reason"] == "panic"
    # Owner's explicit Reconnect press works (no 409) even with Consciousness Off / switch_state == "panic".
    rec_after_panic = mac.post(f"/api/peer-links/{lid}/reconnect", json={})
    assert rec_after_panic.status_code == 200 and rec_after_panic.json()["link"]["channel"]["state"] == "up"
    # Subsequent sync_all keeps the owner-reconnected holder alive.
    peer_ssh_manager.sync_all(mac_root)
    assert (peer_ssh_manager.channel_status_for_link(mac_root, lid) or {}).get("state") == "up"

    # Owner returns (Consciousness On) -> normal non-panic state.
    monkeypatch.setattr("ouroboros.place_projection.switch_state", lambda _r, **_kwargs: "on")
    peer_ssh_manager.sync_all(mac_root)
    assert _wait_until(lambda: (peer_ssh_manager.channel_status_for_link(mac_root, lid) or {}).get("state") == "up")

    # Remote revoke -> reconnect announce sees 401 link_unknown -> marks remote_unknown_at and stops holder.
    peer_links.revoke(srv_root, lid)
    mac.post(f"/api/peer-links/{lid}/reconnect", json={})
    assert _wait_until(lambda: bool(peer_link_store.read_registry(mac_root)["links"][lid].get("remote_unknown_at")))
    assert _wait_until(lambda: (peer_ssh_manager.channel_status_for_link(mac_root, lid) or {}).get("state") == "stopped")
    assert peer_ssh_manager.channel_status_for_link(mac_root, lid)["reason"] == "link_unknown"
    assert mac.post(f"/api/peer-links/{lid}/reconnect", json={}).status_code == 409

    # Shutdown helper leaves zero live master PIDs.
    assert peer_ssh_manager.stop_all_for_shutdown(timeout_sec=2.0) == []


@_POSIX_ONLY
def test_reconnect_wakes_waiting_owner_and_peer_door_isolates_owner_routes(two_node_stand: Dict[str, Any]) -> None:
    mac_root = two_node_stand["mac_root"]
    mac = two_node_stand["mac_client"]

    # Owner SSH routes MUST NOT exist on the peer-only door ASGI app.
    with TestClient(two_node_stand["mac_door_app"]) as door_client:
        assert door_client.post("/api/peer-links/connect-ssh", json={"ssh_alias": "box-dev", "may_start": False}).status_code in (403, 404)
        assert door_client.post("/api/peer-links/lnk_1/reconnect", json={}).status_code in (403, 404)

    # A confirmed Paused link can replace its holder before the place goes Active again.
    c = mac.post("/api/peer-links/connect-ssh", json={"ssh_alias": "box-dev", "may_start": True, "label": "Velm"}).json()
    lid, pid = c["link"]["link_id"], c["link"]["place_id"]
    assert mac.post(f"/api/peer-links/{lid}/confirm", json={"confirm_remote": True}).status_code == 200
    assert _wait_until(lambda: (peer_ssh_manager.channel_status_for_link(mac_root, lid) or {}).get("state") == "up")

    places.edit_place(mac_root, pid, "set_state", author="owner", state="paused")
    mgr = peer_ssh_manager.get_manager(mac_root)
    assert mgr is not None
    previous = mgr._holders[lid].holder
    previous_session = previous.status().session
    assert previous_session
    # Retirement immediately reconciles the link, so arm the fake failure before stopping the holder.
    two_node_stand["set_state"](master_mode="fail", master_stderr="Permission denied (publickey).")
    mgr._stop_entry(lid)  # fixture loses its holder, independently of Pause

    def replacement_waiting_for_owner() -> bool:
        entry = mgr._holders.get(lid)
        if entry is None or entry.holder is previous:
            return False
        status = entry.holder.status()
        return (status.state, status.reason, status.subreason) == ("waiting_owner", REASON_AUTH_REQUIRED, "publickey")

    assert _wait_until(replacement_waiting_for_owner)
    assert previous.is_stopped()
    held = places.place_records(mac_root)
    assert held.places[pid].state == "paused"
    replacement = mgr._holders[lid].holder

    # The owner unlocked the key: Reconnect on Pause retries only this channel, with the place and its rights as they were.
    two_node_stand["set_state"](master_mode="ok")
    rec = mac.post(f"/api/peer-links/{lid}/reconnect", json={})
    assert rec.status_code == 200, rec.text
    body = rec.json()
    assert body["ok"] is True and body["check"] == "completed"
    channel = body["link"]["channel"]
    assert (channel["state"], channel["subreason"], channel["remote_code_check"]) == (
        "up", "return_check_verified", "confirmed",
    )
    current = mgr._holders[lid].holder.status()
    assert current.state == "up" and current.master_pid
    assert current.session and current.session != previous_session
    kept = places.place_records(mac_root)
    assert (kept.places[pid].state, kept.peer(pid)) == ("paused", held.peer(pid)) and lid not in mgr._owner_reconnected
    assert mgr._holders[lid].holder is replacement

    # Active again keeps that same recovered holder and its session.
    places.edit_place(mac_root, pid, "set_state", author="owner", state="active")
    assert mgr._holders[lid].holder is replacement and replacement.status().state == "up"
    assert replacement.status().session == current.session

    # Disconnect place stops holder cleanly.
    places.edit_place(mac_root, pid, "disconnect", author="owner")
    assert _wait_until(lambda: (peer_ssh_manager.channel_status_for_link(mac_root, lid) or {}).get("state") == "stopped")


@_POSIX_ONLY
def test_halfopen_letter_send_and_end_per_request_session_bump(two_node_stand: Dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    mac_root, srv_root = two_node_stand["mac_root"], two_node_stand["srv_root"]
    mac = two_node_stand["mac_client"]

    c = mac.post("/api/peer-links/connect-ssh", json={"ssh_alias": "box-dev", "may_start": True, "label": "Velm"}).json()
    lid, pid = c["link"]["link_id"], c["link"]["place_id"]
    orig_code = c["link"]["code"]
    assert mac.post(f"/api/peer-links/{lid}/confirm", json={"confirm_remote": True}).status_code == 200
    assert _wait_until(lambda: (peer_ssh_manager.channel_status_for_link(mac_root, lid) or {}).get("state") == "up")

    # End-per-request proof: replacing a settled holder bumps channel_session without changing link code.
    old_srv_sess = peer_link_store.read_registry(srv_root)["links"][lid]["channel_session"]
    mgr = peer_ssh_manager.get_manager(mac_root)
    old_holder = mgr._holders[lid].holder
    mgr._stop_entry(lid)
    # Retirement rereads the place itself: an Active link gets its successor without another sync.
    assert _wait_until(lambda: old_holder.is_stopped()
                       and getattr(mgr._holders.get(lid), "holder", old_holder) is not old_holder)
    assert _wait_until(lambda: peer_link_store.read_registry(srv_root)["links"][lid]["channel_session"] != old_srv_sess)
    new_srv_row = peer_link_store.read_registry(srv_root)["links"][lid]
    assert int(new_srv_row["channel_session"], 16) > int(old_srv_sess, 16)
    assert new_srv_row["code"] == orig_code
    with acting_as(srv_root):
        res = peer_replies.send_peer_message(
            srv_root, new_srv_row["place_id"], letter_id="letter-after-bump",
            text="still works without re-pair", origin={"kind": "tool", "task_id": "t-bump"},
        )
    assert res["state"] == "delivered", res

    # Half-open proof: replace l-<link16>.sock with accept-and-close AND accept-and-silent -> uncertain outcome.
    peer_ssh_manager.stop_all_for_shutdown(timeout_sec=2.0)
    monkeypatch.setattr(peer_replies, "_ATTEMPT_SEC", 0.35)
    local_end = peer_channel.ensure_door_dir(mac_root, create=False) / f"l-{derive_link16(lid)}.sock"

    for mode in ("close", "silent"):
        if local_end.exists():
            local_end.unlink()
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(local_end))
        os.chmod(local_end, 0o600)
        srv.listen(4)
        stop_ev = threading.Event()
        held_socks = []

        def _serve(cur_mode: str = mode, s: socket.socket = srv, ev: threading.Event = stop_ev, held=held_socks) -> None:
            while (conn := _accept_until_stopped(s, ev)) is not None:
                if cur_mode == "close":
                    conn.close()
                else:
                    held.append(conn)

        stop_door = _stoppable_accept_loop(srv, stop_ev, _serve)
        try:
            with acting_as(mac_root):
                uncertain = peer_replies.send_peer_message(
                    mac_root, pid, letter_id=f"letter-halfopen-{mode}",
                    text="do not claim delivered", origin={"kind": "tool", "task_id": f"t-half-{mode}"},
                )
            assert uncertain["state"] == "uncertain", (mode, uncertain)
        finally:
            stop_door()
            for hs in held_socks:
                hs.close()


def test_remote_cli_error_mapping() -> None:
    with pytest.raises(peer_link_store.PeerLinkError) as e127:
        peer_ssh_manager._parse_remote_cli_result(PeerSshCommandResult(127, "", "ouroboros_cli_not_found\n"), alias="box-dev")
    assert e127.value.code == "remote_cli_not_found" and e127.value.status == 502

    with pytest.raises(peer_link_store.PeerLinkError) as e2:
        peer_ssh_manager._parse_remote_cli_result(PeerSshCommandResult(2, '{"refusal_code":"server_unreachable"}', ""), alias="box-dev")
    assert e2.value.code == "remote_server_unreachable" and e2.value.status == 502

    with pytest.raises(peer_link_store.PeerLinkError) as e_auth:
        peer_ssh_manager._parse_remote_cli_result(
            PeerSshCommandResult(255, "", "Permission denied (publickey).", False, REASON_AUTH_REQUIRED),
            alias="box-dev",
        )
    assert e_auth.value.code == "auth_required" and e_auth.value.status == 401

    with pytest.raises(peer_link_store.PeerLinkError) as e_hk:
        peer_ssh_manager._parse_remote_cli_result(
            PeerSshCommandResult(255, "", "WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!", False, REASON_HOST_KEY_FAILED),
            alias="box-dev",
        )
    assert e_hk.value.code == "host_key_failed" and e_hk.value.status == 502

    with pytest.raises(peer_link_store.PeerLinkError) as e_to:
        peer_ssh_manager._parse_remote_cli_result(
            PeerSshCommandResult(255, "", "timed out", True, REASON_COMMAND_TIMEOUT),
            alias="box-dev",
        )
    assert e_to.value.code == "host_unreachable" and e_to.value.status == 504

    # S1: exit code 2 with response_interrupted is NOT mislabeled as remote_server_unreachable.
    with pytest.raises(peer_link_store.PeerLinkError) as e_int:
        peer_ssh_manager._parse_remote_cli_result(
            PeerSshCommandResult(2, '{"refusal_code":"response_interrupted","outcome":"unknown"}', ""),
            alias="box-dev",
        )
    assert e_int.value.code == "response_interrupted" and e_int.value.status == 502

    # C4: raw ssh stderr stays in raw_detail (ssh_detail on wire), never in main owner message.
    raw_err = "ssh: connect to host box-dev port 22: No route to host"
    err_c4 = peer_ssh_manager._ssh_failure_to_link_error(REASON_HOST_UNREACHABLE, "network", raw_err, alias="box-dev")
    assert "No route to host" not in str(err_c4) and err_c4.raw_detail == raw_err
    from ouroboros.gateway.peer_contracts import refusal_body
    wire = refusal_body(err_c4.code, str(err_c4), raw_detail=err_c4.raw_detail)
    assert wire["detail"] == "Cannot reach box-dev over SSH." and wire["ssh_detail"] == raw_err

    # C3: remote_door_unreachable is distinct from forwarding_refused.
    err_c3 = peer_ssh_manager._ssh_failure_to_link_error(REASON_REMOTE_DOOR_UNREACHABLE, "probe_failed", "EOF", alias="box-dev")
    assert err_c3.code == "remote_door_unreachable" and "not running" in str(err_c3)

    # A2: /bin/sh -c wrapper with Homebrew + .venv lookup, and multi-line JSON parsing after banner.
    cmd = peer_remote_cli._remote_cli_cmd(["link", "invite", "--remote", "--json"])
    assert cmd.startswith("/bin/sh -c ") and "/opt/homebrew/bin" in cmd and ".venv/bin/ouroboros" in cmd
    banner_multiline = 'Welcome to server {motd}\n{\n  "invite": "ouroboros-invite:2:xyz",\n  "link_id": "lnk_1"\n}\n'
    parsed = peer_remote_cli._extract_json_dict(banner_multiline)
    assert parsed == {"invite": "ouroboros-invite:2:xyz", "link_id": "lnk_1"}


def test_an_unconfirmed_forward_list_does_not_blame_the_ssh_config() -> None:
    """A forward line the Windows audit cannot read is reported as unconfirmed, not as the owner's config."""
    from ouroboros.peer_ssh_exec import REASON_SSH_CONFIG_FORWARDS

    raw = "could not confirm the forward list: debug1: Local forwarding listening on 127.0.0.1 port 50111 (IPv4)"
    err = peer_ssh_manager._ssh_failure_to_link_error(REASON_SSH_CONFIG_FORWARDS, "forwards_unconfirmed", raw,
                                                      alias="box-dev")
    assert (err.code, err.status, err.raw_detail) == ("ssh_config_forwards", 400, raw)
    assert str(err) == "Could not confirm which port forwards SSH opened for box-dev, so the channel was not opened."
    config = peer_ssh_manager._ssh_failure_to_link_error(REASON_SSH_CONFIG_FORWARDS, "verbose_audit", "x",
                                                         alias="box-dev")
    assert str(config).startswith("Your SSH config adds port forwards for box-dev")


@_POSIX_ONLY
def test_consciousness_return_reconciles_peer_replies_and_holders_after_panic(
    two_node_stand: Dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    mac_root = two_node_stand["mac_root"]
    mac = two_node_stand["mac_client"]

    c = mac.post("/api/peer-links/connect-ssh", json={"ssh_alias": "box-dev", "may_start": True, "label": "Velm"}).json()
    lid = c["link"]["link_id"]
    assert mac.post(f"/api/peer-links/{lid}/confirm", json={"confirm_remote": True}).status_code == 200
    assert _wait_until(lambda: (peer_ssh_manager.channel_status_for_link(mac_root, lid) or {}).get("state") == "up")

    monkeypatch.setattr("ouroboros.place_projection.switch_state", lambda _r, **_kwargs: "panic")
    peer_ssh_manager.stop_all_for_shutdown(timeout_sec=2.0)
    peer_ssh_manager.sync_all(mac_root)
    assert (peer_ssh_manager.channel_status_for_link(mac_root, lid) or {}).get("reason") == "panic"

    calls = []
    monkeypatch.setattr(peer_replies, "resume_returned", calls.append)
    # The actual return callback reconciles both the letter queue and the holder.
    monkeypatch.setattr("ouroboros.place_projection.switch_state", lambda _r, **_kwargs: "on")
    peer_ssh_manager.resume_peers_after_consciousness_return(mac_root)
    assert calls == [mac_root]
    assert _wait_until(lambda: (peer_ssh_manager.channel_status_for_link(mac_root, lid) or {}).get("state") == "up")


def test_simultaneous_reconcile_reserves_one_holder(tmp_path, monkeypatch) -> None:
    from concurrent.futures import ThreadPoolExecutor

    class Holder:
        stopping = False

        def is_stopped(self):
            return False

        def set_on_up(self, callback):
            pass

        def start(self):
            pass

    # Wait for a second constructor if unprotected. An atomic install admits
    # only the first constructor, which exits after the bounded wait.
    constructors = threading.Barrier(2)

    def construct(**kwargs):
        try:
            constructors.wait(timeout=0.5)
        except threading.BrokenBarrierError:
            pass
        return Holder()

    mgr = peer_ssh_manager._PeerSshManager(tmp_path)
    monkeypatch.setattr(peer_ssh_manager, "_door_ready_for_holder", lambda _root, _row=None: True)
    monkeypatch.setattr(peer_ssh_manager, "PeerSshHolder", construct)
    monkeypatch.setattr(peer_win_ssh, "WindowsPeerSshHolder", construct)  # the class _new_holder picks on Windows
    monkeypatch.setattr(peer_channel, "ensure_door_dir", lambda _root, **kwargs: tmp_path)
    row = {"ssh_alias": "box-dev", "remote_door_dir": "/tmp/peer-door"}
    start = threading.Barrier(2)

    def reconcile():
        start.wait(timeout=2)
        return mgr._ensure_permanent_holder("link-test", row)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.submit(reconcile), pool.submit(reconcile)
        assert first.result(timeout=3) is second.result(timeout=3) is mgr._holders["link-test"].holder


@_POSIX_ONLY
def test_real_ouroboros_cli_link_commands_over_local_http_server(two_node_stand: Dict[str, Any]) -> None:
    """A1: exercise real ``ouroboros.cli link`` (pretty multi-line JSON) against a live local HTTP server, the main
    server recorded for its data root (the only server ``ouroboros link`` reaches)."""
    import uvicorn
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    from ouroboros import server_process

    srv_root = two_node_stand["srv_root"]
    srv_app = Starlette(routes=[Route("/api/health", lambda _r: JSONResponse({"ok": True})), *peer_owner_routes()])
    srv_app.state.drive_root = srv_root

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    port = int(sock.getsockname()[1])
    sock.listen(16)
    server_process.record_service_binding(srv_root, "main", "127.0.0.1", port, pid=os.getpid())
    server = uvicorn.Server(uvicorn.Config(srv_app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=lambda: server.run(sockets=[sock]), daemon=True)
    thread.start()
    try:
        assert _wait_until(lambda: server.started, timeout=5.0)
        env = {
            **os.environ,
            "OUROBOROS_DATA_DIR": str(srv_root),
            "PYTHONPATH": str(pathlib.Path(__file__).resolve().parents[1]),
        }
        proc = subprocess.run(
            [sys.executable, "-m", "ouroboros.cli", "link", "invite", "--remote", "--may-start", "--json"],
            capture_output=True, text=True, env=env, timeout=15.0,
        )
        assert proc.returncode == 0, (proc.stdout, proc.stderr)
        assert "\n" in proc.stdout.strip(), "real cli._print_json outputs multi-line JSON"
        # Feed real CLI output with a simulated login banner into _parse_remote_cli_result.
        parsed = peer_ssh_manager._parse_remote_cli_result(
            PeerSshCommandResult(proc.returncode, "Last login: today\n" + proc.stdout, proc.stderr),
            alias="box-dev",
        )
        assert str(parsed.get("invite") or "").startswith("ouroboros-invite:2:")
        assert parsed.get("link_id")
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
        sock.close()

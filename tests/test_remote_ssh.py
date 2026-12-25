"""The one SSH session a remote tunnel rides and the principal a remote binding keeps (``ouroboros.remote_ssh``)."""

import os
import pathlib
import sys
from types import SimpleNamespace

import pytest

from ouroboros import platform_layer, remote_deadline, remote_engines, remote_ssh, utils
from ouroboros.gateways import claudexor
from ouroboros.gateways.claudexor import ClaudexorUnavailable

KEY, OTHER_KEY = "SHA256:" + "A" * 43, "SHA256:" + "B" * 43
REF = {"kind": "remote", "connection": "vps", "ssh_host": "u@h", "engine_home": "/e", "store": "s1",
       "principal": f"{KEY}/1000"}


def test_the_host_key_is_the_one_line_openssh_itself_logged():
    art = "+--[ED25519 256]--+\n|  .o=. |\n+----[SHA256]-----+\r\n"
    for line in (f"Host key fingerprint is: {KEY}", f"Host key fingerprint is {KEY}"):  # OpenSSH 10, and before it
        assert remote_ssh.observed_host_key(f"{line}\n{art}", "vps") == KEY
    assert remote_ssh.observed_host_key(f"Host key fingerprint is: {KEY}\r\n" * 2, "vps") == KEY  # a rekey's repeat
    for log in ("", f"Banner: Host key fingerprint is: {KEY}\n",
                f"Host key fingerprint is: {KEY}\nHost key fingerprint is: {OTHER_KEY}\n"):
        with pytest.raises(ClaudexorUnavailable) as refused:
            remote_ssh.observed_host_key(log, "vps")
        assert refused.value.code == "remote_ssh_host_key_unread"


def test_a_step_rides_only_the_session_it_is_bound_to(monkeypatch):
    monkeypatch.setattr(remote_engines, "_ssh_executable", lambda: "ssh")
    host = {"connection": "vps", "ssh_host": "u@h", "control_path": "/data/state/remote_engines/.s0a1b2c3d"}
    argv = remote_engines.ssh_argv(host, "true")
    assert argv[-2:] == ["u@h", "sh -c true"] and argv[argv.index("-F") + 1] == os.devnull
    for option in ("ControlMaster=no", 'ControlPath="/data/state/remote_engines/.s0a1b2c3d"', "ProxyCommand=false"):
        assert option in argv
    with pytest.raises(ClaudexorUnavailable) as refused:
        remote_engines.ssh_argv({**host, "control_path": ""}, "true")
    assert refused.value.code == "remote_ssh_session_unbound"


def test_a_record_binds_only_the_computer_and_login_it_was_made_on():
    record = {"engine_ref": dict(REF)}
    assert remote_deadline.bound_to(record, dict(REF))
    assert not remote_deadline.bound_to(record, {**REF, "principal": f"{OTHER_KEY}/1000"})  # same store elsewhere
    assert not remote_deadline.bound_to(record, {**REF, "principal": f"{KEY}/0"})  # another login there
    assert not remote_deadline.proven_ref({key: value for key, value in REF.items() if key != "principal"})


def test_old_work_reaches_no_other_principal_whatever_its_store(monkeypatch):
    closed = []
    client = SimpleNamespace(engine_ref={**REF, "principal": f"{OTHER_KEY}/1000"}, store_identity="s1",
                             close=lambda: closed.append(True))
    monkeypatch.setattr(remote_engines, "engine_connection",
                        lambda name, **kw: {"name": name, "ssh_host": "u@h", "engine_home": "/e"})
    monkeypatch.setattr(remote_engines, "gateway", lambda name, **kw: client)
    with pytest.raises(ClaudexorUnavailable) as refused:
        remote_engines.bound_gateway(REF)
    assert refused.value.code == "remote_engine_changed" and closed == [True]
    client.engine_ref = dict(REF)
    assert remote_engines.bound_gateway(REF) is client and closed == [True]


GEN = {"connection": "vps", "ssh_host": "u@h", "engine_home": "/e", "store": "s1", "port": 1, "pid": 7,
       "control_path": "/d/.s0a1b2c3d", "principal": f"{KEY}/1000", "host_key": KEY, "remote_host": "127.0.0.1",
       "remote_port": 9000}
ROW = {"name": "vps", "ssh_host": "u@h", "engine_home": "/e", "remote_root": "/r"}
RENEWED = {**GEN, "port": 2}
OLD, NEW = "127.0.0.1:1:127.0.0.1:9000", "127.0.0.1:5:127.0.0.1:9001"


def _left(code="daemon_unreachable", status=0, reason="daemon_unreachable"):
    return ClaudexorUnavailable(code, "x", status_code=status, observation_reason=reason)


def _gateways(monkeypatch, answers):
    """Inert gateways: each records its handshakes and answers by its tunnel's port; nothing is opened."""
    made = []

    class Gateway:
        def __init__(self, facts):
            self.tunnel, self.closed, self.asked = dict(facts), False, []
            self.engine_ref, self.store_identity = {**REF, "principal": facts.get("principal")}, "s1"
            made.append(self)

        def handshake(self, **kwargs):
            self.asked.append(kwargs)
            if answers.get(self.tunnel["port"]):
                raise answers[self.tunnel["port"]]

        def close(self):
            self.closed = True

    monkeypatch.setattr(remote_engines, "RemoteEngineGateway", Gateway)
    return made


def test_only_an_attaching_handshake_renews_and_its_retry_shares_one_deadline(monkeypatch):
    clock, renewals = [100.0], []
    monkeypatch.setattr(remote_ssh, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    def renew(row, failed, end):
        renewals.append((failed, end))
        clock[0] += 4
        return dict(RENEWED)

    monkeypatch.setattr(remote_ssh, "renew_forward", renew)
    made = _gateways(monkeypatch, {1: _left()})
    assert remote_ssh.handshaken(ROW, GEN, 10, True) is made[1] and renewals == [(GEN, 110.0)]
    assert [gateway.asked for gateway in made] == [[{"timeout_sec": 10.0}], [{"timeout_sec": 6.0}]] and made[0].closed
    clock[0] = 100.0
    monkeypatch.setattr(remote_ssh, "renew_forward", lambda row, failed, end: clock.__setitem__(0, end + 1) or RENEWED)
    made = _gateways(monkeypatch, {1: _left()})
    with pytest.raises(ClaudexorUnavailable) as expired:
        remote_ssh.handshaken(ROW, GEN, 10, True)
    assert expired.value.code == "poll_wall_timeout" and made[1].asked == [] and all(g.closed for g in made)
    monkeypatch.setattr(remote_ssh, "renew_forward", lambda *args: pytest.fail("no renewal was due"))
    for failure, renew_flag in ((_left(), False), (_left(reason="observation_read_timeout"), True),
                                (_left("http_500", 500, ""), True), (_left("protocol_incompatible", 0, ""), True)):
        _gateways(monkeypatch, {1: failure})
        with pytest.raises(ClaudexorUnavailable) as kept:
            remote_ssh.handshaken(ROW, GEN, None, renew_flag)
        assert kept.value is failure


def test_a_gateway_lets_every_attaching_caller_renew_bounded_or_not_and_never_a_non_attaching_one(monkeypatch):
    renewals = []
    monkeypatch.setattr(remote_engines, "engine_connection", lambda name, settings=None, **kwargs: dict(ROW))
    monkeypatch.setattr(remote_engines, "tunnel", lambda name, **kwargs: dict(GEN))
    monkeypatch.setattr(remote_ssh, "renew_forward", lambda row, failed, end: renewals.append(end) or dict(RENEWED))
    _gateways(monkeypatch, {1: _left()})
    assert remote_engines.gateway("vps", new_work=False).tunnel["port"] == 2
    assert remote_engines.gateway("vps", new_work=False, timeout_sec=5).tunnel["port"] == 2
    assert renewals[0] is None and renewals[1] is not None
    with pytest.raises(ClaudexorUnavailable) as kept:
        remote_engines.gateway("vps", new_work=False, attach=False)
    assert kept.value.code == "daemon_unreachable" and len(renewals) == 2


def _session(root, monkeypatch, *, port=9001, token="new-token", principal="", store="s1", refuse=(),
             publish_fails=False):
    """Inert doubles of one live session: its published generation, its descriptor and token reads, ``ssh -O`` asks
    (recorded, never run), the probe's handshake and the descriptor publication; nothing listens, connects or starts."""
    folder = root / "vps"
    folder.mkdir(parents=True)
    (folder / "token").write_text("old-token", encoding="utf-8")
    live, asked = {"vps": {**GEN, "tokenPath": str(folder / "token")}}, []

    def run_tracked(argv, *, timeout_sec, what, check=True, **_kwargs):
        asked.append((argv[argv.index("-O") + 1], argv[argv.index("-L") + 1]))
        if asked[-1] in refuse:
            raise ClaudexorUnavailable("remote_command_failed", "refused")
        return remote_engines.SshResult(0, b"", b"")

    def publish(path, body):
        if publish_fails:
            raise OSError("disk full")
        live.update(vps=dict(body))

    class Probe:
        engine_version, engine_build_sha = "6.4.1", "abc"

        def __init__(self, endpoint):
            self.endpoint, self._store_identity = endpoint, ""

        def handshake(self, **_kwargs):
            self._store_identity = store

        def close(self):
            pass

    facts = {"remote_host": "127.0.0.1", "remote_port": port, "remote_token_path": "/t", "transport_uid": 1000,
             "engine_owner_uid": 1000, "remote_home": "/home/u", "login": "u", "node": "h", "host_key": KEY,
             "principal": principal or GEN["principal"]}
    monkeypatch.setattr(claudexor, "ClaudexorGateway", Probe)
    monkeypatch.setattr(remote_deadline, "_panicked", lambda root=None: False)
    monkeypatch.setattr(platform_layer, "acquire_exclusive_file_lock", lambda path, **kwargs: 3)
    monkeypatch.setattr(platform_layer, "release_exclusive_file_lock", lambda path, fd: None)
    monkeypatch.setattr(utils, "atomic_write_json", publish)
    monkeypatch.setattr(remote_engines, "_tunnel_dir", lambda name: root / name)
    monkeypatch.setattr(remote_engines, "published", lambda name: live.get(name))
    monkeypatch.setattr(remote_engines, "_alive", lambda published: True)
    monkeypatch.setattr(remote_engines, "_ssh_executable", lambda: "ssh")
    monkeypatch.setattr(remote_engines, "_free_port", lambda: 5)
    monkeypatch.setattr(remote_engines, "run_tracked", run_tracked)
    monkeypatch.setattr(remote_engines, "_descriptor", lambda host, step=0: dict(facts))
    monkeypatch.setattr(remote_engines, "_token", lambda host, path, step=0: token)
    return live, asked, folder


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX token file modes")
def test_a_forward_is_renewed_only_when_the_live_session_reads_a_rotated_descriptor(tmp_path, monkeypatch):
    live, asked, folder = _session(tmp_path / "same", monkeypatch, port=9000, token="old-token")
    before = dict(live["vps"])
    assert remote_ssh.renew_forward(ROW, before) is None and asked == [] and live["vps"] == before  # untouched
    (folder / "token").unlink()  # an unreadable local token proves no rotation
    assert remote_ssh.renew_forward(ROW, before) is None and asked == [] and live["vps"] == before
    live, asked, folder = _session(tmp_path / "rotated", monkeypatch)
    assert remote_ssh.renew_forward(ROW, {**GEN, "port": 3}) == live["vps"] and asked == []  # another generation
    assert remote_ssh.renew_forward(ROW, dict(live["vps"]), end=remote_ssh.time.monotonic() - 1) is None
    assert asked == []  # a spent deadline asks nothing
    renewed = remote_ssh.renew_forward(ROW, dict(live["vps"]))
    assert asked == [("forward", NEW), ("cancel", OLD)] and renewed == live["vps"]
    assert (renewed["port"], renewed["remote_port"], renewed["renewed_at"] != "") == (5, 9001, True)
    kept = ("pid", "control_path", "principal", "store")
    assert {key: renewed[key] for key in kept} == {key: GEN[key] for key in kept}
    assert renewed["tokenPath"] == str(folder / "token-5") and (folder / "token-5").read_text() == "new-token"
    assert (folder / "token-5").stat().st_mode & 0o777 == 0o600 and not (folder / "token").exists()
    for label, kwargs, expected in (("store", {"store": "s2"}, [("forward", NEW), ("cancel", NEW)]),
                                    ("login", {"principal": f"{OTHER_KEY}/1000"}, []),
                                    ("publication", {"publish_fails": True}, [("forward", NEW), ("cancel", NEW)])):
        live, asked, folder = _session(tmp_path / label, monkeypatch, **kwargs)
        before = dict(live["vps"])
        if label == "publication":  # the earlier generation stays intact; only this call's staging goes
            assert remote_ssh.renew_forward(ROW, before) is None
        else:
            with pytest.raises(ClaudexorUnavailable) as refused:
                remote_ssh.renew_forward(ROW, before)
            assert refused.value.code == "remote_engine_changed"
            from ouroboros.execution_domain import engine_key

            assert refused.value.store_refusal_route == (engine_key(remote_engines.remote_ref(before))[0]
                                                        if label == "store" else None)
        assert live["vps"] == before and asked == expected
        assert not (folder / "token-5").exists() and (folder / "token").read_text() == "old-token"
    live, asked, folder = _session(tmp_path / "cancel", monkeypatch, refuse={("cancel", OLD)})
    renewed = remote_ssh.renew_forward(ROW, dict(live["vps"]))  # committed: an unconfirmed retirement keeps it
    assert renewed == live["vps"] and renewed["port"] == 5 and asked == [("forward", NEW), ("cancel", OLD)]
    assert (folder / "token-5").read_text() == "new-token"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX token file modes")
def test_sweep_forward_renewal_rechecks_admission_after_the_attach_lock(tmp_path, monkeypatch):
    from ouroboros import execution_domain, owned_shutdown

    live, asked, folder = _session(tmp_path, monkeypatch)
    before = dict(live['vps'])
    monkeypatch.setattr(remote_engines, 'engine_connection', lambda *_a, **_k: dict(ROW))
    _gateways(monkeypatch, {1: _left()})
    opens = execution_domain.engine_factory(REF, lambda: pytest.fail('not the owned engine'),
                                            attach=lambda: not owned_shutdown.stop_begun())

    def stop_waiting_for_lock(path, **_kwargs):
        assert path == folder / 'attach.lock'
        monkeypatch.setattr(owned_shutdown._GENERATION_STOP, 'deadline', 1.0)
        return 3

    with monkeypatch.context() as race:
        race.setattr(platform_layer, 'acquire_exclusive_file_lock', stop_waiting_for_lock)
        with pytest.raises(ClaudexorUnavailable) as kept:
            opens()
        assert kept.value.code == 'daemon_unreachable' and owned_shutdown.stop_begun()
    assert live['vps'] == before and not asked and not (folder / 'token-5').exists()

    monkeypatch.setattr(owned_shutdown, '_GENERATION_STOP', owned_shutdown._Stop())
    opens().close()
    assert asked == [('forward', NEW), ('cancel', OLD)] and live['vps']['port'] == 5


@pytest.mark.skipif(sys.platform == "win32", reason="a POSIX home folder and its owner")
def test_a_control_socket_binds_within_af_unix_beside_the_data_or_in_one_private_home_folder(tmp_path, monkeypatch):
    from ouroboros import test_environment

    assert remote_ssh._room() == test_environment.SUN_PATH - 1 - 17  # OpenSSH binds ``<path>.<16 chars>`` first
    data, short = tmp_path / ("d" * 60), tmp_path / "h" / ".ouroboros-ssh"
    data.mkdir()
    short.parent.mkdir()
    judged = []
    monkeypatch.setattr(test_environment, "unsafe_ancestor", lambda path, absent_ok=True: judged.append(path) or "")
    monkeypatch.setattr(remote_ssh, "_short_home", lambda: short)
    beside = len(os.fsencode(str(data / ".s12345678")))
    monkeypatch.setattr(remote_ssh, "_room", lambda: beside)
    near = pathlib.Path(remote_ssh.control_path(data))
    assert near.parent == data and remote_ssh.is_control_path(str(near), data) and not short.exists()
    folder = data / "vps"
    assert remote_ssh.owned_files({"control_path": str(near), "tokenPath": str(folder / "token-5")}, folder) == [
        near, folder / "token-5"]
    for token in (folder / "token.bak", tmp_path / "token", folder / "token-123456"):
        assert remote_ssh.owned_token({"tokenPath": str(token)}, folder) is None
    monkeypatch.setattr(remote_ssh, "_room", lambda: beside - 1)  # one byte too long beside the data
    far = pathlib.Path(remote_ssh.control_path(data))
    assert far.parent == short and remote_ssh.is_control_path(str(far), data) and judged == [short]
    assert short.stat().st_mode & 0o777 == 0o700
    for other in (tmp_path / far.name, short / "control.sock", short / ".s0A1B2C3D", data / f"{near.name}x"):
        assert not remote_ssh.is_control_path(str(other), data)
    short.chmod(0o750)
    with pytest.raises(ClaudexorUnavailable) as opened:
        remote_ssh.control_path(data)
    assert opened.value.code == "remote_ssh_path_unusable" and short.stat().st_mode & 0o777 == 0o750  # not repaired
    short.chmod(0o700)
    monkeypatch.setattr(test_environment, "unsafe_ancestor", lambda path, absent_ok=True: f"{path.parent} is shared")
    with pytest.raises(ClaudexorUnavailable) as shared:
        remote_ssh.control_path(data)
    assert shared.value.code == "remote_ssh_path_unusable"
    monkeypatch.setattr(remote_ssh, "_room", lambda: 8)
    with pytest.raises(ClaudexorUnavailable) as too_long:
        remote_ssh.control_path(data)
    assert too_long.value.code == "remote_ssh_path_too_long"

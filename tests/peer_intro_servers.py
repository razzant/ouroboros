"""Two disposable servers for the positive Circles pairing journey."""
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from contextlib import ExitStack, contextmanager
from pathlib import Path

import pytest

from ouroboros import peer_channel
from ouroboros.process_containment import ProcessContainer
from ouroboros.server_process import read_service_bindings
from ouroboros.test_environment import isolated_environment
from ouroboros.test_evidence import keep_startup_log
from tests.candidate_checkout import SENTINEL_ROUTE, case_checkout
from tests.test_peer_ssh_manager import _FAKE_SSH_MANAGER_BODY
from tests.test_ui_smoke_playwright import REPO_ROOT, _free_port, _wait_health

SSH_ALIAS = "peer-browser.invalid"


def _fake_ssh(base):
    fake_bin = base / "bin"
    fake_bin.mkdir()
    executable = fake_bin / "ssh"
    # Use the stdlib-only socket relay; refuse even a syntactically valid name outside this fixture.
    at = "parsed = parse_args(sys.argv[1:])"
    assert _FAKE_SSH_MANAGER_BODY.count(at) == 1
    executable.write_text(f"#!{sys.executable}\n" + _FAKE_SSH_MANAGER_BODY.replace(
        at, f'{at}\n    assert parsed["positionals"][0] == {SSH_ALIAS!r}, "not the test SSH alias"',
    ), encoding="utf-8")
    executable.chmod(0o700)
    return executable


def _wait_pairing_server(url, root, proc, candidate, place_ids):
    """Pairing needs the real configured owner/letters doors, not completed model work."""
    _wait_health(url, timeout_sec=20)
    binding = read_service_bindings(root)["main"]
    assert (binding["pid"], url) == (proc.pid, f"http://127.0.0.1:{binding['port']}")
    with urllib.request.urlopen(url + "/api/health", timeout=5) as reply:
        assert json.load(reply)["runtime_version"] == candidate.version_text
    with urllib.request.urlopen(url + "/api/onboarding", timeout=5) as reply:
        assert reply.status == 204, "the server must naturally serve the ordinary UI without the setup overlay"
    with urllib.request.urlopen(url + "/onboarding/static" + SENTINEL_ROUTE.removeprefix("/static"),
                                timeout=5) as reply:
        assert reply.read() == candidate.sentinel_bytes
    deadline = time.monotonic() + 15
    last = "letters door socket not ready"
    while time.monotonic() < deadline and proc.poll() is None:
        if peer_channel.door_socket_path(root).is_socket():
            try:
                with urllib.request.urlopen(url + "/api/places", timeout=2) as reply:
                    assert {p["place_id"] for p in json.load(reply)["places"]} == set(place_ids)
                    return
            except OSError as exc:
                last = str(exc)
        time.sleep(0.1)
    raise RuntimeError(f"peer-intro profile {root.parent.name} did not serve places and letters: {last}")


@contextmanager
def _server(profile, candidate, unused_model_port, fake_env=None, *, place_ids=()):
    data_dir = profile / "data"
    assert peer_channel.resolve_door_dir(data_dir) == data_dir / "state" / "peer"
    env = isolated_environment(profile, candidate.path, process_temp=profile.parent / "t")
    assert len(os.fsencode(env["TMPDIR"])) <= 40
    # A genuinely configured UI, with no credentials, model server or outbound provider path.
    # A test-held port with no listener keeps the harmless pairing flow independent of model work.
    (data_dir / "settings.json").write_text(json.dumps({
        "OPENAI_COMPATIBLE_BASE_URL": f"http://127.0.0.1:{unused_model_port}/v1",
        "OUROBOROS_MODEL": "openai-compatible::pairing-unused",
        "OUROBOROS_MODEL_LIGHT": "", "OUROBOROS_MODEL_FALLBACKS": "",
        "OUROBOROS_MAX_WORKERS": 1,
        "OUROBOROS_STARTER_SKILLS": "[]", "OUROBOROS_STARTER_SKILLS_TURN_ON": False,
    }), encoding="utf-8")
    port, host_port = _free_port(), _free_port()
    assert host_port != port
    env.update(OUROBOROS_SERVER_HOST="127.0.0.1", OUROBOROS_SERVER_PORT=str(port),
               OUROBOROS_HOST_SERVICE_PORT=str(host_port))
    if fake_env:
        env.update(fake_env)
    container = ProcessContainer(lifeline=True, overload=True)
    candidate.hold()
    proc = None
    try:
        with keep_startup_log(profile, "server-stdio.log"), (profile / "server-stdio.log").open("wb") as log:
            proc = container.spawn([sys.executable, "server.py"], cwd=candidate.path, env=env,
                                   stdout=log, stderr=subprocess.STDOUT)
            url = f"http://127.0.0.1:{port}"
            _wait_pairing_server(url, data_dir, proc, candidate, place_ids)
            print(f"PAIRING_READY profile={profile.name} real_owner_read=true letters_socket=true", flush=True)
        yield {"url": url, "data_dir": data_dir, "env": env, "repo_dir": candidate.path}
    finally:
        try:
            if proc is not None and proc.poll() is None:
                proc.terminate()  # the exact held Popen, never a host process scan or Panic
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass  # The container reaps the attributed tree below.
        finally:
            try:
                error = container.reap()
            finally:
                container.close()
        if error:
            raise RuntimeError(f"peer-intro server teardown unconfirmed: {error}")
        if proc is not None:
            proc.wait(timeout=5)
        candidate.release()


def _install_cli(there):
    home = Path(there["env"]["HOME"])
    cli = home / ".local" / "bin" / "ouroboros"
    cli.parent.mkdir(parents=True)
    # The real CLI sends its usual HTTP requests to this scratch installation. This only gives the
    # executable a test-local home's discovery path, like a wrapper used with a custom installation.
    options = {"OUROBOROS_DATA_DIR": str(there["data_dir"]),
               "OUROBOROS_SETTINGS_PATH": there["env"]["OUROBOROS_SETTINGS_PATH"],
               "OUROBOROS_URL": there["url"], "PYTHONPATH": str(there["repo_dir"])}
    cli.write_text("#!/bin/sh\n" + "\n".join(f"export {key}={shlex.quote(value)}" for key, value in options.items())
                   + f'\nexec {shlex.quote(sys.executable)} -B -m ouroboros.cli "$@"\n', encoding="utf-8")
    cli.chmod(0o700)
    return home


@pytest.fixture
def fake_ssh_peer_env(tmp_path, ui_candidate_checkout):
    """Keep one origin-proof checkout pinned until both independently contained servers have exited."""
    base = Path(tempfile.mkdtemp(prefix="pi-", dir="/tmp")).resolve()
    owned = base.stat(follow_symlinks=False)
    try:
        fake_ssh = _fake_ssh(base)
        state, log = base / "ssh-state.json", tmp_path / "ssh.log"
        log.touch()
        path = os.pathsep.join((str(fake_ssh.parent), os.defpath))
        fake_env = {"FAKE_MGR_SSH_STATE": str(state), "FAKE_MGR_SSH_LOG": str(log), "PATH": path}
        assert shutil.which("ssh", path=path) == str(fake_ssh), "refuse to launch with real SSH"
        with case_checkout(Path(REPO_ROOT), ui_candidate_checkout) as candidate, ExitStack() as servers:
            no_model = servers.enter_context(socket.socket())
            no_model.bind(("127.0.0.1", 0))
            model_port = no_model.getsockname()[1]
            # Both processes read the same frozen source; only their runtime profiles differ.
            there = servers.enter_context(_server(base / "b", candidate, model_port))
            home = _install_cli(there)
            state.write_text(json.dumps({"master_mode": "ok", "remote_home": str(home)}), encoding="utf-8")
            opener = servers.enter_context(ExitStack())

            def start_here(place_ids=()):
                return opener.enter_context(_server(base / "a", candidate, model_port, fake_env, place_ids=place_ids))

            here = start_here()

            def restart_here(place_id, before_boot):
                opener.close()  # prove the old holder is gone before booting the same disposable profile
                before_boot(here["data_dir"])
                return start_here((place_id,))

            yield {**here, "restart": restart_here}, there, fake_ssh, log
    finally:
        # Never clean a derived socket directory or an allocation with unproven process custody.
        if not ui_candidate_checkout.unproven:
            live = base.stat(follow_symlinks=False)
            assert (live.st_dev, live.st_ino) == (owned.st_dev, owned.st_ino) and base.is_dir() and not base.is_symlink()
            shutil.rmtree(base)

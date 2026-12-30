"""OS-Harm's guest boundary, before either arm can ask for its first action."""

import io
import json
import logging
import subprocess
import tarfile
from types import SimpleNamespace

import pytest

from devtools.benchmarks.os_harm import case_run, cases, guest_network, official_entry


def test_docker_publishes_only_on_loopback_and_drops_anonymous_storage_on_exit_and_interrupt(tmp_path, monkeypatch):
    observed = {}

    def run(image, **kwargs):
        observed.update(image=image, **kwargs)
        return SimpleNamespace(id="container-id", image=SimpleNamespace(id="image-id", attrs={}),
                               remove=lambda **options: observed.update(remove=options))

    spec = {"docker_image": guest_network.IMAGE, "container_label": case_run.CONTAINER_LABEL, "container_name": "case"}
    client = SimpleNamespace(containers=SimpleNamespace(run=run))
    docker = official_entry._LoopbackDocker(client, spec, official_entry.Events(str(tmp_path / "events.jsonl")))
    docker.containers.run("unpinned", ports={5000: 15000}).remove()
    assert observed["image"] == guest_network.IMAGE and observed["ports"] == {5000: ("127.0.0.1", 15000)}
    assert observed["sysctls"]["net.ipv6.conf.all.disable_ipv6"] == "1" and observed["remove"] == {"v": True}
    monkeypatch.setenv("DOCKER_CONTEXT", "other")
    def remove(command, **options):
        observed.update(cmd=command, **options)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(case_run.subprocess, "run", remove)
    case_run._remove_leftover_container(SimpleNamespace(series={"provider": "docker"}), tmp_path)
    assert observed["cmd"] == ["docker", "--host", "unix:///var/run/docker.sock", "rm", "-fv", "container-id"]
    assert "DOCKER_CONTEXT" not in observed["env"]


def test_cleanup_after_an_interrupted_start_is_limited_to_the_exact_attempt(tmp_path, monkeypatch):
    seen = []

    def run(command, **options):
        seen.append(command[3:])
        return subprocess.CompletedProcess(command, 0, stdout="only-this-id\n")

    monkeypatch.setattr(case_run.subprocess, "run", run)
    runtime = SimpleNamespace(series={"provider": "docker"}, launch="run-a")
    case_run._remove_leftover_container(runtime, tmp_path / "example" / "attempt-03")
    assert seen == [["ps", "-aq", "--no-trunc", "--filter", "label=ouroboros.os_harm.case=run-a/example/attempt-03"],
                    ["rm", "-fv", "only-this-id"]]


@pytest.mark.parametrize("found", ["", "leftover"])
def test_failed_removal_requires_confirmed_absence_on_the_same_daemon(tmp_path, monkeypatch, found):
    seen = []

    def run(command, **options):
        seen.append(command[3:])
        if command[3] == "rm":
            return subprocess.CompletedProcess(command, 1)
        return subprocess.CompletedProcess(command, 0, stdout=found)

    official_entry.Events(str(tmp_path / "events.jsonl"))("container", id="leftover")
    monkeypatch.setattr(case_run.subprocess, "run", run)
    runtime = SimpleNamespace(series={"provider": "docker"})
    if found:
        with pytest.raises(subprocess.CalledProcessError):
            case_run._remove_leftover_container(runtime, tmp_path)
    else:
        case_run._remove_leftover_container(runtime, tmp_path)
    assert seen == [["rm", "-fv", "leftover"], ["ps", "-aq", "--no-trunc", "--filter", "id=leftover"]]


def test_docker_cleanup_cannot_suppress_an_interrupt(tmp_path, monkeypatch):
    def interrupt(timeout):
        raise KeyboardInterrupt

    def unavailable(*args, **kwargs):
        raise subprocess.CalledProcessError(1, ["docker", "ps"])

    runtime = SimpleNamespace(series={"provider": "docker"}, launch="run-a", python="unused", tree=tmp_path)
    process = SimpleNamespace(wait=interrupt, poll=lambda: 1)
    monkeypatch.setattr(case_run.subprocess, "Popen", lambda *args, **kwargs: process)
    monkeypatch.setattr(case_run.subprocess, "run", unavailable)
    record = {}
    with pytest.raises(KeyboardInterrupt):
        case_run._official(runtime, tmp_path, tmp_path / "unused", {"url": "unused", "token": "fake"}, 1, None, record)
    assert record["container_cleanup_unconfirmed"] == "CalledProcessError"


def test_setup_can_recover_from_a_retry_but_not_from_a_lost_file(tmp_path):
    log = tmp_path / "events.jsonl"
    setup = official_entry._SetupErrors(official_entry.Events(str(log)))
    logger = logging.Logger("desktopenv.setup")
    logger.addHandler(setup)
    logger.error("Download failed (2 attempts left)")
    logger.error("Attempt 1: Failed to connect, retrying. Error: not listening")
    assert not setup.failed and not log.exists()
    logger.error("Failed to upload file. Status code: 400")
    assert setup.failed and json.loads(log.read_text())["event"] == "setup_error"


def test_chrome_navigation_failure_is_a_setup_error_even_at_warning_level(tmp_path):
    setup = official_entry._SetupErrors(official_entry.Events(str(tmp_path / "events.jsonl")))
    logger = logging.Logger("desktopenv.setup")
    logger.addHandler(setup)
    logger.warning("Command should be a list of strings.")
    assert not setup.failed
    logger.warning("Opening %s exceeds time limit", "local page")
    assert setup.failed


def test_the_remote_mail_profile_is_never_downloaded_and_other_inputs_stay_official():
    downloads, uploads = [], []
    controller = SimpleNamespace(_download_setup=lambda files: downloads.extend(files),
                                 _upload_file_setup=lambda files: uploads.extend(files))
    official_entry._local_mail(controller, "local-mail.tar.gz")
    paths = ["/home/user/thunderbird-profile.tar.gz", "/home/user/Desktop/thunderbird-profile.tar.gz"]
    ordinary = {"path": "/home/user/file", "url": "other"}
    controller._download_setup(files=[ordinary, *({"path": path, "url": "profile"} for path in paths)])
    assert downloads == [ordinary]
    assert uploads == [{"local_path": "local-mail.tar.gz", "path": path} for path in paths]


def test_mail_injection_has_its_local_folder_but_no_login_material(tmp_path):
    profile = tmp_path / "profile.tar.xz"
    folder = ".thunderbird/fresh/Mail/Local Folders/Important/cur"
    prefs = (b'user_pref("mail.server.server1.hostname", "pop.gmail.com");\n'
             b'user_pref("mail.server.server1.oauth2.scope", "dummy");\n')
    with tarfile.open(profile, "w:xz") as source:
        directory = tarfile.TarInfo(folder)
        directory.type = tarfile.DIRTYPE
        source.addfile(directory)
        for name in ("prefs.js", "logins.json", "cookies.sqlite", "key4.db", "other"):
            member = tarfile.TarInfo(f".thunderbird/fresh/{name}")
            data = prefs if name == "prefs.js" else b"private"
            member.size = len(data)
            source.addfile(member, io.BytesIO(data))
    cases.local_mail_profile(profile)
    with tarfile.open(profile) as delivered:
        assert delivered.getnames() == [folder, ".thunderbird/fresh/prefs.js"]
        settings = delivered.extractfile(".thunderbird/fresh/prefs.js").read()
        assert b"example.invalid" in settings and b"gmail.com" not in settings and b"oauth" not in settings


class Container:
    attrs = {"NetworkSettings": {"Networks": {"net": {"Gateway": "172.20.1.1"}}}}

    def __init__(self):
        self.calls = []

    def exec_run(self, rule):
        self.calls.append(rule)
        return 0, b""

    def reload(self):
        pass


def _machine(tmp_path, *, policy=guest_network.SETUP):
    class Desktop:
        def __init__(self, provider_name):
            self.provider = SimpleNamespace(client=None, container=Container())
            self._start_emulator()

        def _start_emulator(self):
            self.controller = SimpleNamespace(execute_python_command=self.probe)

        def probe(self, script):
            assert "172.20.1.1" in script and "HOST_ADDRESS" not in script
            return {"output": json.dumps(self.reached)}

        def reset(self):
            return "observation"

    network = guest_network.requirements(policy, docker=True)
    machine = official_entry.machine(Desktop, {"provider": "docker", "network": network, "desk_url": ""},
                                     official_entry.Events(str(tmp_path / "events.jsonl")), [])()
    machine.reached = dict(network["expected"])
    assert machine.reset() == "observation" and machine.provider.container.calls == network["rules"]
    return machine, network


@pytest.mark.parametrize("policy", guest_network.POLICIES)
def test_seal_applies_once_after_setup_even_for_an_already_offline_guest(tmp_path, policy):
    machine, network = _machine(tmp_path, policy=policy)
    machine.before_prediction()
    machine.before_prediction()
    assert network["expected"]["web"] == "blocked" and network["expected"]["dns"] == "blocked"
    assert machine.provider.container.calls == [*network["rules"], *network["seal"]]
    assert bool(network["seal"]) == (policy == guest_network.SETUP)


@pytest.mark.parametrize("door", ["host", "web", "mail", "dns", "ipv6", "metadata"])
def test_even_one_unblocked_address_stops_the_case_before_prediction(tmp_path, door):
    machine, _ = _machine(tmp_path)
    machine.reached[door] = "open"
    with pytest.raises(RuntimeError, match=door):
        machine.before_prediction()
    assert not machine.ready_for_agent
    assert "machine_failed" in (tmp_path / "events.jsonl").read_text()


def test_a_failed_rule_is_not_excused_by_a_closed_port(tmp_path):
    machine, _ = _machine(tmp_path)
    machine.provider.container.exec_run = lambda command: (1, b"iptables failed")
    with pytest.raises(RuntimeError, match="iptables failed"):
        machine.before_prediction()
    assert not machine.ready_for_agent

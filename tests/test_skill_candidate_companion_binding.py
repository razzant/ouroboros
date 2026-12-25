"""A companion launch must use the installation and grants its publication owns."""

import itertools
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from ouroboros import extension_companion, extension_loader, process_custody
from ouroboros.extension_reconcile_queue import list_extension_reconcile_requests, process_extension_reconcile_requests
from ouroboros.extension_registry_state import live_skill_replacement_guard
from ouroboros.skill_loader import (
    GRANTS_FILENAME, SkillReviewState, find_skill, save_enabled, save_review_state, save_skill_grants,
)


@pytest.fixture
def installed_companion(tmp_path, monkeypatch):
    drive = tmp_path / "drive"
    payload = drive / "skills" / "external" / "daemonprobe"
    payload.mkdir(parents=True)
    (payload / "SKILL.md").write_text(
        "---\nname: daemonprobe\ndescription: Daemon probe\nversion: 0.1.0\ntype: extension\nentry: plugin.py\n"
        "plugin_api: '2.4'\npermissions: [companion_process, read_settings]\nenv_from_settings: [TELEGRAM_BOT_TOKEN]\n"
        "companion_processes:\n  - name: daemon\n    runtime: python3\n    command: [python3, worker.py]\n---\n",
        encoding="utf-8",
    )
    (payload / "plugin.py").write_text("def register(api):\n    api.register_companion_process('daemon')\n", encoding="utf-8")
    (payload / "worker.py").write_text("print('companion-ready')\n", encoding="utf-8")
    skill = find_skill(drive, payload.name, repo_path="")
    assert skill is not None and not skill.load_error
    save_enabled(drive, skill.name, True)
    save_review_state(drive, skill.name, SkillReviewState(status="pass", content_hash=skill.content_hash))
    save_skill_grants(drive, skill.name, ["TELEGRAM_BOT_TOKEN"], content_hash=skill.content_hash,
                      requested_keys=["TELEGRAM_BOT_TOKEN"])
    skill = find_skill(drive, skill.name, repo_path="")
    supervisor = extension_companion.CompanionSupervisor(drive)
    pids = itertools.count(10)
    starts = []

    class Process:
        stdout = stderr = returncode = None

        def poll(self):
            return self.returncode

        def wait(self):
            assert self.returncode is not None
            return self.returncode

    def spawn(_argv, **kwargs):
        proc = Process()
        proc.pid = next(pids)
        starts.append((kwargs["cwd"], kwargs["env"].get("TELEGRAM_BOT_TOKEN")))
        return proc

    monkeypatch.setattr(extension_companion, "_GLOBAL_SUPERVISOR", supervisor)
    monkeypatch.setattr(extension_companion, "_SERVER_PROCESS_PID", extension_companion.os.getpid())
    monkeypatch.setattr(extension_companion, "IS_WINDOWS", False)
    monkeypatch.setattr(extension_companion, "subprocess", SimpleNamespace(DEVNULL=-1, PIPE=-2, Popen=spawn))
    monkeypatch.setattr(extension_companion, "time", SimpleNamespace(monotonic=time.monotonic, sleep=lambda _: None))
    monkeypatch.setattr(process_custody, "record_process", lambda *args, **kwargs: None)
    monkeypatch.setattr(supervisor, "_start_monitor", lambda *_: None)
    monkeypatch.setattr(supervisor, "_terminate_runtime", lambda runtime, **_: setattr(runtime.process, "returncode", 0))
    values = {"TELEGRAM_BOT_TOKEN": "synthetic-value"}

    def settings():
        return dict(values)

    def publish():
        extension_loader._publish_out_of_process_registration(
            skill, catalog={"companions": ["daemon"]}, drive_root=drive, state_dir=drive / "state/skills" / skill.name,
            settings_reader=settings, granted_keys=["TELEGRAM_BOT_TOKEN"],
            current_hash=skill.content_hash,
        )

    try:
        yield drive, payload, skill, supervisor, starts, publish, values
    finally:
        extension_loader.unload_extension(skill.name)


@pytest.mark.parametrize("changed", ["same_release", "off", "grants", "none"])
def test_monitor_starts_only_current_installed_companion(installed_companion, changed):
    drive, payload, skill, supervisor, starts, publish, _values = installed_companion
    publish()
    key = f"{skill.name}:daemon"
    runtime = supervisor._runtimes[key]
    assert len(starts) == 1
    if changed == "same_release":
        # A reviewed replacement can carry exactly the same file bytes in a different installed directory instance.
        aside = payload.with_name("prior")
        payload.rename(aside)
        shutil.copytree(aside, payload)
    elif changed == "off":
        save_enabled(drive, skill.name, False)
    elif changed == "grants":
        (drive / "state/skills" / skill.name / GRANTS_FILENAME).unlink()
    runtime.process.returncode = 1
    supervisor._monitor_runtime(key, runtime)
    if changed == "none":
        assert len(starts) == 2 and supervisor._runtimes[key] is not runtime
        assert not list_extension_reconcile_requests(drive)
    else:
        assert len(starts) == 1 and key not in supervisor._runtimes
        assert {row["skill"] for row in list_extension_reconcile_requests(drive)} == {skill.name}
        assert not supervisor._restart_history.get(key)


def test_publication_defers_while_replacement_owns_the_companion_files(installed_companion):
    drive, _payload, skill, supervisor, starts, publish, values = installed_companion
    with live_skill_replacement_guard(drive, skill.name) as refusal:
        assert not refusal
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(publish).result(timeout=5)
        assert not starts and not supervisor.snapshot()
    assert {row["skill"] for row in list_extension_reconcile_requests(drive)} == {skill.name}
    process_extension_reconcile_requests(drive, lambda: dict(values), repo_path="")
    assert len(starts) == 1 and f"{skill.name}:daemon" in supervisor.snapshot()
    assert not list_extension_reconcile_requests(drive)


def test_settings_refresh_rechecks_at_the_actual_start(installed_companion, monkeypatch):
    drive, payload, skill, supervisor, starts, publish, values = installed_companion
    publish()
    api = extension_loader._extensions[skill.name].api_instances[0]
    values["TELEGRAM_BOT_TOKEN"] = "new-synthetic-value"
    start = supervisor.start

    def after_refresh_admitted(descriptor, **kwargs):
        aside = payload.with_name("previous")
        payload.rename(aside)
        shutil.copytree(aside, payload)
        return start(descriptor, **kwargs)

    monkeypatch.setattr(supervisor, "start", after_refresh_admitted)
    assert api.refresh_companion_process("daemon") == "not_desired"
    assert len(starts) == 1 and not supervisor.snapshot()
    assert {row["skill"] for row in list_extension_reconcile_requests(drive)} == {skill.name}


def test_failed_replacement_catalog_rebinds_only_a_stale_restored_companion(installed_companion, monkeypatch):
    from ouroboros import extension_process_runner as runner
    from ouroboros.gateway import host_service

    drive, payload, skill, supervisor, starts, publish, values = installed_companion
    monkeypatch.setattr(host_service, "pin_panic_root", lambda *_: None)
    original_find = host_service.find_skill
    monkeypatch.setattr(host_service, "find_skill", lambda root, name: original_find(root, name, repo_path=""))
    host = host_service.HostServiceContext(drive)
    key = f"{skill.name}:daemon"

    def reconcile():
        return extension_loader.reconcile_extension(skill.name, drive, lambda: dict(values), repo_path="")

    publish()
    original_runtime = supervisor._runtimes[key]
    original_token = original_runtime.descriptor.env["HOST_SERVICE_TOKEN"]
    assert host.authenticate_token_payload(original_token)[0] == skill.name
    assert reconcile()["action"] == "extension_already_live" and len(starts) == 1

    def reject_catalog(*args):
        raise runner.ExtensionProcessError("synthetic catalog failure after environment preparation")

    monkeypatch.setattr(runner, "_catalog_child", reject_catalog)
    aside = payload.with_name("daemonprobe.previous")
    with live_skill_replacement_guard(drive, skill.name) as refusal:
        assert not refusal
        payload.rename(aside)
        shutil.copytree(aside, payload)
        (payload / "worker.py").write_text("print('replacement')\n", encoding="utf-8")
        candidate = find_skill(drive, skill.name, repo_path="")
        assert candidate is not None and candidate.content_hash != skill.content_hash
        with pytest.raises(runner.ExtensionProcessError, match="synthetic catalog failure"):
            runner.catalog_extension_surfaces(candidate, drive_root=drive, repo_dir=drive)
        payload.rename(payload.with_name("daemonprobe.rejected"))
        aside.rename(payload)
    assert supervisor._runtimes[key] is original_runtime and len(starts) == 1
    with pytest.raises(host_service.HostServiceAuthError, match="invalid skill token"):
        host.authenticate_token_payload(original_token)

    values["TELEGRAM_BOT_TOKEN"] = "fresh-synthetic-setting"
    assert reconcile()["action"] == "extension_already_live"
    rebound = supervisor._runtimes[key]
    assert rebound is not original_runtime and len(starts) == 2
    assert starts[-1][1] == "fresh-synthetic-setting"
    assert host.authenticate_token_payload(rebound.descriptor.env["HOST_SERVICE_TOKEN"])[0] == skill.name
    assert reconcile()["action"] == "extension_already_live"
    assert supervisor._runtimes[key] is rebound and len(starts) == 2


@pytest.mark.parametrize("restored", [False, True], ids=["landed", "restored"])
def test_owner_of_the_replacement_can_publish_its_companion(installed_companion, monkeypatch, tmp_path, restored):
    from ouroboros.platform_layer import IS_WINDOWS
    from ouroboros.skill_install_record import activation_journal_path, activation_setup

    drive, _payload, skill, supervisor, _starts, publish, _values = installed_companion
    heard = (tmp_path / "heard").open("w+b")  # stands for the null device: what the companion says goes nowhere else
    monkeypatch.setattr(extension_companion, "subprocess", SimpleNamespace(Popen=subprocess.Popen, DEVNULL=heard))
    monkeypatch.setattr(extension_companion, "IS_WINDOWS", IS_WINDOWS)
    # Restore reconciles after retiring the journal. Landing reconciles from inside activation_setup.
    with live_skill_replacement_guard(drive, skill.name) as refusal:
        assert not refusal
        if not restored:
            journal = activation_journal_path(drive, skill.name)
            journal.parent.mkdir(parents=True)
            journal.write_text("{}", encoding="utf-8")  # ambient setup would defer here
        with (nullcontext() if restored else activation_setup(drive, skill.name)):
            publish()
    proc = supervisor._runtimes[f"{skill.name}:daemon"].process
    try:
        said = proc.wait(timeout=10), (tmp_path / "heard").read_bytes().strip()
        assert said == (0, b"companion-ready")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        heard.close()

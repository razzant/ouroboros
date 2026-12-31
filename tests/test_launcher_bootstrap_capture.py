"""Bootstrap capture preserves diagnostics without changing Git's machine data (#5396)."""
from __future__ import annotations

import logging
import os
import subprocess
import sys
from threading import Event
from types import SimpleNamespace

import pytest

from ouroboros import launcher_bootstrap as boot


def test_git_failure_keeps_status_and_diagnostics_through_the_owned_capture(tmp_path):
    # Cyrillic small es is D1 81 in UTF-8. The second byte is undefined in cp1252.
    utf8 = "с".encode("utf-8")
    with pytest.raises(UnicodeDecodeError):
        utf8.decode("cp1252")
    child = [sys.executable, "-c", "import sys; "
             f"sys.stdout.buffer.write({utf8!r} + b'\\r\\n'); "
             "sys.stderr.buffer.write(b'failed \\x81\\n'); raise SystemExit(4)"]
    shutdown = Event()

    def run(command, **kwargs):
        if kwargs.get("text"):
            # Model the old locale-sensitive request on the same machine as the fix.
            kwargs.setdefault("encoding", "cp1252")
        return boot.run_bootstrap_command(command, shutdown, **kwargs)

    with pytest.raises(subprocess.CalledProcessError) as failure:
        boot._run_git(SimpleNamespace(hidden_run=run), child, cwd=tmp_path)
    assert (failure.value.returncode, failure.value.cmd) == (4, child)
    assert (failure.value.stdout, failure.value.stderr) == ("с\n", "failed \\x81\n")


def test_remote_reader_updates_a_proved_named_remote_with_non_ascii_output(tmp_path):
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd[1:])
        return subprocess.CompletedProcess(cmd, 0, "с\r\n".encode("utf-8"), b"\x81")

    manifest = {"managed_remote_name": "с", "managed_remote_url": "https://example.invalid/remote"}
    boot._ensure_managed_remote(SimpleNamespace(hidden_run=run), tmp_path, manifest)
    assert calls[:3] == [["config", "--local", "--list"], ["remote"],
                         ["remote", "set-url", "с", manifest["managed_remote_url"]]]


@pytest.mark.parametrize("read_head", [False, True])
def test_machine_output_is_strict_but_stderr_cannot_hide_it(tmp_path, monkeypatch, read_head):
    stdout = b"b" * 40 + b"\n" if read_head else b"managed\n"

    def run(cmd, **kwargs):
        if cmd[1:] == ["rev-parse", "--show-toplevel"]:
            return subprocess.CompletedProcess(cmd, 0, os.fsencode(tmp_path) + b"\n", b"")
        if cmd[1:] == ["rev-parse", "--absolute-git-dir"]:
            return subprocess.CompletedProcess(cmd, 0, os.fsencode(tmp_path / ".git") + b"\n", b"")
        result = subprocess.CompletedProcess(cmd, 0, stdout, b"bad diagnostic \x81\n")
        if kwargs.get("text") or kwargs.get("encoding"):
            result.stdout = result.stdout.decode(kwargs.get("encoding", "cp1252"), kwargs.get("errors", "strict"))
            result.stderr = result.stderr.decode(kwargs.get("encoding", "cp1252"), kwargs.get("errors", "strict"))
        return result

    if read_head:
        (tmp_path / ".git").mkdir()
        monkeypatch.setattr(boot.subprocess, "run", run)
    def read():
        if read_head:
            return boot.checkout_sha(tmp_path)
        return boot._remote_names(SimpleNamespace(hidden_run=run), tmp_path)

    assert read() == ("b" * 40 if read_head else {"managed"})
    stdout = b"bad machine value \xff\n"
    with pytest.raises(UnicodeDecodeError):
        read()


@pytest.mark.parametrize("status,error", [(0, UnicodeDecodeError), (4, subprocess.CalledProcessError)])
def test_unreadable_remote_names_stop_bootstrap_before_writes(tmp_path, status, error):
    def run(cmd, **kwargs):
        if cmd[1:] == ["config", "--local", "--list"]:  # a read: another address is saved, so the names decide
            return subprocess.CompletedProcess(cmd, 0, b"remote.managed.url=https://example.invalid/old\n", b"")
        assert cmd[1:] == ["remote"], "unreadable names must not select a mutation"
        result = subprocess.CompletedProcess(cmd, status, b"managed\x81\n", b"fatal \x81\n")
        if kwargs.get("check"):
            result.check_returncode()
        return result

    manifest = {"managed_remote_name": "managed", "managed_remote_url": "https://example.invalid/remote"}
    with pytest.raises(error):
        boot._ensure_managed_remote(SimpleNamespace(hidden_run=run), tmp_path, manifest)
    assert not list(tmp_path.iterdir()), "nor is the managed record written"


@pytest.mark.parametrize("status", [0, 1])
def test_import_probe_keeps_status_and_reason_despite_malformed_output(tmp_path, caplog, monkeypatch, status):
    monkeypatch.setenv("PYTHONIOENCODING", "cp1252")
    context = SimpleNamespace(hidden_run=subprocess.run, repo_dir=tmp_path, log=logging.getLogger("probe"),
                              embedded_python=sys.executable, data_dir=tmp_path / "data")
    (tmp_path / "launcher.py").write_text(
        "import sys\nsys.stdout.buffer.write(b'bad \\xff\\n')\n"
        "sys.stderr.write('José: import failed\\n')\n"
        "sys.stderr.flush()\nsys.stderr.buffer.write(b'malformed \\x81\\n')\n" + f"raise SystemExit({status})\n",
        encoding="utf-8",
    )
    assert boot.source_launcher_importable(context, desktop=False) is (status == 0)
    assert os.environ["PYTHONIOENCODING"] == "cp1252"  # the successor and other children keep their own env
    if status:
        assert "Source launcher probe failed" in caplog.text
        assert "bad \\xff\nJosé: import failed\nmalformed \\x81" in caplog.text

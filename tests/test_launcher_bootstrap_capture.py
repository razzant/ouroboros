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


@pytest.mark.parametrize("status,out,expected", [
    (0, "https://example.invalid/с\r\n".encode("utf-8"), "https://example.invalid/с"),
    (1, b"fatal \x81\n", ""),
])
def test_remote_reader_uses_only_successful_git_output(tmp_path, status, out, expected):
    context = SimpleNamespace(hidden_run=lambda cmd, **kw: subprocess.CompletedProcess(cmd, status, out, b"\x81"))
    assert boot._remote_url(context, tmp_path, "origin") == expected


@pytest.mark.parametrize("read_head", [False, True])
def test_machine_output_is_strict_but_stderr_cannot_hide_it(tmp_path, monkeypatch, read_head):
    stdout = b"b" * 40 + b"\n" if read_head else b"https://example.invalid/remote\n"

    def run(cmd, **kwargs):
        result = subprocess.CompletedProcess(cmd, 0, stdout, b"bad diagnostic \x81\n")
        if kwargs.get("text") or kwargs.get("encoding"):
            result.stdout = result.stdout.decode(kwargs.get("encoding", "cp1252"), kwargs.get("errors", "strict"))
            result.stderr = result.stderr.decode(kwargs.get("encoding", "cp1252"), kwargs.get("errors", "strict"))
        return result

    if read_head:
        monkeypatch.setattr(boot.subprocess, "run", run)
        read = lambda: boot.checkout_sha(tmp_path)
    else:
        read = lambda: boot._remote_url(SimpleNamespace(hidden_run=run), tmp_path, "origin")
    assert read() == stdout.decode().strip()
    stdout = b"bad machine value \xff\n"
    with pytest.raises(UnicodeDecodeError):
        read()


def test_malformed_remote_names_stop_bootstrap_before_writes(tmp_path):
    def run(cmd, **kwargs):
        assert cmd[1:] == ["remote"], "unreadable names must not select a mutation"
        return subprocess.CompletedProcess(cmd, 0, b"managed\x81\n", b"")

    manifest = {"managed_remote_name": "managed", "managed_remote_url": "https://example.invalid/remote"}
    with pytest.raises(UnicodeDecodeError):
        boot._ensure_managed_remote(SimpleNamespace(hidden_run=run), tmp_path, manifest)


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

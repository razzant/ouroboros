from __future__ import annotations

import contextlib
import http.server
import json
import os
import pathlib
import shutil
import subprocess
import sys
import threading

import pytest


def _make_bundle_root(tmp_path: pathlib.Path, root: pathlib.Path | None = None) -> pathlib.Path:
    root = root or tmp_path / "Ouroboros"
    (root / "python-standalone" / "bin").mkdir(parents=True)
    (root / "python-standalone" / "bin" / "python3").write_text("#!/bin/sh\n", encoding="utf-8")
    (root / "python-standalone" / "python.exe").write_text("@echo off\r\n", encoding="utf-8")
    (root / "repo.bundle").write_text("bundle", encoding="utf-8")
    (root / "repo_bundle_manifest.json").write_text("{}", encoding="utf-8")
    (root / "VERSION").write_text("5.29.0-rc.2\n", encoding="utf-8")
    (root / "bin").mkdir()
    (root / "bin" / "ouroboros").write_text("# Ouroboros packaged CLI shim\n", encoding="utf-8")
    return root


def _set_test_home(monkeypatch, home: pathlib.Path) -> None:
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))


def test_packaged_cli_resolves_bundle_from_nested_bin(tmp_path):
    from ouroboros import packaged_cli

    root = _make_bundle_root(tmp_path)

    assert packaged_cli._find_bundle_root([root / "bin" / "ouroboros"]) == root


def test_packaged_cli_run_start_launches_desktop_and_strips_start(tmp_path, monkeypatch):
    from ouroboros import packaged_cli

    root = _make_bundle_root(tmp_path)
    launched = []
    inner = {}

    monkeypatch.setenv("OUROBOROS_PACKAGED_BUNDLE_ROOT", str(root))
    monkeypatch.setenv("OUROBOROS_CLI_START_TIMEOUT", "1")
    monkeypatch.setattr(packaged_cli, "_bootstrap_runtime", lambda runtime: None)
    monkeypatch.setattr(packaged_cli, "_gateway_supervisor_ready", lambda _url: False)
    monkeypatch.setattr(packaged_cli, "_wait_for_ready", lambda _url, _data_dir, explicit_url: "http://127.0.0.1:8765")
    monkeypatch.setattr(packaged_cli, "_launch_desktop_app", lambda runtime: launched.append(runtime.bundle_root))

    def fake_inner(runtime, args):
        inner["args"] = list(args)
        return 0

    monkeypatch.setattr(packaged_cli, "_run_inner_cli", fake_inner)

    assert packaged_cli.main(["run", "--start", "2+2?"]) == 0
    assert launched == [root]
    assert inner["args"] == ["run", "2+2?"]


def test_packaged_cli_linux_relaunches_outer_appimage(tmp_path, monkeypatch):
    from ouroboros import packaged_cli

    appimage = tmp_path / "Ouroboros.AppImage"
    appimage.write_bytes(b"appimage")
    bundle_root = tmp_path / "mount" / "usr" / "lib" / "ouroboros" / "_internal"

    monkeypatch.setattr(packaged_cli, "IS_MACOS", False)
    monkeypatch.setattr(packaged_cli, "IS_WINDOWS", False)
    monkeypatch.setenv("APPIMAGE", str(appimage))
    monkeypatch.setenv("APPDIR", str(tmp_path / "mount"))  # the runtime's mount holds this bundle

    assert packaged_cli._desktop_app_path(bundle_root) == appimage


def test_run_start_never_opens_another_appimage_apps_file(tmp_path, monkeypatch):
    """From another AppImage app's terminal APPIMAGE/APPDIR are that app's: this tar.gz copy opens itself."""
    from ouroboros import packaged_cli

    root = tmp_path / "Ouroboros"
    (root / "_internal").mkdir(parents=True)
    (root / "Ouroboros").write_bytes(b"app")
    (tmp_path / "Editor.AppImage").write_bytes(b"another app")
    monkeypatch.setattr(packaged_cli, "IS_MACOS", False)
    monkeypatch.setattr(packaged_cli, "IS_WINDOWS", False)
    monkeypatch.setenv("APPIMAGE", str(tmp_path / "Editor.AppImage"))
    monkeypatch.setenv("APPDIR", str(tmp_path / ".mount_Editor"))
    assert packaged_cli._desktop_app_path(root / "_internal") == root / "Ouroboros"


@pytest.mark.parametrize("windows", [False, True])
def test_run_start_launches_the_app_without_the_cli_bytecode_prefix(tmp_path, monkeypatch, windows):
    """The CLI shim's prefix lies outside the data dir; the app derives its own, so its workers write bytecode."""
    from ouroboros import packaged_cli

    root = tmp_path / "Ouroboros"
    (root / "_internal").mkdir(parents=True)
    (root / ("Ouroboros.exe" if windows else "Ouroboros")).write_bytes(b"app")
    runtime = packaged_cli.PackagedRuntime(
        bundle_root=root / "_internal", embedded_python=tmp_path / "python", app_root=tmp_path / "home/Ouroboros",
        repo_dir=tmp_path / "home/Ouroboros/repo", data_dir=tmp_path / "home/Ouroboros/data", app_version="7.9.0")
    launched = {}
    monkeypatch.setattr(packaged_cli, "IS_MACOS", False)
    monkeypatch.setattr(packaged_cli, "IS_WINDOWS", windows)
    for name in ("APPIMAGE", "APPDIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PYTHONPYCACHEPREFIX", str(tmp_path / "cli-cache"))
    monkeypatch.setattr(packaged_cli.subprocess, "Popen", lambda args, **kwargs: launched.update(args=args, kwargs=kwargs))
    packaged_cli._launch_desktop_app(runtime)
    assert launched["args"] == [str(root / ("Ouroboros.exe" if windows else "Ouroboros"))]
    assert "PYTHONPYCACHEPREFIX" not in launched["kwargs"].get("env", {"PYTHONPYCACHEPREFIX": "inherited"})


def test_packaged_cli_linux_extract_relaunch_uses_private_temp_base(tmp_path, monkeypatch):
    from ouroboros import packaged_cli

    appimage = tmp_path / "Ouroboros.AppImage"
    appimage.write_bytes(b"appimage")
    private_tmp = tmp_path / "private-runtime"
    original_tmp = tmp_path / "caller-tmp"
    runtime = packaged_cli.PackagedRuntime(
        bundle_root=tmp_path / "mount/usr/lib/ouroboros/_internal",
        embedded_python=tmp_path / "python",
        app_root=tmp_path / "home/Ouroboros",
        repo_dir=tmp_path / "home/Ouroboros/repo",
        data_dir=tmp_path / "home/Ouroboros/data",
        app_version="6.97.0",
    )
    launched = {}

    monkeypatch.setattr(packaged_cli, "IS_MACOS", False)
    monkeypatch.setattr(packaged_cli, "IS_WINDOWS", False)
    monkeypatch.setenv("APPIMAGE", str(appimage))
    monkeypatch.setenv("APPDIR", str(tmp_path / "mount"))
    monkeypatch.setenv("APPIMAGE_EXTRACT_AND_RUN", "1")
    monkeypatch.setenv("TMPDIR", str(original_tmp))
    monkeypatch.setattr(packaged_cli.tempfile, "mkdtemp", lambda **_kwargs: str(private_tmp))
    monkeypatch.setattr(
        packaged_cli.subprocess,
        "Popen",
        lambda args, **kwargs: launched.update(args=args, kwargs=kwargs),
    )

    packaged_cli._launch_desktop_app(runtime)

    child_env = launched["kwargs"]["env"]
    assert launched["args"] == [str(appimage)]
    assert child_env["TMPDIR"] == str(private_tmp)
    assert child_env["APPIMAGE_EXTRACT_AND_RUN"] == "1"
    assert child_env["OUROBOROS_APPIMAGE_RESTORE_TMPDIR"] == "1"
    assert child_env["OUROBOROS_APPIMAGE_ORIGINAL_TMPDIR_SET"] == "1"
    assert child_env["OUROBOROS_APPIMAGE_ORIGINAL_TMPDIR"] == str(original_tmp)
    assert os.environ["TMPDIR"] == str(original_tmp)


def test_packaged_cli_explicit_extract_flag_is_carried_to_relaunch(tmp_path, monkeypatch):
    from ouroboros import packaged_cli

    appimage = tmp_path / "Ouroboros.AppImage"
    appimage.write_bytes(b"appimage")
    extracted_appdir = tmp_path / "appimage-extracted"
    extracted_appdir.mkdir()
    private_tmp = tmp_path / "private-runtime"
    runtime = packaged_cli.PackagedRuntime(
        bundle_root=extracted_appdir / "usr/lib/ouroboros/_internal",
        embedded_python=tmp_path / "python",
        app_root=tmp_path / "home/Ouroboros",
        repo_dir=tmp_path / "home/Ouroboros/repo",
        data_dir=tmp_path / "home/Ouroboros/data",
        app_version="6.97.0",
    )
    launched = {}

    monkeypatch.setattr(packaged_cli, "IS_MACOS", False)
    monkeypatch.setattr(packaged_cli, "IS_WINDOWS", False)
    monkeypatch.setenv("APPIMAGE", str(appimage))
    monkeypatch.setenv("APPDIR", str(extracted_appdir))
    monkeypatch.delenv("APPIMAGE_EXTRACT_AND_RUN", raising=False)
    monkeypatch.setattr(packaged_cli.os.path, "ismount", lambda _path: False)
    monkeypatch.setattr(packaged_cli.tempfile, "mkdtemp", lambda **_kwargs: str(private_tmp))
    monkeypatch.setattr(
        packaged_cli.subprocess,
        "Popen",
        lambda args, **kwargs: launched.update(args=args, kwargs=kwargs),
    )

    packaged_cli._launch_desktop_app(runtime)

    child_env = launched["kwargs"]["env"]
    assert child_env["APPIMAGE_EXTRACT_AND_RUN"] == "1"
    assert child_env["TMPDIR"] == str(private_tmp)


def test_packaged_cli_normal_linux_relaunch_keeps_process_environment(tmp_path, monkeypatch):
    from ouroboros import packaged_cli

    appimage = tmp_path / "Ouroboros.AppImage"
    appimage.write_bytes(b"appimage")
    runtime = packaged_cli.PackagedRuntime(
        bundle_root=tmp_path / "mount/usr/lib/ouroboros/_internal",
        embedded_python=tmp_path / "python",
        app_root=tmp_path / "home/Ouroboros",
        repo_dir=tmp_path / "home/Ouroboros/repo",
        data_dir=tmp_path / "home/Ouroboros/data",
        app_version="6.97.0",
    )
    launched = {}

    monkeypatch.setattr(packaged_cli, "IS_MACOS", False)
    monkeypatch.setattr(packaged_cli, "IS_WINDOWS", False)
    monkeypatch.setenv("APPIMAGE", str(appimage))
    mounted_appdir = tmp_path / "mount"
    mounted_appdir.mkdir()
    monkeypatch.setenv("APPDIR", str(mounted_appdir))
    monkeypatch.delenv("APPIMAGE_EXTRACT_AND_RUN", raising=False)
    for key in (*packaged_cli.TUPLE_KEYS, *packaged_cli.WORK_ROOT_KEYS):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(packaged_cli.os.path, "ismount", lambda _path: True)
    monkeypatch.setattr(
        packaged_cli.subprocess,
        "Popen",
        lambda args, **kwargs: launched.update(args=args, kwargs=kwargs),
    )

    packaged_cli._launch_desktop_app(runtime)

    assert launched["args"] == [str(appimage)]
    assert launched["kwargs"]["env"] == {k: v for k, v in os.environ.items() if k != "PYTHONPYCACHEPREFIX"}


def test_packaged_cli_does_not_treat_prompt_start_text_as_option(tmp_path, monkeypatch):
    from ouroboros import packaged_cli

    root = _make_bundle_root(tmp_path)
    launched = []
    inner = {}

    monkeypatch.setenv("OUROBOROS_PACKAGED_BUNDLE_ROOT", str(root))
    monkeypatch.setattr(packaged_cli, "_bootstrap_runtime", lambda runtime: None)
    monkeypatch.setattr(packaged_cli, "_launch_desktop_app", lambda runtime: launched.append(runtime.bundle_root))
    def fake_inner(_runtime, args):
        inner["args"] = list(args)
        return 0

    monkeypatch.setattr(packaged_cli, "_run_inner_cli", fake_inner)

    assert packaged_cli.main(["run", "hello", "--start"]) == 0
    assert launched == []
    assert inner["args"] == ["run", "hello", "--start"]


def test_packaged_cli_does_not_intercept_abbreviated_start(tmp_path, monkeypatch):
    from ouroboros import packaged_cli

    root = _make_bundle_root(tmp_path)
    launched = []
    inner = {}

    monkeypatch.setenv("OUROBOROS_PACKAGED_BUNDLE_ROOT", str(root))
    monkeypatch.setattr(packaged_cli, "_bootstrap_runtime", lambda runtime: None)
    monkeypatch.setattr(packaged_cli, "_launch_desktop_app", lambda runtime: launched.append(runtime.bundle_root))
    def fake_inner(_runtime, args):
        inner["args"] = list(args)
        return 0

    monkeypatch.setattr(packaged_cli, "_run_inner_cli", fake_inner)

    assert packaged_cli.main(["run", "--sta", "2+2?"]) == 0
    assert launched == []
    assert inner["args"] == ["run", "--sta", "2+2?"]


def test_packaged_cli_rejects_packaged_server_subcommand(tmp_path, monkeypatch, capsys):
    from ouroboros import packaged_cli

    root = _make_bundle_root(tmp_path)
    monkeypatch.setenv("OUROBOROS_PACKAGED_BUNDLE_ROOT", str(root))

    assert packaged_cli.main(["server"]) == 2
    assert "packaged 'ouroboros server' is not supported" in capsys.readouterr().err


def test_packaged_cli_inner_env_ignores_inherited_repo_and_data(tmp_path, monkeypatch):
    from ouroboros.packaged_cli import CALLER_DIR_ENV, PackagedRuntime, _inner_cli_env

    runtime = PackagedRuntime(
        bundle_root=tmp_path / "bundle",
        embedded_python=tmp_path / "bundle" / "python-standalone" / "bin" / "python3",
        app_root=tmp_path / "home" / "Ouroboros",
        repo_dir=tmp_path / "home" / "Ouroboros" / "repo",
        data_dir=tmp_path / "home" / "Ouroboros" / "data",
        app_version="5.29.0-rc.2",
    )
    monkeypatch.setenv("PYTHONPATH", "/bad")
    monkeypatch.setenv("OUROBOROS_REPO_DIR", "/bad/repo")
    monkeypatch.setenv("OUROBOROS_DATA_DIR", "/bad/data")
    monkeypatch.setenv("OUROBOROS_URL", "http://127.0.0.1:9000")
    monkeypatch.setenv(CALLER_DIR_ENV, "/bad/caller")
    monkeypatch.delenv("PYTHONPYCACHEPREFIX", raising=False)  # no custom prefix: the data root's own

    env = _inner_cli_env(runtime)

    assert env["PYTHONPATH"] == str(runtime.repo_dir)
    assert env["OUROBOROS_REPO_DIR"] == str(runtime.repo_dir)
    assert env["OUROBOROS_DATA_DIR"] == str(runtime.data_dir)
    assert env["OUROBOROS_URL"] == "http://127.0.0.1:9000"
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["PYTHONPYCACHEPREFIX"] == str(runtime.data_dir / "state" / "pycache.noindex")
    assert env[CALLER_DIR_ENV] == os.getcwd()

    def gone():
        raise FileNotFoundError("the folder was removed under the shell")

    monkeypatch.setattr(os, "getcwd", gone)
    assert CALLER_DIR_ENV not in _inner_cli_env(runtime)  # left out, never the inherited one


@contextlib.contextmanager
def _note_door():
    """A loopback server that accepts notes as the main server does: its URL and the notes it was given."""
    posted = []

    class Door(http.server.BaseHTTPRequestHandler):
        def _answer(self, body):
            data = json.dumps(body).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._answer({"status": "ok"})

        def do_POST(self):
            posted.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self._answer({"accepted": True, "row_address": "row:1@t#a", "author": {"kind": "agent"}})

        def log_message(self, *_args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Door)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", posted
    finally:
        server.shutdown()
        server.server_close()
        thread.join(10)


# The packaged command's own process, without a bundle to find or a repository to clone: this checkout stands for the
# managed repository the inner CLI runs in.
_OUTER_COMMAND = """
import pathlib, sys
from ouroboros import packaged_cli as outer
root = pathlib.Path(__file__).parent
runtime = outer.PackagedRuntime(
    bundle_root=root / "bundle", embedded_python=pathlib.Path(sys.executable), app_root=root / "app",
    repo_dir=pathlib.Path(outer.__file__).resolve().parents[1], data_dir=root / "data", app_version="0")
outer.resolve_packaged_runtime, outer._bootstrap_runtime = lambda: runtime, lambda _runtime: None
sys.exit(outer.main())
"""


def test_a_notes_paths_mean_the_folder_the_packaged_command_was_called_from(tmp_path):
    """Both processes run for real: the outer one in the agent's folder, the inner one in the managed repository, as a
    package of our name in the agent's folder must never be the code that runs."""
    from ouroboros.packaged_cli import CALLER_DIR_ENV

    words = "Готово: R&D 100% $HOME\nвторая строка"
    caller, another = tmp_path / "agent folder", tmp_path / "another"
    (caller / "ouroboros").mkdir(parents=True)
    another.mkdir()
    (caller / "ouroboros" / "__init__.py").write_text("raise SystemExit('the agent folder ran')", encoding="utf-8")
    (caller / "note.txt").write_bytes(words.encode("utf-8"))
    outer = tmp_path / "outer.py"
    outer.write_text(_OUTER_COMMAND, encoding="utf-8")
    with _note_door() as (url, posted):
        env = {**os.environ, "PYTHONPATH": str(pathlib.Path(__file__).resolve().parents[1]), "OUROBOROS_URL": url,
               CALLER_DIR_ENV: str(another), "PYTHONDONTWRITEBYTECODE": "1"}
        for workspace, text_file, stdin, room in ((".", "-", words, caller), (str(another), "note.txt", "", another)):
            done = subprocess.run(
                [sys.executable, str(outer), "chat", "send", "--from-agent", "Codex (0a1b2c3d)", "--workspace",
                 workspace, "--text-file", text_file],
                cwd=caller, env=env, input=stdin.encode("utf-8"), capture_output=True, timeout=120, check=False)
            assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
            assert posted[-1]["text"] == words and os.path.samefile(posted[-1]["workspace_path"], room)
        assert len(posted) == 2


def test_a_relative_note_path_is_refused_when_the_app_does_not_say_where_it_was_called(tmp_path, monkeypatch):
    """The outer command changes only with the app, the inner one with every update inside it, so an older outer one
    can hand over no folder; the managed repository the inner one runs in is never the one that was meant."""
    from ouroboros import cli
    from ouroboros.packaged_cli import CALLER_DIR_ENV

    (tmp_path / "note.txt").write_text("words", encoding="utf-8")
    monkeypatch.chdir(tmp_path)  # stands for that repository, where a file of this name exists too
    monkeypatch.setenv("OUROBOROS_PACKAGED_CLI", "1")
    monkeypatch.delenv(CALLER_DIR_ENV, raising=False)
    for read in (lambda: cli._from_caller(".", "--workspace"), lambda: cli._note_text_file("note.txt")):
        with pytest.raises(cli.CLIError, match="absolute path; nothing was sent"):
            read()
    assert cli._from_caller(str(tmp_path), "--workspace") == str(tmp_path)
    assert cli._note_text_file(str(tmp_path / "note.txt")) == "words"
    monkeypatch.delenv("OUROBOROS_PACKAGED_CLI")  # the plain command runs in the caller's folder itself
    monkeypatch.setenv(CALLER_DIR_ENV, str(tmp_path / "elsewhere"))
    assert cli._from_caller(".", "--workspace") == "." and cli._note_text_file("note.txt") == "words"


@pytest.mark.parametrize("root, wrapper, windows", [
    ("Ouroboros.app/Contents/Frameworks", "Ouroboros.app/Contents/Resources/bin/ouroboros", False),
    ("Ouroboros/_internal", "Ouroboros/bin/ouroboros", False),
    ("Ouroboros/_internal", "Ouroboros/bin/ouroboros.cmd", True),
])
def test_the_installed_command_is_the_wrapper_inside_this_app(tmp_path, monkeypatch, root, wrapper, windows):
    """``Install CLI`` is optional, so an ``ouroboros`` on PATH is not promised; the app's own wrapper always is."""
    from ouroboros import packaged_cli

    bundle = _make_bundle_root(tmp_path, tmp_path / root)
    shutil.rmtree(bundle / "bin")
    monkeypatch.setattr(packaged_cli, "IS_WINDOWS", windows)
    monkeypatch.setattr(packaged_cli, "bundled_resource_bases", lambda: [tmp_path / "checkout", bundle])
    monkeypatch.setattr(packaged_cli.sys, "executable", str(tmp_path / "python" / "python3"))
    for name in ("APPIMAGE", "APPDIR"):
        monkeypatch.delenv(name, raising=False)
    assert packaged_cli.installed_command() == []  # no wrapper, no script: nothing is guessed
    (tmp_path / wrapper).parent.mkdir(parents=True)
    (tmp_path / wrapper).write_text("", encoding="utf-8")
    assert packaged_cli.installed_command() == [str(tmp_path / wrapper)]


def test_the_installed_command_of_an_appimage_is_its_file_unless_it_runs_extracted(tmp_path, monkeypatch):
    from ouroboros import packaged_cli

    mount = tmp_path / ".mount_Ourobo"
    bundle = _make_bundle_root(tmp_path, mount / "usr" / "lib" / "ouroboros" / "_internal")
    shutil.rmtree(bundle / "bin")
    wrapper = bundle.parent / "bin" / "ouroboros"
    wrapper.parent.mkdir()
    wrapper.write_text("", encoding="utf-8")
    monkeypatch.setattr(packaged_cli, "IS_WINDOWS", False)
    monkeypatch.setattr(packaged_cli, "bundled_resource_bases", lambda: [bundle])
    monkeypatch.delenv("APPIMAGE_EXTRACT_AND_RUN", raising=False)

    def command(image, appdir, *, mounted):
        with monkeypatch.context() as patch:
            patch.setenv("APPIMAGE", image)
            patch.setenv("APPDIR", str(appdir))
            patch.setattr(os.path, "ismount", lambda path: mounted)
            return packaged_cli.installed_command()

    own, other = "/home/me/Ouroboros.AppImage", "/home/me/Editor.AppImage"
    assert command(own, mount, mounted=True) == [own, "--cli"]  # the wrapper's mount ends with the app, the file stays
    assert command(own, mount, mounted=False) == [str(wrapper)]  # extracted, without FUSE: an ordinary folder
    # Another AppImage app's pair, inherited from its terminal, says nothing about this copy.
    assert command(other, tmp_path / ".mount_Editor", mounted=True) == [str(wrapper)]


@pytest.mark.parametrize("windows, name", [(False, "ouroboros"), (True, "ouroboros.exe")])
def test_a_source_installs_command_is_the_script_beside_its_python(tmp_path, monkeypatch, windows, name):
    from ouroboros import packaged_cli

    monkeypatch.setattr(packaged_cli, "IS_WINDOWS", windows)
    monkeypatch.setattr(packaged_cli, "bundled_resource_bases", lambda: [tmp_path / "checkout"])
    monkeypatch.setattr(packaged_cli.sys, "executable", str(tmp_path / "python3"))
    assert packaged_cli.installed_command() == []
    (tmp_path / name).write_text("", encoding="utf-8")
    assert packaged_cli.installed_command() == [str(tmp_path / name)]


_ENTRY_POLICY_PROBE = """
import json, os, runpy, sys
import ouroboros.launcher_windows_runtime as runtime
import ouroboros.packaged_cli as cli
import ouroboros.packaged_cli_install  # imported unpatched first, as an importer would; a run's dataclass needs it
seen = []
def first_work(*_args, **_kwargs):
    seen.append((sys.dont_write_bytecode, os.environ.get("PYTHONDONTWRITEBYTECODE")))
    raise SystemExit(75)
runtime.refuse_while_setup_changes = cli.resolve_packaged_runtime = first_work
sys.argv = ["install-ouroboros-cli", "--dry-run"]
for module in ("ouroboros.packaged_cli", "ouroboros.packaged_cli_install"):
    sys.dont_write_bytecode = False
    os.environ.pop("PYTHONDONTWRITEBYTECODE", None)
    runpy.run_module(module, run_name=module)  # its code as an import runs it: no first work, no policy
    seen.append((sys.dont_write_bytecode, os.environ.get("PYTHONDONTWRITEBYTECODE")))
    try:
        runpy.run_module(module, run_name="__main__")
    except SystemExit:
        pass
print(json.dumps(seen))
"""


def test_only_the_cli_entries_stop_bytecode_and_an_import_changes_no_policy(tmp_path):
    """WA6: ``python -m ouroboros.packaged_cli`` and ``python -m ouroboros.packaged_cli_install`` stop bytecode
    writes before their first project import (their wrappers set the variable too). Their code run as an import
    (the installer imports the CLI, a worker's first-party walk imports both) leaves the importer's policy and its
    children's environment as they were. Probed in an interpreter of its own: this session keeps its own policy."""
    env = {key: value for key, value in os.environ.items() if key != "PYTHONDONTWRITEBYTECODE"}
    env["PYTHONPYCACHEPREFIX"] = str(tmp_path / "pycache")  # whatever it writes stays out of the source tree
    done = subprocess.run([sys.executable, "-B", "-c", _ENTRY_POLICY_PROBE], env=env, capture_output=True,
                          text=True, timeout=120, cwd=pathlib.Path(__file__).resolve().parents[1])
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.splitlines()[-1]) == [[False, None], [True, "1"]] * 2


def test_installer_plan_chooses_user_local_path_dir(tmp_path, monkeypatch):
    from ouroboros.packaged_cli_install import plan_posix_install

    root = _make_bundle_root(tmp_path)
    home = tmp_path / "home"
    target_dir = home / ".local" / "bin"
    target_dir.mkdir(parents=True)
    _set_test_home(monkeypatch, home)
    monkeypatch.setenv("PATH", str(target_dir))

    plan = plan_posix_install(root)

    assert plan.target == target_dir / "ouroboros"
    assert plan.source == root / "bin" / "ouroboros"


def test_installer_plan_ignores_ambient_path_dirs(tmp_path, monkeypatch):
    from ouroboros.packaged_cli_install import plan_posix_install

    root = _make_bundle_root(tmp_path)
    home = tmp_path / "home"
    harness_dir = home / ".kimi-code" / "bin"
    harness_dir.mkdir(parents=True)
    system_dir = tmp_path / "system-bin"
    system_dir.mkdir()
    _set_test_home(monkeypatch, home)
    monkeypatch.setenv("PATH", os.pathsep.join([str(harness_dir), str(system_dir)]))

    plan = plan_posix_install(root)

    assert plan.target == home / ".local" / "bin" / "ouroboros"
    assert plan.obsolete_shims == ()
    assert plan.shadowing_commands == ()


def test_installer_default_migrates_owned_shadowing_shim(tmp_path, monkeypatch, capsys):
    from ouroboros.packaged_cli_install import _print_plan, install_posix, plan_posix_install

    root = _make_bundle_root(tmp_path, root=tmp_path / "new-bundle")
    old_root = _make_bundle_root(tmp_path, root=tmp_path / "old-bundle")
    home = tmp_path / "home"
    harness_dir = home / ".kimi-code" / "bin"
    harness_dir.mkdir(parents=True)
    target_dir = home / ".local" / "bin"
    old_shim = harness_dir / "ouroboros"
    os.chmod(root / "bin" / "ouroboros", 0o755)
    os.chmod(old_root / "bin" / "ouroboros", 0o755)
    os.symlink(old_root / "bin" / "ouroboros", old_shim)
    _set_test_home(monkeypatch, home)
    monkeypatch.setenv("PATH", os.pathsep.join([str(harness_dir), str(target_dir)]))

    plan = plan_posix_install(root)

    assert plan.target == target_dir / "ouroboros"
    assert plan.obsolete_shims == (old_shim,)
    assert plan.shadowing_commands == ()

    _print_plan(plan, dry_run=True)
    assert f"Would remove older Ouroboros CLI shim: {old_shim}" in capsys.readouterr().out

    install_posix(plan)

    assert not old_shim.is_symlink()
    assert plan.target.resolve() == (root / "bin" / "ouroboros").resolve()
    if os.name != "nt":
        assert shutil.which("ouroboros", path=os.environ["PATH"]) == str(plan.target)

    reinstall = plan_posix_install(root)
    assert reinstall.action == "refresh"
    assert reinstall.obsolete_shims == ()
    install_posix(reinstall)


def test_installer_keeps_unowned_shadowing_command(tmp_path, monkeypatch, capsys):
    from ouroboros.packaged_cli_install import _print_plan, install_posix, plan_posix_install

    root = _make_bundle_root(tmp_path)
    home = tmp_path / "home"
    harness_dir = home / ".kimi-code" / "bin"
    harness_dir.mkdir(parents=True)
    target_dir = home / ".local" / "bin"
    earlier_command = harness_dir / "ouroboros"
    earlier_command.write_text("#!/bin/sh\necho foreign\n", encoding="utf-8")
    os.chmod(earlier_command, 0o755)
    _set_test_home(monkeypatch, home)
    monkeypatch.setenv("PATH", os.pathsep.join([str(harness_dir), str(target_dir)]))

    plan = plan_posix_install(root)

    assert plan.obsolete_shims == ()
    assert plan.shadowing_commands == (earlier_command,)

    install_posix(plan)
    _print_plan(plan, dry_run=False)

    captured = capsys.readouterr()
    assert earlier_command.read_text(encoding="utf-8") == "#!/bin/sh\necho foreign\n"
    assert f"earlier PATH command may shadow the installed CLI: {earlier_command}" in captured.err
    assert f"Put {target_dir} before {harness_dir} in PATH" in captured.out


def test_installer_explicit_target_does_not_migrate_owned_shadow(tmp_path, monkeypatch):
    from ouroboros.packaged_cli_install import install_posix, plan_posix_install

    root = _make_bundle_root(tmp_path, root=tmp_path / "new-bundle")
    old_root = _make_bundle_root(tmp_path, root=tmp_path / "old-bundle")
    home = tmp_path / "home"
    harness_dir = home / ".kimi-code" / "bin"
    harness_dir.mkdir(parents=True)
    explicit_dir = home / "bin"
    old_shim = harness_dir / "ouroboros"
    os.symlink(old_root / "bin" / "ouroboros", old_shim)
    _set_test_home(monkeypatch, home)
    monkeypatch.setenv("PATH", os.pathsep.join([str(harness_dir), str(explicit_dir)]))

    plan = plan_posix_install(root, target_dir=explicit_dir)

    assert plan.obsolete_shims == ()
    assert plan.shadowing_commands == (old_shim,)

    install_posix(plan)

    assert old_shim.is_symlink()
    assert plan.target.resolve() == (root / "bin" / "ouroboros").resolve()


def test_installer_removes_old_shim_only_after_new_install_succeeds(tmp_path, monkeypatch):
    from ouroboros import packaged_cli_install
    from ouroboros.packaged_cli_install import install_posix, plan_posix_install

    root = _make_bundle_root(tmp_path, root=tmp_path / "new-bundle")
    old_root = _make_bundle_root(tmp_path, root=tmp_path / "old-bundle")
    home = tmp_path / "home"
    harness_dir = home / ".kimi-code" / "bin"
    harness_dir.mkdir(parents=True)
    target_dir = home / ".local" / "bin"
    old_shim = harness_dir / "ouroboros"
    os.symlink(old_root / "bin" / "ouroboros", old_shim)
    _set_test_home(monkeypatch, home)
    monkeypatch.setenv("PATH", os.pathsep.join([str(harness_dir), str(target_dir)]))
    plan = plan_posix_install(root)

    def fail_install(_source, _target):
        raise OSError("simulated install failure")

    monkeypatch.setattr(packaged_cli_install.os, "symlink", fail_install)

    with pytest.raises(OSError, match="simulated install failure"):
        install_posix(plan)

    assert old_shim.is_symlink()


def test_posix_path_hint_prepends_target(tmp_path, monkeypatch):
    from ouroboros.packaged_cli_install import _posix_path_hint

    target_dir = tmp_path / "home" / ".local" / "bin"
    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("SHELL", "/bin/zsh")

    assert _posix_path_hint(target_dir) == (
        f'Add this to ~/.zprofile if needed: export PATH="{target_dir}:$PATH"'
    )


def test_installer_plan_accepts_expected_wrapper_in_sibling_resources_dir(tmp_path, monkeypatch):
    from ouroboros.packaged_cli_install import plan_posix_install

    contents = tmp_path / "Ouroboros.app" / "Contents"
    root = _make_bundle_root(tmp_path, root=contents / "Frameworks")
    (root / "bin" / "ouroboros").unlink()
    resources_bin = contents / "Resources" / "bin"
    resources_bin.mkdir(parents=True)
    wrapper = resources_bin / "ouroboros"
    wrapper.write_text("#!/bin/sh\n", encoding="utf-8")
    target_dir = tmp_path / "target-bin"
    target_dir.mkdir()
    monkeypatch.setenv("OUROBOROS_PACKAGED_CLI_WRAPPER", str(wrapper))

    plan = plan_posix_install(root, target_dir=target_dir)

    assert plan.source == wrapper
    assert plan.target == target_dir / "ouroboros"


def test_installer_rejects_wrapper_source_outside_bundle(tmp_path, monkeypatch):
    from ouroboros.packaged_cli import PackagedCLIError
    from ouroboros.packaged_cli_install import plan_posix_install

    root = _make_bundle_root(tmp_path)
    outside = tmp_path / "other" / "bin" / "ouroboros"
    outside.parent.mkdir(parents=True)
    outside.write_text("#!/bin/sh\n", encoding="utf-8")
    target_dir = tmp_path / "target-bin"
    target_dir.mkdir()
    monkeypatch.setenv("OUROBOROS_PACKAGED_CLI_WRAPPER", str(outside))

    with pytest.raises(PackagedCLIError, match="outside this bundle"):
        plan_posix_install(root, target_dir=target_dir)


def test_installer_refuses_unrelated_existing_command(tmp_path):
    from ouroboros.packaged_cli import PackagedCLIError
    from ouroboros.packaged_cli_install import plan_posix_install

    root = _make_bundle_root(tmp_path)
    target_dir = tmp_path / "bin"
    target_dir.mkdir()
    (target_dir / "ouroboros").write_text("#!/bin/sh\necho nope\n", encoding="utf-8")

    with pytest.raises(PackagedCLIError, match="refusing to overwrite existing non-Ouroboros command"):
        plan_posix_install(root, target_dir=target_dir)



@pytest.mark.skipif(os.name == "nt", reason="POSIX symlink install")
def test_installer_replaces_its_own_dead_link_and_still_refuses_a_live_other_copy(tmp_path):
    """After the app moved, the earlier command is a dead link: running Install CLI again replaces it."""
    from ouroboros.packaged_cli import PackagedCLIError
    from ouroboros.packaged_cli_install import install_posix, plan_posix_install

    root = _make_bundle_root(tmp_path)
    target_dir = tmp_path / "bin"
    target_dir.mkdir()
    (target_dir / "ouroboros").symlink_to(tmp_path / "Desktop" / "Ouroboros.app" / "Contents" / "Resources" / "bin" / "ouroboros")
    plan = plan_posix_install(root, target_dir=target_dir)
    assert plan.action == "replace", "the old installer refused its own dead link without --force"
    install_posix(plan)
    assert (target_dir / "ouroboros").resolve() == (root / "bin" / "ouroboros").resolve()
    other = _make_bundle_root(tmp_path, tmp_path / "Other")
    (target_dir / "ouroboros").unlink()
    (target_dir / "ouroboros").symlink_to(other / "bin" / "ouroboros")
    with pytest.raises(PackagedCLIError, match="refusing to overwrite"):
        plan_posix_install(root, target_dir=target_dir)
    assert plan_posix_install(root, target_dir=target_dir, force=True).action == "replace"
    (target_dir / "ouroboros").unlink()
    (target_dir / "ouroboros").symlink_to(tmp_path / "temporarily-offline" / "owner-command")  # someone else's
    with pytest.raises(PackagedCLIError, match="refusing to overwrite"):
        plan_posix_install(root, target_dir=target_dir)
    assert plan_posix_install(root, target_dir=target_dir, force=True).action == "replace"


def test_installer_replaces_its_own_cmd_whose_app_is_gone(tmp_path):
    from ouroboros.packaged_cli import PackagedCLIError
    from ouroboros.packaged_cli_install import _windows_shim_text, plan_windows_install

    root = _make_bundle_root(tmp_path)
    (root / "bin" / "ouroboros.cmd").write_text("@echo off\r\n", encoding="utf-8")
    target_dir = tmp_path / "bin"
    target_dir.mkdir()
    shim = target_dir / "ouroboros.cmd"
    shim.write_text(_windows_shim_text(tmp_path / "Old" / "bin" / "ouroboros.cmd"), encoding="utf-8")
    assert plan_windows_install(root, target_dir=target_dir).action == "replace"
    live = _make_bundle_root(tmp_path, tmp_path / "Live")
    (live / "bin" / "ouroboros.cmd").write_text("@echo off\r\n", encoding="utf-8")
    shim.write_text(_windows_shim_text(live / "bin" / "ouroboros.cmd"), encoding="utf-8")
    with pytest.raises(PackagedCLIError, match="refusing to overwrite"):
        plan_windows_install(root, target_dir=target_dir)
    shim.write_text('@echo off\r\ncall "C:\\gone\\tool.cmd" %*\r\n', encoding="utf-8")  # someone else's, unmarked
    with pytest.raises(PackagedCLIError, match="refusing to overwrite"):
        plan_windows_install(root, target_dir=target_dir)


def test_windows_install_cmd_expands_to_the_shipped_sibling_wrapper(tmp_path, monkeypatch):
    """The install cmd records ``OUROBOROS_PACKAGED_CLI_WRAPPER=%~dp0ouroboros.cmd``:
    both wrappers ship beside each other in ``bin\\`` (build_windows.ps1) while the
    cmd's ROOT resolves into ``_internal``, so the pin must expand from the
    installer's own folder to the sibling the bundle accepts. The stale ``%ROOT%\\bin``
    pin named a file the shipped layout never carries, so the default discovery
    alone cannot install it."""
    import re

    from ouroboros.packaged_cli import PackagedCLIError
    from ouroboros.packaged_cli_install import _is_expected_wrapper_source, plan_windows_install

    app = tmp_path / "Ouroboros"
    root = _make_bundle_root(tmp_path, root=app / "_internal")  # the ROOT the cmd resolves
    bin_dir = app / "bin"  # where build_windows.ps1 ships both wrappers
    bin_dir.mkdir()
    (bin_dir / "install-ouroboros-cli.cmd").write_text("@echo off\r\n", encoding="utf-8")
    wrapper = bin_dir / "ouroboros.cmd"
    wrapper.write_text("@echo off\r\n", encoding="utf-8")

    cmd = pathlib.Path("packaging/cli/install-ouroboros-cli.cmd").read_text(encoding="utf-8")
    pin = re.search(r'set "OUROBOROS_PACKAGED_CLI_WRAPPER=(.*?ouroboros\.cmd)"', cmd)
    assert pin, "install cmd lost its OUROBOROS_PACKAGED_CLI_WRAPPER pin"
    recorded = pin.group(1).replace("%~dp0", str(bin_dir) + os.sep)
    assert recorded.lower() == str(wrapper).lower()

    assert _is_expected_wrapper_source(wrapper, root, windows=True)
    monkeypatch.setenv("OUROBOROS_PACKAGED_CLI_WRAPPER", recorded)
    assert plan_windows_install(root).source == wrapper

    monkeypatch.delenv("OUROBOROS_PACKAGED_CLI_WRAPPER", raising=False)
    stale = root / "bin" / "ouroboros.cmd"  # the pre-fix %ROOT%\bin pin
    assert not stale.exists()
    with pytest.raises(PackagedCLIError, match="packaged wrapper is missing"):
        plan_windows_install(root)


def test_installer_under_an_appimage_points_at_its_cli_instead_of_linking_into_the_mount(tmp_path, monkeypatch):
    """Only this app's own AppImage: its runtime exports APPIMAGE/APPDIR to every descendant, so a tar.gz or deb
    install run from another AppImage app's terminal inherits that app's pair and installs as without it."""
    from ouroboros.packaged_cli import PackagedCLIError
    from ouroboros.packaged_cli_install import plan_posix_install

    root = _make_bundle_root(tmp_path)
    (tmp_path / "bin").mkdir()
    monkeypatch.setenv("APPIMAGE", "/home/me/Ouroboros.AppImage")
    monkeypatch.setenv("APPDIR", str(root))  # the bundle lies in this AppImage's mount
    with pytest.raises(PackagedCLIError, match='use "/home/me/Ouroboros.AppImage" --cli'):
        plan_posix_install(root, target_dir=tmp_path / "bin")
    monkeypatch.setenv("APPIMAGE", "/home/me/Editor.AppImage")
    monkeypatch.setenv("APPDIR", str(tmp_path / ".mount_Editor"))  # another app's, inherited from its terminal
    assert plan_posix_install(root, target_dir=tmp_path / "bin").action == "create"
    monkeypatch.delenv("APPIMAGE")
    assert plan_posix_install(root, target_dir=tmp_path / "bin").action == "create"


_MOUNTED_APP = pathlib.Path("/Volumes/Disk/Ouroboros.app/Contents/Resources")


def test_installer_rejects_macos_dmg_or_translocation_paths(tmp_path, monkeypatch):
    """Measured, not guessed from a folder name: a translocated copy is refused (a path-component fact, the same on
    every OS), an ordinary writable disk under /Volumes is accepted (the old rule refused every /Volumes path).
    The read-only mount, the DMG itself, is measured natively: the next test."""
    import types

    from ouroboros.packaged_cli import PackagedCLIError
    from ouroboros.packaged_cli_install import reject_unstable_macos_path

    with pytest.raises(PackagedCLIError, match="refusing to install CLI from a DMG"):
        reject_unstable_macos_path(pathlib.Path("/private/var/AppTranslocation/Ouroboros.app/Contents/Resources"))
    monkeypatch.setattr(os, "statvfs", lambda _path: types.SimpleNamespace(f_flag=0), raising=False)
    reject_unstable_macos_path(_MOUNTED_APP)


@pytest.mark.skipif(not hasattr(os, "ST_RDONLY"),
                    reason="a mount is measured by statvfs' ST_RDONLY, which Windows lacks")
def test_installer_rejects_an_app_on_a_read_only_mount(monkeypatch):
    """The DMG case, on the platforms that can measure it (macOS, Linux)."""
    import types

    from ouroboros.packaged_cli import PackagedCLIError
    from ouroboros.packaged_cli_install import reject_unstable_macos_path

    monkeypatch.setattr(os, "statvfs", lambda _path: types.SimpleNamespace(f_flag=os.ST_RDONLY), raising=False)
    with pytest.raises(PackagedCLIError, match="refusing to install CLI from a DMG"):
        reject_unstable_macos_path(_MOUNTED_APP)


def test_a_platform_that_cannot_measure_a_mount_refuses_none_by_it(monkeypatch):
    """Windows has no ``ST_RDONLY`` (and its installer never asks): an unmeasurable mount gets no label. Every OS runs
    this by taking the constant away."""
    import types

    from ouroboros.packaged_cli_install import reject_unstable_macos_path

    monkeypatch.delattr(os, "ST_RDONLY", raising=False)
    monkeypatch.setattr(os, "statvfs", lambda _path: types.SimpleNamespace(f_flag=1), raising=False)
    reject_unstable_macos_path(_MOUNTED_APP)


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell wrapper test")
def test_posix_wrapper_ignores_poisoned_env_and_finds_internal_root(tmp_path, monkeypatch):
    app = tmp_path / "Ouroboros"
    bin_dir = app / "bin"
    internal = app / "_internal"
    python_dir = internal / "python-standalone" / "bin"
    bin_dir.mkdir(parents=True)
    python_dir.mkdir(parents=True)
    shutil.copyfile(pathlib.Path("packaging/cli/ouroboros"), bin_dir / "ouroboros")
    os.chmod(bin_dir / "ouroboros", 0o755)
    (internal / "repo.bundle").write_text("bundle", encoding="utf-8")
    (internal / "repo_bundle_manifest.json").write_text("{}", encoding="utf-8")
    log = tmp_path / "python.log"
    (python_dir / "python3").write_text(
        "#!/bin/sh\n"
        f"printf '%s\\n' \"$OUROBOROS_PACKAGED_BUNDLE_ROOT\" > {log}\n"
        f"printf '%s\\n' \"$*\" >> {log}\n"
        f"printf '%s\\n' \"$PYTHONDONTWRITEBYTECODE\" >> {log}\n"
        f"printf '%s\\n' \"$PYTHONPYCACHEPREFIX\" >> {log}\n",
        encoding="utf-8",
    )
    os.chmod(python_dir / "python3", 0o755)
    poisoned = tmp_path / "poison"
    (poisoned / "python-standalone" / "bin").mkdir(parents=True)
    (poisoned / "repo.bundle").write_text("bad", encoding="utf-8")
    (poisoned / "repo_bundle_manifest.json").write_text("{}", encoding="utf-8")
    (poisoned / "python-standalone" / "bin" / "python3").write_text("exit 9\n", encoding="utf-8")
    os.chmod(poisoned / "python-standalone" / "bin" / "python3", 0o755)
    monkeypatch.setenv("OUROBOROS_PACKAGED_BUNDLE_ROOT", str(poisoned))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    subprocess.run([str(bin_dir / "ouroboros"), "status"], cwd=tmp_path, check=True)

    lines = log.read_text(encoding="utf-8").splitlines()
    assert lines[0] == str(internal)
    assert lines[1].startswith("-c ") and lines[1].endswith(" status")
    assert lines[2] == "1"
    assert lines[3] == str(tmp_path / "cache" / "ouroboros" / "pycache.noindex")


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell wrapper test")
def test_posix_wrapper_imports_packaged_cli_from_internal_bundle(tmp_path, monkeypatch):
    # Keep the app separate from the caller's decoy package on case-insensitive disks.
    app = tmp_path / "packaged" / "Ouroboros"
    bin_dir = app / "bin"
    internal = app / "_internal"
    python_dir = internal / "python-standalone" / "bin"
    module_dir = internal / "ouroboros"
    bin_dir.mkdir(parents=True)
    python_dir.mkdir(parents=True)
    module_dir.mkdir(parents=True)
    shutil.copyfile(pathlib.Path("packaging/cli/ouroboros"), bin_dir / "ouroboros")
    os.chmod(bin_dir / "ouroboros", 0o755)
    (internal / "repo.bundle").write_text("bundle", encoding="utf-8")
    (internal / "repo_bundle_manifest.json").write_text("{}", encoding="utf-8")
    os.symlink(sys.executable, python_dir / "python3")
    marker = tmp_path / "marker.txt"
    (module_dir / "__init__.py").write_text("", encoding="utf-8")
    (module_dir / "packaged_cli.py").write_text(
        "import os, pathlib, sys\n"
        "pathlib.Path(os.environ['OUROBOROS_TEST_MARKER']).write_text('\\n'.join([\n"
        "    os.environ.get('PYTHONPATH', ''),\n"
        "    os.environ.get('OUROBOROS_PACKAGED_BUNDLE_ROOT', ''),\n"
        "    repr(sys.argv[1:]),\n"
        "    os.getcwd(),\n"
        "]), encoding='utf-8')\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("OUROBOROS_TEST_MARKER", str(marker))
    decoy = tmp_path / "ouroboros"  # a checkout's package in the caller's folder is never the code that runs
    decoy.mkdir()
    (decoy / "__init__.py").write_text("", encoding="utf-8")
    (decoy / "packaged_cli.py").write_text("raise SystemExit('the caller folder ran')\n", encoding="utf-8")

    subprocess.run([str(bin_dir / "ouroboros"), "status", "two words"], cwd=tmp_path, check=True)

    *lines, called_from = marker.read_text(encoding="utf-8").splitlines()
    assert lines == [str(internal), str(internal), "['status', 'two words']"]
    assert os.path.samefile(called_from, tmp_path)  # the caller's folder, which it then hands to the inner CLI


def test_packaged_cli_install_delegates_windows_path_mutation_to_platform_layer():
    source = pathlib.Path("ouroboros/packaged_cli_install.py").read_text(encoding="utf-8")

    assert "ensure_windows_user_path" in source
    assert "import winreg" not in source
    assert "ctypes.windll" not in source


def test_packaged_cli_install_delegates_macos_path_check_to_platform_layer():
    source = pathlib.Path("ouroboros/packaged_cli_install.py").read_text(encoding="utf-8")

    assert "is_unstable_macos_app_path" in source
    assert 'startswith("/Volumes/")' not in source
    assert '"AppTranslocation" in' not in source


def test_packaged_endpoint_follows_the_configured_roots_and_explicit_url_wins(tmp_path, monkeypatch):
    """The packaged CLI resolves the tuple its desktop app and config resolve (#1239): a relocated
    data root and port file are this deployment's and reach the inner CLI; an explicit URL wins.
    Negative control: the earlier contract ignored both and read the default root's endpoint."""
    from ouroboros import packaged_cli

    home = tmp_path / "home"
    _set_test_home(monkeypatch, home)
    bundle = _make_bundle_root(tmp_path)
    monkeypatch.setattr(packaged_cli, "_find_bundle_root", lambda _: bundle)
    for key in ("OUROBOROS_APP_ROOT", "OUROBOROS_REPO_DIR", "OUROBOROS_SETTINGS_PATH", "OUROBOROS_PID_FILE"):
        monkeypatch.delenv(key, raising=False)
    relocated, data = tmp_path / "relocated-port", tmp_path / "custom-data"
    relocated.write_text("41999")
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    monkeypatch.setenv("OUROBOROS_PORT_FILE", str(relocated))
    monkeypatch.delenv("OUROBOROS_URL", raising=False)
    runtime = packaged_cli.resolve_packaged_runtime()
    assert (runtime.data_dir, runtime.settings_path, runtime.port_file) == (data, data / "settings.json", relocated)
    assert runtime.repo_dir == home / "Ouroboros/repo" and runtime.bundle_root == bundle
    default_port = home / "Ouroboros/data/state/server_port"  # another deployment's endpoint
    default_port.parent.mkdir(parents=True)
    default_port.write_text("41888")
    assert packaged_cli._base_url_from_args([], runtime.port_file) == "http://127.0.0.1:41999"
    inner = packaged_cli._inner_cli_env(runtime)
    assert (inner["OUROBOROS_PORT_FILE"], inner["OUROBOROS_DATA_DIR"], inner["OUROBOROS_SETTINGS_PATH"]) == (
        str(relocated), str(data), str(data / "settings.json"))
    assert packaged_cli._base_url_from_args(["--url", "http://127.0.0.1:41777/"], runtime.port_file) == "http://127.0.0.1:41777"
    monkeypatch.setenv("OUROBOROS_URL", "http://127.0.0.1:41666")
    assert packaged_cli._base_url_from_args([], runtime.port_file) == "http://127.0.0.1:41666"
    monkeypatch.delenv("OUROBOROS_PORT_FILE")
    plain = packaged_cli.resolve_packaged_runtime()
    assert plain.port_file == data / "state/server_port" and "OUROBOROS_PORT_FILE" not in packaged_cli._inner_cli_env(plain)

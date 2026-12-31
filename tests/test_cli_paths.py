from __future__ import annotations

import io
import json
import os
import subprocess
import urllib.error
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ouroboros import cli, cli_attachments, cli_local_http, cli_rooms, launch_roots, packaged_cli, platform_layer, server_process
from ouroboros.git_selection import SELECTED_GIT_ENV
from ouroboros.packaged_cli import CALLER_DIR_ENV


@pytest.mark.parametrize("preselected", [False, True], ids=["source-path", "packaged-selection"])
def test_attach_probe_uses_an_absolute_git_without_rewriting_path(tmp_path, monkeypatch, preselected):
    caller = tmp_path.resolve()
    tools, top, extra = caller / "tools", caller / "checkout", caller / "extra tools"
    nested = top / "subfolder"
    tools.mkdir()
    extra.mkdir()
    nested.mkdir(parents=True)
    executable = tools / ("git.exe" if platform_layer.IS_WINDOWS else "git")
    executable.write_text("inert placeholder", encoding="utf-8")
    executable.chmod(0o755)
    monkeypatch.chdir(caller)
    monkeypatch.setenv("PATH", "tools")
    monkeypatch.delenv(platform_layer.BUNDLE_DIR_ENV, raising=False)
    monkeypatch.setattr(platform_layer, "common_tool_directories", lambda _: [str(extra)])
    monkeypatch.setattr(platform_layer, "_PATH_BOOTSTRAPPED", False)
    monkeypatch.setenv("GIT_DIR", "unrelated")
    monkeypatch.delenv(SELECTED_GIT_ENV, raising=False)
    if preselected:
        monkeypatch.setenv(SELECTED_GIT_ENV, str(executable))
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        assert argv[0] == str(executable)
        assert "GIT_DIR" not in kwargs["env"]
        if argv[1:] == ["--version"]:
            kwargs["stdout"].write(b"git version 2.50.0\n")
            return subprocess.CompletedProcess(argv, 0)
        assert kwargs["cwd"] == str(nested)
        return subprocess.CompletedProcess(argv, 0, os.fsencode(top) + b"\n")

    monkeypatch.setattr(cli_rooms.subprocess, "run", run)
    assert cli_rooms.attach_folder(str(nested)) == str(top)
    expected = [[str(executable), "rev-parse", "--show-toplevel"]]
    if not preselected:
        expected.insert(0, [str(executable), "--version"])
    assert calls == expected
    assert os.environ["PATH"] == "tools"
    assert os.environ.get(SELECTED_GIT_ENV) == (str(executable) if preselected else None)


def test_attach_missing_git_keeps_nearest_worktree_marker(tmp_path, monkeypatch):
    checkout = tmp_path.resolve() / "checkout"
    nested = checkout / "nested"
    nested.mkdir(parents=True)
    (checkout / ".git").write_text("gitdir: not-needed-by-the-fallback\n", encoding="utf-8")
    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv(SELECTED_GIT_ENV, raising=False)
    monkeypatch.delenv(platform_layer.BUNDLE_DIR_ENV, raising=False)
    monkeypatch.setattr(platform_layer, "common_tool_directories", lambda _: [])
    monkeypatch.setattr(platform_layer, "_PATH_BOOTSTRAPPED", False)
    probe = Mock(side_effect=lambda *_a, **_kw: pytest.fail("missing Git must not run a subprocess"))
    monkeypatch.setattr(cli_rooms.subprocess, "run", probe)
    assert cli_rooms.attach_folder(str(nested)) == str(checkout)
    probe.assert_not_called()


@pytest.mark.parametrize("quote", ['"', "'"])
def test_quoted_windows_unc_remains_a_full_share_path(monkeypatch, quote):
    unc = r"\\host\share\my notes\input.txt"
    expected = PureWindowsPath(unc)
    assert expected.is_absolute()
    checked = []

    def path_on_windows(path):
        parsed = PureWindowsPath(path)
        checked.append(parsed)
        return SimpleNamespace(is_file=lambda: parsed == expected)

    monkeypatch.delenv("OUROBOROS_PACKAGED_CLI", raising=False)
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.setattr(cli_attachments, "Path", path_on_windows)
    cli_attachments._attach_path(f"{quote}{unc}{quote}")
    assert checked == [expected]


@pytest.mark.skipif(os.name != "nt", reason="native Windows pathname semantics")
def test_packaged_attach_never_reads_a_path_on_an_unresolved_drive(monkeypatch):
    monkeypatch.setenv("OUROBOROS_PACKAGED_CLI", "1")
    monkeypatch.delenv(CALLER_DIR_ENV, raising=False)
    checked = Mock(return_value=SimpleNamespace(is_file=lambda: True))
    monkeypatch.setattr(cli_attachments, "Path", checked)
    with pytest.raises(cli.CLIError, match="give an absolute path"):
        cli_attachments._attach_path(r"\incoming\letter.txt")
    monkeypatch.setenv(CALLER_DIR_ENV, r"C:\caller")
    with pytest.raises(cli.CLIError, match="give an absolute path"):
        cli_attachments._attach_path(r"D:incoming\letter.txt")
    checked.assert_not_called()
    cli_attachments._attach_path(r"\incoming\letter.txt")
    checked.assert_called_once_with(r"C:\incoming\letter.txt")


@pytest.mark.parametrize("quoted", [False, True])
def test_attach_spaced_path_is_one_file(tmp_path, monkeypatch, quoted):
    monkeypatch.delenv("OUROBOROS_PACKAGED_CLI", raising=False)
    monkeypatch.chdir(tmp_path)
    path = Path("two words.txt")
    path.write_text("fixture", encoding="utf-8")
    assert cli_attachments._attach_path(f'"{path}"' if quoted else str(path)) == path


@pytest.mark.skipif(platform_layer.IS_WINDOWS, reason="POSIX filename quoting convention")
def test_attach_keeps_posix_escaped_quote(tmp_path, monkeypatch):
    monkeypatch.delenv("OUROBOROS_PACKAGED_CLI", raising=False)
    monkeypatch.chdir(tmp_path)
    path = Path('a "quote".txt')
    path.write_text("fixture", encoding="utf-8")
    assert cli_attachments._attach_path(r'"a \"quote\".txt"') == path


@pytest.mark.parametrize("case", [  # route, then each invocation's (uses --start, binds paths to caller)
    ("cold", [(True, True), (True, True), (False, True)]),
    ("cold-fallback-port", [(True, True), (True, True), (False, True)]),
    ("cold-explicit", [(True, True), (True, True), (False, True)]),
    ("cold-env", [(True, True), (False, True)]),
    ("running", [(True, True)]),
    ("plain-running", [(False, True)]),
    ("foreign-running", [(False, False)]),
    ("explicit-foreign", [(True, False), (False, False)]),
    ("cold-unverified", [(True, None), (False, False)]),
    ("cold-unverified-absolute", [(True, False)]),
    pytest.param(("cold-unverified", [(True, None), (False, False)], "rooted-workspace"),
                 marks=pytest.mark.skipif(os.name != "nt", reason="native Windows pathname semantics"),
                 id="windows-cold-unverified-rooted-workspace"),
    pytest.param(("cold-unverified", [(True, None), (False, False)], "rooted-attach"),
                 marks=pytest.mark.skipif(os.name != "nt", reason="native Windows pathname semantics"),
                 id="windows-cold-unverified-rooted-attach"),
    pytest.param(("cold-unverified-absolute", [(True, False)], "absolute"),
                 marks=pytest.mark.skipif(os.name != "nt", reason="native Windows pathname semantics"),
                 id="windows-cold-unverified-drive-and-unc"),
    pytest.param(("cold-explicit", [(True, True), (False, True)], "rooted-both"),
                 marks=pytest.mark.skipif(os.name != "nt", reason="native Windows pathname semantics"),
                 id="windows-cold-localhost-rooted-paths"),
    pytest.param(("cold-explicit", [(True, True), (False, True)], "drive-relative"),
                 marks=pytest.mark.skipif(os.name != "nt", reason="native Windows pathname semantics"),
                 id="windows-cold-localhost-drive-relative"),
    ("cold-ipv6", [(True, None)]),
    ("explicit-remote", [(False, False)]),
    ("packaged", [(True, False)]),
    ("rejected-peer", [(False, True)]),
], ids=lambda case: case[0])
def test_run_task_post_paths_follow_the_actual_connection_branch(tmp_path, monkeypatch, capsys, case):
    from ouroboros import config

    route, invocations, *path_case = case
    caller, managed = tmp_path.resolve() / "independent caller", tmp_path.resolve() / "managed checkout"
    caller.mkdir()
    managed.mkdir()
    (caller / "README.md").write_text("synthetic caller input", encoding="utf-8")
    (managed / "README.md").write_text("not the requested input", encoding="utf-8")
    monkeypatch.chdir(caller)
    monkeypatch.delenv("OUROBOROS_URL", raising=False)
    monkeypatch.delenv("OUROBOROS_PACKAGED_CLI", raising=False)
    monkeypatch.delenv("OUROBOROS_CLIENT_PORT_FILE", raising=False)
    loopback = "http://127.0.0.1:45678"
    fallback = route == "cold-fallback-port"
    serving = "http://127.0.0.1:45679" if fallback else loopback
    data = tmp_path.resolve() / "model-free data"
    monkeypatch.setattr(launch_roots, "data_dir", lambda: data)
    monkeypatch.setattr(launch_roots, "direct_data_dir", lambda *_: data)
    port_file = data / "state" / "server_port"
    port_file.parent.mkdir(parents=True)
    port_file.write_text("45678", encoding="utf-8")
    monkeypatch.setattr(config, "resolve_port_file", lambda: port_file)
    cold = route.startswith("cold")

    def start_source(*_a, **_kw):
        if fallback:
            port_file.write_text("45679", encoding="utf-8")
        return SimpleNamespace(poll=lambda: None)

    spawn = Mock(side_effect=start_source)
    monkeypatch.setattr(cli.subprocess, "Popen", spawn)
    proof = Mock(side_effect=lambda url, root: route != "foreign-running" and url == serving and root == data)
    monkeypatch.setattr(server_process, "serves_data_root", proof)
    posts, health, states = [], [], []
    unbound = route in {"foreign-running", "explicit-foreign", "cold-unverified", "cold-unverified-absolute"}

    def binding(root, service):
        assert (root, service) == (data, "main")
        if unbound or (cold and not spawn.called):
            raise cli.ConnectionCLIError("no live main binding")
        return {"port": 45679 if fallback else 45678, "host": "127.0.0.1"}

    read_binding = Mock(side_effect=binding)
    monkeypatch.setattr(server_process, "read_verified_service_binding", read_binding)

    class CheckedConnection:
        def __init__(self, bound, timeout):
            assert timeout == 30.0
            self.url = f"http://127.0.0.1:{bound['port']}"

        def connect(self):
            if route == "rejected-peer":
                raise cli.ConnectionCLIError("synthetic accepted peer is not this installation")

        def request(self, method, path, body, headers):
            assert (method, path) == ("POST", "/api/tasks")
            assert headers == {"Accept": "application/json", "Content-Type": "application/json"}
            posts.append(("checked", self.url + path, json.loads(body)))

        def getresponse(self):
            return SimpleNamespace(status=200, read=lambda: b'{"task_id":"synthetic"}')

        def close(self):
            pass

    checked = Mock(side_effect=CheckedConnection)
    monkeypatch.setattr(cli_local_http, "_VerifiedLocalHTTPConnection", checked)

    def urlopen(request, **_):
        if isinstance(request, str):
            assert route == "packaged"
            request = cli.urllib.request.Request(request)
        method, path = request.get_method(), request.selector
        if (method, path) == ("GET", "/api/health"):
            health.append(request.full_url)
            if cold and not fallback and not spawn.called:
                raise urllib.error.URLError("synthetic server not yet listening")
            return io.BytesIO(b'{"boot":{"dialogue_ready":true}}')
        if (method, path) == ("GET", "/api/state?view=compact") and route == "packaged":
            states.append(request.full_url)
            return io.BytesIO(b'{"supervisor_ready":true}')
        assert (method, path) == ("POST", "/api/tasks")
        posts.append(("ordinary", request.full_url, json.loads(request.data)))
        return io.BytesIO(b'{"task_id":"synthetic"}')

    for command in (cli, packaged_cli):
        monkeypatch.setattr(command, "open_url", urlopen)
    main = cli.main
    if route == "packaged":
        runtime = packaged_cli.PackagedRuntime(tmp_path / "bundle", tmp_path / "python", tmp_path,
                                              managed, data, "fixture")
        monkeypatch.setattr(packaged_cli, "resolve_packaged_runtime", lambda: runtime)
        monkeypatch.setattr(packaged_cli, "_set_global_bytecode_suppression", lambda _: None)
        monkeypatch.setattr(packaged_cli, "_bootstrap_runtime", lambda _: None)
        monkeypatch.setattr(packaged_cli, "_launch_desktop_app", Mock(side_effect=AssertionError("unexpected launch")))

        def inner(_, args):
            assert "--start" not in args
            with monkeypatch.context() as child:
                child.chdir(managed)
                child.setenv(CALLER_DIR_ENV, str(caller))
                child.setenv("OUROBOROS_PACKAGED_CLI", "1")
                return cli.main(args)

        monkeypatch.setattr(packaged_cli, "_run_inner_cli", inner)
        main = packaged_cli.main
    alias = "http://localhost:45678"
    url = {"explicit-foreign": alias, "cold-explicit": alias, "cold-unverified": loopback,
           "cold-unverified-absolute": alias, "cold-ipv6": "http://[::1]:45678", "rejected-peer": loopback}.get(route)
    request_origin = "https://example.invalid" if route == "explicit-remote" else url or serving
    if route == "cold-env":
        request_origin = alias
    if route in {"explicit-remote", "cold-env"}:
        monkeypatch.setenv("OUROBOROS_URL", request_origin)
    flags = ["--url", url] if url else []
    attached = ["README.md", "~/remote home.txt"] if route == "explicit-remote" else ["README.md"]
    workspace = "."
    input_base = caller
    if route == "cold-unverified-absolute":
        workspace, attached = str(caller), [str(caller / "README.md")]
    if path_case:
        [kind] = path_case
        workspace = r"\caller-project" if kind in ("rooted-workspace", "rooted-both") else str(caller)
        attached = ["/caller-input/README.md" if kind in ("rooted-attach", "rooted-both")
                    else r"\\fixture.invalid\share\README.md"]
        if kind == "drive-relative":
            other = "Z:" if caller.drive.upper() != "Z:" else "Y:"
            input_base = Path(os.path.abspath(other))
            workspace, attached = caller.drive + "project", [other + r"subdir\..\input.txt"]
            monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", caller.drive + "override.json")
            monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", other + "worktrees")
    workspace_args = [] if route == "cold-ipv6" else ["--workspace", workspace]
    argv = [*flags, "run", "--detach", *workspace_args, *(part for path in attached for part in ("--attach", path))]
    for wants_start, expected_caller in invocations:
        start = ["--start"] if wants_start else []
        result = main([*argv, *start, "Do work"])
        if expected_caller is None or route == "rejected-peer":
            assert result == 2 and posts == []
            if expected_caller is None:
                assert "absolute paths" in capsys.readouterr().err
            continue
        assert result == 0
        [(transport, posted_to, task)] = posts
        posts.clear()
        assert transport == ("checked" if expected_caller else "ordinary")
        assert posted_to == (serving if expected_caller else request_origin) + "/api/tasks"
        assert task["workspace_mode"] == "external" and task["memory_mode"] == "forked"
        assert task["workspace_root"] == (str(caller / workspace) if expected_caller else workspace)
        assert task["attachments"] == [{"path": str(input_base / path) if expected_caller else path} for path in attached]

    assert checked.call_count == sum(expected_caller is True for _, expected_caller in invocations)
    if route in {"explicit-remote", "packaged", "cold-ipv6"}:
        read_binding.assert_not_called()
    else:
        assert read_binding.call_count == len(invocations)
    if url or route in {"explicit-remote", "cold-env"}:
        proof.assert_not_called()
    # The packaged wrapper checks before deciding to launch and again in _wait_for_ready.
    wrapper_checks = 2 if route == "packaged" else 0
    assert states == [request_origin + "/api/state?view=compact"] * wrapper_checks
    assert health == ([(url or (alias if route == "cold-env" else loopback)) + "/api/health"] if cold else []) + [request_origin + "/api/health"] * (
        len(invocations) + wrapper_checks)
    if cold:
        spawn.assert_called_once()
        source = Path(cli.__file__).resolve().parents[1]
        assert spawn.call_args.kwargs["cwd"] == source and source != caller
        assert spawn.call_args.kwargs["env"]["PYTHONPATH"] == str(source)
        if path_case == ["drive-relative"]:
            assert spawn.call_args.kwargs["env"]["OUROBOROS_SETTINGS_PATH"] == str(caller / "override.json")
            assert spawn.call_args.kwargs["env"]["OUROBOROS_SUBAGENT_WORKTREE_ROOT"] == str(input_base / "worktrees")
    else:
        spawn.assert_not_called()


class _FinishedRun:
    """A server whose one task is already done: what was sent to it, and the patch and result it answers with."""
    base_url, timeout, patch = "http://127.0.0.1:1", 30.0, b"diff --git a/a b/a\n"

    def __init__(self):
        self.sent = []

    def request(self, method, _path, body=None, **_options):
        if method == "POST":
            self.sent.append(body)
            return {"task_id": "synthetic"}
        return {"status": "completed", "result": "the answer", "artifact_status": "ready",
                "artifacts": [{"kind": "workspace_patch", "name": "workspace.patch"}]}

    def get_bytes(self, _path):
        return self.patch


@pytest.fixture
def folders(tmp_path, monkeypatch):
    """The folder a person runs the command in, and the managed repository the app's inner command runs in, where the
    versions before this one left the files of their runs."""
    caller, managed = tmp_path / "caller", tmp_path / "managed"
    for folder, words in ((caller, "the caller's words"), (managed, "other words")):
        folder.mkdir()
        (folder / "prompt.txt").write_text(words, encoding="utf-8")
    for name in ("result.patch", "result.json"):
        (managed / name).write_text("an older run's", encoding="utf-8")
    server = _FinishedRun()
    monkeypatch.setattr(cli, "_client", lambda *_args, **_options: server)
    monkeypatch.chdir(managed)
    monkeypatch.setenv("OUROBOROS_PACKAGED_CLI", "1")
    monkeypatch.setenv(CALLER_DIR_ENV, str(caller))
    return caller, managed, server


@pytest.mark.parametrize("packaged", [True, False])
def test_the_files_of_a_run_are_those_of_the_folder_it_was_called_from(folders, monkeypatch, capsys, packaged):
    caller, managed, server = folders
    before = {path.name: path.read_bytes() for path in managed.iterdir()}
    if not packaged:
        monkeypatch.delenv("OUROBOROS_PACKAGED_CLI")
        monkeypatch.chdir(caller)
    assert cli.main(["run", "--no-stream", "--prompt-file", "prompt.txt", "--patch-out", "result.patch",
                     "--result-json-out", "result.json"]) == 0
    assert [body["description"] for body in server.sent] == ["the caller's words"]
    assert (caller / "result.patch").read_bytes() == server.patch
    assert json.loads((caller / "result.json").read_text(encoding="utf-8"))["result"] == "the answer"
    assert capsys.readouterr().out.strip() == "the answer"
    assert {path.name: path.read_bytes() for path in managed.iterdir()} == before, "nothing lands in the app's own folder"


def test_a_prompt_file_is_the_one_that_was_named_or_nothing_is_sent(folders, capsys):
    """Only the exact name counts: its neighbour without the leading space holds somebody else's words."""
    caller, _managed, server = folders
    (caller / " prompt.txt").write_text("the words named", encoding="utf-8")
    assert cli.main(["run", "--no-stream", "--prompt-file", " prompt.txt"]) == 0
    assert [body["description"] for body in server.sent] == ["the words named"]
    (caller / "latin.txt").write_bytes("caf\xe9".encode("latin-1"))
    for named in ("latin.txt", "absent.txt"):
        assert cli.main(["run", "--no-stream", "--prompt-file", named]) == 2
        assert f"--prompt-file '{named}' is unreadable" in capsys.readouterr().err and len(server.sent) == 1


@pytest.mark.parametrize("flag", ["--prompt-file", "--patch-out", "--result-json-out"])
def test_an_older_app_that_names_no_folder_is_told_so_before_a_task_exists(folders, monkeypatch, capsys, flag):
    """The outer command changes only with the app, so it may hand over no folder: the task must not run first."""
    caller, managed, server = folders
    monkeypatch.delenv(CALLER_DIR_ENV)
    words = [] if flag == "--prompt-file" else ["do it"]
    assert cli.main(["run", "--no-stream", flag, "prompt.txt", *words]) == 2
    said = capsys.readouterr().err
    assert flag in said and "absolute path; nothing was sent" in said and server.sent == []
    assert cli.main(["run", "--no-stream", flag, str(caller / "prompt.txt"), *words]) == 0
    assert len(server.sent) == 1 and (managed / "prompt.txt").read_text(encoding="utf-8") == "other words"

"""The check of the installed macOS app: where it may run, what it may report, what it takes for proof.

scripts/macos_release_smoke.py decides the first two and scripts/macos_release_checks.py holds the
checks. One hosted Mac runs them for a release (ci.yml, `build`) and a manual run of
desktop-window.yml rehearses them. Here run the parts that need no packaged app.
"""
import contextlib
import json
import os
import re
import shlex
import subprocess
import sys
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from ouroboros import server_control
from ouroboros.contracts.skill_manifest import parse_skill_manifest_text
from ouroboros.settings_defaults import SETTINGS_DEFAULTS
from scripts import macos_release_checks as checks
from scripts import macos_release_smoke as smoke
from scripts.release_proof_macos import APP_CHECKS, app_checks_from_report

REPO = Path(__file__).resolve().parents[1]
COMMIT, TAG = "a" * 40, "v7.15.0"
REQUIRED = [name for names in APP_CHECKS.values() for name in names]
HOSTED = {"GITHUB_ACTIONS": "true", "RUNNER_ENVIRONMENT": "github-hosted", "RUNNER_OS": "macOS"}
VIRTUAL_MAC = smoke.Machine("Darwin", virtual=True)
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="a Mac's paths and Git configuration")


def _workflow(name: str) -> dict:
    return yaml.safe_load((REPO / ".github/workflows" / name).read_text(encoding="utf-8"))


# —— Where it may run ——


@pytest.mark.parametrize(("machine", "environ", "guest", "reason"), [
    (VIRTUAL_MAC, HOSTED, False, ""),
    (VIRTUAL_MAC, {}, True, ""),
    (smoke.Machine("Darwin"), {}, False, "only a GitHub-hosted macOS runner"),
    (smoke.Machine("Darwin"), {}, True, "a physical computer"),
    (VIRTUAL_MAC, {**HOSTED, "RUNNER_ENVIRONMENT": "self-hosted"}, False, "only a GitHub-hosted macOS runner"),
    (VIRTUAL_MAC._replace(installation="/Users/a/Ouroboros/repo/.git"), HOSTED, False, "already has an Ouroboros"),
    (VIRTUAL_MAC._replace(busy_ports=(8765,)), HOSTED, False, "[8765]"),
    (VIRTUAL_MAC._replace(busy_ports=(8767,)), {}, True, "[8767]"),
    (smoke.Machine("Linux"), HOSTED, True, "this is Linux"),
], ids=["hosted", "guest", "somebody's-mac", "somebody's-mac-with-the-flag", "self-hosted", "installed-already",
        "busy-port", "busy-port-in-a-guest", "linux"])
def test_only_a_mac_nobody_lives_on_may_run_the_checks(machine, environ, guest, reason):
    refused = smoke.refusal(machine, environ, isolated_guest=guest)
    assert reason in refused if reason else refused == ""


def test_the_guarded_ports_are_the_ones_an_unconfigured_app_takes():
    assert smoke.APP_PORTS == checks.APP_PORTS == (
        checks.PORT, SETTINGS_DEFAULTS["LOCAL_MODEL_PORT"], SETTINGS_DEFAULTS["OUROBOROS_HOST_SERVICE_PORT"])


def _call(tmp_path: Path) -> list[str]:
    (tmp_path / "Ouroboros.dmg").write_bytes(b"the released image")
    (tmp_path / "report.json").write_text("an older report", encoding="utf-8")
    return ["--app", str(tmp_path / "Ouroboros.app"), "--dmg", str(tmp_path / "Ouroboros.dmg"),
            "--commit", COMMIT, "--tag", TAG, "--output", str(tmp_path / "report.json")]


def test_a_refused_computer_is_left_as_it_was(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(smoke.Machine, "here", classmethod(lambda cls: cls("Darwin")))
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    for effect in ("isolate", "prove_all"):
        monkeypatch.setattr(smoke, effect, lambda *_given: pytest.fail("the checks started on a refused computer"))
    assert smoke.main(_call(tmp_path)) == 2
    assert (tmp_path / "report.json").read_text(encoding="utf-8") == "an older report"
    assert "only a GitHub-hosted macOS runner" in capsys.readouterr().err


@posix_only
def test_the_app_and_the_checks_are_told_nothing_of_the_job(tmp_path):
    """The real isolate(), in a process that holds what a release job may hold."""
    job = dict.fromkeys(("GITHUB_TOKEN", "GITHUB_ENV", "ACTIONS_ID_TOKEN_REQUEST_TOKEN", "OPENAI_API_KEY",
                         "SIGN_IDENTITY", "OUROBOROS_RELEASE_TAG", "PYTHONPATH", "SSH_AUTH_SOCK"), "/job-value")
    script = ("import json, os, sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
              "from scripts import macos_release_smoke as smoke; "
              "print(json.dumps([smoke.isolate(Path(sys.argv[2])), dict(os.environ)]))")
    done = subprocess.run([sys.executable, "-c", script, str(REPO), str(tmp_path)], env={**os.environ, **job},
                          capture_output=True, text=True, check=True, timeout=120)
    app, own = json.loads(done.stdout)
    told = {"HOME", "TMPDIR", "USER", "LOGNAME", "SHELL", "LANG", "PATH"}
    offline = {"PIP_NO_INDEX", "PIP_DISABLE_PIP_VERSION_CHECK", "HTTP_PROXY", "HTTPS_PROXY", "http_proxy",
               "https_proxy", "NO_PROXY", "no_proxy"}
    assert "/job-value" not in done.stdout and set(own) == told and set(app) == told | offline
    assert (own["HOME"], app["HOME"]) == (str(tmp_path / "driver"), str(tmp_path / "home"))
    assert app["PATH"] == "/usr/bin:/bin:/usr/sbin:/sbin" and "127.0.0.1" in app["NO_PROXY"].split(",")


# —— What it may report ——


def test_the_checks_are_exactly_those_a_release_has_to_prove():
    names = list(checks.INSTALLED_APP_CHECKS)
    assert set(names) == set(APP_CHECKS["installedApp"]) and list(APP_CHECKS["taggedCode"]) == ["stop_review_race"]
    # The updated app runs the launcher of another source, so the DMG's own has to meet Panic before that.
    assert names == ["install", "chat", "stop", "skill_install", "panic", "update"]


def test_a_complete_report_is_the_one_the_release_proof_reads(tmp_path):
    report = tmp_path / "report.json"
    smoke.write_report(report, commit=COMMIT, tag=TAG, sha256="b" * 64, passed=REQUIRED)
    assert app_checks_from_report(json.loads(report.read_text(encoding="utf-8")), commit=COMMIT, tag=TAG,
                                  sha256="b" * 64) == {
        scope: dict.fromkeys(names, "passed") for scope, names in APP_CHECKS.items()}
    assert [path.name for path in tmp_path.iterdir()] == ["report.json"]


@pytest.mark.parametrize("passed", [REQUIRED[1:], [*REQUIRED, "another"], [*REQUIRED, REQUIRED[0]], []],
                         ids=["one-lost", "one-unknown", "one-twice", "none"])
def test_an_incomplete_list_never_becomes_a_report(tmp_path, passed):
    with pytest.raises(RuntimeError, match="the release proof asks for"):
        smoke.write_report(tmp_path / "report.json", commit=COMMIT, tag=TAG, sha256="b" * 64, passed=passed)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(("outcome", "code", "reason"), [
    ("whole", 0, ""),
    ("a check failed", 1, "::error::The macOS app is not proved: no reply in the chat within 240 s"),
    ("a check is missing", 1, "the release proof asks for"),
    ("the image changed", 1, "Ouroboros.dmg changed while its app was being checked"),
])
def test_only_a_whole_success_leaves_a_report(tmp_path, monkeypatch, capsys, outcome, code, reason):
    call, root = _call(tmp_path), tmp_path / "root"

    def prove_all(args, folder, environment):
        assert folder == root and environment == {"HOME": "the app's"} and not args.output.exists()
        if outcome == "a check failed":
            raise checks.CheckFailed("no reply in the chat within 240 s")
        if outcome == "the image changed":
            args.dmg.write_bytes(b"another image")
        return REQUIRED[1:] if outcome == "a check is missing" else REQUIRED

    monkeypatch.setattr(smoke.Machine, "here", classmethod(lambda cls: VIRTUAL_MAC))
    monkeypatch.setattr(smoke, "tempfile", SimpleNamespace(mkdtemp=lambda **_where: str(root.mkdir() or root)))
    monkeypatch.setattr(smoke, "isolate", lambda _root: {"HOME": "the app's"})
    monkeypatch.setattr(smoke, "prove_all", prove_all)
    assert smoke.main([*call, "--isolated-guest"]) == code
    assert (tmp_path / "report.json").exists() == (code == 0) and not root.exists()
    assert reason in capsys.readouterr().out


def test_the_first_failure_ends_the_run_and_quits_the_app(tmp_path, monkeypatch):
    seen: list[str] = []

    def fail(*_given):
        raise checks.CheckFailed("no reply in the chat within 240 s")

    app = SimpleNamespace(configure=lambda _model: seen.append("configure"), show_logs=lambda: seen.append("logs"),
                          close=lambda: seen.append("close"))
    monkeypatch.setattr(checks, "TurnModel", contextlib.nullcontext)
    monkeypatch.setattr(checks, "InstalledApp", lambda *_given, **_named: app)
    monkeypatch.setattr(checks, "INSTALLED_APP_CHECKS", {
        "install": lambda *_given: seen.append("install"), "chat": fail, "panic": lambda *_given: seen.append("panic")})
    monkeypatch.setattr(checks, "check_stop_review_race", lambda *_given: seen.append("race"))
    with pytest.raises(checks.CheckFailed):
        smoke.prove_all(SimpleNamespace(app=tmp_path, commit=COMMIT, tag=TAG), tmp_path, {})
    assert seen == ["configure", "install", "logs", "close"]


# —— What it takes for proof ——

LISTING = """\
  100     1 Ss   Fri Dec 25 03:32:02 2026     /tmp/x/Ouroboros.app/Contents/MacOS/Ouroboros --no-ui
  101   100 S    Fri Dec 25 03:32:04 2026     /tmp/x/python3 /tmp/x/home/Ouroboros/repo/server.py
  102   101 Z    Fri Dec 25 03:32:05 2026     (python3)
  103   101 S+   Fri Dec 25 03:32:05 2026     /bin/sleep 123456
  900     1 S    Fri Dec 25 03:00:00 2026     /usr/sbin/another
"""


def test_a_process_is_known_by_its_place_in_the_tree_and_its_birth():
    table = checks.process_table(LISTING)
    tree = checks.tree_below(100, table)
    assert set(table) == {100, 101, 103, 900} and set(tree) == {100, 101, 103}  # a zombie has ended
    assert tree[103] == checks.Process(103, 101, "Fri Dec 25 03:32:05 2026", "/bin/sleep 123456")
    born = "103   101 S+   Fri Dec 25 "
    reused = checks.process_table(LISTING.replace(f"{born}03:32:05", f"{born}04:00:00"))
    assert [process.pid for process in checks.still_alive(tree.values(), reused)] == [100, 101]


def test_a_list_of_processes_that_lost_a_row_is_no_census(monkeypatch):
    nameless = checks.process_table("  104     1 S    Fri Dec 25 03:32:05 2026     \n\n")
    assert nameless == {104: checks.Process(104, 1, "Fri Dec 25 03:32:05 2026", "")}
    with pytest.raises(checks.CheckFailed, match="unreadable row"):
        checks.process_table("  104     1 S    Fri Dec\n")
    monkeypatch.setattr(checks, "subprocess", SimpleNamespace(run=lambda *_given, **_named: SimpleNamespace(stdout="")))
    with pytest.raises(checks.CheckFailed, match="incomplete"):
        checks.read_processes()


def test_the_census_after_panic_finds_every_process_of_the_installation(monkeypatch):
    app = checks.InstalledApp.__new__(checks.InstalledApp)
    app.root, app.launcher, app.seen = Path("no-such-folder"), SimpleNamespace(pid=100), {}
    monkeypatch.setattr(checks, "read_processes", lambda: checks.process_table(LISTING))
    app.tree()
    stranger = "  900     1 S    Fri Dec 25 03:00:00 2026     /usr/sbin/another\n"
    orphan = "  103     1 S    Fri Dec 25 03:32:05 2026     /bin/sleep 123456\n"
    child = "  104   {} S    Fri Dec 25 03:40:00 2026     /bin/cat\n"

    def left(listing: str, marked: list[int] | None, holders: set[int] | None = frozenset()) -> list[str]:
        monkeypatch.setattr(checks, "read_processes", lambda: checks.process_table(listing))
        monkeypatch.setattr(checks, "pids_with_env_marker", lambda _scope: marked)
        monkeypatch.setattr(checks, "listeners", lambda *ports: {checks.APP_PORTS: holders}[ports])
        return app.survivors("scope")

    assert left(stranger, []) == []
    assert left(stranger + orphan + child.format(103), []) == ["103 /bin/sleep 123456", "104 /bin/cat"]
    assert left(stranger + child.format(1), []) == ["104 /bin/cat"]  # its parent ended after the last census
    assert left(stranger + orphan.replace("03:32:05", "04:00:00"), []) == []  # the pid of another process now
    assert left(stranger, [900]) == ["900 /usr/sbin/another"]
    assert left(stranger, [], {900}) == ["the listeners [900] on the app's ports (8765, 8766, 8767)"]
    assert left(stranger, None) != [] != left(stranger, [], None)  # unread is not empty
    assert left(stranger + orphan, None)[0] == "103 /bin/sleep 123456"  # and still names what it did see
    app.root = Path("another")
    assert left(stranger, []) == ["900 /usr/sbin/another"]


UNREAD = subprocess.TimeoutExpired("ps", 60)


@pytest.mark.parametrize(("censuses", "left"), [
    ([UNREAD, ["unknown: the system did not say who listens"], []], ""),
    ([["103 /bin/sleep 123456"], UNREAD], "103 /bin/sleep 123456"),
    ([UNREAD], "unknown: Command 'ps' timed out"),
], ids=["slow-then-empty", "left-then-slow", "never-read"])
def test_one_empty_census_is_the_proof_and_a_slow_one_is_neither_proof_nor_failure(monkeypatch, censuses, left):
    app, clock, coming = checks.InstalledApp.__new__(checks.InstalledApp), [0], list(censuses)

    def survivors(_scope):
        clock[0] += 50
        census = coming.pop(0) if len(coming) > 1 else coming[0]
        if census is UNREAD:
            raise census
        return census

    app.survivors = survivors
    monkeypatch.setattr(checks, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=lambda _seconds: None))
    if left:
        with pytest.raises(checks.CheckFailed, match=f"still running after Panic: .*{re.escape(left)}"):
            app.wait_gone("scope")
    else:
        app.wait_gone("scope")


@pytest.mark.parametrize(("code", "server_runs", "refused"), [
    (0, False, ""),
    (None, True, "still runs after"),
    (1, False, "the app exited with 1"),
    (0, True, "its server 101 still runs"),
], ids=["ended", "needs-force", "failed", "left-its-server"])
def test_a_quit_counts_only_when_app_and_server_end_by_themselves(monkeypatch, code, server_runs, refused):
    table, asked = checks.process_table(LISTING), []

    def wait(timeout):
        if code is None:
            raise subprocess.TimeoutExpired("Ouroboros", timeout)
        return code

    app = checks.InstalledApp.__new__(checks.InstalledApp)
    app.launcher = SimpleNamespace(terminate=lambda: asked.append("quit"), wait=wait)  # it cannot be killed
    monkeypatch.setattr(checks, "read_processes", lambda: table if server_runs else {})
    if refused:
        with pytest.raises(checks.CheckFailed, match=refused):
            app.quit(table[101])
    else:
        app.quit(table[101])
    assert asked == ["quit"]


def test_an_app_that_will_not_quit_is_ended_with_no_group_but_its_own(monkeypatch):
    asked, app = [], checks.InstalledApp.__new__(checks.InstalledApp)

    def wait(timeout):
        if len(asked) < 2:
            raise subprocess.TimeoutExpired("Ouroboros", timeout)

    app.launcher = SimpleNamespace(pid=100, poll=lambda: None, wait=wait, terminate=lambda: asked.append("quit"))
    monkeypatch.setattr(checks, "kill_process_group_id", asked.append)
    app.close()
    assert asked == ["quit", 100]


def test_the_servers_own_exit_code_is_read_from_the_launchers_log(tmp_path):
    assert checks.panic_exit_codes(tmp_path) == []
    (tmp_path / "launcher.log.1").write_text("Agent exited with code 42\n", encoding="utf-8")
    (tmp_path / "launcher.log").write_text(
        "Agent exited with code 99\nPanic stop (exit code 99, input panic) — shutting down completely.\n",
        encoding="utf-8")
    assert checks.panic_exit_codes(tmp_path) == [99] == [checks.PANIC_EXIT_CODE]
    source = (REPO / "launcher.py").read_text(encoding="utf-8")
    assert '"Panic stop (exit code %d, input %s)' in source  # the line this reads


def test_the_server_is_the_launchers_own_child_alone_on_the_port(monkeypatch):
    app = checks.InstalledApp.__new__(checks.InstalledApp)
    app.repo, app.launcher, app.seen = Path("/tmp/x/home/Ouroboros/repo"), SimpleNamespace(pid=100), {}
    script = "/tmp/x/home/Ouroboros/repo/server.py"
    table = checks.process_table(LISTING.replace(script, str(app.repo / "server.py")))
    monkeypatch.setattr(checks, "read_processes", lambda: table)
    for holders, server in (({101}, table[101]), ({900}, None), ({101, 900}, None), (set(), None), (None, None)):
        monkeypatch.setattr(checks, "listeners", lambda _port, holders=holders: holders)
        assert app.server() == server
    app.repo = Path("/tmp/x/another/repo")
    monkeypatch.setattr(checks, "listeners", lambda _port: {101})
    assert app.server() is None


@pytest.mark.parametrize(("answer", "exit_code", "found"), [
    ("{own}\n123\n", 1, {123}), ("{own}\n123\n", 0, {123}), ("{own}\n", 1, set()),
    ("", 1, None), ("123\n", 1, None), ("{own}\n", -9, None),
], ids=["held", "all-held", "free", "no-answer", "not-even-itself", "cut-off"])
def test_ports_are_free_only_in_a_whole_answer_that_names_this_process_too(monkeypatch, answer, exit_code, found):
    asked = []

    def run(command, **_options):  # lsof ends with 1 as soon as one of the ports is free
        asked.append([word for word in command if word.startswith("-iTCP:")])
        return SimpleNamespace(returncode=exit_code, stdout=answer.format(own=os.getpid()))

    monkeypatch.setattr(checks, "subprocess", SimpleNamespace(run=run))
    assert checks.listeners(8765, 8767) == found
    [ports] = asked
    assert ports[:2] == ["-iTCP:8765", "-iTCP:8767"] and len(ports) == 3


@pytest.mark.skipif(sys.platform != "darwin", reason="asks macOS itself")
def test_macos_names_a_process_its_port_its_program_and_its_end():
    child = subprocess.Popen(
        [sys.executable, "-c", "import socket, sys; server = socket.create_server(('127.0.0.1', 0)); "
                               "print(server.getsockname()[1], flush=True); sys.stdin.read()"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        port = int(child.stdout.readline())
        tree = checks.tree_below(os.getpid(), checks.read_processes())
        assert child.pid in tree and checks.listeners(port) == {child.pid}
        assert checks.program_of(child.pid) == checks.program_of(os.getpid()) and checks.program_of(child.pid).is_file()
    finally:
        child.communicate(timeout=30)  # its input ends, and so does the child
    assert checks.still_alive([tree[child.pid]], checks.read_processes()) == [] and checks.listeners(port) == set()


def test_waiting_ends_with_the_app_or_with_the_time():
    app = checks.InstalledApp.__new__(checks.InstalledApp)
    app.launcher = SimpleNamespace(poll=lambda: 3, returncode=3)
    with pytest.raises(checks.CheckFailed, match="the app exited with 3; expected reply in the chat"):
        app.wait_for("reply in the chat", lambda: "", 60)
    app.launcher = SimpleNamespace(poll=lambda: None, returncode=None)
    with pytest.raises(checks.CheckFailed, match="no reply in the chat within 0 s"):
        app.wait_for("reply in the chat", lambda: "", 0)
    assert app.wait_for("reply in the chat", lambda: "here", 0) == "here"


@pytest.mark.parametrize("ended", ["completed", "failed", "cancelled"])
def test_an_answered_turn_counts_only_when_its_task_completed(ended):
    app = checks.InstalledApp.__new__(checks.InstalledApp)
    app.wait_quiet = lambda _task_id: ended
    if ended == "completed":
        assert app.wait_completed("t1") == ended
    else:
        with pytest.raises(checks.CheckFailed, match=f"ended as {ended}"):
            app.wait_completed("t1")


def test_every_press_of_stop_has_an_id_of_its_own():
    asked, app = [], checks.InstalledApp.__new__(checks.InstalledApp)
    app.ask = lambda method, path, body, **_named: asked.append((method, path, body))
    app.press_stop("t1")
    app.press_stop("t1")
    ids = [body.pop("stop_action_id") for _method, _path, body in asked]
    assert asked == [("POST", "/api/tasks/t1/cancel", {"cascade": True})] * 2
    assert len(set(ids)) == 2 and all(name.startswith("stop-") for name in ids)


@pytest.mark.parametrize(("frames", "took", "accepted"), [
    ([], 2, False),
    ([{"type": "chat"}, {"type": "panic_accepted"}], 0, False),
    ([{"type": "chat"}, {"type": "panic_accepted", "persisted": True}], 1.9, True),
    ([{"type": "panic_accepted", "persisted": True}], 2.1, False),
    ([{"type": "panic_accepted"}, {"type": "panic_accepted", "persisted": True}], 0, False),
], ids=["no-answer", "not-saved", "saved", "too-late", "saved-in-a-second-answer"])
def test_panic_is_sent_once_and_its_first_answer_counts_as_long_as_the_page_waits(monkeypatch, frames, took, accepted):
    sent, now, chat = [], [0], checks.Chat()

    class Socket(list):  # the frames that come back
        def send(self, text):
            sent.append(json.loads(text))
            now[0] += took  # so much of the page's time is gone before an answer is there
            chat._read()

    chat._socket = Socket(map(json.dumps, frames))
    monkeypatch.setattr(checks, "time", SimpleNamespace(monotonic=lambda: now[0]))
    assert chat.press_panic() is accepted
    assert sent == [{"type": "command", "cmd": "/panic", "client_surface": {"channel": "web"}}]
    assert server_control.PANIC_ACK_BOUND_SEC < checks.PANIC_ANSWER  # the server answers by then or never


@pytest.mark.parametrize(("fault", "refused", "happened"), [
    ("", "", ["press", "end", "gone", "start"]),
    ("launcher", "not the app's executable", []),
    ("commit", "the installed app runs", []),
    ("answer", "not told within 2 s", ["press", "end"]),
    ("start", "no server ready for work", ["press", "end", "gone", "start"]),
    ("chat", "Panic lost messages of the chat: .*the word", ["press", "end", "gone", "start"]),
], ids=["whole", "another-launcher", "another-commit", "late-answer", "no-next-start", "lost-chat"])
def test_panic_has_to_reach_the_dmgs_own_launcher_and_answers_for_the_next_start(
        tmp_path, monkeypatch, fault, refused, happened):
    seen, app = [], checks.InstalledApp.__new__(checks.InstalledApp)
    server, own = checks.process_table(LISTING)[101], Path("Ouroboros.app/Contents/MacOS/Ouroboros")
    said = [{"role": "user", "text": "say it"}, {"role": "assistant", "text": "the word"}]
    for name, text in (("logs/launcher.log", "Panic stop (exit code 99, input panic)"),
                       ("state/panic_stop.flag", "panic")):
        (tmp_path / name).parent.mkdir()
        (tmp_path / name).write_text(text, encoding="utf-8")

    def wait_ready():
        checks.require(fault != "start", "no server ready for work within 480 s")
        return server

    for name, stand_in in {
        "data": tmp_path, "commit": COMMIT, "manifest": {"app_version": "7.15.0"}, "executable": own,
        "launcher": SimpleNamespace(pid=100, wait=lambda timeout: seen.append("end") or 0),
        "running": lambda: {"version": "7.15.0", "commit": COMMIT, "head": "c" * 40 if fault == "commit" else COMMIT},
        "server": lambda: server, "tree": dict, "wait_ready": wait_ready,
        "wait_gone": lambda _scope: seen.append("gone"), "start": lambda: seen.append("start"),
        "history": lambda: said[:1] if fault == "chat" and "start" in seen else said,
    }.items():
        setattr(app, name, stand_in)
    page = SimpleNamespace(press_panic=lambda: seen.append("press") or fault != "answer")
    for name, stand_in in {
        "Chat": lambda: contextlib.nullcontext(page),
        "start_long_command": lambda *_given: None,
        "installation_marker": lambda _data, create: "scope",
        "pids_with_env_marker": lambda _scope: [101],
        "program_of": lambda _pid: own.with_name("ouroboros-shell") if fault == "launcher" else own,
    }.items():
        monkeypatch.setattr(checks, name, stand_in)
    if refused:
        with pytest.raises(checks.CheckFailed, match=refused):
            checks.check_panic(app, None)
    else:
        assert checks.check_panic(app, None)["launcher"] == 100
    assert seen == happened


def _ask(model: checks.TurnModel, words: str, *tools: str) -> str:
    """One request as the app sends it; the called tool's name or the answer."""
    body = {"model": "mock-model", "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": words}],
            "tools": [{"type": "function", "function": {"name": name}} for name in tools]}
    request = urllib.request.Request(f"{model.base_url}/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=60) as answer:
        message = json.load(answer)["choices"][0]["message"]
    return message["tool_calls"][0]["function"]["name"] if message.get("tool_calls") else message["content"]


def test_a_scripted_answer_comes_only_out_of_its_own_turn():
    with checks.TurnModel() as model:
        marker, turn = model.expect({"tool": "seal"}, lambda body: {"final": f"{len(body['messages'])} messages"})
        assert _ask(model, f"{marker}: please") == _ask(model, "please", "seal") == checks.NOT_ASKED
        assert [_ask(model, f"{marker}: please", "seal") for _ in range(3)] == ["seal", "2 messages", "2 messages"]
    assert turn.rounds == 3


@pytest.mark.parametrize(("goes_on", "refused"), [
    ("", ""),
    ("command", "no end of the stopped turn's process and command"),
    ("turn", "the stopped turn went on"),
], ids=["over", "command-left", "asked-its-model-again"])
def test_stop_counts_only_when_the_command_and_the_turn_are_over(monkeypatch, goes_on, refused):
    table, turn, answers = checks.process_table(LISTING), SimpleNamespace(rounds=1), [404, 200]
    app = checks.InstalledApp.__new__(checks.InstalledApp)
    app.data, app.launcher = Path("no-such-folder"), SimpleNamespace(poll=lambda: None, returncode=None)
    app.state = lambda: {"active_chat_activities": [
        {"activity_id": "t1", "client_message_id": "mine", "phase": "working"}]}
    app.tree = lambda: table
    app.press_stop = lambda _task_id: {"status": answers.pop(), "body": {"ok": True}}
    app.wait_quiet = lambda _task_id: "cancelled"
    app.history = lambda: [{"system_type": "cancel_receipt", "task_id": "t1"}]

    def wait_until(probe, _seconds):  # the turn shows itself only while somebody waits for it
        turn.rounds += goes_on == "turn"
        return probe()

    for name, stand_in in {
        "Chat": lambda: contextlib.nullcontext(SimpleNamespace(heard=lambda _words: "")),
        "start_long_command": lambda *_given: (turn, "mine", table[103]),
        "ArtifactOracle": lambda _data: None,
        "conversation_turn_row": lambda *_given: {"carrier_pid": 101},
        "read_processes": lambda: {103: table[103]} if goes_on == "command" else {},
        "wait_until": wait_until,
        "SETTLE": 0,
    }.items():
        monkeypatch.setattr(checks, name, stand_in)
    if refused:
        with pytest.raises(checks.CheckFailed, match=refused):
            checks.check_stop(app, None)
    else:
        assert checks.check_stop(app, None) == {"task": "t1", "ended": "cancelled", "process": 101, "command": 103}


def test_the_page_is_asked_for_with_every_script_and_style_it_names():
    page, asked = (REPO / "web/index.html").read_text(encoding="utf-8"), []
    app = checks.InstalledApp.__new__(checks.InstalledApp)
    app.file = lambda path, kind: asked.append((path, kind)) or page
    named = re.findall(r'"(/static/[^"]+\.(?:js|css))"', page)
    assert checks.open_page(app) == len(named) and "/static/app.js" in named
    kinds = {".js": "text/javascript", ".css": "text/css"}
    assert asked[0] == ("/", "text/html")
    assert sorted(asked[1:]) == sorted((path, kinds[Path(path).suffix]) for path in named)


@pytest.mark.parametrize("status", ["succeeded", "failed"])
def test_an_installation_without_a_job_id_is_followed_to_its_end(tmp_path, monkeypatch, status):
    """The app leaves the id empty when its queue has not taken the job within ten seconds."""
    done = status == "succeeded"
    answers = {
        "/api/skill-sources": {"source": {"id": "s1"}},
        "/api/skill-catalog": {"items": [{"id": f"s1/{checks.SKILL}", "source_key": "key", "digest": "digest"}]},
        "/api/skill-catalog/install": {"ok": True, "job_id": "", "basis": "trusted"},
        "/api/skills/lifecycle-queue": {"events": [{"kind": "install", "target": checks.SKILL, "status": status}]},
        "/api/extensions": {"skills": [{"name": checks.SKILL, "enabled": done, "live_loaded": done}]},
    }
    app = checks.InstalledApp.__new__(checks.InstalledApp)
    app.root, app.launcher = tmp_path, SimpleNamespace(poll=lambda: None)
    app.ask = lambda _method, path, *_body, **_named: {"status": 200, "body": answers[path]}
    monkeypatch.setattr(checks, "git", lambda *_command: "")
    if done:
        checks.install_skill(app)
    else:
        with pytest.raises(checks.CheckFailed, match="the installation ended as"):
            checks.install_skill(app)


def test_a_reply_counts_only_beside_the_message_it_answers():
    rows = [{"role": "user", "client_message_id": "mine", "text": "say it"},
            {"role": "assistant", "task_id": "", "text": "still working", "is_progress": True},
            {"role": "assistant", "task_id": "t1", "text": "the word"}, {"role": "system", "text": "restarted"}]
    assert checks.exchange(rows, "mine", "the word") == "t1"
    assert checks.exchange(rows, "another", "the word") == checks.exchange(rows, "mine", "other words") == ""
    assert checks.conversation(rows) == {("user", "say it"), ("assistant", "the word")}


def test_the_fixed_skill_is_an_extension_that_computes_the_seal():
    manifest = parse_skill_manifest_text(checks.SKILL_FILES["SKILL.md"])
    assert (manifest.name, manifest.type, manifest.entry, list(manifest.permissions)) == (
        checks.SKILL, "extension", "plugin.py", ["tool"])
    plugin, tools = {}, {}
    exec(compile(checks.SKILL_FILES["plugin.py"], "plugin.py", "exec"), plugin)
    plugin["register"](SimpleNamespace(register_tool=lambda name, handler, **_words: tools.update({name: handler})))
    assert tools["seal"](None, message="a message") == f"seal={checks.seal_of('a message')} pid={os.getpid()}"


@posix_only
def test_the_official_address_leads_to_the_local_update_and_no_other_address_works(tmp_path, monkeypatch):
    installed, official = tmp_path / "installed", "https://github.com/razzant/ouroboros"
    checks.git(tmp_path, "init", "--quiet", "--initial-branch=ouroboros", str(installed))
    for name, text in {"VERSION": "7.15.0-rc.1\n", "launcher.py": "main()\n"}.items():
        (installed / name).write_text(text, encoding="utf-8")
    checks.git(installed, "add", "--all")
    checks.git(installed, "commit", "--quiet", "--message", "Installed")
    base = checks.git(installed, "rev-parse", "HEAD")
    app = checks.InstalledApp.__new__(checks.InstalledApp)
    app.home, app.data, app.feed = tmp_path / "home", tmp_path / "home/Ouroboros/data", tmp_path / "feed"
    app.manifest = {"managed_remote_url": f"{official}.git"}
    app.configure(SimpleNamespace(base_url="http://127.0.0.1:1/v1"))
    settings = json.loads((app.data / "settings.json").read_text(encoding="utf-8"))
    assert [row["kind"] for row in json.loads(settings["OUROBOROS_SKILL_SOURCES"])] == ["builtin"]

    version = checks.next_release("7.15.0-rc.1")
    target = checks.publish_update(installed, "ouroboros", app.feed, version)
    assert version == "7.15.1" and checks.git(app.feed, "rev-parse", "HEAD^") == base
    assert checks.git(app.feed, "diff", "--name-only", "HEAD^").split() == ["VERSION", "launcher.py"]
    assert checks.git(installed, "rev-parse", "HEAD") == base
    monkeypatch.setenv("HOME", str(app.home))  # from here on Git reads what the app's Git reads
    for name in ("GIT_CONFIG_GLOBAL", "XDG_CONFIG_HOME"):
        monkeypatch.delenv(name, raising=False)
    for address in (official, f"{official}.git"):
        refs = {ref: commit for commit, ref in (
            line.split("\t") for line in checks.git(tmp_path, "ls-remote", address).splitlines())}
        assert {refs[name] for name in ("refs/heads/main", "refs/heads/ouroboros-stable", "refs/heads/ouroboros",
                                        "refs/tags/v7.15.1^{}")} == {target}
    with pytest.raises(checks.CheckFailed, match="not allowed"):
        checks.git(tmp_path, "ls-remote", "https://127.0.0.1:9/another.git")


# The tests of #5881, written out here: read from the script under test, a wrong name would agree with itself.
RACE = ("tests/test_review_explicit_continuation.py::"
        "test_mixed_wave_checks_the_original_live_start_as_well_as_the_selected_successor")
STOP_RACES = [f"{RACE}[identity-less-stop-during-git]", f"{RACE}[identity-less-stop-under-launch-contention]",
              f"{RACE}[identity-less-stop-during-second-git]"]


@pytest.mark.parametrize(("third", "exit_code", "head", "changed", "refused"), [
    ("<testcase name='{name}'/>", 0, COMMIT, "", ""),
    ("<testcase name='{name}'><skipped/></testcase>", 0, COMMIT, "", "not all three passed"),
    ("<testcase name='{name}'/><testcase name='{name}'><error/></testcase>", 0, COMMIT, "", "not all three passed"),
    ("", 0, COMMIT, "", "not all three passed"),
    ("<testcase name='{name}'><failure/></testcase>", 1, COMMIT, "", "pytest exited with 1"),
    ("<testcase name='{name}'/>", 0, "c" * 40, "", "the checkout is not at"),
    ("<testcase name='{name}'/>", 0, COMMIT, " M supervisor/queue.py", "differs from the release commit"),
], ids=["passed", "skipped", "teardown-error", "not-collected", "failed", "another-commit", "changed-code"])
def test_the_stop_race_needs_three_passes_on_the_release_commit(
        tmp_path, monkeypatch, third, exit_code, head, changed, refused):
    def run(command, **_options):
        assert [word for word in command if "::" in word] == STOP_RACES
        names = [race.partition("::")[2] for race in STOP_RACES]
        rows = "".join(f"<testcase name='{name}'/>" for name in names[:2]) + third.format(name=names[2])
        report = next(word.partition("=")[2] for word in command if word.startswith("--junitxml="))
        Path(report).write_text(f"<testsuites><testsuite>{rows}</testsuite></testsuites>", encoding="utf-8")
        return SimpleNamespace(returncode=exit_code)

    monkeypatch.setattr(checks, "git", lambda _folder, command, *_rest: {"rev-parse": head, "status": changed}[command])
    monkeypatch.setattr(checks, "subprocess", SimpleNamespace(run=run))
    if refused:
        with pytest.raises(checks.CheckFailed, match=refused):
            checks.check_stop_review_race(COMMIT, tmp_path)
    else:
        assert checks.check_stop_review_race(COMMIT, tmp_path) == {"passed": 3}


# —— Who calls it ——


def test_the_release_and_the_manual_run_make_the_same_call():
    for workflow, job in (("ci.yml", "build"), ("desktop-window.yml", "installed-macos-app")):
        [script] = [step["run"] for step in _workflow(workflow)["jobs"][job]["steps"]
                    if "macos_release_smoke.py" in step.get("run", "")]
        [line] = [line for line in script.replace("\\\n", " ").splitlines() if "macos_release_smoke.py" in line]
        options = [word for word in shlex.split(line) if word.startswith("--")]
        assert options == ["--app", "--dmg", "--commit", "--tag", "--output"], workflow


def test_the_manual_mac_waits_for_a_request_and_holds_no_secret():
    workflow = _workflow("desktop-window.yml")
    job = workflow["jobs"]["installed-macos-app"]
    asked = workflow[True]["workflow_dispatch"]["inputs"]["installed_macos_app"]  # YAML reads the key `on` as true
    assert job["if"] == "github.event_name == 'workflow_dispatch' && inputs.installed_macos_app"
    assert (asked["type"], asked["default"]) == ("boolean", False)
    assert [name for name, other in workflow["jobs"].items() if "macos" in other["runs-on"]] == ["installed-macos-app"]
    assert workflow["permissions"] == {"contents": "read"} and "permissions" not in job
    assert "secrets." not in json.dumps(job) and job["steps"][0]["with"]["persist-credentials"] is False
    assert [step["env"]["OUROBOROS_SIGN"] for step in job["steps"] if step.get("run") == "bash build.sh"] == ["0"]


def test_a_rehearsal_never_cancels_the_release_tags_own_run():
    group = _workflow("desktop-window.yml")["concurrency"]["group"]
    assert all(f"${{{{ {part} }}}}" in group for part in (
        "github.event_name", "inputs.installed_macos_app || false", "github.sha"))

"""A skill's helper ends with all it started and with nothing it did not start (``extension_companion``).

Real processes of this test alone, in its own folder. A helper is held by its group (its Job on Windows) from start to
measured end, so a child that outlives the root still ends with it; a port only says who listens on it, so a stranger
there lives through every door and is named to the person instead.
"""
from __future__ import annotations

import errno
import functools
import json
import os
import pathlib
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from ouroboros import extension_companion, platform_layer, process_custody
from ouroboros.extension_companion import CompanionDescriptor, CompanionRefused, CompanionSupervisor
from tests._extension_dispatch_harness import _restore_server_pid  # noqa: F401 (autouse fixture)

_NAMES_LISTENERS = sys.platform == "win32" or shutil.which("lsof")  # a slim Linux may have nothing that tells
_OLD_RELEASE = pathlib.Path(__file__).parent / "fixtures" / "nminus1" / "process_rows_e210776aa4a.py"
_LISTENER = ("import signal, socket, sys, time; 'deaf' in sys.argv and signal.signal(signal.SIGTERM, signal.SIG_IGN); "
             "s = socket.socket(); s.bind(('127.0.0.1', int(sys.argv[1]))); s.listen(); "
             "print('listening', flush=True); time.sleep(300)")
# A child that takes the port, ignores TERM and reports itself in ``child``; ``slow`` finishes a second after TERM.
_CHILD = """
import os, pathlib, signal, socket, sys, time
home, port, kind = pathlib.Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
def finish(*_):
    time.sleep(1); (home / "finished").write_text("saved"); os._exit(0)
signal.signal(signal.SIGTERM, finish if kind == "slow" else signal.SIG_IGN)
listener = socket.socket(); listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
listener.bind(("127.0.0.1", port)); listener.listen()
(home / "child.tmp").write_text(str(os.getpid())); (home / "child.tmp").replace(home / "child")
time.sleep(300)
"""
# The root: starts the child, then waits for a file that tells it how to end.
_ROOT = """
import pathlib, subprocess, sys, time
home = pathlib.Path(sys.argv[1])
subprocess.Popen([sys.executable, str(home / "child.py"), *sys.argv[1:4]], stdin=subprocess.DEVNULL,
                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
while not (home / "exit").exists():
    time.sleep(0.05)
code = int((home / "exit").read_text()); (home / "exit").unlink()
raise SystemExit(code)
"""


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _until(read, what: str, timeout: float = 60.0):
    deadline = time.monotonic() + timeout
    while not (value := read()):
        assert time.monotonic() < deadline, what
        time.sleep(0.05)
    return value


def _told(port: int) -> dict:
    """Who listens there by this host's own tool, asked again while a busy machine answers too late."""
    return _until(lambda: platform_layer.port_listeners(port), "nobody was named on the port") if _NAMES_LISTENERS else {}


def _gone(pid: int) -> bool:
    from ouroboros.process_containment import pid_is_zombie

    return platform_layer.pid_provably_gone(pid) or pid_is_zombie(pid)


@pytest.fixture
def helper(tmp_path, monkeypatch):
    """A supervisor over one helper whose root starts one child on the helper's port; every process ends with the test."""
    extension_companion.init_server_process_pid()
    monkeypatch.setattr(extension_companion, "_LINGER_LOOK_SEC", 0.2)
    home = tmp_path / "helper"
    home.mkdir()
    (home / "child.py").write_text(_CHILD, encoding="utf-8")
    (home / "root.py").write_text(_ROOT, encoding="utf-8")
    seen, supervisors = {}, []

    def note(pid):
        seen[pid] = platform_layer.process_start_time(pid)
        return pid

    class Helper:
        port = _free_port()
        path = home

        def supervisor(self, make=CompanionSupervisor):
            supervisors.append(make(tmp_path / "data"))
            return supervisors[-1]

        def next_server(self):
            monkeypatch.setattr(extension_companion, "_GLOBAL_SUPERVISOR", None)
            monkeypatch.setattr(process_custody, "_SESSION_ID", "next-generation")
            return self.supervisor(extension_companion.init_global_supervisor)

        def descriptor(self, kind="deaf", **fields):
            return CompanionDescriptor("skill", "bridge", [sys.executable, str(home / "root.py"), str(home), str(self.port), kind],
                                       home, {}, ports=[self.port], **fields)

        def start(self, supervisor, kind="deaf", **fields):
            """The root's Popen and its child's PID, once the child listens."""
            (home / "child").unlink(missing_ok=True)
            assert supervisor.start(self.descriptor(kind, **fields))
            root = supervisor._runtimes["skill:bridge"].process
            note(root.pid)
            return root, self.child()

        def end_root(self, code):
            (home / "exit.tmp").write_text(str(code), encoding="utf-8")
            (home / "exit.tmp").replace(home / "exit")  # whole at once: the root reads it as soon as it is there

        def child(self):
            return note(int(_until(lambda: (home / "child").exists() and (home / "child").read_text(), "the child never listened")))

    (tmp_path / "data").mkdir()
    yield Helper()
    for supervisor in supervisors:
        supervisor.panic_kill_all()
    platform_layer.end_measured(seen, force=True)  # this test's own processes, each by the birth it was seen with


@pytest.mark.parametrize("door", ["off", "server_end", "forced_exit", "panic_request"])
def test_every_door_ends_the_helpers_own_child_and_leaves_a_stranger_on_its_port(helper, tmp_path, door):
    supervisor = helper.supervisor()
    root, child = helper.start(supervisor)
    declared = _free_port()  # the helper declares it and never opened it: a stranger listens there by now
    supervisor._runtimes["skill:bridge"].descriptor.ports.append(declared)
    stranger = subprocess.Popen([sys.executable, "-c", _LISTENER, str(declared)], stdout=subprocess.PIPE, text=True)
    try:
        assert stranger.stdout.readline().strip() == "listening"
        started = time.monotonic()
        if door == "off":
            supervisor.stop("skill", "bridge", timeout_sec=2)
        elif door == "server_end":
            supervisor.stop_all(timeout_sec=2)
        elif door == "forced_exit":
            supervisor.panic_kill_all()
        else:
            [receipt] = supervisor.panic_kill_all(request_only=True)
            assert receipt["requested"] and time.monotonic() - started < 2, "Panic asks and waits for nothing"
        _until(lambda: _gone(root.pid) and _gone(child), "the helper or its child outlived its stop")
        if door in ("off", "server_end"):
            assert supervisor.snapshot() == {}
        assert stranger.poll() is None
        with socket.create_connection(("127.0.0.1", declared), timeout=5):
            pass
    finally:
        stranger.kill()
        stranger.wait(timeout=10)
        stranger.stdout.close()


@pytest.mark.parametrize("door", ["server_end", "forced_exit", "panic_request"])
def test_a_helper_being_stopped_stays_in_sight_of_every_other_door(helper, door):
    """The root ends at the first request and its child ignores it. For the rest of that grace a closing server, its
    forced exit and Panic used to find nothing there, and the child outlived them all."""
    if sys.platform == "win32":
        pytest.skip("a Windows Job ends at the first request")
    supervisor = helper.supervisor()
    _root, child = helper.start(supervisor)
    runtime = supervisor._runtimes["skill:bridge"]
    stop = threading.Thread(target=supervisor.stop, args=("skill", "bridge", 90), daemon=True)
    stop.start()
    _until(lambda: runtime.exited, "the root never ended")
    assert not _gone(child)
    if door == "server_end":
        supervisor.stop_all(timeout_sec=1)
        assert _gone(child), "the server's end did not wait for it"
    elif door == "forced_exit":
        supervisor.panic_kill_all()
    else:  # a handle the stop is reading this very moment refuses a request that waits for nothing: Panic asks twice
        _until(lambda: all(row["requested"] for row in supervisor.panic_kill_all(request_only=True)), "Panic was refused")
    stop.join(60)
    assert not stop.is_alive() and _gone(child) and supervisor.snapshot() == {}


def test_the_servers_end_gives_every_helper_its_grace_at_once(helper, tmp_path):
    """Two helpers whose children ignore TERM take the whole grace each: one after the other they would outlast the
    launcher's own bound for the server's end."""
    supervisor = helper.supervisor()
    roots = [helper.start(supervisor)]
    second = helper.descriptor()
    second.name, second.ports, helper.port = "second", [], _free_port()
    second.command[3] = str(helper.port)
    (helper.path / "child").unlink()
    assert supervisor.start(second)
    roots.append((supervisor._runtimes["skill:second"].process, helper.child()))
    started = time.monotonic()
    supervisor.stop_all(timeout_sec=6)
    assert time.monotonic() - started < 11 or sys.platform == "win32"
    assert all(_gone(root.pid) and _gone(child) for root, child in roots) and supervisor.snapshot() == {}


def _failing_looks(monkeypatch, count=1):
    """The next ``count`` looks at the helper's group cannot tell; the list returned is empty once they have failed."""
    read, left = extension_companion._tree_remains, [None] * count

    def look(proc, **kw):
        try:
            return left.pop()
        except IndexError:  # none left to fail; a watch and a start may both have asked for the last one
            return read(proc, **kw)

    monkeypatch.setattr(extension_companion, "_tree_remains", look)
    return left


@pytest.mark.parametrize("first_look_failed", [False, True])
def test_a_child_that_is_still_finishing_is_not_cut_at_its_roots_exit(helper, monkeypatch, first_look_failed):
    if sys.platform == "win32":
        pytest.skip("a Windows Job has no gentler request than its end")
    supervisor = helper.supervisor()
    _root, child = helper.start(supervisor, "slow")
    failing = _failing_looks(monkeypatch) if first_look_failed else []
    supervisor.stop("skill", "bridge", timeout_sec=20)
    assert _gone(child) and (helper.path / "finished").read_text() == "saved" and not failing


@pytest.mark.parametrize(("root", "door"), [("runs", "off"), ("left_its_work_to_a_child", "off"), ("runs", "forced_exit"),
                                          ("runs", "panic_request"), ("runs", "start")])
def test_off_ends_the_helpers_own_server_and_names_what_else_it_had_set_apart(helper, root, door):
    """A helper may put what it starts into sessions of their own. The one that serves its declared port is the helper's
    own server and ends with it, or the next start would meet it there: deaf to the request, it is forced after the grace,
    or by whoever comes meanwhile, a new start included. Any other is left running, on Linux it can be the person's browser,
    and the skill's card names it while it runs."""
    if sys.platform == "win32":
        pytest.skip("everything a helper starts on Windows belongs to its Job")
    apart = ("import pathlib, subprocess, sys, time; "
             "own = [subprocess.Popen([sys.executable, '-c', *what], start_new_session=True).pid for what in "
             "(['import time; time.sleep(300)'], sys.argv[2:5])]; "
             "(pathlib.Path(sys.argv[1]) / 'apart').write_text(' '.join(map(str, own))); time.sleep(300)")
    supervisor = helper.supervisor()
    descriptor = helper.descriptor()
    descriptor.command = [sys.executable, "-c", apart, str(helper.path), _LISTENER, str(helper.port), "deaf"]
    if root != "runs":
        descriptor.command[1:1] = ["-c", "import subprocess, sys; subprocess.Popen(sys.argv[1:])", sys.executable]
    assert supervisor.start(descriptor) and supervisor.left_running("skill") == {}
    browser, server = map(int, _until(lambda: (helper.path / "apart").exists() and (helper.path / "apart").read_text().split(),
                                      "nothing was set apart"))
    try:
        _until(lambda: all(platform_layer.process_group_id(pid) == pid for pid in (browser, server)), "no session of their own")
        _until(lambda: extension_companion._port_error(helper.port), "the helper's server never listened")
        if root != "runs":
            _until(lambda: supervisor._runtimes["skill:bridge"].lingers, "the child's work was not seen to go on")
        runtime = supervisor._runtimes["skill:bridge"]
        can_signal = not platform_layer.IS_LINUX or platform_layer.can_hold_children()
        grace = 2 if door == "off" or not can_signal else 90
        stop = threading.Thread(target=supervisor.stop, args=("skill", "bridge", grace), daemon=True)
        stop.start()
        if door != "off" and _NAMES_LISTENERS:
            _until(lambda: runtime.exited, "the root never ended")
            assert not _gone(server)
            if door == "start":
                again = helper.descriptor()
                again.command = [sys.executable, "-c", "import time; time.sleep(300)"]
                if can_signal:
                    assert supervisor.start(again)
                else:
                    with pytest.raises(CompanionRefused):
                        supervisor.start(again)
            else:
                supervisor.panic_kill_all(request_only=door == "panic_request")
        stop.join(60)  # well inside the grace of a door that forces it
        if door == "start":
            supervisor.stop("skill", "bridge", timeout_sec=2)
        assert not stop.is_alive() and supervisor.snapshot() == {} and not _gone(browser)
        if _NAMES_LISTENERS and not can_signal:
            assert not _gone(server) and set(supervisor.left_running("skill")) == {str(browser), str(server)}
        elif _NAMES_LISTENERS:
            assert _gone(server) or door != "off", "the stop did not see the helper's own server end"
            _until(lambda: _gone(server), "the helper's own server outlived it")
            [(named, program)] = supervisor.left_running("skill").items()
            assert named == str(browser) and "python" in program.lower() and supervisor.left_running("other") == {}
    finally:
        for pid in (browser, server):
            platform_layer.force_kill_pid(pid)
    _until(lambda: supervisor.left_running("skill") == {}, "an ended program stayed on the card")
    assert supervisor._left_apart["skill"] == {}, "an ended program is asked about forever"


@pytest.mark.parametrize("failure", ["open", "send"])
def test_separate_listener_is_disclosed_after_root_exit_without_descriptor_delivery(tmp_path, monkeypatch, failure):
    from ouroboros import platform_linux_abi

    service = CompanionSupervisor(tmp_path)
    descriptor = CompanionDescriptor("skill", "bridge", [], tmp_path, {}, ports=[8800])
    proc = SimpleNamespace(pid=765430, returncode=None, poll=lambda: proc.returncode)
    runtime = extension_companion.CompanionRuntime(descriptor, proc)
    service._runtimes["skill:bridge"] = runtime
    pid, birth = 765431, "4422.boot"
    current, opens, sends = {pid: birth}, [], []

    def hold(number):
        opens.append(number)
        if failure == "open":
            raise OSError(errno.ENOSYS, failure)
        return os.open(os.devnull, os.O_RDONLY)

    def send(fd, sig):
        os.fstat(fd)
        sends.append(sig)
        raise OSError(errno.EPERM, failure)

    def forbidden(*_a, **_kw):
        pytest.fail("unexpected native request or wait")

    clock = iter(range(100))
    for name, value in {
        "IS_WINDOWS": False, "set_apart": lambda root: dict(current), "port_listeners": lambda port, among: {pid: "server"},
        "terminate_process_tree": lambda root: setattr(root, "returncode", 0), "retire_tracked": lambda *a, **kw: True,
        "_tree_remains": lambda *a, **kw: False, "process_name": lambda number: "server",
        "seen_ended": lambda number, expected: bool(current.get(number)) and current[number] != expected,
        "request_process_tree_kill": lambda root: {"pid": root.pid, "requested": True},
        "_force_tree": forbidden, "time": SimpleNamespace(monotonic=clock.__next__, sleep=forbidden),
    }.items():
        monkeypatch.setattr(extension_companion, name, value)
    for owner, name, value in (
            (platform_layer, "IS_WINDOWS", False), (platform_layer, "IS_LINUX", True),
            (platform_layer, "process_start_time", current.get), (platform_linux_abi, "_call", forbidden),
            (os, "kill", forbidden), (os, "killpg", forbidden), (os, "pidfd_open", hold),
            (signal, "SIGKILL", 9), (signal, "pidfd_send_signal", send)):
        monkeypatch.setattr(owner, name, value, raising=False)
    service.stop("skill", "bridge", timeout_sec=0)
    assert not service.snapshot() and service.left_running("skill") == {str(pid): "server"}
    assert opens == [pid, pid] and len(sends) == (2 if failure == "send" else 0)
    current[pid] = ""  # a missed observation neither names the program nor retires the identity
    pending = {}
    assert not service.left_running("skill", pending) and pending == {"bridge": "stop_unconfirmed"}
    current[pid] = birth
    pending = {}
    assert service.left_running("skill", pending) == {str(pid): "server"} and not pending
    service._runtimes["skill:bridge"] = runtime
    monkeypatch.setattr(extension_companion, "time", SimpleNamespace(monotonic=forbidden, sleep=forbidden))
    root, listener = service.panic_kill_all(request_only=True)
    assert root["requested"] and listener["pid"] == pid and not listener["requested"]
    assert listener["confirmation"] == "unconfirmed"
    current[pid] = "4423.boot"
    assert not service.left_running("skill", pending) and not pending and not service._left_serving["skill"]


def test_a_slow_look_at_who_listens_is_not_taken_from_the_helpers_grace(helper, monkeypatch):
    """Naming a listener can take seconds of its own. They used to be the helper's: the request to end came together with
    the kill, which takes everything under the main process along, the person's browser too."""
    if sys.platform == "win32":
        pytest.skip("a Windows Job has no gentler request than its end")
    saves = ("import os, pathlib, signal, subprocess, sys, time\nhome = pathlib.Path(sys.argv[1])\n"
             "def finish(*_):\n    time.sleep(1); (home / 'finished').write_text('saved'); os._exit(0)\n"
             "signal.signal(signal.SIGTERM, finish)\n"
             "own = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)'], start_new_session=True)\n"
             "(home / 'apart.tmp').write_text(str(own.pid)); (home / 'apart.tmp').replace(home / 'apart'); time.sleep(300)\n")
    supervisor = helper.supervisor()
    descriptor = helper.descriptor()
    descriptor.command = [sys.executable, "-c", saves, str(helper.path)]
    assert supervisor.start(descriptor)
    browser = int(_until(lambda: (helper.path / "apart").exists() and (helper.path / "apart").read_text(), "nothing was set apart"))
    try:
        _until(lambda: platform_layer.process_group_id(browser) == browser, "it never got its own session")
        monkeypatch.setattr(extension_companion, "port_listeners", lambda *_: time.sleep(5) or {})
        supervisor.stop("skill", "bridge", timeout_sec=5)
        assert (helper.path / "finished").read_text() == "saved" and not _gone(browser)
    finally:
        platform_layer.force_kill_pid(browser)


def test_a_crash_ends_the_leftover_child_before_the_helper_starts_again(helper):
    """The root died and its child holds the port: the automatic restart used to meet that port and give up."""
    supervisor = helper.supervisor()
    root, child = helper.start(supervisor, max_restarts=1)
    (helper.path / "child").unlink()
    helper.end_root(7)
    successor = helper.child()
    assert successor != child and _gone(child)
    assert supervisor._runtimes["skill:bridge"].process.pid != root.pid
    supervisor.stop("skill", "bridge", timeout_sec=2)
    assert _gone(successor)


@pytest.mark.parametrize("end", ["turned_off", "turned_off_and_on", "by_itself", "failed_looks"])
def test_a_helper_that_left_its_work_to_a_child_runs_while_that_child_does(helper, monkeypatch, end):
    """A command that starts a daemon and exits cleanly: its daemon goes on, turning the skill off ends it, and one that
    ended by itself is not called running. Looks at the group that could not tell end nobody."""
    supervisor = helper.supervisor()
    first, child = helper.start(supervisor)
    failing = _failing_looks(monkeypatch) if end == "failed_looks" else []
    helper.end_root(0)
    _until(lambda: supervisor._runtimes["skill:bridge"].lingers, "the child's work was not seen to go on")
    assert not _gone(child) and supervisor.companion_ownership("skill", ["bridge"]) == ([], {})
    if end == "failed_looks":  # the watch over it and a start beside it meet them too
        for _ in range(2):
            failing.extend([None] * 3)
            assert supervisor.start(helper.descriptor())
            _until(lambda: not failing, "nobody looked")
        assert supervisor._runtimes["skill:bridge"].process is first and not _gone(child)
    if end == "turned_off":
        supervisor.stop("skill", "bridge", timeout_sec=2)
        assert _gone(child) and supervisor.snapshot() == {}
        return
    if end == "turned_off_and_on":  # On within the grace of Off: a new helper, never a refusal over the old one's child
        stop = threading.Thread(target=supervisor.stop, args=("skill", "bridge", 90), daemon=True)
        runtime = supervisor._runtimes["skill:bridge"]
        stop.start()
        _until(lambda: runtime.retiring, "the stop never began")
        root, _successor = helper.start(supervisor)
        stop.join(60)
        assert not stop.is_alive() and _gone(child) and supervisor._runtimes["skill:bridge"].process is root
        supervisor.stop("skill", "bridge", timeout_sec=2)
        return
    platform_layer.force_kill_pid(child)
    _until(lambda: supervisor.companion_ownership("skill", ["bridge"]) == (["bridge"], {}), "a dead helper stayed running")
    assert supervisor.snapshot() == {}


def test_the_work_a_clean_exit_left_is_not_cut_by_a_start_and_takes_new_settings(helper, monkeypatch):
    """Between the root's clean exit and its monitor's look the helper is running all the same: a start then used to end
    the child and begin again. Changed settings do restart it, as they do any running helper."""
    supervisor = helper.supervisor()
    monkeypatch.setattr(supervisor, "_start_monitor", lambda *_: None)
    root, child = helper.start(supervisor)
    helper.end_root(0)
    _until(lambda: root.poll() == 0, "the root never exited")
    failing = _failing_looks(monkeypatch)
    assert supervisor.start(helper.descriptor()) and supervisor._runtimes["skill:bridge"].process is root and not _gone(child)
    assert not failing
    refresh = lambda word: supervisor.refresh("skill", "bridge", lambda: {"WORD": word}, compare_keys=["WORD"],  # noqa: E731
                                              still_valid=lambda: True, timeout_sec=2)
    assert refresh(None) == "unchanged" == supervisor.refresh_blocker("skill", "bridge", {}) and not _gone(child)
    (helper.path / "child").unlink()
    assert refresh("new") == "restarted" and _gone(child) and helper.child() != child
    supervisor.stop("skill", "bridge", timeout_sec=2)


@pytest.mark.parametrize("record", ["this_release", "older_release"])
def test_the_next_server_replaces_its_own_proven_leftover_and_names_an_unproven_one(helper, tmp_path, monkeypatch, caplog, record):
    """The server died and its helper lives on. The next one ends it only where its row proves it. A row the release
    before wrote on a Mac in another language proves nothing here: the program keeps running, and the log and the card
    say so. That release's rows elsewhere already hold a birth, as this one's do everywhere."""
    if record == "older_release" and sys.platform == "win32":
        pytest.skip("that release's Windows rows hold the same creation time")
    dead = helper.supervisor()
    left, child = helper.start(dead)
    dead._panic_requested = True  # a dead server's monitor restarts nothing
    ledger = process_custody.ledger_path(tmp_path / "data")
    [row] = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    if record == "older_release":  # by its own code, in a Russian terminal
        made = subprocess.run([sys.executable, str(_OLD_RELEASE), str(left.pid)], env={**os.environ, "LC_ALL": "ru_RU.UTF-8"},
                              capture_output=True, text=True, encoding="utf-8", timeout=60, check=True)
        row["fingerprint"] = json.loads(made.stdout)["row"]
        ledger.write_text(json.dumps(row) + "\n", encoding="utf-8")
    supervisor = helper.next_server()
    if record == "this_release" or "start_time_boot" in row["fingerprint"]:
        root, successor = helper.start(supervisor)
        assert root.pid != left.pid and successor != child and _gone(left.pid) and _gone(child)
        return
    monkeypatch.setattr(extension_companion, "port_listeners", _told)
    with pytest.raises(CompanionRefused) as refused:
        supervisor.start(helper.descriptor())
    assert f"left running, not proven this installation's own: companion:skill:bridge pid={left.pid}" in caplog.text
    said = str(refused.value)
    who = f"(process {child}). " if _NAMES_LISTENERS else "another program. "
    assert said.startswith(f"Port {helper.port} is in use by ") and f"{who}Ouroboros can't tell" in said, said
    assert left.poll() is None and not _gone(child) and supervisor.snapshot() == {}


def test_a_killed_servers_helpers_never_run_beside_the_next_servers_own(helper):
    """A hung server had to be killed: its helpers used to run on, two of each, until somebody stopped the old ones by
    hand. The next server ends all of them before its own first helper, whatever skill they serve, with no port to tell."""
    dead = helper.supervisor()
    old = []
    for skill in ("mail", "phone"):
        descriptor = helper.descriptor()
        descriptor.skill_name, descriptor.ports, helper.port = skill, [], _free_port()
        descriptor.command[3] = str(helper.port)
        (helper.path / "child").unlink(missing_ok=True)
        assert dead.start(descriptor)
        old += [dead._runtimes[f"{skill}:bridge"].process.pid, helper.child()]
    dead._panic_requested = True  # a dead server's monitor restarts nothing
    root, child = helper.start(helper.next_server())
    _until(lambda: all(map(_gone, old)), "a helper of the killed server ran on beside the new one")
    assert not _gone(root.pid) and not _gone(child)


def test_a_first_start_waits_for_the_end_of_what_an_earlier_server_left(helper, monkeypatch):
    ended = []
    monkeypatch.setattr(process_custody, "stop_recorded_companions", lambda *_a, **_kw: (time.sleep(1), ended.append(True)))
    supervisor = helper.next_server()
    assert not ended, "the server's own start waited for it"
    assert supervisor.start(helper.descriptor()) and ended
    helper.child()


def card_says(refusal: str) -> bool:
    """Whether the skill's card knows this sentence of a refused start: it then says it whole, in the page's language, and
    keeps the switch (``START_REFUSALS``, web/modules/skill_card_renderer.js)."""
    source = (pathlib.Path(__file__).parents[1] / "web/modules/skill_card_renderer.js").read_text(encoding="utf-8")
    phrases = re.findall(r"^    '(.+)',$", source.split("const START_REFUSALS = [")[1].split("].map(")[0], re.M)
    assert len(phrases) == 4
    return any(re.fullmatch(re.sub(r"\\{\w+\\}", ".+", re.escape(phrase.replace("’", "'"))), refusal) for phrase in phrases)


def test_the_port_sentence_is_whole_without_the_programs_name_and_is_one_its_card_knows(tmp_path, monkeypatch):
    refusal = functools.partial(CompanionSupervisor(tmp_path)._port_refusal, wait=0)
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        assert _told(port).get(os.getpid()) or not _NAMES_LISTENERS
        monkeypatch.setattr(extension_companion, "port_listeners", lambda _port: {})
        unnamed = refusal(port)
        monkeypatch.setattr(extension_companion, "port_listeners", lambda _port: {4194304: "a-rather-long-program-name"})
        named = refusal(port)
    assert unnamed.startswith(f"Port {port} is in use by another program. Ouroboros can't tell whether it started that")
    assert "by a-rather-long-program-name (process 4194304). " in named and card_says(named) and card_says(unnamed)
    assert refusal(port) == ""
    monkeypatch.setattr(extension_companion, "port_listeners", lambda _port: {})
    monkeypatch.setattr(extension_companion, "_port_error", lambda _port: PermissionError(errno.EACCES, "Permission denied"))
    assert refusal(port) == f"Port {port} can't be opened: Permission denied." and card_says(refusal(port))


def test_a_helper_that_died_beside_a_listener_on_its_port_names_that_listener(helper, tmp_path, monkeypatch):
    """A Mac lets a helper start beside a program that listens on every address, and the helper then fails on its own: its
    last failure names who listens there, not only an exit code. With nobody there the exit is all there is to say."""
    from ouroboros.extension_health import read_extension_health

    said = {}
    for skill, listeners in (("taken", {4194304: "node"}), ("once", {4194304: "node"}), ("free", {})):
        monkeypatch.setattr(extension_companion, "port_listeners", lambda _port, listeners=listeners: listeners)
        died = helper.descriptor(max_restarts=0, restart_policy="never" if skill == "once" else "on_failure")
        died.skill_name, died.command = skill, [sys.executable, "-c", "raise SystemExit(1)"]
        assert helper.supervisor().start(died)
        failure = _until(lambda: ((read_extension_health(tmp_path / "data", skill) or {}).get("companion_failures")
                                  or {}).get("bridge"), "the failure was never recorded")
        said[skill] = failure["load_error"]
    exited = "companion 'bridge' exited with code 1 after exhausting its restart budget"
    assert said["free"] == exited
    assert said["taken"].startswith(f"Port {helper.port} is in use by node (process 4194304). ") and exited in said["taken"]
    assert said["once"].startswith(f"Port {helper.port} is in use by node ") and "exited with code 1)" in said["once"]


def test_a_listener_on_every_address_is_named_once_the_helper_died_beside_it(tmp_path, monkeypatch):
    if not _NAMES_LISTENERS:
        pytest.skip("nothing on this host names a port's listener")
    refusal = CompanionSupervisor(tmp_path)._port_refusal
    with socket.socket() as busy:
        busy.bind(("0.0.0.0", 0))
        busy.listen()
        port = busy.getsockname()[1]
        monkeypatch.setattr(extension_companion, "port_listeners", _told)
        assert f"(process {os.getpid()})" in refusal(port, died=True)
    monkeypatch.undo()
    assert refusal(port, died=True) == ""


def test_windows_names_every_listener_it_can_and_keeps_the_number_of_one_it_cannot(monkeypatch):
    class Refused(Exception):
        pass

    def process(pid):
        return SimpleNamespace(name=lambda: "node.exe" if pid != 5 else (_ for _ in ()).throw(Refused()))

    rows = [SimpleNamespace(pid=pid, status=status, laddr=SimpleNamespace(port=port))
            for pid, status, port in ((4, "LISTEN", 4321), (5, "LISTEN", 4321), (6, "LISTEN", 80), (7, "ESTABLISHED", 4321))]
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(
        CONN_LISTEN="LISTEN", Error=Refused, Process=process, net_connections=lambda kind: rows))
    assert platform_layer.port_listeners(4321) == {4: "node.exe", 5: ""}


def test_a_port_another_skill_of_this_server_uses_is_said_to_be_that_skills(helper, monkeypatch):
    """The other skill declared the port, so no tool that names listeners is needed."""
    monkeypatch.setattr(extension_companion, "port_listeners", lambda _port: {})
    supervisor = helper.supervisor()
    helper.start(supervisor)
    other = helper.descriptor()
    other.skill_name = "other"
    with pytest.raises(CompanionRefused, match=f"^Port {helper.port} is in use by the skill skill. Turn one") as taken:
        supervisor.start(other)
    assert card_says(str(taken.value))


@pytest.mark.parametrize("off_meanwhile", [False, True])
def test_a_port_that_comes_free_a_moment_later_is_taken_and_nobody_is_asked(helper, off_meanwhile):
    """Windows frees a port a moment after the process that listened there has ended. Off and On, a changed setting or a new
    server's first start then met the port of the skill's own ended helper, and its card asked the person to close it. A
    skill turned off in that moment stays off."""
    supervisor = helper.supervisor()
    leaving = socket.create_server(("127.0.0.1", helper.port))
    try:
        threading.Timer(0.5, leaving.close).start()
        if off_meanwhile:
            assert not supervisor.start(helper.descriptor(), only_if=lambda: leaving.fileno() != -1)
            assert leaving.fileno() == -1 and supervisor.snapshot() == {}
        else:
            helper.start(supervisor)
    finally:
        leaving.close()


def test_a_new_server_leaves_an_older_launcher_no_numbers_to_kill_by(helper, tmp_path, caplog):
    left = tmp_path / "data" / "state" / "extension_companions.json"
    left.parent.mkdir()
    left.write_text(json.dumps({"skill:bridge": {"pid": os.getpid(), "ports": [8765]}}), encoding="utf-8")
    assert helper.next_server().earlier.join() is None and not left.exists() and "older release" not in caplog.text
    left.mkdir()  # stands for a file this system refuses to delete
    helper.next_server()
    assert "extension_companions.json of an older release stays" in caplog.text


def test_a_helper_no_job_could_hold_is_ended_with_the_tree_of_its_live_root(tmp_path, monkeypatch):
    """Windows can refuse a Job (inside some other program's own one): the root's handle alone would leave its children."""
    asked = []
    monkeypatch.setattr(extension_companion, "IS_WINDOWS", True)
    monkeypatch.setattr(extension_companion, "kill_pid_tree", lambda pid, **_kw: asked.append(("tree", pid)))
    monkeypatch.setattr(extension_companion, "kill_process_tree", lambda proc, **_kw: asked.append(("held", proc.pid)))
    for job, code in ((None, None), (7, None), (None, 0)):
        extension_companion._force_tree(SimpleNamespace(pid=11, _ouroboros_job=job, poll=lambda code=code: code))
    assert asked == [("tree", 11), ("held", 11), ("held", 11), ("held", 11)]
    del asked[:]
    alone = SimpleNamespace(pid=12, _ouroboros_job=None, poll=lambda: 1 if asked else None)
    CompanionSupervisor(tmp_path)._terminate_runtime(extension_companion.CompanionRuntime(
        CompanionDescriptor("skill", "bridge", ["fake"], tmp_path, {}), alone), timeout_sec=5)
    assert asked == [("tree", 12), ("held", 12)], "an ordinary stop on Windows"


def test_a_helper_is_asked_to_end_where_its_system_hides_the_boot_or_its_handle_is_busy(monkeypatch):
    """Android shows a process's start ticks and refuses the boot id beside them; those ticks are enough for a child this
    process has not reaped. And while another thread holds the child's handle the live root still gets the request."""
    if sys.platform == "win32":
        pytest.skip("a Windows Job needs neither")
    from ouroboros.tools import shell_process

    asleep = [sys.executable, "-c", "import time; time.sleep(300)"]
    with monkeypatch.context() as hidden:
        hidden.setattr(shell_process, "process_kernel_birth", lambda _pid: None)
        for module in (shell_process, platform_layer):
            hidden.setattr(module, "_proc_start_ticks", lambda _pid: 4242)
        hidden.setattr(platform_layer, "IS_MACOS", False)
        hidden.setattr(platform_layer, "observe_child_exit", lambda *_: (0, 0))
        first = shell_process.contained_popen(subprocess.Popen, asleep, start_new_session=True)
        assert platform_layer.retained_child_group(first, term=True) is True, "nothing vouched for this process's own child"
    second = shell_process.contained_popen(subprocess.Popen, asleep, start_new_session=True)
    with second._ouroboros_group_lock:
        platform_layer.terminate_process_tree(second)
    assert first.wait(60) == second.wait(60) == -15
    third = shell_process.contained_popen(subprocess.Popen, asleep, start_new_session=True)
    monkeypatch.setattr(extension_companion, "kill_pid_tree", lambda *_a, **_kw: None)  # as over a root already dead
    third._ouroboros_group_lock.acquire()
    threading.Timer(0.5, third._ouroboros_group_lock.release).start()
    extension_companion._force_tree(third)  # a forced end waits for the reader, or nothing would end it
    assert third.wait(60) == -9

"""Status discloses the last verified installed host APK, and opens without a receipt."""
import contextlib
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "bootstrap" / "core-control"
READER = Path(__file__).resolve().parents[2] / "ouroboros" / "installation_stop.py"
ANCHOR = "base=/data/local/ouroboros-phone\n"
CAVEAT = "not Git HEAD"
HISTORICAL = "historical; not proof of a live process"


@pytest.fixture
def phone(tmp_path):
    """Execute the real status branch against a temporary phone tree.

    Only the single root anchor line is rewritten, so the status logic under
    test stays byte-identical; a moved anchor fails here instead of letting the
    check silently pass against nothing.
    """
    text = SOURCE.read_text(encoding="utf-8")
    assert text.count(ANCHOR) == 1, "the core-control root anchor moved"
    base = tmp_path / "phone root"  # a space: every path the script builds from it must stay quoted (#5015)
    script = tmp_path / "core-control"
    script.write_text(text.replace(ANCHOR, "base='%s'\n" % base), encoding="utf-8")
    state = base / "rootfs/opt/ouroboros/data/state"
    state.mkdir(parents=True)
    (state / "server_port").write_text("8765", encoding="utf-8")

    def status(*action):
        env = os.environ.copy()
        fake_bin = base / "fake-bin"
        if fake_bin.exists():
            env["PATH"] = str(fake_bin) + os.pathsep + env["PATH"]
        with subprocess.Popen(["sh", str(script), *(action or ("status",))], env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True, start_new_session=True) as process:
            try:
                out, err = process.communicate(timeout=30)
            except subprocess.TimeoutExpired:  # the whole group: a subshell left reading the flag never outlives it
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.communicate()
                raise
        return subprocess.CompletedProcess(process.args, process.returncode, out, err)

    return state, status


def test_status_reports_the_receipt_version_as_the_installed_apk(phone):
    state, status = phone
    (state / "android_host.json").write_text(
        '{\n  "schema_version": 1,\n  "source_commit": "579049da",\n'
        '  "version_code": 6,\n  "version_name": "7.0.0-alpha.2026091202"\n}\n',
        encoding="utf-8")
    result = status()
    assert result.returncode == 0, result.stderr
    assert "Android host APK: 7.0.0-alpha.2026091202 (versionCode 6)" in result.stdout
    assert CAVEAT in result.stdout
    assert "Live core probe: unavailable (Linux entry is not installed)." in result.stdout


def _entry(state, success):
    base = state.parents[4]
    entry = base / "bin/enter-linux"
    entry.parent.mkdir(parents=True)
    entry.write_text("#!/bin/sh\nexit %d\n" % (0 if success else 1), encoding="utf-8")
    entry.chmod(0o755)
    fake_bin = base / "fake-bin"
    fake_bin.mkdir()
    unshare = fake_bin / "unshare"
    unshare.write_text("#!/bin/sh\nshift 2\nexec \"$@\"\n", encoding="utf-8")
    unshare.chmod(0o755)


def test_a_saved_stop_beside_a_core_that_still_answers_is_not_called_stopped(phone):
    state, status = phone
    _entry(state, success=True)
    (state / "panic_stop.flag").write_bytes(b"panic")
    said = status().stdout
    assert "the core still answers" in said and "Live core probe: healthy" in said and "Stopped with Panic" not in said


def test_status_labels_a_saved_receipt_historical_when_probe_is_unhealthy(phone):
    state, status = phone
    _entry(state, success=False)
    (state / "server_process.json").write_text('{"pid": 4933}\n', encoding="utf-8")
    result = status()
    assert result.returncode == 0, result.stderr
    assert "Live core probe: no healthy core at the recorded endpoint." in result.stdout
    assert HISTORICAL in result.stdout
    assert '{"pid": 4933}' in result.stdout


def test_status_separates_healthy_probe_from_saved_receipt(phone):
    state, status = phone
    _entry(state, success=True)
    (state / "server_process.json").write_text('{"pid": 4933}\n', encoding="utf-8")
    result = status()
    assert result.returncode == 0, result.stderr
    assert "Live core probe: healthy at http://127.0.0.1:8765" in result.stdout
    assert HISTORICAL in result.stdout


def test_status_opens_without_a_receipt(phone):
    state, status = phone
    assert not (state / "android_host.json").exists()
    result = status()
    assert result.returncode == 0, result.stderr
    assert "Recorded runtime endpoint: http://127.0.0.1:8765" in result.stdout
    assert "Android host APK" not in result.stdout
    assert CAVEAT not in result.stdout


def test_status_marks_an_unreadable_receipt_unknown(phone):
    state, status = phone
    (state / "android_host.json").write_text('{"schema_version": 1}\n', encoding="utf-8")
    result = status()
    assert result.returncode == 0, result.stderr
    assert "Android host APK: unknown (versionCode unknown)" in result.stdout
    assert CAVEAT in result.stdout


@pytest.mark.parametrize("code,said,content,pending", [
    (0, "", "", True), (1, "no-panic", "panic", False), (2, "", "panic", True), (127, "", "panic", True),
    (2, "", "", False),
    (1, "", "panic", True), (1, "", "", False),  # #5015 X6: the entry's own exit 1 before the reader runs
])
def test_panic_reader_failure_falls_back_to_the_file(phone, code, said, content, pending):
    """Only the reader's own answer ("no-panic", exit 1) supersedes the file; any other failure, the entry's own
    exit 1 before Python runs included (its OOM check), reads the file, which fails closed."""
    state, status = phone
    _entry(state, success=False)
    base = state.parents[4]
    reader = base / "rootfs/opt/ouroboros/repo/ouroboros/installation_stop.py"
    reader.parent.mkdir(parents=True)
    reader.touch()
    entry = base / "bin/enter-linux"
    entry.write_text('#!/bin/sh\ncase "$*" in *installation_stop.py*) %sexit %d;; *) exit 1;; esac\n'
                     % (f"echo {said}; " if said else "", code), encoding="utf-8")
    (state / "panic_stop.flag").write_text(content, encoding="utf-8")
    result = status()
    assert result.returncode == 0, result.stderr
    assert ("Stopped with Panic" in result.stdout) is pending
    assert "Live core probe: no healthy core" in result.stdout, "a saved Stop is no proof that the core has ended"


def _reader(state, mode):
    """The phone tree's Panic reader: the real one run over this tree by the Linux entry, one that fails before its
    answer, or none (an old body). The last two leave core-control its raw read."""
    if mode == "old_body":
        return
    _entry(state, success=False)
    base = state.parents[4]
    module = base / "rootfs/opt/ouroboros/repo/ouroboros/installation_stop.py"
    module.parent.mkdir(parents=True)
    shutil.copy2(READER, module)
    run = "exit 2" if mode == "reader_failed" else (
        f'shift; script=$1; data=$2; shift 2; exec "{sys.executable}" "{base}/rootfs$script" "{base}/rootfs$data" "$@"')
    (base / "bin/enter-linux").write_text(
        f'#!/bin/sh\ncase "$*" in *installation_stop.py*) {run};; *) exit 1;; esac\n', encoding="utf-8")


_READERS = pytest.mark.parametrize("reader", ["reader", "reader_failed", "old_body"])


@_READERS
@pytest.mark.parametrize("kind,pending", [
    ("absent", False), ("no_folder", False), ("link_to_empty", False), ("link_to_panic", True), ("directory", True),
    ("dangling_link", True), ("unreadable", True), ("fifo", True), ("device", True), ("closed_folder", True),
    ("closed_ancestor", True), ("file_for_folder", True),
])
def test_both_reads_fail_closed(phone, reader, kind, pending):
    """#5015: only an entry proven missing reads as no Panic, for the body's reader and for the raw read alike. One
    that cannot be read is Panic: a folder on its way that cannot be searched hides it as well as its own mode. Only a
    regular file is read, so a FIFO is never waited on."""
    state, status = phone
    _reader(state, reader)
    flag, other, closed = state / "panic_stop.flag", state / "other", None
    if kind in {"unreadable", "closed_folder", "closed_ancestor"} and os.geteuid() == 0:
        pytest.skip("root reads whatever the mode")
    if kind == "no_folder":
        shutil.rmtree(state)
    elif kind == "file_for_folder":
        shutil.rmtree(state)
        state.write_bytes(b"")
    elif kind == "directory":
        flag.mkdir()
    elif kind == "dangling_link":
        flag.symlink_to(state / "missing")
    elif kind.startswith("link_to_"):
        other.write_bytes(b"panic" if kind == "link_to_panic" else b"")
        flag.symlink_to(other)
    elif kind == "device":
        flag.symlink_to("/dev/null")
    elif kind == "fifo":  # #5015 X6: never read, so never waited on: unknown, Panic
        os.mkfifo(flag)
    elif kind != "absent":
        flag.write_bytes(b"")  # no input to whoever can read it
        closed = {"unreadable": flag, "closed_folder": state, "closed_ancestor": state.parent}[kind]
        closed.chmod(0)
    try:
        result = status()
    finally:
        if closed is not None:
            closed.chmod(0o700)
    assert result.returncode == 0, result.stderr
    assert ("Stopped with Panic" in result.stdout) is pending, result.stdout


@_READERS
def test_both_reads_apply_one_rule_to_the_bytes(phone, reader):
    """#5015: Panic exactly when the bytes, stripped of ASCII whitespace on both sides, are ``panic``. The raw read
    used to strip trailing newlines only, so an input the body's reader honours was none to it."""
    state, status = phone
    _reader(state, reader)
    for content in (b"panic", b"panic\n", b" panic", b"\r\n\tpanic \x0b\x0c\n", b"\x0c\x0bpanic", b"", b" \n\t ",
                    b"pa nic", b"panic!", b"panicpanic", b"panic\n\nx", b"Panic", b"pani", b"panic\x00", b"\x1cpanic",
                    b"\xc2\xa0panic"):
        (state / "panic_stop.flag").write_bytes(content)
        result = status()
        assert result.returncode == 0, result.stderr
        assert ("Stopped with Panic" in result.stdout) is (content.strip() == b"panic"), (content, result.stdout)


@_READERS
def test_an_automatic_start_says_its_own_word_only(phone, reader):
    """#5015: the app compares the whole output, stderr merged into it (``RuntimeClient``), so nothing the reader or
    the Linux entry says may reach it: here the entry complains on stderr first, as its OOM reset does when it fails
    (round 5, Neon N5-1). Panic still answers ``stopped``."""
    state, status = phone
    _reader(state, reader)
    base = state.parents[4]
    entry = base / "bin/enter-linux"
    if entry.exists():
        entry.write_text(entry.read_text(encoding="utf-8").replace(
            "#!/bin/sh\n", "#!/bin/sh\necho 'enter-linux: cannot reset the OOM score' >&2\n", 1), encoding="utf-8")
    for name in ("setsid", "unshare"):  # nothing is started; the entry still runs for the reader
        tool = base / "fake-bin" / name
        tool.parent.mkdir(exist_ok=True)
        tool.write_text("#!/bin/sh\n" + ("exit 0\n" if name == "setsid" else 'shift 2\nexec "$@"\n'), encoding="utf-8")
        tool.chmod(0o755)
    payload = base / "rootfs/opt/ouroboros/launcher/current/launcher.py"
    payload.parent.mkdir(parents=True)
    payload.touch()
    started = status("start", "automatic")
    assert (started.stdout, started.stderr) == ("starting\n", "")
    (state / "panic_stop.flag").write_bytes(b"panic")
    stopped = status("start", "automatic")
    assert (stopped.stdout, stopped.stderr) == ("stopped\n", "")


@pytest.mark.parametrize("port", ["8765", "not a port", "70000", "0", "12345678901234567890"])
def test_a_saved_stop_is_the_readers_own_input_whatever_else_is_broken(phone, port):
    """No port, Linux entry or body file is needed: Stop pressed while a core starts has nothing else to reach."""
    from ouroboros.installation_stop import panic_input

    state, status = phone
    (state / "server_port").write_text(port, encoding="utf-8")
    saved = status("panic")
    assert (saved.returncode, saved.stdout, saved.stderr) == (0, "saved 8765\n" if port == "8765" else "saved\n", "")
    first = panic_input(state.parent)
    assert first and [path.name for path in state.iterdir() if "panic" in path.name] == ["panic_stop.flag"]
    assert status("panic").returncode == 0 and panic_input(state.parent) != first, "a second press is an input of its own"


@pytest.mark.parametrize("standing,newer,said", [(True, False, "starting\n"), (True, True, "running\n"), (False, False, "running\n")])
def test_a_start_waits_out_a_core_that_a_stop_is_ending(phone, standing, newer, said):
    """That core still answers for the seconds its launcher takes to end it: a Start that attached to it would be told it
    runs and be left with nothing. A core is attached to at once without a standing Stop, and when its launcher took the
    lock after that Stop: it has yet to receive the one its own Start answered."""
    state, status = phone
    _entry(state, success=True)
    base = state.parents[4]
    asked = base / "asked"
    (base / "bin/enter-linux").write_text(f'#!/bin/sh\necho >> "{asked}"\n[ "$(wc -l < "{asked}")" -le 2 ]\n', encoding="utf-8")
    for tool in ("setsid", "sleep"):
        (base / "fake-bin" / tool).write_text("#!/bin/sh\n", encoding="utf-8")
        (base / "fake-bin" / tool).chmod(0o755)
    payload = base / "rootfs/opt/ouroboros/launcher/current/launcher.py"
    payload.parent.mkdir(parents=True)
    payload.touch()
    if standing:
        assert status("panic").stdout.startswith("saved")
    lock = base / "rootfs/opt/ouroboros/ouroboros.pid"
    lock.write_text("17", encoding="utf-8")
    beside = time.time() + (60 if newer else -60)
    os.utime(lock, (beside, beside))
    assert status("start", "owner").stdout == said
    assert len(asked.read_text(encoding="utf-8").splitlines()) == (3 if said == "starting\n" else 1)


@pytest.mark.parametrize("asked", [True, False])
@pytest.mark.parametrize("standing", [True, False])
def test_a_start_hands_its_launcher_the_stop_it_answers(phone, standing, asked):
    """The launcher looks at Panic's name seconds later: without this it would take a Stop pressed in between for the
    one its owner's Start answered. The app asks first, so a Stop pressed before the start is another file too; an older
    app does not. A shell whose ``stat`` cannot say hands on nothing, and the launcher looks itself."""
    state, status = phone
    base = state.parents[4]
    seen, flag = base / "seen", state / "panic_stop.flag"
    if standing:
        assert status("panic").stdout.startswith("saved")
    for name, body in (("setsid", f'printf "%s\\n" "$@" > "{seen}"'), ("unshare", "exit 1")):
        tool = base / "fake-bin" / name
        tool.parent.mkdir(exist_ok=True)
        tool.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
        tool.chmod(0o755)
    payload = base / "rootfs/opt/ouroboros/launcher/current/launcher.py"
    payload.parent.mkdir(parents=True)
    payload.touch()
    says = subprocess.run(["stat", "-c", "%i %Y", str(state)], capture_output=True).returncode == 0
    entry, answer = flag.stat() if standing else None, ()
    if asked:
        answer = (status("stood", "owner").stdout.removesuffix("\n"),)
        assert status("panic").stdout.startswith("saved")
    assert status("start", "owner", *answer).stdout == "starting\n"
    deadline = time.monotonic() + 10
    while not seen.exists() or "--seed-bundle" not in seen.read_text(encoding="utf-8"):
        assert time.monotonic() < deadline
        time.sleep(0.01)
    [stood] = [line.split("=", 1)[1] for line in seen.read_text(encoding="utf-8").splitlines()
               if line.startswith("OUROBOROS_PANIC_AT_START=")]
    assert stood == (f"{entry.st_ino} {int(entry.st_mtime)}" if standing and says else "" if standing else "none")

"""The Startup Failed window's facts: only this start's own output, bounded, masked and escaped; the bridge it exposes.

Each start goes through the launcher's real copy (``process_logging.copy_capped_output``) over a fake pipe, into a
shared ``agent_stdout.log`` that may already hold an earlier start's lines. No window opens and nothing is opened.
"""
from __future__ import annotations

import base64
import html
import io
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

from ouroboros import launcher_startup_failure as failure_page
from ouroboros.launcher_startup_failure import FailurePageApi, StartOutput, StartupFailure, log_hint
from ouroboros.process_logging import OUTPUT_TAIL_BYTES, copy_capped_output
from tests.test_launcher_handoff_stop import native_guard as native_guard

SECRET = "sk-ant-api03-" + "A" * 90  # a provider key's shape the redaction rules mask


class _Report:
    def warning(self, *args):
        pass

    def info(self, *args):
        pass


def _start(tmp_path, output: bytes, *, earlier: bytes = b"", returncode=1) -> StartOutput:
    """One start: its pipe copied by the launcher's own copy into the shared log, which holds an earlier start's."""
    path = tmp_path / "agent_stdout.log"
    if earlier:
        path.write_bytes(earlier)
    tail = bytearray()
    copier = threading.Thread(target=copy_capped_output, args=(io.BytesIO(output), path),
                              kwargs={"report": _Report(), "tail": tail}, daemon=True)
    copier.start()
    return StartOutput(SimpleNamespace(returncode=returncode), copier, tail)


def test_only_this_starts_own_output_is_shown_never_an_earlier_starts(tmp_path):
    """The shared file ends with both starts' lines; the window shows this start's alone."""
    start = _start(tmp_path, b"this start: ModuleNotFoundError: No module named 'x'\n",
                   earlier=b"an earlier start: KeyError\n")
    failure = StartupFailure.of(start, True, "1.2.3", tmp_path)
    assert failure.output == "this start: ModuleNotFoundError: No module named 'x'"
    assert "earlier start" not in failure.details and "earlier start" not in failure.page
    assert (tmp_path / "agent_stdout.log").read_bytes() == (
        b"an earlier start: KeyError\nthis start: ModuleNotFoundError: No module named 'x'\n")


@pytest.mark.parametrize("recycled", [False, True], ids=["first-child-exits", "successor-fails-before-spawn"])
def test_the_page_reports_only_the_generation_it_names(native_guard, tmp_path, monkeypatch, recycled):
    """The real lifecycle loop and ``start_agent`` over a fake child. A first child that exits before serving keeps
    its exit code and its own output. A healthy child that restarted (exit 42) whose successor's
    preparation fails before its spawn leaves no output and no exit code: the healthy generation's lines are never
    attributed to a start that never ran."""
    import launcher

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "server.py").write_text("print('server')\n", encoding="utf-8")
    (tmp_path / "logs").mkdir()
    spawned = []

    class Child:
        pid = 4242
        returncode = 42 if recycled else 3

        def __init__(self):
            self.stdout = io.BytesIO(b"generation 1: serving\n" if recycled else
                                     b"Traceback (most recent call last):\nModuleNotFoundError: No module named 'x'\n")

        def wait(self):  # a serving child's own restart, or a child that died before serving
            if not recycled:
                launcher._shutdown_event.set()
            return self.returncode

    def load_settings():
        if spawned:  # the successor's settings read: an integrity refusal before its spawn
            raise ValueError("fixture: the saved settings failed their integrity check")
        return {}

    for name, value in {
        "IS_WINDOWS": False, "DATA_DIR": tmp_path, "REPO_DIR": repo, "EMBEDDED_PYTHON": sys.executable,
        "_shutdown_event": threading.Event(), "_agent_exit_before_ready": threading.Event(),
        "sync_existing_repo_from_bundle": lambda *a: None, "_bootstrap_context": lambda: None,
        "install_deps": lambda *a: True, "launcher_sources_changed": lambda *a, **kw: False, "_agent_proc": None, "_agent_start": None,
        "_start_output": None, "_generation_at": None, "_external_host_result": {},
        "_pre_generation_cleanup": lambda: [], "automatic_launch_allowed": lambda *a: True,
        "_clear_port_file": lambda: True, "update_external_host": lambda *a: {},
        "_shell_facts": lambda: {"bundle_version": ""}, "_load_settings": load_settings,
        "_apply_settings_to_env": lambda settings: None, "subprocess_new_group_kwargs": lambda *, suspended: {},
        "_hidden_popen": lambda cmd, **kwargs: spawned.append(cmd) or Child(),
        "_write_server_process_record": lambda *a, **kw: None, "_await_generation_endpoint": lambda *a, **kw: 1,
        "_update_server_process_record_port": lambda *a: None, "_wait_for_server": lambda *a, **kw: recycled,
        "_retire_agent": lambda *a: None,
    }.items():
        monkeypatch.setattr(launcher, name, value)
    monkeypatch.setattr(launcher.time, "sleep", lambda *a: None)
    if recycled:
        with pytest.raises(ValueError, match="integrity"):
            launcher.agent_lifecycle_loop(1)
    else:
        launcher.agent_lifecycle_loop(1)
    assert len(spawned) == 1, "one child ran: the successor never reached its spawn"
    failure = StartupFailure.of(launcher._start_output, launcher._agent_exit_before_ready.is_set(), "1.2.3", tmp_path)
    if recycled:
        assert failure.output == "" and "generation 1" not in failure.details and "Last output" not in failure.details
        assert failure.what_failed == "The local agent server did not become ready."
    else:
        assert failure.what_failed == "The local agent server exited with code 3 before it became ready."
        assert failure.output == "Traceback (most recent call last):\nModuleNotFoundError: No module named 'x'"
    assert f"Launcher log: {tmp_path / 'launcher.log'}" in failure.details


def test_the_excerpt_is_the_last_lines_and_a_line_the_tail_cut_is_dropped(tmp_path):
    short = b"".join(b"line %03d\n" % index for index in range(100))
    shown = StartupFailure.of(_start(tmp_path / "a", short), True, "", tmp_path).output.splitlines()
    assert shown == [f"line {index:03d}" for index in range(100 - failure_page.EXCERPT_LINES, 100)]
    long = b"".join(b"line %03d " % index + b"x" * 300 + b"\n" for index in range(100))  # past the kept tail
    assert len(long) > OUTPUT_TAIL_BYTES
    shown = StartupFailure.of(_start(tmp_path / "b", long), True, "", tmp_path).output.splitlines()
    assert shown[-1].startswith("line 099 ") and all(line.startswith("line ") for line in shown)
    assert sum(len(line) + 1 for line in shown) <= OUTPUT_TAIL_BYTES


@pytest.mark.parametrize("ending", [b"", b"\n"], ids=["no-newline", "final-newline"])
def test_one_line_longer_than_the_kept_tail_shows_its_end(tmp_path, ending):
    """The kept tail cut inside one last line: dropping that cut line would leave nothing, so its end is shown."""
    line = b"one-line dump " + b"x" * OUTPUT_TAIL_BYTES + b" end of the line" + ending
    shown = StartupFailure.of(_start(tmp_path, line), True, "", tmp_path).output
    assert shown.endswith("x end of the line") and len(shown) <= OUTPUT_TAIL_BYTES
    assert "one-line dump" not in shown, "only the kept tail: the line's start was never kept"


def test_a_key_block_whose_opening_line_the_cap_cut_is_masked_whole(tmp_path):
    """The byte cap cut the first kept line, and that line ends with the opening delimiter of a private-key-shaped
    block kept whole after it: the mask reads the whole tail before that line is dropped, so the block's body is
    masked, and the readable error after it stays."""
    body = base64.b64encode(b"Inert fixture prose, not key material. " * 3).decode("ascii")  # no key: plain prose
    block = f"-----BEGIN PRIVATE KEY-----\n{body}\n-----END PRIVATE KEY-----\n"
    data = ("padding " * 1900 + block + "diagnostic context\n" * 20 + "FileNotFoundError: config\n").encode()
    kept = data[-OUTPUT_TAIL_BYTES:]
    assert block.encode() in kept and b"-----BEGIN PRIVATE KEY-----" in kept.partition(b"\n")[0]
    failure = StartupFailure.of(_start(tmp_path, data), True, "1.2.3", tmp_path)
    assert body not in failure.details and body not in failure.page
    lines = failure.output.splitlines()
    assert lines[:2] == ["[REDACTED_PRIVATE_KEY]", "-----END PRIVATE KEY-----"], "the cut line alone was dropped"
    assert lines[-1] == "FileNotFoundError: config"


def test_the_output_is_masked_and_the_page_escapes_it(tmp_path):
    start = _start(tmp_path, f"token {SECRET}\n</textarea><script>alert(1)</script>\n".encode())
    failure = StartupFailure.of(start, True, "1.2.3", tmp_path)
    assert SECRET not in failure.details and SECRET not in failure.page and "REDACTED" in failure.details
    assert "<script>alert(1)" not in failure.page and "&lt;/textarea&gt;&lt;script&gt;" in failure.page
    assert failure.page.count("</textarea>") == 1, "only the field's own end closes it"
    assert html.escape(failure.details) in failure.page, "Copy details copies exactly the masked details"


def test_a_configured_value_the_server_echoed_is_masked_and_a_readable_error_stays(tmp_path, monkeypatch):
    """The diagnostic copy's mask: a value saved in Settings with no shape any rule knows is masked on the page and in
    what Copy details copies; the readable error around it, and an ordinary line, stay as written."""
    import ouroboros.redaction as redaction

    configured = "harmless4sentinel2value"  # a fake saved setting's value: no prefix, no key=value around it
    monkeypatch.setattr(redaction, "configured_secret_values", lambda *a, **k: (configured,))
    output = f"RuntimeError: the provider refused the key {configured} for this route\nOSError: port 8765 in use\n"
    failure = StartupFailure.of(_start(tmp_path, output.encode()), True, "1.2.3", tmp_path)
    assert configured not in failure.details and configured not in failure.page
    first, second = failure.output.splitlines()
    assert first.startswith("RuntimeError: the provider refused the key ") and first.endswith(" for this route")
    assert second == "OSError: port 8765 in use"
    assert html.escape(failure.details) in failure.page, "Copy details copies exactly the masked details"


@pytest.mark.parametrize("broken", ["call", "import"])
def test_a_failing_mask_shows_no_output_and_keeps_the_exit_code_and_paths(tmp_path, monkeypatch, broken):
    import ouroboros.redaction as redaction

    if broken == "call":
        monkeypatch.setattr(redaction, "redact_call_projection", lambda value, **kwargs: 1 / 0)
    else:
        monkeypatch.setitem(sys.modules, "ouroboros.redaction", None)  # the import itself fails
    failure = StartupFailure.of(_start(tmp_path, f"{SECRET}\n".encode()), True, "1.2.3", tmp_path)
    assert failure.output == "" and SECRET not in failure.details and SECRET not in failure.page
    assert "Last output" not in failure.details
    assert "exited with code 1 before it became ready" in failure.details
    assert f"Launcher log: {tmp_path / 'launcher.log'}" in failure.details
    assert f"Server output log: {tmp_path / 'agent_stdout.log'}" in failure.details


def test_settings_the_mask_could_not_read_withhold_the_output_and_an_empty_read_shows_it(tmp_path, monkeypatch):
    """The mask hides the values saved in Settings, so it must have read them. A readable document holding none shows
    the ordinary error, and so does an install with no document at all. A read that fails (the settings-integrity
    refusal of a pinned document that changed, a present document that cannot be read as one object, or an inventory
    collector that fails) leaves the mask its conventional rules alone, so no excerpt is shown, and the exit code and
    both log paths stay."""
    from ouroboros import config

    settings = tmp_path / "settings.json"
    settings.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(config, "SETTINGS_PATH", settings)
    for key in config.SETTINGS_DEFAULTS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv(config.SETTINGS_INTEGRITY_ENV, raising=False)
    output = b"OSError: port 8765 in use\n"
    assert StartupFailure.of(_start(tmp_path / "read", output), True, "1.2.3", tmp_path).output == (
        "OSError: port 8765 in use")
    monkeypatch.setenv(config.SETTINGS_INTEGRITY_ENV, "0" * 64)  # the pin names other bytes than the document's
    failure = StartupFailure.of(_start(tmp_path / "refused", output), True, "1.2.3", tmp_path)
    assert failure.output == "" and "Last output" not in failure.details
    assert "exited with code 1 before it became ready" in failure.details
    assert f"Launcher log: {tmp_path / 'launcher.log'}" in failure.details
    assert f"Server output log: {tmp_path / 'agent_stdout.log'}" in failure.details
    monkeypatch.delenv(config.SETTINGS_INTEGRITY_ENV, raising=False)
    settings.unlink()  # no document is no saved secret: the error shows
    assert StartupFailure.of(_start(tmp_path / "absent", output), True, "1.2.3", tmp_path).output == (
        "OSError: port 8765 in use")
    settings.mkdir()  # a present document that cannot be opened as a file: an I/O failure, unpinned
    assert StartupFailure.of(_start(tmp_path / "unreadable", output), True, "1.2.3", tmp_path).output == ""
    settings.rmdir()
    settings.write_text("{}", encoding="utf-8")  # readable again, but the inventory's collector fails
    from ouroboros.gateway import secret_rows

    def broken(_connections):
        raise ImportError("fixture: the connection-row helper of another install")

    monkeypatch.setattr(secret_rows, "typed_connection_secret_fields", broken)
    assert StartupFailure.of(_start(tmp_path / "collector", output), True, "1.2.3", tmp_path).output == ""


@pytest.mark.parametrize(("returncode", "exited", "said"), [
    (1, True, "The local agent server exited with code 1 before it became ready."),
    (-9, True, "The local agent server ended on signal 9 before it became ready."),
    (1, False, "The local agent server did not become ready."),  # the launcher's own stop: not its exit code
    (None, True, "The local agent server did not become ready."),
])
def test_the_exit_code_is_named_only_when_the_server_ended_by_itself(tmp_path, returncode, exited, said):
    failure = StartupFailure.of(_start(tmp_path, b"boom\n", returncode=returncode), exited, "1.2.3", tmp_path)
    assert failure.what_failed == said
    assert failure.details.splitlines()[:2] == ["Ouroboros 1.2.3 failed to start.", said]


def test_no_start_and_no_output_leave_no_output_section(tmp_path):
    for start in (None, _start(tmp_path, b"")):
        failure = StartupFailure.of(start, True, "", tmp_path)
        assert failure.output == "" and "Last output" not in failure.details
        assert failure.details.splitlines()[0] == "Ouroboros failed to start."


def test_a_localized_traceback_reads_in_the_childs_own_stream_encoding(tmp_path, monkeypatch):
    """A real child writes its traceback in the stream encoding its interpreter takes from the environment it inherits
    (here a legacy code page); the excerpt decodes by the same rule, so it reads as written, and a byte that encoding
    cannot decode (native output) becomes a replacement character instead of losing the excerpt."""
    monkeypatch.setenv("PYTHONIOENCODING", "cp1251")
    message = "Нет файла: C:/Users/Пётр/данные.json"
    child = subprocess.Popen([sys.executable, "-c", f"raise FileNotFoundError({message!r})"],
                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    tail = bytearray()
    copier = threading.Thread(target=copy_capped_output, args=(child.stdout, tmp_path / "agent_stdout.log"),
                              kwargs={"report": _Report(), "tail": tail}, daemon=True)
    copier.start()
    try:
        assert child.wait(timeout=120) == 1
        copier.join(timeout=30)
    finally:
        if child.poll() is None:
            child.kill()  # this test's own child, by its handle
            child.wait()
        child.stdout.close()
    assert message.encode("cp1251") in bytes(tail), "the child wrote its legacy code page, not UTF-8"
    lines = StartupFailure.of(StartOutput(child, copier, tail), True, "1.2.3", tmp_path).output.splitlines()
    assert lines[0] == "Traceback (most recent call last):" and lines[-1] == f"FileNotFoundError: {message}"
    native = StartupFailure.of(_start(tmp_path / "native", b"native: \x98 end\n"), True, "", tmp_path)
    assert native.output == "native: \ufffd end"  # 0x98 has no character in cp1251


def test_a_wide_encoded_final_error_at_the_cap_reads_as_written(tmp_path, monkeypatch):
    """A child writing UTF-16LE (``PYTHONIOENCODING``) past the byte cap: its line break is two bytes, so the tail is
    decoded whole before its cut first line is dropped, and every line shown, the final error too, reads as written."""
    monkeypatch.setenv("PYTHONIOENCODING", "utf-16-le")
    final = "FileNotFoundError: Нет файла настроек"
    data = ("earlier context\n" * 800 + final + "\n").encode("utf-16-le")
    assert len(data) > OUTPUT_TAIL_BYTES
    lines = StartupFailure.of(_start(tmp_path, data), True, "", tmp_path).output.splitlines()
    assert lines == ["earlier context"] * (failure_page.EXCERPT_LINES - 1) + [final]


def test_a_pipe_a_survivor_still_holds_is_awaited_only_briefly(tmp_path):
    """A worker that kept the pipe open: the copy is joined with a bound, and what it read so far is shown."""
    joins = []
    start = StartOutput(SimpleNamespace(returncode=1), SimpleNamespace(join=lambda timeout: joins.append(timeout)),
                        bytearray(b"still writing\n"))
    assert StartupFailure.of(start, True, "", tmp_path).output == "still writing"
    assert joins == [failure_page.COPY_SETTLE_SEC]


def test_the_page_says_what_failed_where_the_logs_are_and_that_reopening_is_the_retry(tmp_path):
    page = StartupFailure(1, "1.2.3", tmp_path / "<logs>", "boom").page
    for text in ("<h2>Ouroboros failed to start</h2>", "exited with code 1", html.escape(str(tmp_path / "<logs>")),
                 "Open logs folder", "Copy details", "close this window and open Ouroboros again",
                 "window.pywebview.api.open_logs_folder()", "execCommand('copy')", "Select and copy"):
        assert text in page, text
    assert "<logs>" not in page
    assert page.count("<button") == 2, "no Try again: opening Ouroboros again is the retry"


def test_the_bridge_offers_only_open_logs_folder(tmp_path, monkeypatch):
    """pywebview exposes every public method: one, which opens the logs folder and answers how it went."""
    opened = []
    monkeypatch.setattr(failure_page, "open_path_external", opened.append)
    api = FailurePageApi(tmp_path)
    assert [name for name in dir(api) if not name.startswith("_")] == ["open_logs_folder"]
    assert api.open_logs_folder() == {"ok": True} and opened == [tmp_path]
    monkeypatch.setattr(failure_page, "open_path_external", lambda path: 1 / 0)
    assert api.open_logs_folder()["ok"] is False


def test_the_windows_box_names_the_real_launcher_log(tmp_path):
    assert log_hint(tmp_path) == f"Check {tmp_path / 'launcher.log'} for details."


def test_the_copy_keeps_its_own_tail_whether_or_not_storage_held_it(tmp_path):
    """The tail is what the pipe carried: the same bytes the file got, and still there when storage refused them."""
    data = b"".join(b"%05d " % index + b"y" * 50 + b"\n" for index in range(400))
    stored, tail = tmp_path / "agent_stdout.log", bytearray()
    copy_capped_output(io.BytesIO(data), stored, report=_Report(), tail=tail)
    assert bytes(tail) == data[-OUTPUT_TAIL_BYTES:] and stored.read_bytes() == data
    blocker = tmp_path / "not-a-directory"
    blocker.write_bytes(b"")
    refused = bytearray()
    copy_capped_output(io.BytesIO(data), blocker / "agent_stdout.log", report=_Report(), tail=refused)
    assert bytes(refused) == data[-OUTPUT_TAIL_BYTES:] and not (blocker / "agent_stdout.log").exists()

"""The Startup Failed window's facts: only this start's own output, bounded, masked and escaped; the bridge it exposes.

Each start goes through the launcher's real copy (``process_logging.copy_capped_output``) over a fake pipe, into a
shared ``agent_stdout.log`` that may already hold an earlier start's lines. No window opens and nothing is opened.
"""
from __future__ import annotations

import html
import io
import sys
import threading
from types import SimpleNamespace

import pytest

from ouroboros import launcher_startup_failure as failure_page
from ouroboros.launcher_startup_failure import FailurePageApi, StartOutput, StartupFailure, log_hint
from ouroboros.process_logging import OUTPUT_TAIL_BYTES, copy_capped_output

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


def test_the_excerpt_is_the_last_lines_and_a_line_the_tail_cut_is_dropped(tmp_path):
    short = b"".join(b"line %03d\n" % index for index in range(100))
    shown = StartupFailure.of(_start(tmp_path / "a", short), True, "", tmp_path).output.splitlines()
    assert shown == [f"line {index:03d}" for index in range(100 - failure_page.EXCERPT_LINES, 100)]
    long = b"".join(b"line %03d " % index + b"x" * 300 + b"\n" for index in range(100))  # past the kept tail
    assert len(long) > OUTPUT_TAIL_BYTES
    shown = StartupFailure.of(_start(tmp_path / "b", long), True, "", tmp_path).output.splitlines()
    assert shown[-1].startswith("line 099 ") and all(line.startswith("line ") for line in shown)
    assert sum(len(line) + 1 for line in shown) <= OUTPUT_TAIL_BYTES


def test_the_output_is_masked_and_the_page_escapes_it(tmp_path):
    start = _start(tmp_path, f"token {SECRET}\n</textarea><script>alert(1)</script>\n".encode())
    failure = StartupFailure.of(start, True, "1.2.3", tmp_path)
    assert SECRET not in failure.details and SECRET not in failure.page and "REDACTED" in failure.details
    assert "<script>alert(1)" not in failure.page and "&lt;/textarea&gt;&lt;script&gt;" in failure.page
    assert failure.page.count("</textarea>") == 1, "only the field's own end closes it"
    assert html.escape(failure.details) in failure.page, "Copy details copies exactly the masked details"


@pytest.mark.parametrize("broken", ["call", "import"])
def test_a_failing_mask_shows_no_output_and_keeps_the_exit_code_and_paths(tmp_path, monkeypatch, broken):
    import ouroboros.redaction as redaction

    if broken == "call":
        monkeypatch.setattr(redaction, "redact_projection", lambda value: 1 / 0)
    else:
        monkeypatch.setitem(sys.modules, "ouroboros.redaction", None)  # the import itself fails
    failure = StartupFailure.of(_start(tmp_path, f"{SECRET}\n".encode()), True, "1.2.3", tmp_path)
    assert failure.output == "" and SECRET not in failure.details and SECRET not in failure.page
    assert "Last output" not in failure.details
    assert "exited with code 1 before it became ready" in failure.details
    assert f"Launcher log: {tmp_path / 'launcher.log'}" in failure.details
    assert f"Server output log: {tmp_path / 'agent_stdout.log'}" in failure.details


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

"""One working task, one exact owner Resume, one unsent required-book refusal (#3773), and the rows a person reads
beside it: a refused start and an ended call, each compared in one unit (#3206, #3276)."""
import pytest

from ouroboros.context_view_facts import SIZE_REFUSAL_KEY
from ouroboros.host_notice import STEPS
from tests._capacity_round import ended_call_row, refused_start_row, resumed_book_round
from tests._native_model_testing import MODEL, live_wait as live_wait, main_call as main_call, setup as setup


def test_exact_resume_refuses_the_restored_required_book_request_without_dispatch(main_call, monkeypatch):
    scene = resumed_book_round(main_call, monkeypatch)
    row, notice = scene.notice_row, scene.notice_row["notice"]
    assert scene.outcome["reason_code"] == "context_capacity"
    assert scene.outcome["outcome_axes"]["execution"]["status"] == "infra_failed"
    # This round's own admission refused the request before sending it, so the row says so; the choices are its step.
    assert row["text"].startswith("The next request, with the development handbook this task requires, does not fit "
                                  "this model's window; it was not sent. ")
    assert "If Continue is available, it starts a new episode" in row["text"]
    assert notice["step"] == "required_book" and STEPS["required_book"] not in row["text"]
    assert row["record"] == scene.text and notice["details"] == scene.text.removeprefix("⚠️ ")
    slot = scene.usage[SIZE_REFUSAL_KEY]
    usable = slot["capacity"] - slot["reserve"]
    assert MODEL in notice["details"]
    assert f"{slot['tokens'] - slot['book']:,} against {usable:,} usable" in notice["details"]


def test_resumed_book_refusal_keeps_intermediate_bytes_and_projects_the_cause(main_call, monkeypatch, tmp_path):
    from pathlib import Path

    from ouroboros.observability import preserved_salvage_path
    from ouroboros.projects_registry import mirrored_answer
    from ouroboros.task_finalization import build_sealed_final_package, sealed_final_prompt_section, terminal_result_fields
    from supervisor.terminal_delivery import build_completed_result_event, delivery_id_for
    from tests.test_child_terminal_incident_placement import LINEAGE, _worker_final

    draft = "I found two rows.\n\n  Проверяю вторую."
    scene = resumed_book_round(main_call, monkeypatch, intermediate=draft)
    assert scene.text.encode() == draft.encode()
    assert scene.usage["terminal_origin"] == "host_salvage"
    stored = {"result": scene.text, **terminal_result_fields(scene.usage)}
    assert mirrored_answer(stored, "error") == {}
    sealed = build_sealed_final_package(stored, draft)
    assert sealed["final_result_text"] == "" and sealed["intermediate_result_text"] == draft
    assert "Retained intermediate output:\n" + draft in sealed_final_prompt_section(sealed)
    for lineage in ({}, LINEAGE):
        task = {"id": scene.task_id, "chat_id": 1, **lineage}
        live = _worker_final(tmp_path, task, text=draft, origin=stored["terminal_origin"],
                             terminal_provider_cause=stored["terminal_provider_cause"],
                             terminal_provider_notice=stored["terminal_provider_notice"], host_notice_row=scene.notice_row)
        assert Path(preserved_salvage_path(tmp_path, task["id"])).read_bytes() == draft.encode()
        replay = build_completed_result_event(tmp_path, task, scene.task_id, stored)
        for event in (live, replay):
            meta = event["progress_meta"]
            assert meta["notice"] == scene.notice_row["notice"]
            assert scene.usage["terminal_provider_notice"].removeprefix("⚠️ ") == meta["notice"]["details"]
            assert draft not in event["text"] and draft not in meta["notice"]["details"] and "log_text" not in event
            assert "it was not sent" in event["text"]
            assert "Intermediate output is saved" in event["text"]
            assert event["delivery_id"] == delivery_id_for(scene.task_id, draft)
            assert event["role"] == "system" and event["system_type"] == "terminal_incident"
            assert (meta.get("card_row") == "timeline") is bool(lineage)
            if lineage:
                assert meta["card_row_id"] == event["delivery_id"] + ":terminal_incident"


def test_salvaged_copy_keeps_the_exact_utf8_bytes_under_windows_line_endings(tmp_path, monkeypatch):
    """A text-mode write on Windows turns each LF into CRLF (an existing CRLF into CR CR LF). The retained intermediate
    text is raw salvage, so its copy is written as bytes; the translation is simulated, so every platform checks it."""
    from pathlib import Path

    from ouroboros.observability import preserve_salvaged_output, preserved_salvage_path

    def windows_text_write(self, data, encoding=None, errors=None, newline=None):
        return self.write_bytes(data.replace("\n", "\r\n").encode(encoding or "utf-8", errors or "strict"))

    monkeypatch.setattr(Path, "write_text", windows_text_write)
    drafts = {"lf": "Нашёл две строки.\n\n  Проверяю вторую.\n", "crlf": "Нашёл две строки.\r\n\r\n  Проверяю вторую.\r\n",
              "cr": "Нашёл две строки.\rПроверяю вторую."}
    for name, draft in drafts.items():
        path = preserve_salvaged_output(tmp_path, f"salvage_{name}", draft)
        assert path == preserved_salvage_path(tmp_path, f"salvage_{name}"), name
        assert Path(path).read_bytes() == draft.encode("utf-8"), name


@pytest.mark.parametrize("legacy", [False, True])
def test_a_receipt_names_the_saved_copy_only_when_its_bytes_are_that_answer(tmp_path, monkeypatch, legacy):
    """The exact copy is named under any platform line ending; so is one an earlier text write left with the platform's
    own, where it translates. Another answer under the same filename is not named."""
    import os
    from pathlib import Path

    from ouroboros.observability import (
        preserve_salvaged_output, preserve_undelivered_output, preserved_salvage_path, undelivered_copy_paths,
    )
    from ouroboros.terminal_projection import _answer_copy

    answer = "Нашёл две строки.\n\n  Проверяю вторую.\n"
    path = preserve_undelivered_output(tmp_path, "t1", answer)
    assert not preserved_salvage_path(tmp_path, "t1.undelivered")
    if legacy:
        _, old = undelivered_copy_paths(tmp_path, "t1")
        Path(path).rename(old)
        path = str(old)
        assert not preserved_salvage_path(tmp_path, "t1.undelivered")
    receipt = {"preserved_path": path}

    def named(text):
        return _answer_copy(tmp_path, "t1", receipt, [receipt], text)

    for linesep in ("\n", "\r\n"):
        monkeypatch.setattr(os, "linesep", linesep)
        assert named(answer) == path, linesep
        assert named(answer + "Ещё строка.\n") is None, linesep
    Path(path).write_bytes(answer.replace("\n", "\r\n").encode("utf-8"))
    assert named(answer) == path  # written before: os.linesep is still CRLF here
    monkeypatch.setattr(os, "linesep", "\n")
    assert named(answer) is None
    task_copy = preserve_salvaged_output(tmp_path, "t1.undelivered", "real task's draft")
    assert task_copy != path and preserved_salvage_path(tmp_path, "t1.undelivered") == task_copy


def test_answers_differing_only_in_line_endings_share_a_saved_copy_without_either_being_guessed(tmp_path, monkeypatch):
    """Two exhausted answers of one task, one saved path: the copy holds the CRLF text. Only that answer is named; its
    LF twin is not, though a Windows text write would have made these very bytes from it. An older copy that no other
    answer can be mistaken for stays named, and no text, id or digest is normalised to decide."""
    import os
    from pathlib import Path

    from ouroboros.observability import preserve_undelivered_output
    from ouroboros.terminal_projection import _answer_copy

    lf = "Нашёл две строки.\n\n  Проверяю вторую.\n"
    crlf = lf.replace("\n", "\r\n")
    path = preserve_undelivered_output(tmp_path, "t1", crlf)
    lf_receipt = {"delivery_id": "final:t1:lf", "preserved_path": path, "text": lf}
    crlf_receipt = {"delivery_id": "final:t1:crlf", "preserved_path": path, "text": crlf}
    other = {"delivery_id": "final:t1:other", "preserved_path": path, "text": "Другой ответ.\n"}

    def named(receipt, text, *rivals):
        return _answer_copy(tmp_path, "t1", receipt, [receipt, *rivals], text)

    monkeypatch.setattr(os, "linesep", "\r\n")
    assert named(crlf_receipt, crlf, lf_receipt) == path  # byte for byte this answer
    assert named(lf_receipt, lf, crlf_receipt) is None  # the translation of this one is that one's exact copy
    Path(path).write_bytes(lf.encode("utf-8"))  # now the LF text was the one written
    assert named(lf_receipt, lf, crlf_receipt) == path
    assert named(crlf_receipt, crlf, lf_receipt) is None
    # An older copy: an LF answer a Windows text write saved as CRLF. Unrelated answers under the path do not hide it;
    # the same answer's other receipt (a copy of its own row) is not a rival.
    Path(path).write_bytes(crlf.encode("utf-8"))
    assert named(lf_receipt, lf, other) == path
    assert named(dict(lf_receipt), lf, {**lf_receipt}, other) == path
    assert named(lf_receipt, lf, {**crlf_receipt, "text": None}) == path  # a rival with no text proves nothing
    # The shared CRLF file may have been written before the other answer's path was stamped.
    for unstamped in ({"preserved_path": ""}, {}):
        assert named(lf_receipt, lf, {"text": crlf, **unstamped}) is None
        assert named(lf_receipt, lf, {"text": other["text"], **unstamped}) == path
        assert named(crlf_receipt, crlf, {"text": lf, **unstamped}) == path  # exact bytes
    monkeypatch.setattr(os, "linesep", "\n")
    assert named(lf_receipt, lf, crlf_receipt) is None  # no translation exists here: only the exact twin is named
    assert named(crlf_receipt, crlf, lf_receipt) == path


def test_other_terminals_keep_their_own_words(tmp_path):
    from supervisor.terminal_delivery import delivery_id_for
    from tests.test_child_terminal_incident_placement import _worker_final

    task = {"id": "ordinary", "chat_id": 1}
    answer = "  The answer is 42.\n"
    for origin, text in (("model_final", answer), ("host_notice", "Ordinary failure")):
        event = _worker_final(tmp_path, task, origin=origin, text=text, terminal_provider_notice="Other diagnostic")
        assert event["text"] == text and event["delivery_id"] == delivery_id_for(task["id"], text)
        assert (event.get("role") == "system") is (origin == "host_notice")
        assert "notice" not in event.get("progress_meta", {})


def test_a_refused_start_and_an_ended_call_compare_in_one_unit():
    start, call = refused_start_row(), ended_call_row()
    # An input limit is compared with the input alone: nothing names the frame's total (the limit plus the reserve).
    assert "300,000 input tokens" in start["text"] and "272,000-token input limit" in start["text"]
    assert "No reliable retry size" in start["text"] and "does not enlarge the provider's window" in start["text"]
    assert start["notice"]["values"] == {"estimate": "300,000", "limit": "272,000"}
    assert "Measured, in tokens: input 300,000" in start["notice"]["details"]
    assert start["notice"]["step"] == "larger_window" and "296,576" not in start["text"] + start["notice"]["details"]
    assert call["text"] == ("The call on Synthetic · Voice ended: this room needs 300,000 tokens of input, and the "
                            "selected model takes 272,000 on this route today. Its transcript is in this room.")
    assert call["notice"]["step"] == "open_calls"

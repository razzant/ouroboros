"""Antigravity's two local views of one input, with synthetic rows and no transport."""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.test_desktop_agents_skill import _wrapped

CHAT = "synthetic-chat"
REF = "dag-123456789abc"
ANSWER = {"step_index": 12, "type": "PLANNER_RESPONSE", "source": "MODEL", "status": "DONE", "content": "Done."}


def _append(path, *rows):
    with path.open("ab") as stream:
        for row in rows:
            stream.write(row if isinstance(row, bytes) else (json.dumps(row) + "\n").encode())


@pytest.fixture
def chat(tmp_path, monkeypatch, request):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "skills"))
    monkeypatch.setenv("CLAUDEXOR_OPERATOR_HOME", str(tmp_path))
    from desktop_agents.lib import antigravity as ag, common as c

    summary = {"conversation_id": CHAT, "status": "IDLE", "not_fully_idle": 0, "killed": 0}
    monkeypatch.setattr(ag, "_summaries", lambda *args, **kwargs: [summary])
    log = ag.transcript(CHAT)
    log.parent.mkdir(parents=True)
    full = log.with_name("transcript_full.jsonl")
    for path in (log, full):
        _append(path, {**ANSWER, "step_index": 10})
    # Build the retained parts to known byte lengths, independently of the reader's slicing.
    left, right, edge = getattr(request, "param", (1, 0, "Я"))
    opening, closing = _wrapped("|").split("|")
    head = c.header("Synthetic", REF, 1) + "\n" + "начало " * 120
    head += "a" * (2048 - left - len((opening + head).encode()))
    tail = "конец " * 160
    tail += "b" * (2048 - right - len((tail + closing).encode()))
    middle = edge + "only in the original" + "мир\n" * 240 + edge
    text = head + middle + tail
    row = {"step_index": 11, "type": "SYSTEM_MESSAGE", "source": "SYSTEM", "status": "DONE",
           "created_at": "2001-02-03T04:05:06.123Z", "content": _wrapped(text)}
    short = {**row, "truncated_fields": ["content"],
             "content": _wrapped(f"{head}\n<truncated {len(middle.encode())} bytes>\n{tail}")}
    mark = {**ag.watermark(summary), "letter_sha256": c.letter_digest(text)}

    def look(position=mark):
        result = ag.progress(json.loads(json.dumps(position)), REF, CHAT)
        saved = json.dumps(result, ensure_ascii=False)
        assert "only in the original" not in saved and "начало" not in saved
        return result

    return SimpleNamespace(ag=ag, c=c, log=log, full=full, row=row, short=short, mark=mark, look=look, summary=summary)


@pytest.mark.parametrize("chat", [(0, 0, "Я"), (1, 0, "Я"), (0, 1, "Я"),
                                  (1, 3, "🦉"), (2, 2, "🦉"), (3, 1, "🦉")], indirect=True)
def test_only_whole_utf8_characters_survive_at_each_end_of_the_envelope(chat):
    _append(chat.log, chat.short, ANSWER)
    _append(chat.full, chat.row)
    state, reply, mark = chat.look()
    assert (state, reply, mark["took"]) == ("replied", "Done.", True)


def test_late_full_row_keeps_the_original_reply_boundary_and_costs_no_idle_rereads(chat, monkeypatch):
    chat.full.unlink()
    chat.mark.update(chat.ag.watermark(chat.summary))  # no full log at send time
    _append(chat.log, chat.short, ANSWER, {"type": "USER_INPUT"}, {**ANSWER, "content": "Another answer."})
    state, text, mark = chat.look()
    assert (state, text, mark["offset"]) == ("queued", None, chat.mark["offset"])
    _append(chat.full, json.dumps(chat.row).encode())
    state, text, mark = chat.look(mark)
    assert (state, text, mark.get("took")) == ("queued", None, None)
    with monkeypatch.context() as patch:
        def unexpected(*args, **kwargs):
            pytest.fail("unchanged files should need metadata only")

        patch.setattr(chat.ag, "open_confined_file", unexpected)
        patch.setattr(chat.c, "jsonl_after", unexpected)
        assert chat.look(mark) == ("queued", None, mark)
    _append(chat.full, b"\n")
    state, text, mark = chat.look(mark)
    assert (state, text, mark["took"]) == ("replied", "Done.", True)


def test_full_log_leading_the_short_one_cannot_supply_a_take_or_an_answer_alone(chat):
    _append(chat.full, chat.row, {**ANSWER, "content": "Full log only."})
    assert chat.look()[:2] == ("queued", None)
    _append(chat.log, chat.short)
    state, text, mark = chat.look()
    assert (state, text, mark["took"]) == ("running", None, True)
    _append(chat.log, ANSWER)
    assert chat.look(mark)[:2] == ("replied", "Done.")


@pytest.mark.parametrize("pages", [1, 4])
def test_a_quote_with_the_same_ref_does_not_hide_a_later_take(chat, monkeypatch, pages):
    monkeypatch.setattr(chat.c, "TAIL_BYTES", 50_000)
    fake = {**chat.short, "step_index": 10}
    _append(chat.log, fake, chat.short, ANSWER)
    _append(chat.full, {**chat.row, "step_index": 10, "content": chat.row["content"] + " extra"})
    if pages > 1:
        _append(chat.full, {"content": "x" * 120_000})
    _append(chat.full, chat.row)
    windows, read = [], chat.ag._full_window

    def page(handle, start):
        windows.append(start)
        return read(handle, start)

    monkeypatch.setattr(chat.ag, "_full_window", page)
    mark = chat.mark
    for _ in range(pages - 1):
        start = mark["full_at"][2]
        state, reply, mark = chat.look(mark)
        assert (state, reply, mark.get("took")) == ("queued", None, None)
        assert 0 < mark["full_at"][2] - start <= chat.c.TAIL_BYTES
    state, reply, mark = chat.look(mark)
    assert len(windows) == pages
    assert (state, reply, mark["took"]) == ("ambiguous", None, True)


def test_a_saved_watch_without_a_full_position_uses_the_bounded_tail(chat):
    chat.mark.pop("full_at")
    _append(chat.full, chat.row)
    _append(chat.log, chat.short, ANSWER)
    assert chat.look()[:2] == ("replied", "Done.")


@pytest.mark.parametrize("mixed", ["busy", "unknown", "other-input", "gap"])
def test_shared_turn_confirms_take_in_the_outbox_without_assigning_a_reply(chat, tmp_path, mixed):
    from desktop_agents.lib.service import Service

    if mixed in ("busy", "unknown"):
        chat.mark["pre_send_state"] = mixed
    else:
        _append(chat.log, {"type": "USER_INPUT"} if mixed == "other-input" else b"invalid\n")
    service = Service(tmp_path / "outbox")
    service.outbox.begin(program="antigravity", session_id=CHAT, corr_id=REF, delivery="now", missed_now=True,
                         return_to={"chat_id": 1}, pre_send_watermark=chat.mark)
    record = service.outbox.transition(REF, state="waiting_reply", carrier="watcher", status="sent_unconfirmed")
    _append(chat.log, chat.short, ANSWER)
    assert service._check(record, carrier="watcher")["state"] == "waiting_reply"
    _append(chat.full, chat.row)
    service._check(service.outbox.get(REF), carrier="watcher")
    result = service.read(correlation_id=REF, ctx=SimpleNamespace(current_chat_id=1))["correlation"]
    assert (result["letter_taken"], result["turn_effect"], result["reply_status"]) == (True, "unknown", "ambiguous")
    assert (result["status"], result["placement_status"]) == ("missed_now", "reply_ambiguous")
    assert "reply_text" not in result and "only in the original" not in json.dumps(service.outbox.get(REF))


@pytest.mark.parametrize("case", ["sha", "no-digest", "step", "bool-step", "time", "source", "type", "status",
                                  "sender", "priority", "opening", "tail", "still-short", "unmarked", "prefix-only",
                                  "head", "suffix", "marker", "count", "leading-zero", "shifted-cut", "surrogate",
                                  "user-quote", "model-quote", "duplicate-step", "wrong-chat", "before-send"])
def test_incomplete_or_unrelated_proof_is_not_a_take(chat, case):
    short, full = chat.short, chat.row
    if case == "sha":
        full["content"] = full["content"].replace("original", "forgery!")
    elif case == "no-digest":
        chat.mark.pop("letter_sha256")
    elif case == "step":
        full["step_index"] += 1
    elif case == "bool-step":
        short["step_index"], full["step_index"] = 1, True
    elif case == "time":
        full["created_at"] = "2026-01-02T00:00:01Z"
    elif case in ("source", "type", "status"):
        full[case] = {"source": "SYSTEM_SDK", "type": "USER_INPUT", "status": "RUNNING"}[case]
    elif case in ("sender", "priority", "opening"):
        old, new = {"sender": ("sender=system", "sender=friend"), "priority": ("HIGH", "NONE"),
                    "opening": ("The following", "The preceding")}[case]
        for row in (short, full):
            row["content"] = row["content"].replace(old, new)
    elif case == "tail":
        full["content"] += "\nmore"
    elif case == "still-short":
        full["truncated_fields"] = ["content"]
    elif case == "unmarked":
        short.pop("truncated_fields")
    elif case == "prefix-only":
        short["content"] = full["content"][:2500]
    elif case in ("head", "suffix", "marker", "leading-zero"):
        old, new = {"head": ("начало", "замена"), "suffix": ("конец", "слово"), "marker": ("bytes>", "bytes >"),
                    "leading-zero": ("<truncated ", "<truncated 0")}[case]
        short["content"] = short["content"].replace(old, new, 1)
    elif case in ("count", "shifted-cut"):
        head, rest = short["content"].split("\n<truncated ")
        size, tail = rest.split(" bytes>\n")
        if case == "shifted-cut":
            head = head[:-1]  # correct count, but one whole ASCII byte was wrongly omitted
        short["content"] = f"{head}\n<truncated {int(size) + 1} bytes>\n{tail}"
    elif case == "surrogate":
        full["content"] = full["content"].replace("original", "\ud800")
    elif case in ("user-quote", "model-quote"):
        short["type"] = "USER_INPUT" if case == "user-quote" else "PLANNER_RESPONSE"
    elif case == "duplicate-step":
        _append(chat.full, {**full, "content": "conflicting version"})
    elif case == "wrong-chat":
        other = chat.ag.transcript("other")
        other.parent.mkdir(parents=True)
        _append(other.with_name(chat.full.name), full)
        chat.mark["full_path"] = str(other.with_name(chat.full.name))
        full = {"type": "USER_INPUT"}
    _append(chat.full, full)
    if case == "before-send":
        chat.mark.update(chat.ag.watermark(chat.summary))
    _append(chat.log, short, {**ANSWER, "content": "I got " + REF})
    state, reply, mark = chat.look()
    assert (state, reply, mark.get("took")) == ("queued", None, None)


def test_small_letters_do_not_read_the_full_log(chat, monkeypatch):
    text = chat.c.header("Example", REF, 1) + "\nShort"
    chat.mark["letter_sha256"] = chat.c.letter_digest(text)
    monkeypatch.setattr(chat.ag, "open_confined_file", lambda *_: pytest.fail("unexpected full read"))
    _append(chat.log, {**chat.row, "content": _wrapped(text)}, ANSWER)
    assert chat.look()[:2] == ("replied", "Done.")


def test_substituted_path_does_not_open_another_chats_log(chat, monkeypatch):
    chat.mark["path"] = str(chat.ag.transcript("another"))
    monkeypatch.setattr(chat.ag, "_file", lambda *_: pytest.fail("unexpected lookup"))
    assert chat.look() == ("queued", None, chat.mark)


@pytest.mark.skipif(os.name == "nt", reason="symlink creation needs a Windows privilege")
def test_a_link_to_another_transcript_never_supplies_the_missing_words(chat):
    other = chat.full.with_name("another")
    chat.full.rename(other)
    _append(other, chat.row)
    chat.full.symlink_to(other)
    _append(chat.log, chat.short, ANSWER)
    assert not chat.look()[2].get("took")


def test_rotation_of_the_short_log_keeps_only_the_known_next_step(chat):
    chat.log.rename(chat.log.with_name("closed"))
    _append(chat.log, chat.short, ANSWER)
    _, _, waiting = chat.look()
    _append(chat.full, chat.row)
    assert chat.look(waiting)[:2] == ("replied", "Done.")


@pytest.mark.parametrize("earlier", [{"type": "USER_INPUT"}, b"invalid\n", {"source": "MODEL"}])
def test_lag_then_rotation_preserves_competing_activity(chat, earlier):
    _append(chat.log, earlier, chat.short)
    state, reply, waiting = chat.look()
    assert (state, reply, waiting.get("took")) == ("queued", None, None)
    chat.log.rename(chat.log.with_name("retired"))
    _append(chat.log, chat.short, ANSWER)
    _append(chat.full, chat.row)
    state, reply, mark = chat.look(waiting)
    assert (state, reply, mark.get("took")) == ("ambiguous", None, True)
    assert waiting["mixed"]


@pytest.mark.parametrize("barrier", [{"type": "USER_INPUT", "step_index": 12}, b"invalid\n"], ids=["input", "gap"])
@pytest.mark.parametrize("change", ["replace", "rewrite", "append"])
def test_lag_keeps_a_boundary_after_the_short_letter(chat, barrier, change):
    _append(chat.log, chat.short)
    _, _, waiting = chat.look()
    _append(chat.log, barrier)
    state, reply, waiting = chat.look(waiting)
    assert (state, reply, waiting.get("took")) == ("queued", None, None)
    if change == "replace":
        chat.log.rename(chat.log.with_name("retired"))
        _append(chat.log, chat.short)
    elif change == "rewrite":  # same inode, longer file, same letter at the same position
        with chat.log.open("r+b") as handle:
            handle.truncate(chat.mark["offset"])
        _append(chat.log, chat.short)
    _append(chat.log, {**ANSWER, "step_index": 13, "content": "Shared answer."})
    _append(chat.full, chat.row)
    state, reply, mark = chat.look(waiting)
    assert (state, reply, mark.get("took")) == ("ambiguous", None, True)
    assert mark["turn_effect"] == "unknown"
    assert "Shared answer." not in json.dumps(mark)


@pytest.mark.parametrize("truncate", [False, True], ids=["ordinary", "truncate-before-letter"])
def test_reply_appended_while_the_full_letter_lags_is_still_separate(chat, truncate):
    if truncate:  # the answer will grow the new log past the old send position
        prior = json.dumps({**ANSWER, "step_index": 10}).ljust(len(json.dumps(chat.short)) + 1)
        chat.log.write_bytes(prior.encode() + b"\n")
        chat.mark.update(chat.ag.watermark(chat.summary))
        chat.log.write_bytes(b"")
    _append(chat.log, chat.short)
    _, _, waiting = chat.look()
    _append(chat.log, ANSWER)
    state, reply, waiting = chat.look(waiting)
    assert (state, reply, waiting.get("took")) == ("queued", None, None)
    _append(chat.log, {"type": "USER_INPUT"}, {**ANSWER, "content": "Someone else's answer."})
    _append(chat.full, chat.row)
    assert chat.look(waiting)[:2] == ("replied", "Done.")


@pytest.mark.parametrize("initial", ["busy", "unknown"])
def test_empty_rotation_keeps_watching_for_a_take_only(chat, initial):
    chat.mark.update(pre_send_state=initial, after_reply=None)
    chat.log.rename(chat.log.with_name("retired"))
    chat.log.touch()
    state, reply, waiting = chat.look()
    assert (state, reply, waiting.get("mixed")) == ("queued", None, True)
    _append(chat.log, chat.short, ANSWER)
    _append(chat.full, chat.row)
    state, reply, mark = chat.look(waiting)
    assert (state, reply, mark.get("took")) == ("ambiguous", None, True)


def test_append_after_full_check_keeps_the_reply(chat, monkeypatch):
    _append(chat.log, chat.short)
    _append(chat.full, chat.row)
    check = chat.ag._full_letter

    def growing(*args):
        result = check(*args)
        _append(chat.log, ANSWER)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(chat.ag, "_full_letter", growing)
        state, reply, mark = chat.look()
    assert state in ("queued", "running") and reply is None and not mark.get("mixed")
    assert chat.look(mark)[:2] == ("replied", "Done.")


def test_rotation_during_the_full_read_cannot_attribute_an_answer(chat, monkeypatch):
    _append(chat.log, chat.short, ANSWER)
    _append(chat.full, chat.row)
    read = chat.ag._full_window

    def replacing(*args):
        result = read(*args)
        assert result[0] == [chat.row]
        chat.full.rename(chat.full.with_name("retired"))
        _append(chat.full, {**chat.row, "content": "Another input."})
        return result

    monkeypatch.setattr(chat.ag, "_full_window", replacing)
    state, reply, mark = chat.look()
    assert chat.full.with_name("retired").exists()
    assert (state, reply, mark.get("took")) == ("queued", None, None)


def test_full_log_rotation_after_a_lag_keeps_take_and_withholds_reply(chat):
    _append(chat.log, chat.short, ANSWER)
    _, _, waiting = chat.look()
    chat.full.rename(chat.full.with_name("retired"))
    _append(chat.full, chat.row)
    state, reply, mark = chat.look(waiting)
    assert (state, reply, mark["took"]) == ("ambiguous", None, True)


def test_full_record_must_begin_on_a_line_boundary(chat):
    _append(chat.full, b"partial")
    chat.mark.update(chat.ag.watermark(chat.summary))
    _append(chat.log, chat.short, ANSWER)
    _append(chat.full, chat.row)
    assert not chat.look()[2].get("took")


def test_a_second_short_copy_after_the_take_prevents_a_separate_reply(chat):
    _append(chat.full, chat.row)
    _append(chat.log, chat.short)
    state, _, mark = chat.look()
    assert state == "running" and mark["took"]
    _append(chat.log, ANSWER, {**chat.short, "step_index": 13})
    assert chat.look(mark)[:2] == ("ambiguous", None)


def test_one_bounded_window_per_look_even_when_an_earlier_tool_filled_the_log(chat, monkeypatch):
    monkeypatch.setattr(chat.c, "TAIL_BYTES", 50_000)
    _append(chat.log, chat.short, ANSWER)
    _append(chat.full, {"step_index": 9, "content": "x" * 47_000}, chat.row)
    state, _, mark = chat.look()
    assert state == "queued" and not mark.get("took")
    assert chat.look(mark)[:2] == ("replied", "Done.")

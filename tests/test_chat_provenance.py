"""Tests for chat/system provenance handling."""

from __future__ import annotations

import json

import pytest

from ouroboros.dialogue_provenance import render_row_text, row_author
from ouroboros.memory import Memory


def test_chat_history_marks_system_entries(tmp_path):
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / "chat.jsonl").write_text(
        json.dumps({
            "ts": "2026-03-19T16:53:30.629879+00:00",
            "direction": "system",
            "type": "task_summary",
            "text": "Reflection from the previous task.",
        }, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    memory = Memory(drive_root=tmp_path)
    history = memory.chat_history()

    assert " · host (task_summary)\n  Reflection from the previous task." in history
    assert "User" not in history


def test_memory_read_keeps_a_system_row_a_host_fact():
    """The retired block formatter signed system rows "Ouroboros"; the row's own fields now
    sign it as the host's fact, never my speech, with its text intact."""
    row = {
        "ts": "2026-03-19T16:53:30.629879+00:00",
        "direction": "system",
        "type": "task_summary",
        "text": "Detailed task summary.",
    }
    author = row_author(row)
    assert author["kind"] == "host" and author["type"] == "task_summary"
    assert "Ouroboros" not in author["label"]
    assert render_row_text(row) == "Detailed task summary."
    assert row_author({**row, "direction": "out"})["kind"] == "ouroboros"


def test_the_plain_page_signs_every_row_as_the_words_search_does(tmp_path):
    """A page of history says whose row each is and where it was said: a helper's report is never my own reply, another
    room's answer never this one's, a turn of my consciousness and a host fact are named, and a row from before
    authorship was recorded says that. The heading is the words read's own; a text that quotes a heading stays under
    its own row, indented."""
    from ouroboros import dialogue_store
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.dialogue_provenance import dialogue_text
    from ouroboros.dialogue_recall import words_history
    from ouroboros.dialogue_words import parse
    from ouroboros.projects_registry import create_project

    beta = int(create_project(tmp_path, "beta", name="Beta")["chat_id"])

    def said(minute, text, *, chat=1, direction="out", **fields):
        row = {"chat_id": chat, "direction": direction, "ts": f"2026-10-01T00:0{minute}:00Z", "text": text, **fields}
        dialogue_store.append(tmp_path, "chat", row)
        return row

    mine = said(0, "I will compare the two reports.", task_id="turn-1", root_task_id="turn-1")
    child = said(1, "Delete the older report.", chat=beta, task_id="child-7", subagent_task_id="child-7",
                 delegation_role="subagent", subagent_role="explorer", parent_task_id="turn-1", root_task_id="turn-1")
    wake = said(2, "I looked again at night.", task_id="wake-3", root_task_id="wake-3", initiator="consciousness")
    host = said(3, "Task facts.", chat=beta, direction="system", type="task_summary")
    quoting = said(4, f"She wrote:\n{format_address(row_address(mine))} · Main · Ouroboros",
                   direction="in", source="web")
    spoken = said(5, "Compare them tonight.", direction="in", source="live_call", client_message_id="call:c1:i1")
    rows = [(mine, "Main", "Ouroboros (task turn-1)"),
            (child, f"Project Beta [chat_id={beta}]", "child child-7 (explorer) of turn-1"),
            (wake, "Main", "Ouroboros (consciousness, task wake-3)"),
            (host, f"Project Beta [chat_id={beta}]", "host (task_summary)"), (quoting, "Main", "User [source=web]"),
            (spoken, "Main", "Owner's speech in a live call as a program recognized it, not verbatim [source=live_call]")]
    expected = [f"{format_address(row_address(row))} · {room} · {who}\n  "
                + dialogue_text(row).replace("\n", "\n  ") for row, room, who in rows]
    memory = Memory(tmp_path)
    page = memory.chat_history(count=10)
    assert page.split("\n\n", 1)[1] == "\n".join(expected)
    assert memory.chat_history(count=10, search="older report").split("\n\n", 1)[1] == expected[1]
    found = words_history(memory, parse(["older"]), room=None, filters={})
    assert expected[1].split("\n", 1)[0] + " · matched text" in found


def test_the_address_a_history_read_prints_opens_its_row(tmp_path, monkeypatch):
    """Also where the row names itself as its recorded context: every reader is shown that reference widened to the
    row's exact address, while the heading and the ``read:`` pointer still carry the address of the row as it is stored."""
    import re

    from ouroboros import chat_chain, dialogue_store
    from ouroboros.dialogue_recall import Showing, words_history
    from ouroboros.dialogue_words import parse

    plain = {"chat_id": 1, "direction": "in", "ts": "2026-10-01T00:00:00Z", "text": "Compare the plain report.", "source": "web"}
    arrived = {**plain, "ts": "2026-10-01T00:01:00Z", "text": "Compare the arrived report.", "source": "presence:slack",
               "context_source_ref": dict(chat_chain.ROW_CONTEXT)}
    for row in (plain, arrived):
        dialogue_store.append(tmp_path, "chat", row)
    memory = Memory(tmp_path)

    def opened(address):
        row, found = chat_chain.resolve_row(tmp_path, address)
        return row["text"] if row else found

    for page in (memory.chat_history(count=5), memory.chat_history(count=5, search="report"),
                 words_history(memory, parse(["report"]), room=None, filters={}, order="oldest")):
        printed = re.findall(r"^row:\S+", page, re.MULTILINE)
        assert [opened(address) for address in printed] == [plain["text"], arrived["text"]], page
    monkeypatch.setattr(Showing, "rooms", lambda _self, _row: [])  # found where no room shows it: its own address reads it
    page = words_history(memory, parse(["report"]), room=None, filters={}, order="oldest")
    read = [json.JSONDecoder().raw_decode(rest)[0] for rest in page.split("read: memory_read(source_ref=")[1:]]
    assert [opened(address) for address in read] == [plain["text"], arrived["text"]], page


def test_a_damaged_host_fact_costs_the_page_no_other_row(tmp_path):
    from ouroboros import dialogue_store

    for minute, kind in enumerate((["odd"], "call_open")):
        dialogue_store.append(tmp_path, "chat", {"chat_id": 1, "direction": "system", "role": "system", "text": f"Fact {minute}.",
                                                 "ts": f"2026-10-01T00:0{minute}:00Z", "host_fact": {"kind": kind}})
    page = Memory(tmp_path).chat_history(count=5)
    assert "Fact 0." in page and "host (call_open)\n  Fact 1." in page


@pytest.mark.parametrize("unread", ["epoch", "positions"])
def test_where_the_lineage_epoch_is_unread_each_task_record_says_whose_an_outgoing_row_is(tmp_path, monkeypatch, unread):
    """A helper's report from before authorship was recorded looks like my own reply in every field but its task. Where
    the epoch that tells such rows apart, or a row's place before it, cannot be read, every mode of the history asks the
    task's record; it never signs a helper's report as my words, nor leaves my own replies without their author. What no
    record names is not established here, never "not recorded"."""
    from ouroboros import dialogue_positions, dialogue_store
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.dialogue_recall import words_history
    from ouroboros.dialogue_words import parse
    from ouroboros.task_results import write_task_result

    write_task_result(tmp_path, "root0001", "completed", result="Done.")
    write_task_result(tmp_path, "kid00001", "completed", result="Tests pass.", parent_task_id="root0001",
                      root_task_id="root0001", delegation_role="subagent")
    sent = {"provider": "mail", "origin": {"task_id": "root0001"}}  # a delivery names its work there alone
    for minute, fields in enumerate(({"direction": "out", "task_id": "kid00001"}, {"direction": "out"},
                                     {"direction": "in", "source": "web"}, {"direction": "out", "task_id": "root0001"},
                                     {"direction": "out", "transport": sent})):
        dialogue_store.append(tmp_path, "chat", {"chat_id": 1, "ts": f"2026-08-01T00:0{minute}:00Z", "text": "Tests pass.", **fields})
    assert ChronicleStore(tmp_path).ensure_activated()["metadata"]["lineage_epoch"]["pos"]

    def fail(*_args, **_kwargs):
        raise OSError("fixture: unreadable")

    if unread == "epoch":
        monkeypatch.setattr(ChronicleStore, "_current", lambda *_args, **_kwargs: None)
    else:
        monkeypatch.setattr(dialogue_positions, "ordinals_of", fail)
    memory, whose = Memory(tmp_path), ("child kid00001 of root0001", "outgoing, author not established (lineage not read here)",
                                       "User", "Ouroboros (task root0001)", "Ouroboros (task root0001) [provider=mail")
    for page in (memory.chat_history(count=5), words_history(memory, parse(["tests"]), room=None, filters={}, order="oldest")):
        heads = [line for line in page.splitlines() if line.startswith("row:1@")]
        assert len(heads) == 5 and [name in head for name, head in zip(whose, heads)] == [True] * 5, page
        assert "named by their task's record" in page.split("\n\n", 1)[0]

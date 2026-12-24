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
    rows = [(mine, "Main", "Ouroboros (task turn-1)"),
            (child, f"Project Beta [chat_id={beta}]", "child child-7 (explorer) of turn-1"),
            (wake, "Main", "Ouroboros (consciousness, task wake-3)"),
            (host, f"Project Beta [chat_id={beta}]", "host (task_summary)"), (quoting, "Main", "User [source=web]")]
    expected = [f"{format_address(row_address(row))} · {room} · {who}\n  "
                + dialogue_text(row).replace("\n", "\n  ") for row, room, who in rows]
    memory = Memory(tmp_path)
    page = memory.chat_history(count=10)
    assert page.split("\n\n", 1)[1] == "\n".join(expected)
    assert memory.chat_history(count=10, search="older report").split("\n\n", 1)[1] == expected[1]
    found = words_history(memory, parse(["older"]), room=None, filters={})
    assert expected[1].split("\n", 1)[0] + " · matched text" in found


@pytest.mark.parametrize("unread", ["epoch", "positions"])
def test_an_old_outgoing_row_is_nobodys_where_its_lineage_cannot_be_read(tmp_path, monkeypatch, unread):
    """A row from before authorship was recorded is mine, a helper's or unknown by the epoch at its position alone. Where
    either was not read, every mode of the history says that, and signs nothing as my own words."""
    from ouroboros import dialogue_positions, dialogue_store
    from ouroboros.chat_references import LINEAGE_UNREAD_AUTHOR
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.dialogue_recall import words_history
    from ouroboros.dialogue_words import parse

    for minute, fields in enumerate(({"direction": "out"}, {"direction": "out", "task_id": "kid", "subagent_task_id": "kid",
                                                            "parent_task_id": "root"}, {"direction": "in", "source": "web"})):
        dialogue_store.append(tmp_path, "chat", {"chat_id": 1, "ts": f"2026-08-01T00:0{minute}:00Z", "text": "Tests pass.", **fields})
    assert ChronicleStore(tmp_path).ensure_activated()["metadata"]["lineage_epoch"]["pos"]

    def fail(*_args, **_kwargs):
        raise OSError("fixture: unreadable")

    if unread == "epoch":
        monkeypatch.setattr(ChronicleStore, "_current", lambda *_args, **_kwargs: None)
    else:
        monkeypatch.setattr(dialogue_positions, "ordinals_of", fail)
    memory = Memory(tmp_path)
    for page in (memory.chat_history(count=5), words_history(memory, parse(["tests"]), room=None, filters={}, order="oldest")):
        heads = [line for line in page.splitlines() if line.startswith("row:1@")]
        assert [who in head for who, head in zip((LINEAGE_UNREAD_AUTHOR, "child kid of root", "User"), heads)] == [True] * 3, page
        assert "Ouroboros" not in "".join(heads) and "lineage" in page.split("\n\n", 1)[0]

"""Every memory reader retains where a reported message went and what is known."""
from __future__ import annotations

import json

import pytest

from ouroboros.dialogue_provenance import row_author
from ouroboros.memory import Memory
from ouroboros.utils import append_jsonl


def _chronicle_view(row):
    """One chat row as ``memory_read`` renders it — the successor of the retired block formatter."""
    from ouroboros import chat_chain
    from ouroboros.tools.chronicle import _row_line

    header, text = _row_line(chat_chain.row_address(row), row, 0, {})
    return f"{header} {text}"


def _history_line(row):
    """The entry ``chat_history`` prints for the row, on its own page and with the words mode's heading."""
    from ouroboros.dialogue_provenance import RoomLabelResolver, dialogue_text
    from ouroboros.dialogue_recall import row_signature

    return f"{row_signature(row, row_author(row), [], RoomLabelResolver())}\n  {dialogue_text(row)}"


def _view_line(row):
    """The line the memory view prints for an open row of lane 1 (``memory_view._spoken``)."""
    from ouroboros import chat_chain
    from ouroboros.dialogue_provenance import render_memory_row

    return render_memory_row(chat_chain.row_address(row), row, author=row_author(row), indent="  ")


def _row(state):
    return {
        "ts": "2026-01-02T03:04:05Z", "direction": "out", "chat_id": 73,
        "text": "The exact message", "source": "presence:chat-provider",
        "transport": {"provider": "chat-provider", "account_id": "account-1",
                      "conversation_id": "direct-7", "thread_id": "thread-2",
                      "delivery": {"state": state, "delivery_id": "request-3", "part_id": "0"}},
    }


@pytest.mark.parametrize("state,label", [
    ("delivered", "delivery=delivered"),
    ("authored", "delivery=authored (delivery unconfirmed)"),
    ("accepted", "delivery=accepted (provider acceptance only)"),
])
def test_outgoing_destination_and_state_survive_all_memory_views(tmp_path, state, label):
    row = _row(state)
    memory = Memory(tmp_path)
    append_jsonl(tmp_path / "logs/chat.jsonl", row)
    for view in (_view_line(row), memory.chat_history(count=10), _chronicle_view(row)):
        assert "The exact message" in view
        assert "provider=chat-provider" in view
        assert "account=account-1" in view
        assert "conversation=direct-7" in view
        assert "thread=thread-2" in view
        assert label in view


@pytest.mark.parametrize("state", ["failed", "uncertain"])
def test_failed_send_is_a_system_fact_not_confirmed_speech(state):
    row = {**_row(state), "direction": "system", "type": "presence_delivery"}
    for view in (_history_line(row), _chronicle_view(row)):
        assert "delivery=" + state in view
        assert "conversation=direct-7" in view
        assert "delivery=delivered" not in view
    assert " · host (presence_delivery) [" in _history_line(row)
    author = row_author(row)
    assert author["kind"] == "host" and "Ouroboros" not in author["label"]
    # In the view it is a typed fact of its task's lane-2 line: the state and the address, no JSON.
    from ouroboros import memory_view
    from ouroboros.memory_inventory import row_meta

    assert memory_view._typed_fact(row_meta(row)) == "delivery " + state
    assert memory_view._typed_fact(row_meta({**row, "type": "task_summary"})) == ""


def test_an_ordinary_reply_names_me_without_transport_facts():
    row = {"direction": "out", "ts": "2026-01-02T03:04:05Z", "text": "Hello", "source": "web", "transport": {}}
    assert row_author(row)["label"] == "Ouroboros"  # no transport facts, no suffix
    assert _history_line(row).endswith(" · Ouroboros [source=web]\n  Hello")


def test_attachment_and_mail_receipt_facts_do_not_disappear_from_memory(tmp_path):
    row = {**_row("accepted"), "type": "presence_delivery", "text": ""}
    row["transport"]["message"] = {
        "attachments": [{"filename": "report.pdf", "mime_type": "application/pdf"}],
        "recipients": ["reader@example.org"], "subject": "Requested report",
        "provider_message_id": "provider-42",
    }
    memory = Memory(tmp_path)
    append_jsonl(tmp_path / "logs/chat.jsonl", row)
    for view in (_view_line(row), memory.chat_history(count=10), _chronicle_view(row)):
        assert "Delivery details:" in view and "report.pdf" in view
        assert "reader@example.org" in view and "Requested report" in view
        assert "provider acceptance only" in view
    # Memory text (the view's line and memory_read) carries the details as words, never JSON;
    # chat_history keeps its raw details.
    for view in (_view_line(row), _chronicle_view(row)):
        assert "{" not in view and "[Delivery details: attachments filename report.pdf, mime_type application/pdf; " \
            "provider_message_id provider-42; recipients reader@example.org; subject Requested report]" in view
    assert '"filename": "report.pdf"' in memory.chat_history(count=10)
    assert "report.pdf" in memory.chat_history(count=10, search="report.pdf")
    legacy = {**row, "type": ""}
    assert "Delivery details:" not in _history_line(legacy)


def test_search_and_snapshot_use_the_original_delivery_details(tmp_path):
    from ouroboros import dialogue_store
    from ouroboros.memory import chat_history_filter

    row = {**_row("accepted"), "type": "presence_delivery", "text": ""}
    details = row["transport"]["message"] = {"filename": "report-\udcff.txt"}
    dialogue_store.append(tmp_path, "chat", row)
    matched = []
    assert chat_history_filter({}, "report", root=tmp_path, on_match=lambda _, text: matched.append(text))(row)
    assert json.dumps(details, ensure_ascii=False) in matched[0]  # the search snapshot hashes this text
    memory = Memory(tmp_path)
    page = memory.chat_history(search="\udcff")
    assert page.startswith("Showing 1 of 1") and r"report-\udcff.txt" in page.encode().decode()
    assert memory.chat_history(search=r"\udcff").startswith("(no messages matching query)")


def test_search_and_snapshot_keep_raw_json_fields_of_wordless_events(tmp_path):
    from ouroboros import dialogue_store
    from ouroboros.memory import chat_history_filter

    for value in ("Café-\udcff", r"Café-\udcff"):
        events = [
            {"type": "task_summary", "summary_kind": "host_task_facts", "task_id": "turn",
             "presence_recovery": {"recorded_status": "running"}, "source_text": value, "source_event": {"text": value}},
            {"type": "place_arrival", "direction": "in", "context_source_ref": {"path": value},
             "transport": {"message": {"reaction": {"schema_version": 1, "change": "add",
                            "target": {"message_id": "7", "excerpt": {"text": value}}}}}},
            {"type": "acceptance_late_settlement", "late_evidence": {"detail": value}},
        ]
        matched = []
        matches = chat_history_filter({}, "Café", root=tmp_path, on_match=lambda _, text: matched.append(text))
        for event in events:
            row = {"ts": "2026-01-02T03:04:05Z", "chat_id": 73, "direction": "system", "text": "", **event}
            dialogue_store.append(tmp_path, "chat", row)
            assert matches(row)
        assert [text.count(json.dumps(value, ensure_ascii=False)) for text in matched] == [2, 2, 1]
    memory = Memory(tmp_path)
    for needle, shown in [("\udcff", r'"Café-\udcff"'), (r"\udcff", r'"Café-\\udcff"')]:
        page = memory.chat_history(search=needle)
        assert page.startswith("Showing 3 of 3") and page.encode().decode().count(shown) == 5


def test_private_contact_search_distinguishes_a_recorded_byte_from_literal_backslash_text(tmp_path):
    from ouroboros import dialogue_store
    from ouroboros.memory import chat_history_filter

    contact = {"task_id": "work", "binding_id": "desk", "source_event_id": "event", "label": "Café-\udcff"}
    row = {"ts": "2026-01-02T03:04:05Z", "chat_id": 1, "direction": "out", "type": "main_notice",
           "task_id": "work", "text": "Private update", "presence_contact": contact}
    dialogue_store.append(tmp_path, "chat", row)
    dialogue_store.append(tmp_path, "chat", {**row, "presence_contact": {**contact, "label": r"Café-\udcff"}})
    matched = []
    assert chat_history_filter({}, "Café", root=tmp_path, on_match=lambda _, text: matched.append(text))(row)
    assert '"Café-\udcff"' in matched[0]  # the snapshot fingerprints the original label
    memory = Memory(tmp_path)
    byte = memory.chat_history(search="\udcff")
    literal = memory.chat_history(search=r"\udcff")
    assert byte.startswith("Showing 1 of 1") and r'"Café-\udcff"' in byte.encode().decode()
    assert literal.startswith("Showing 1 of 1") and r'"Café-\\udcff"' in literal.encode().decode()

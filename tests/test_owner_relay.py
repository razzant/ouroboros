"""A relay's authority follows exact retained owner rows, independently of lane."""
import json
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from ouroboros.chat_chain import format_address, row_address
from ouroboros.owner_relay import held_owner_messages, quote_rows, write_relay, select_return
from ouroboros import dialogue_store, store
from ouroboros.loop_round_limits import _drain_incoming_messages
from ouroboros.owner_mailbox import drain_owner_entries
from tests import _dialogue as dialogue_test
from tests._owner_relay_shared import context, continuation_metadata


def source(tmp_path):
    row = {"chat_id": 1, "direction": "in", "ts": "2026-10-01T00:00:00Z", "text": "  exact\nowner words  ",
           "client_message_id": "owner-1", "attachments": []}
    dialogue_store.append(tmp_path, "chat", row)
    return row, format_address(row_address(row))


def test_an_unknown_address_is_refused_and_note_is_never_substituted(tmp_path, monkeypatch):
    from ouroboros.tools.control_relay import _tell_task
    row, handle = source(tmp_path)
    ctx = context(tmp_path, row)
    events = []
    monkeypatch.setattr("ouroboros.tools.control_routing.send_act",
                        lambda ctx, evt, **_kw: events.append(evt) or {"status": "queued"})
    assert "no stored row" in _tell_task(ctx, "receiver", "note", [handle[:-1] + ("0" if handle[-1] != "0" else "1")])
    assert not events
    _tell_task(ctx, "receiver", "my own note", [handle])
    assert events[0]["message"] == "my own note"
    assert events[0]["quotes"][0]["text"] == row["text"]
    assert events[0]["quotes"][0]["source"]["address"] == handle
    _tell_task(ctx, "receiver", "later note")
    assert events[1]["message"] == "later note" and events[1]["quotes"] == []


def test_a_note_quoting_several_messages_keys_its_receipt_on_one_quote_s_own_room_and_id(tmp_path, monkeypatch):
    """The note's receipt names ONE quoted message: an id-less first quote never lends its room to a later one's id."""
    from ouroboros.tools.control_relay import _tell_task
    quotes = [{"text": "Words without an id", "source": {"chat_id": 1, "client_message_id": "", "address": "first"}},
              {"text": "Words in the room", "source": {"chat_id": 42, "client_message_id": "owner-2", "address": "second"}}]
    monkeypatch.setattr("ouroboros.owner_relay.quote_rows", lambda ctx, handles, **_kw: (quotes, ""))
    events = []
    monkeypatch.setattr("ouroboros.tools.control_routing.send_act",
                        lambda ctx, evt, **_kw: events.append(evt) or {"status": "queued"})
    _tell_task(context(tmp_path), "receiver", "context", ["first", "second"])
    assert (events[0]["chat_id"], events[0]["client_message_id"]) == (42, "owner-2")


def test_each_quoted_message_gets_one_receipt_under_its_own_room_and_id(tmp_path):
    """Two rooms' messages may share an id: a steer quoting both writes each its own pair's receipt, the act's own
    message none twice, and a second quote of one message adds none; a quote that names no room gets none in Main."""
    import json
    from supervisor.steering import _steer_receipt
    quotes = [{"source": {"chat_id": 1, "client_message_id": "owner-1"}},
              {"source": {"chat_id": 42, "client_message_id": "owner-1"}},
              {"source": {"chat_id": 42, "client_message_id": "owner-1"}},
              {"source": {"client_message_id": "owner-unplaced"}}]
    evt = {"routing_token": "r1", "relay_id": "r1", "chat_id": 1, "client_message_id": "owner-1", "quotes": quotes,
           "issuer": {"kind": "owner_turn"}}
    _steer_receipt(SimpleNamespace(DRIVE_ROOT=tmp_path), evt, "receiver", target_label="Receiver", status="delivered")
    rows = [json.loads(line) for line in (tmp_path / "logs" / "chat_annotations.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sorted((row["source_chat_id"], row["client_message_id"]) for row in rows) == [(1, "owner-1"), (42, "owner-1")]
    assert {row["routing_token"] for row in rows} == {"r1"}


def test_atomic_relay_is_idempotent_and_note_never_enters_owner_corpus(tmp_path):
    row, handle = source(tmp_path)
    sender = context(tmp_path, row)
    quotes, error = quote_rows(sender, [handle])
    assert not error
    args = dict(relay_id="r1", note="MODEL NOTE", quotes=quotes, chat_id=1, teller_task_id="teller")
    assert write_relay(tmp_path, "receiver", **args)[1]
    assert not write_relay(tmp_path, "receiver", **args)[1]
    assert len(drain_owner_entries(tmp_path, "receiver")) == 1
    with pytest.raises(ValueError, match="different words"):
        write_relay(tmp_path, "receiver", **{**args, "note": "changed"})
    receiver = context(tmp_path)
    receiver.task_id = "receiver"
    messages = []
    _drain_incoming_messages(messages, queue.Queue(), tmp_path, "receiver", None, set(), owner_ctx=receiver)
    assert [r["content"] for r in receiver._owner_directives] == [row["text"]]
    assert "MODEL NOTE" in str(messages)
    assert handle in held_owner_messages(receiver)
    assert select_return(receiver, "")[0]["source"]["chat_id"] == 1
    assert not drain_owner_entries(tmp_path, "receiver")


def test_cross_room_paused_target_keeps_mail_without_resuming_and_dedupes_generation(tmp_path, monkeypatch):
    from supervisor.steering import _handle_steer_task
    from supervisor import queue as q
    row, handle = source(tmp_path)
    quotes, _ = quote_rows(context(tmp_path, row), [handle])
    target = {"id": "receiver", "chat_id": 42, "drive_root": str(tmp_path), "_owner_hold": True}
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={}, PENDING=[target],
                          persist_queue_snapshot=lambda **kw: None)
    monkeypatch.setattr(q, "ACCEPTANCE_FENCES", {"receiver": {"status": "active", "owner_message_generation": 2}})
    event = {"target_task_id": "receiver", "message": "note", "quotes": quotes, "relay_id": "r1",
             "routing_token": "r1", "chat_id": 1, "client_message_id": "owner-1", "issuer": {"kind": "task"}}
    _handle_steer_task(event, ctx)
    _handle_steer_task(event, ctx)
    assert q.ACCEPTANCE_FENCES["receiver"]["owner_message_generation"] == 3
    assert ctx.PENDING == [target] and target["_owner_hold"] is True
    assert len(drain_owner_entries(tmp_path, "receiver")) == 1
    relays = [r for r in dialogue_test.chat_rows(tmp_path) if r.get("type") == "relay_entry"]
    assert len(relays) == 1 and relays[0]["text"] == "note"
    assert relays[0]["relay"]["text"] == row["text"]


def test_empty_return_with_nothing_open_is_ordinary_and_stays_ambiguous_among_several(tmp_path):
    """Grok filled reply_to_relay="" on an ordinary send from a call (27.10) and the owner's message was
    refused twice. With no open relay the empty selector means nothing; among several it is ambiguous."""
    from ouroboros.tools.control_runtime import _send_user_message
    ctx = context(tmp_path)
    assert _send_user_message(ctx, "reply", reply_to_relay="").startswith("OK:")
    assert ctx.pending_events[0]["chat_id"] == 1 and ctx.pending_events[0]["system_type"] == "proactive_message"
    relay = {"relay_id": "r", "source": {"chat_id": 1, "address": "h"}}
    ctx._open_relays = {"r": relay, "s": {**relay, "relay_id": "s"}}
    assert "RELAY_RETURN_UNRESOLVED" in _send_user_message(ctx, "reply", reply_to_relay="")
    assert len(ctx.pending_events) == 1


def test_return_survives_teller_end_and_refuses_ambiguous_or_hidden_sender(tmp_path):
    from ouroboros.tools.control_runtime import _send_user_message
    row, handle = source(tmp_path)
    recipient = context(tmp_path)
    recipient.current_chat_id = 42
    recipient.task_metadata = {"origin_suppressed": True}
    relay = {"relay_id": "r", "source": {"chat_id": 1, "address": handle}}
    recipient._open_relays = {"r": relay, "s": {**relay, "relay_id": "s"}}
    assert "RELAY_RETURN_UNRESOLVED" in _send_user_message(recipient, "answer", reply_to_relay="")
    assert not recipient.pending_events
    recipient.current_chat_id = 0
    assert "hidden" in _send_user_message(recipient, "answer", reply_to_relay="r")
    assert not recipient.pending_events and len(recipient._open_relays) == 2
    recipient.current_chat_id = 42
    assert _send_user_message(recipient, "answer", reply_to_relay="r").startswith("OK:")
    [event] = recipient.pending_events
    assert event["chat_id"] == 1 and event["system_type"] == "relay_reply"
    assert event["progress_meta"]["reply_to"]["snippet"] == "exact owner words"
    assert event["progress_meta"]["reply_to_relay"] == "r"
    assert "r" not in recipient._open_relays and "s" in recipient._open_relays


def test_saved_ack_updates_each_quoted_owner_row(tmp_path):
    from ouroboros.owner_relay import retain_owner_message
    from ouroboros.project_dialogue import latest_chat_annotations
    row, handle = source(tmp_path)
    sender = context(tmp_path, row)
    second = {**row, "client_message_id": "owner-2", "text": "second exact words"}
    retain_owner_message(sender, second)
    quotes, error = quote_rows(sender, [handle, format_address(row_address(second))])
    assert not error
    write_relay(tmp_path, "receiver", relay_id="both", note="context", quotes=quotes,
                chat_id=1, teller_task_id="teller")
    receiver = context(tmp_path)
    receiver.task_id = "receiver"
    events = queue.Queue()
    _drain_incoming_messages([], queue.Queue(), tmp_path, "receiver", events, set(), owner_ctx=receiver)
    annotations = latest_chat_annotations(tmp_path)
    assert all(annotations[key]["status"] == "read" for key in ("owner-1", "owner-2"))
    assert all(annotations[key]["target_task_ids"] == ["receiver"] for key in ("owner-1", "owner-2"))
    assert events.get_nowait()["relay_ack"]["relay_id"] == "both"


def test_revoked_place_owner_row_is_not_quoted_or_relayed(tmp_path):
    """A held place row is rechecked when the account is revoked before delivery."""
    from ouroboros import places
    from ouroboros.owner_relay import inject_relay
    from tests.test_place_owner_author import _place_row

    connected = places.connect_place(tmp_path, connector="bridge", provider="chat", account_id="qa",
                                     label="Team chat")
    places.edit_place(tmp_path, connected.place_id, "confirm_owner_account", author="owner",
                      platform_actor_id="anton", account_id="qa")
    row = _place_row(connected.place_id)
    dialogue_store.append(tmp_path, "chat", row)
    stored = next(entry.row for entry in dialogue_store.iter_rows(tmp_path, "chat"))
    handle = format_address(row_address(stored))
    sender = context(tmp_path, stored)
    assert handle in held_owner_messages(sender)

    places.edit_place(tmp_path, connected.place_id, "revoke_owner_account", author="owner",
                      platform_actor_id="anton", account_id="qa")
    assert quote_rows(sender, [handle])[0] == []

    receiver = context(tmp_path)
    receiver.task_id = "receiver"
    inject_relay(receiver, {"relay": {"relay_id": "r1", "quotes": []},
                            "owner_rows": [stored], "source_task_id": "sender", "text": "note"}, [])
    assert not [row for row in getattr(receiver, "_owner_directives", []) if row.get("source") == "owner_mailbox"]
    assert not held_owner_messages(receiver)


def test_cross_root_relay_validates_source_place_but_holds_on_recipient_root(tmp_path):
    """A relay keeps source-place authority when sender and recipient use different data roots."""
    from ouroboros import places
    from ouroboros.owner_relay import inject_relay
    from tests.test_place_owner_author import _place_row

    source_root, recipient_root = tmp_path / "source", tmp_path / "recipient"
    source_root.mkdir()
    recipient_root.mkdir()
    connected = places.connect_place(source_root, connector="bridge", provider="chat", account_id="qa",
                                     label="Source chat")
    places.edit_place(source_root, connected.place_id, "confirm_owner_account", author="owner",
                      platform_actor_id="anton", account_id="qa")
    row = _place_row(connected.place_id)
    dialogue_store.append(source_root, "chat", row)
    stored = next(entry.row for entry in dialogue_store.iter_rows(source_root, "chat"))
    sender = context(source_root, stored)
    handle = format_address(row_address(stored))
    quotes, error = quote_rows(sender, [handle])
    assert not error
    relay, created = write_relay(recipient_root, "receiver", relay_id="cross", note="note", quotes=quotes,
                                 chat_id=1, teller_task_id="sender", canonical_root=source_root)
    assert created

    receiver = context(recipient_root)
    receiver.task_id = "receiver"
    inject_relay(receiver, relay, [])
    assert [row.get("content") for row in receiver._owner_directives] == [stored["text"]]
    assert handle in held_owner_messages(receiver)

    third_root = tmp_path / "third"
    third_root.mkdir()
    forwarded, error = quote_rows(receiver, [handle])
    assert not error and forwarded[0]["text"] == stored["text"]
    forwarded_entry, created = write_relay(third_root, "receiver", relay_id="cross-again", note="note",
                                            quotes=forwarded, chat_id=1, teller_task_id="receiver",
                                            canonical_root=recipient_root)
    assert created
    third = context(third_root)
    third.task_id = "receiver"
    inject_relay(third, forwarded_entry, [])
    assert [row.get("content") for row in third._owner_directives] == [stored["text"]]


def test_retained_current_quotes_extend_owner_corpus_without_the_note(tmp_path):
    from ouroboros.task_results import write_task_result
    from ouroboros.owner_words import task_owner_words
    row, handle = source(tmp_path)
    quotes, _ = quote_rows(context(tmp_path, row), [handle])
    write_task_result(tmp_path, "receiver", "running", origin_message_text="Original task")
    write_relay(tmp_path, "receiver", relay_id="r", note="NOT OWNER", quotes=quotes,
                chat_id=1, teller_task_id="teller")
    receiver = context(tmp_path)
    receiver.task_id = "receiver"
    _drain_incoming_messages([], queue.Queue(), tmp_path, "receiver", None, set(), owner_ctx=receiver)
    words, absent = task_owner_words(tmp_path, "receiver")
    assert not absent and [r["text"] for r in words] == ["Original task", row["text"]]
    assert "NOT OWNER" not in str(words)


@pytest.mark.parametrize("changed", [False, True])
def test_quoted_file_is_staged_on_the_recipient_drive_with_its_original_hash(tmp_path, changed):
    from ouroboros.chat_uploads import store_upload, claim_refs, uploads_dir
    from ouroboros.owner_relay import retain_owner_message
    from ouroboros.tools.core import _read_file
    from ouroboros.tools.registry import ToolContext
    _path, ref = store_upload(b"exact attached words", "note.txt", data_dir=tmp_path)
    claim_refs([ref], tmp_path)
    row, _ = source(tmp_path)
    row["attachments"] = [ref]
    sender = context(tmp_path)
    retain_owner_message(sender, row)
    quotes, _ = quote_rows(sender, [format_address(row_address(row))])
    child = tmp_path / "child"
    child.mkdir()
    write_relay(child, "receiver", relay_id="file", note="context", quotes=quotes,
                chat_id=1, teller_task_id="teller", canonical_root=tmp_path)
    if changed:
        (uploads_dir(tmp_path) / ref["upload"]).write_bytes(b"substituted bytes")
    receiver = context(child)
    receiver.task_id = "receiver"
    messages = []
    _drain_incoming_messages(messages, queue.Queue(), child, "receiver", None, set(), owner_ctx=receiver)
    if changed:
        assert "rejected" in str(messages)
        assert "substituted bytes" not in str(messages)
    else:
        artifact = child / "task_results/artifacts/receiver/attachments" / ref["upload"]
        assert artifact.read_bytes() == b"exact attached words"
        reader = ToolContext(repo_dir=tmp_path, drive_root=child, task_id="receiver")
        assert "exact attached words" in _read_file(reader, "attachments/" + ref["upload"], root="artifact_store")
        assert "read_file" in str(messages)


def test_note_carries_the_tellers_summary_and_the_card_names_its_rooms(tmp_path, monkeypatch):
    """The teller writes one line for the owner; the saved row names the room the note came from and the work it was
    written for, by the title it had then (Main's note card reads the receiver from it)."""
    from ouroboros.note_signature import card_sender
    from ouroboros.owner_relay import publish_relay
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.control_relay import _tell_task
    events = []
    monkeypatch.setattr("ouroboros.tools.control_routing.send_act",
                        lambda ctx, evt, **_kw: events.append(evt) or {"status": "queued"})
    _tell_task(context(tmp_path), "receiver", "a0e1:research-done,no-safe-restore", summary="  Research is done; no safe fix yet  ")
    assert events[0]["summary"] == "Research is done; no safe fix yet"
    entry, _ = write_relay(tmp_path, "receiver", relay_id="s1", note=events[0]["message"], quotes=[], chat_id=1,
                           teller_task_id="teller", summary=events[0]["summary"])
    assert entry["relay"]["summary"] == "Research is done; no safe fix yet"
    assert "summary" not in write_relay(tmp_path, "receiver", relay_id="s2", note="plain", quotes=[], chat_id=1,
                                        teller_task_id="teller")[0]["relay"], "no summary, no key: older readers see today's shape"
    write_task_result(tmp_path, "teller", "running", origin_message_text="Teller work")
    write_task_result(tmp_path, "receiver", "running", origin_message_text="Receiver work", title="Receiver title",
                      suggested_name="Receiver work")
    sent = []
    publish_relay(tmp_path, "receiver", entry, SimpleNamespace(send_message=lambda chat_id, text, **kw: sent.append(kw)))
    relay = sent[0]["progress_meta"]["relay"]
    assert relay["summary"] == "Research is done; no safe fix yet"
    assert relay["sender"] == {"task_id": "teller", "chat_id": 1, "name": "Main"}
    assert relay["target"] == {"task_id": "receiver", "title": "Receiver work"}, "the work's display name, as its card shows it"
    saved = next(found.row for found in dialogue_store.rows_by_client_id(tmp_path, entry["msg_id"]))
    assert saved["relay"]["sender"]["name"] == "Main", "history draws the same card as the live frame"
    assert saved["relay"]["target"] == relay["target"]
    assert card_sender(tmp_path, "ghost") == {} and card_sender(tmp_path, "") == {}
    # A row saved before the stamp (or by an older install) publishes as it is: no backfill, no invented receiver.
    older, _ = write_relay(tmp_path, "receiver", relay_id="s3", note="older", quotes=[], chat_id=1, teller_task_id="teller")
    log_chat = __import__("supervisor.message_bus", fromlist=["log_chat"]).log_chat
    stored = log_chat("out", 1, 0, older["text"], ts=older["ts"], task_id="receiver", record_type="relay_entry",
                      client_message_id=older["msg_id"], message_meta={"relay": older["relay"]}, drive_root=tmp_path,
                      require_write=True)
    assert "target" not in stored["relay"]
    sent.clear()
    publish_relay(tmp_path, "receiver", older, SimpleNamespace(send_message=lambda chat_id, text, **kw: sent.append(kw)))
    assert "target" not in sent[0]["progress_meta"]["relay"] and "sender" not in sent[0]["progress_meta"]["relay"]
    # A work without a readable name is stamped by id only: the card says `this work`, never the id or the text.
    nameless, _ = write_relay(tmp_path, "nameless", relay_id="s4", note="to a nameless work", quotes=[], chat_id=1,
                              teller_task_id="teller")
    sent.clear()
    publish_relay(tmp_path, "nameless", nameless, SimpleNamespace(send_message=lambda chat_id, text, **kw: sent.append(kw)))
    assert sent[0]["progress_meta"]["relay"]["target"] == {"task_id": "nameless"}


def test_a_note_from_a_task_turned_into_a_project_returns_to_that_project(tmp_path, monkeypatch):
    """F1: a running task bound after admission keeps its old chat until readmission; its note's return
    room is its room by the room rule now, named on the card, never the stale admitted chat."""
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.control_relay import _tell_task
    alpha = create_project(tmp_path, "alpha", name="Alpha")
    write_task_result(tmp_path, "teller", "running", chat_id=1, title="teller")
    bind_task_to_project(tmp_path, "teller", alpha["id"], alpha["chat_id"], origin={"absent": "system"})
    events = []
    monkeypatch.setattr("ouroboros.tools.control_routing.send_act",
                        lambda ctx, evt, **_kw: events.append(evt) or {"status": "queued"})
    moved = context(tmp_path)  # current_chat_id stays 1: the admitted chat
    _tell_task(moved, "receiver", "Please give me your result.")
    assert events[0]["chat_id"] == alpha["chat_id"]
    plain = context(tmp_path)
    plain.task_id = "main-teller"  # an unbound Main teller still returns to Main
    _tell_task(plain, "receiver", "A note.")
    assert events[1]["chat_id"] == 1
    entry, _ = write_relay(tmp_path, "receiver", relay_id="r1", note="n", quotes=[], chat_id=alpha["chat_id"],
                           teller_task_id="teller")
    assert entry["relay"]["source"]["chat_id"] == alpha["chat_id"] and entry["relay"]["source"]["label"] == "Alpha"


def test_a_relayed_owner_reply_keeps_what_it_replied_to(tmp_path):
    """F2: the owner's elliptical Reply reaches the told work with the message it answers, labelled as a host
    reference beside the verbatim owner words, never as owner words."""
    from ouroboros.chat_references import reference_from_row
    from ouroboros.owner_relay import inject_relay, owner_quote, relay_envelope
    notice = {"chat_id": 1, "direction": "out", "type": "main_notice", "task_id": "teller",
              "ts": "2026-10-01T00:00:00Z", "text": "A specific project observation."}
    dialogue_store.append(tmp_path, "chat", notice)
    owner = {"chat_id": 1, "direction": "in", "ts": "2026-10-01T00:01:00Z", "client_message_id": "owner-reply",
             "text": "Why is that here?", "reply_to": reference_from_row(notice)}
    dialogue_store.append(tmp_path, "chat", owner)
    target = format_address(row_address(notice))
    quote = owner_quote(tmp_path, owner)
    assert quote["reply_to"]["address"] == target
    envelope = relay_envelope("quoted", [quote], chat_id=1)
    assert envelope["quotes"][0]["reply_to"]["snippet"] == "A specific project observation."
    receiver, messages = context(tmp_path), []
    receiver.task_id = "receiver"
    inject_relay(receiver, {"kind": "relay_entry", "text": "Please answer the owner.", "relay": envelope,
                            "owner_rows": [owner], "source_task_id": "teller"}, messages)
    words = next(str(m["content"]) for m in messages if "Owner words quoted verbatim" in str(m["content"]))
    assert "Why is that here?" in words and target in words and "A specific project observation." in words
    assert words.index("Why is that here?") < words.index("[Host reference") and "not the owner's words" in words
    unrelated = {**owner, "client_message_id": "plain", "ts": "2026-10-01T00:02:00Z", "text": "Plain."}
    unrelated.pop("reply_to")
    assert "reply_to" not in owner_quote(tmp_path, unrelated)  # nothing invented for an ordinary message


@pytest.mark.parametrize("shape", ["quiz_row", "late_answer"])
@pytest.mark.parametrize("comment", ["", "  Do it on Saturday.\nAfter lunch.  "], ids=["press", "press-with-words"])
def test_a_relayed_answer_carries_the_card_it_answers(tmp_path, shape, comment):
    """Audit 05.11 item 37: a quoted answer (a quiz row, or the owner row a late answer's head holds) reaches the told
    work with its card as the message it replies to, in the asker's name, beside my human's words."""
    from ouroboros.owner_relay import owner_quote
    card = {"quiz_id": "q7", "question": "Publish exactly this reply?", "state": "answered", "answered_index": 0,
            "options": ["Publish it", "Not now"], "option_details": ["Chess only", "Nothing"], "comment": comment}
    answer = {"chat_id": 1, "direction": "in", "ts": "2026-10-01T00:01:00Z", "client_message_id": "owner-answer",
              "text": comment or "1. Publish it", **({"type": "quiz_answer", "task_id": "asker", "quiz": card}
              if shape == "quiz_row" else {"late_answer": {"task_id": "asker", "quiz_id": "q7", "answer_snapshot": {
                  "task_id": "asker", "quiz": {**card, "answered_after_terminal": True}}}})}
    dialogue_store.append(tmp_path, "chat", answer)
    receiver, messages = context(tmp_path), []
    receiver.task_id = "receiver"
    args = {"relay_id": "quoted", "note": "Please act on it.", "chat_id": 1, "teller_task_id": "teller"}
    entry, created = write_relay(tmp_path, "receiver", quotes=[owner_quote(tmp_path, answer)], **args)
    assert created
    assert write_relay(tmp_path, "receiver", quotes=[owner_quote(tmp_path, answer)], **args) == (entry, False)
    if comment:
        assert "Chess only" not in entry["relay"]["question_frame"]  # stored form keeps its bytes
    _drain_incoming_messages(messages, queue.Queue(), tmp_path, "receiver", None, set(), owner_ctx=receiver)
    [row] = receiver._owner_directives
    expected_source = "owner_mailbox" if shape == "late_answer" else "owner_quiz_answer"
    assert (row["source"], row["content"]) == (expected_source if comment else "owner_press", comment or "1. Publish it")
    assert row["reply_to"] == {"address": "quiz q7 of task asker", "author": "Ouroboros, task asker",
                               "text": "Publish exactly this reply?\n1. Publish it (Chess only)\n2. Not now (Nothing)\n"
                                       "(host record: my human pressed option 1)"}  # corpus retains the complete card
    [words] = [str(m["content"]) for m in messages if m.get("_host_context_kind") == "owner_words"]
    assert "[Host question frame]" in words and "Publish exactly this reply?" in words  # the model reads it too
    assert "the text of task asker, as is its detail «Chess only»" in words and "Not now" not in words and "Nothing" not in words
    if comment:
        assert words.count(comment) == 1 and "Owner words quoted verbatim" in words
    else:
        assert ("\n(host record: my human pressed «1. Publish it» and wrote no words; the label is the text of task asker)"
                "\n") in words and "\n1. Publish it\n" not in words


@pytest.mark.parametrize("accepted_minute,released", [("00", False), (None, False), ("04", True)],
                         ids=["withdrawal-after-acceptance", "acceptance-time-unknown", "new-approval"])
def test_relayed_quiz_uses_acceptance_not_the_time_of_its_delivered_copy(tmp_path, accepted_minute, released):
    from types import SimpleNamespace

    from ouroboros.answer_facts import ANSWER_ACCEPTED_AT
    from ouroboros.loop_messages import _record_owner_directive
    from ouroboros.owner_relay import inject_relay, owner_quote, owner_row_address, relay_envelope
    from ouroboros.owner_words import FIELD, directive_owner_rows
    from ouroboros.safety_records import owner_card

    card = {"quiz_id": "q7", "question": "Publish the synthetic draft?", "state": "answered", "answered_index": 0,
            "answered_after_terminal": True, "options": ["Publish it", "Not now"]}
    if accepted_minute is not None:
        card["answered_at"] = f"2026-12-16T10:{accepted_minute}:00Z"
    answer = {"chat_id": 1, "direction": "in", "ts": "2026-12-16T10:05:00Z", "client_message_id": "owner-answer",
              "text": "1. Publish it", "late_answer": {"task_id": "asker", "quiz_id": "q7",
                                                        "answer_snapshot": {"task_id": "asker", "quiz": card}}}
    receiver = context(tmp_path)
    receiver.task_id = "receiver"
    withdrawal = {"source": "owner_mailbox", "content": "Keep the draft private.", "msg_id": "withdrawal",
                  "origin": {"ts": "2026-12-16T10:02:00Z", "mail_kind": "owner_text"}}
    _record_owner_directive(receiver, **withdrawal)
    inject_relay(receiver, {"owner_rows": [answer], "text": "A copy of the answer.", "source_task_id": "teller",
                           "relay": relay_envelope("quoted", [owner_quote(tmp_path, answer)], chat_id=1)}, [])
    _, relayed = receiver._owner_directives
    assert relayed["ts"] == answer["ts"] and relayed["msg_id"] == owner_row_address(answer)
    assert relayed.get(ANSWER_ACCEPTED_AT) == card.get("answered_at")
    subject = lambda: (card["question"], [], True, [])
    assert bool(owner_card(receiver, subject)) is released

    # Replay just the actual governing field into a helper; a newer delivery still does not change the decision clock.
    field = [r for r in directive_owner_rows(receiver) if r.get("answer_input") or r["source"] == "reply_target"]
    helper = SimpleNamespace(task_metadata={FIELD: field})
    _record_owner_directive(helper, **withdrawal)
    assert bool(owner_card(helper, subject)) is released


@pytest.mark.parametrize("shape", ["words", "file_only", "card_answer"])
def test_a_held_row_names_its_source_by_the_words_its_checksum_covers(tmp_path, shape):
    """A start opened by a held row (``start_task`` ``owner_source``) carries that row's identity by value and the
    words its checksum covers: an inbound row's stored text, a file-only row's host placeholder included, a card
    answer's recorded choice without its frame. The pair finds the row again and passes a cross-room binding's
    integrity check; one text rule for every shape does not (a file-only row hashed by its owner words is lost)."""
    from ouroboros.owner_quiz import quiz_answer_frame
    from ouroboros.owner_relay import owner_row_source, owner_text
    from ouroboros.project_dialogue import build_owner_message_ref, resolve_owner_message_source
    from ouroboros.projects_registry import _validated_origin

    block = {"quiz_id": "q-palette", "question": "Which colors should the table legend use?",
             "options": ["Use blue and gold", "Use gray and green"], "state": "answered",
             "answered_index": 0, "asked_at": "2024-04-09T10:05:00+00:00", "answered_at": "2024-04-09T10:14:00+00:00"}
    row = {"words": {"chat_id": 1, "direction": "in", "ts": "2024-04-08T13:45:00+00:00", "client_message_id": "owner-b",
                     "text": "  Check the seed table;\nverify its totals  "},
           "file_only": {"chat_id": 1, "direction": "in", "ts": "2024-04-08T13:46:00+00:00", "client_message_id": "owner-f",
                         "text": "(file attached)", "text_placeholder": True,
                         "attachments": [{"upload": "0" * 32 + "_seed-counts.csv", "name": "seed-counts.csv", "kind": "file"}]},
           "card_answer": {"chat_id": 412, "direction": "system", "ts": block["answered_at"], "type": "quiz_answer",
                           "source": "owner_quiz_answer", "task_id": "asker", "quiz": block,
                           "client_message_id": "quiz_answer:asker:q-palette",
                           "text": quiz_answer_frame(block, 0, "")}}[shape]
    dialogue_store.append(tmp_path, "chat", row)
    ref, words = owner_row_source(row)
    assert words == {"words": row["text"], "file_only": "(file attached)",
                     "card_answer": "1. Use blue and gold"}[shape]
    assert "[Owner quiz answer]" not in words
    assert resolve_owner_message_source(tmp_path, ref)["client_message_id"] == row["client_message_id"]
    assert _validated_origin({"ref": ref, "text": words}, 4242)["source_ref"] == ref  # another room: the copy's check
    lost = build_owner_message_ref(chat_id=row["chat_id"], client_message_id=row["client_message_id"], ts=row["ts"],
                                   text=owner_text(row))  # the owner's words alone, for every shape
    assert (resolve_owner_message_source(tmp_path, lost) is None) == (shape == "file_only")


def test_a_relay_answer_is_owed_before_the_queue_and_survives_a_failed_send(tmp_path, monkeypatch):
    """F4: the named return is owed in the terminal outbox under a stable id before the queue sees it; a send
    the sender reports failed after its durable append (``MessageTransportError``) stays owed (deferred) on the
    existing retry clock, and the receipt never claims it was sent. A send with an unknown outcome closes (next test)."""
    from supervisor import events_chat_delivery as delivery, progress_delivery, terminal_delivery
    from supervisor.message_bus import MessageTransportError
    from ouroboros.tools.control_runtime import _send_user_message
    monkeypatch.setattr(progress_delivery, "_fences", {})  # the refusal leaves a volatile retry continuation
    monkeypatch.setattr(progress_delivery, "_unconfirmed", {})
    row, handle = source(tmp_path)
    q = queue.Queue()
    recipient = context(tmp_path)
    recipient.task_id, recipient.event_queue = "recipient", q
    recipient._open_relays = {"once": {"relay_id": "once", "source": {"chat_id": 1, "address": handle, "label": "Main"}}}
    receipt = _send_user_message(recipient, "Response after relay", reply_to_relay="once")
    assert receipt.startswith("OK: answer to relay once owed to Main") and " sent " not in receipt
    queued = q.get_nowait()
    assert queued["delivery_id"] == "relay-return:once:recipient" and not recipient._open_relays

    def owed():
        return {row["delivery_id"]: row for row in terminal_delivery.pending_deliveries(tmp_path)}["relay-return:once:recipient"]
    assert owed()["text"] == "Response after relay" and owed()["chat_id"] == 1

    def outage(*_a, **_k):
        raise MessageTransportError("injected sender outage")

    failing = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={}, append_jsonl=lambda *a, **k: None,
                              send_with_budget=outage)
    assert delivery._handle_send_message(queued, failing) is False
    assert owed().get("delivery_deferred") is True and owed()["system_type"] == "relay_reply"
    assert owed().get("transport_failed") is True and not owed().get("emitted")


def test_a_relay_answer_whose_first_send_has_no_known_outcome_is_closed_without_replay(tmp_path, monkeypatch):
    """#3739: a bare sender exception proves neither a refusal before any effect nor a delivery. The first send
    closes in the outbox as unconfirmed and is never sent again: not by the handler, and not by a direct call whose
    process no longer remembers it (a direct call names no claim key; the outbox row under its root still answers)."""
    from ouroboros.terminal_outbox import FIRST_SEND_UNCONFIRMED
    from ouroboros.tools.control_runtime import _send_user_message
    from supervisor import events_chat_delivery as delivery, progress_delivery, terminal_delivery
    monkeypatch.setattr(progress_delivery, "_fences", {})
    monkeypatch.setattr(progress_delivery, "_unconfirmed", {})
    _row, handle = source(tmp_path)
    q = queue.Queue()
    recipient = context(tmp_path)
    recipient.task_id, recipient.event_queue = "recipient", q
    recipient._open_relays = {"unsure": {"relay_id": "unsure",
                                         "source": {"chat_id": 1, "address": handle, "label": "Main"}}}
    _send_user_message(recipient, "Response after relay", reply_to_relay="unsure")
    queued = q.get_nowait()
    did, sends, logged = queued["delivery_id"], [], []
    assert did == "relay-return:unsure:recipient"

    def outage(*args, **_k):
        sends.append(args)
        raise OSError("injected sender outage")

    failing = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={}, send_with_budget=outage,
                              append_jsonl=lambda _path, row, **_k: logged.append(row))
    assert delivery._handle_send_message(dict(queued), failing) is False and len(sends) == 1
    assert did not in {row["delivery_id"] for row in terminal_delivery.pending_deliveries(tmp_path)}
    assert terminal_delivery._read_registry(tmp_path)["exhausted"][did]["reason"] == FIRST_SEND_UNCONFIRMED
    assert delivery._handle_send_message(dict(queued), failing) is False and len(sends) == 1
    progress_delivery._unconfirmed.clear()  # a successor only has the durable record
    logged.clear()
    assert delivery._send_message(dict(queued), failing) is False and len(sends) == 1
    assert [row for row in logged if row.get("type") == "send_message_event_error"] == []  # refused, not crashed


def test_pending_text_replay_merges_late_consciousness_origin(tmp_path, monkeypatch):
    from supervisor import terminal_delivery
    from ouroboros import terminal_projection

    monkeypatch.setattr(terminal_projection, "main_delivery_current", lambda *_a, **_k: True)
    pending_deliveries = terminal_delivery.pending_deliveries
    register_pending_delivery = terminal_delivery.register_pending_delivery

    event = {"type": "send_message", "delivery_id": "late-origin", "task_id": "wake",
             "chat_id": 1, "text": "wake", "terminal_projection_token": "token"}
    assert register_pending_delivery(tmp_path, event)
    stamped = {**event, "initiator": "consciousness",
               "progress_meta": {"initiator": "consciousness"}}
    assert register_pending_delivery(tmp_path, stamped)
    row = next(row for row in pending_deliveries(tmp_path) if row["delivery_id"] == "late-origin")
    assert row["initiator"] == "consciousness"
    assert row["progress_meta"]["initiator"] == "consciousness"


def test_pending_reregistration_without_deferral_keeps_original_timestamp(tmp_path, monkeypatch):
    from supervisor.terminal_delivery import pending_deliveries, register_pending_delivery

    first = {"type": "send_message", "delivery_id": "stable-ts", "task_id": "wake", "chat_id": 1,
             "text": "wake", "ts": "2026-11-05T00:00:00+00:00"}
    assert register_pending_delivery(tmp_path, first)
    assert register_pending_delivery(tmp_path, {**first, "ts": None})
    row = next(row for row in pending_deliveries(tmp_path) if row["delivery_id"] == "stable-ts")
    assert row["ts"] == first["ts"]


def test_an_unrecordable_relay_answer_sends_nothing_and_keeps_the_relay_open(tmp_path, monkeypatch):
    from ouroboros.tools.control_runtime import _send_user_message
    row, handle = source(tmp_path)
    q = queue.Queue()
    recipient = context(tmp_path)
    recipient.task_id, recipient.event_queue = "recipient", q
    recipient._open_relays = {"once": {"relay_id": "once", "source": {"chat_id": 1, "address": handle, "label": "Main"}}}
    monkeypatch.setattr("supervisor.terminal_delivery.register_pending_delivery", lambda *_a, **_k: False)
    receipt = _send_user_message(recipient, "Response after relay", reply_to_relay="once")
    assert "RELAY_RETURN_NOT_OWED" in receipt and q.empty() and "once" in recipient._open_relays


def _carried_entry(canonical, drive, member, quote, *, went_to="", teller="root", earlier_ref=""):
    """One host-carried relay entry as the carriage writes it (``owner_relay._carry_to_member``)."""
    address = quote["source"]["address"]
    return write_relay(drive, member, relay_id=f"{'carry-context' if went_to else 'carry'}:{address}", note="",
                       quotes=[quote], chat_id=1, teller_task_id=teller, canonical_root=canonical,
                       host_carried={"went_to": went_to, **({"earlier_ref": earlier_ref} if earlier_ref else {})})


def _helper(drive, task_id="helper"):
    from ouroboros.tools.registry import ToolContext
    ctx = ToolContext(repo_dir=drive, drive_root=drive, task_id=task_id)
    ctx.task_metadata = {"delegation_role": "subagent", "root_task_id": "root", "parent_task_id": "root"}
    ctx._owner_directives = []
    return ctx


def test_a_carried_entry_renders_the_carried_line_and_holds_the_row_outside_corpus_return_and_receipt(tmp_path):
    """A row the host carries is my human's words shown once under the carried line, held with its fact, its file
    staged on the member's drive; it enters no corpus, opens no return relay, posts no receipt and moves no owner
    hash. A helper gets no handles fact and no runtime handle list; a root with its own row prints both."""
    from ouroboros.chat_uploads import claim_refs, store_upload
    from ouroboros.context import build_runtime_section
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, OWNER_WORDS_KIND
    from ouroboros.loop_messages import owner_source_sha256
    from ouroboros.owner_relay import owner_quote
    from tests._context_shared import _make_health_env
    import json
    _path, ref = store_upload(b"carried attached words", "plan.txt", data_dir=tmp_path)
    claim_refs([ref], tmp_path)
    row, address = source(tmp_path)
    row["attachments"] = [ref]
    child = tmp_path / "child"
    child.mkdir()
    entry, created = _carried_entry(tmp_path, child, "helper", owner_quote(tmp_path, row, address=address))
    assert created and entry["host_carried"] == {"went_to": ""} and entry["msg_id"] == f"relay:carry:{address}:helper"
    helper = _helper(child)
    hash_before = owner_source_sha256(helper)
    events, messages = queue.Queue(), [{"role": "user", "content": "Your assignment."}]
    controls = _drain_incoming_messages(messages, queue.Queue(), child, "helper", events, set(), owner_ctx=helper)
    assert controls["owner_carried_addressed"] == [address]
    [shown] = messages[1:]
    line = f"[Owner words quoted verbatim; {row['ts']}; Main; carried to this work by the host (reached this work); handle {address}]"
    assert str(shown["content"]).startswith(f"{line}\n{row['text']}\n") and shown[HOST_CONTEXT_KIND_KEY] == OWNER_WORDS_KIND
    assert "[Message from Ouroboros" not in str(shown) and "owner_quote_handles" not in str(messages)
    assert helper._owner_directives == [] and owner_source_sha256(helper) == hash_before
    assert not getattr(helper, "_open_relays", None) and events.empty() and not drain_owner_entries(child, "helper")
    assert held_owner_messages(helper)[address]["carried"] == {"from": "root", "went_to": "", "at": entry["ts"]}
    assert held_owner_messages(helper)[address]["text"] == row["text"]
    assert (child / "task_results/artifacts/helper/attachments" / ref["upload"]).read_bytes() == b"carried attached words"
    assert "read_file" in str(shown["content"])
    env = _make_health_env(tmp_path / "env")
    section = json.loads(build_runtime_section(env, {"id": "helper", "metadata": helper.task_metadata}, ctx=helper).split("\n\n", 1)[1])
    assert "owner_quote_handles" not in section
    # The other direction: a context entry names where the row went and is no closing control; a root prints both facts.
    other = tmp_path / "other"
    other.mkdir()
    _carried_entry(tmp_path, other, "helper", owner_quote(tmp_path, {**row, "attachments": []}, address=address), went_to="sibling")
    peer, peer_messages = _helper(other), []
    assert "owner_carried_addressed" not in _drain_incoming_messages(peer_messages, queue.Queue(), other, "helper", None, set(), owner_ctx=peer)
    assert "carried to this work by the host (went to sibling)" in str(peer_messages[0]["content"])
    root, root_messages = context(tmp_path, row), []
    held_owner_messages(root)  # the turn holds its own row
    _drain_incoming_messages(root_messages, queue.Queue(), tmp_path, "teller", None, set(), owner_ctx=root)
    assert "owner_quote_handles held by this turn" in str(root_messages) and address in str(root_messages)
    section = json.loads(build_runtime_section(env, {"id": "teller", "metadata": root.task_metadata}, ctx=root).split("\n\n", 1)[1])
    assert section["owner_quote_handles"] == [address]


@pytest.mark.parametrize("boundary, went_to, expect_copy", [
    ("later", "", True), ("birth", "", False), ("missing", "", False),
    ("malformed", "", False), ("boolean", "", False), ("negative", "", False),
    ("later", "other-work", False), ("omitted", "", True), ("missing-source", "", False),
], ids=["new-row", "birth-row", "missing-pin", "bad-pin", "bool-pin", "negative-pin",
        "context-only-row", "selector-omitted", "missing-source"])
def test_carried_files_respect_the_birth_copy_selection(tmp_path, boundary, went_to, expect_copy):
    from ouroboros.chat_uploads import claim_refs, store_upload
    from ouroboros.owner_held_state import ATTACHMENT_SELECTION_UPPER
    from ouroboros.owner_relay import owner_quote, owner_row_address, owner_row_identity

    _, ref = store_upload(b"owner evidence", "evidence.txt", data_dir=tmp_path)
    claim_refs([ref], tmp_path)
    row, _ = source(tmp_path)
    before = dialogue_store.stream_end(tmp_path, "chat")
    stored = dialogue_store.append(tmp_path, "chat", {**row, "client_message_id": "owner-file", "attachments": [ref]})
    row, address = stored.row, owner_row_address(stored.row)
    after = dialogue_store.stream_end(tmp_path, "chat")
    if boundary == "birth":
        replay = dialogue_store.append(tmp_path, "chat", row)
        assert replay.duplicate and replay.seq == stored.seq
    if boundary == "missing-source":
        row = {**row, "client_message_id": "unrecorded-source"}
        address = owner_row_address(row)
    child = tmp_path / "child"
    entry, created = _carried_entry(tmp_path, child, "helper", owner_quote(tmp_path, row, address=address), went_to=went_to)
    assert created
    helper = _helper(child)
    helper.budget_drive_root = tmp_path
    digest = owner_row_identity(entry["owner_rows"][0])["row_sha256"]
    if boundary != "omitted":
        helper.task_contract = {"inherited_attachment_paths": []}
        if boundary != "missing":
            helper.task_metadata[ATTACHMENT_SELECTION_UPPER] = {
                "birth": after, "malformed": str(before), "boolean": True, "negative": -1,
            }.get(boundary, before)
    messages = [{"role": "user", "content": "Your assignment."}]
    already_at_birth = boundary in ("birth", "omitted")
    if already_at_birth:
        helper._historical_author_inputs = {"task_id": "helper", "anchors": [{
            "position": "first", "status": "captured", "physical_source_status": "observed_projection",
            "source_ref": "context_checkpoints/first", "helper_owner_rows": {digest: "context"},
        }]}
        messages.insert(0, {"role": "system", "content": row["text"]})
    _drain_incoming_messages(messages, queue.Queue(), child, "helper", None, set(), owner_ctx=helper)
    assert held_owner_messages(helper)[address]["text"] == row["text"]
    copied = child / "task_results/artifacts/helper/attachments" / ref["upload"]
    if already_at_birth:
        assert "in your starting words was addressed" in messages[-1]["content"]
    else:
        assert row["text"] in str(messages[-1]["content"])
    if expect_copy:
        assert copied.read_bytes() == b"owner evidence"
    else:
        assert not copied.exists()


def _name_tier(root, monkeypatch):
    """The dialogue on its name tier, as ``tests/test_progress_intake.py::readers`` selects it: under kernel locks SQLite
    lets a reader past an uncommitted write, so only the name lock shows that a reader met a held writer."""
    probed_tier = dialogue_store.probed_tier
    monkeypatch.setattr(dialogue_store, "probed_tier", lambda at: store.TIER_NAME if at == root else probed_tier(at))
    dialogue_store.create(root)
    assert dialogue_store.header_tier(root) == store.TIER_NAME


@contextmanager
def _held_dialogue_writer(root, monkeypatch):
    """Hold the dialogue's real name lock through an in-transaction progress COMMIT, as a stalled writer does."""
    assert dialogue_store.header_tier(root) == store.TIER_NAME
    commit_started, release = threading.Event(), threading.Event()
    insert, commit = dialogue_store.insert_row, store.commit
    progress_conn = None
    row = {"chat_id": 1, "direction": "out", "task_id": "root", "text": "A progress step",
           "ts": "2026-01-01T00:00:00+00:00"}

    def observe_insert(conn, stream, seq, record, *args, **kwargs):
        nonlocal progress_conn
        insert(conn, stream, seq, record, *args, **kwargs)
        if stream == "progress" and record == row:
            progress_conn = conn

    def hold_commit(conn):
        nonlocal progress_conn
        if conn is progress_conn:
            progress_conn = None  # the cutover check also commits; hold only the progress transaction
            assert conn.in_transaction
            commit_started.set()
            assert release.wait(5), "the held dialogue writer was never released"
        return commit(conn)

    with monkeypatch.context() as held, ThreadPoolExecutor(max_workers=1) as pool:
        held.setattr(dialogue_store, "insert_row", observe_insert)
        held.setattr(store, "commit", hold_commit)
        step = pool.submit(dialogue_store.append_progress, root, row)

        def assert_still_held():
            assert not step.done(), "the writer already left the gate; the reader was not tested under contention"
            with pytest.raises(store.StoreBusy) as blocked, dialogue_store.transaction(
                    root, write=False, wait_sec=0, existing_only=True):
                pytest.fail("the genuine dialogue name lock should exclude this reader")
            assert (blocked.value.store_phase, blocked.value.lock_name, blocked.value.reason) == (
                "acquire", dialogue_store.LOCK_NAME, "contention")

        try:
            if not commit_started.wait(5):
                if step.done():
                    step.result()  # surface an early writer failure instead of a bare event timeout
                pytest.fail("the writer never reached its in-transaction COMMIT")
            assert_still_held()
            yield
            assert_still_held()
        finally:
            release.set()
        assert step.result(timeout=5).row["text"] == row["text"]


@contextmanager
def _dialogue_lock_waits(monkeypatch):
    """The timeout of every dialogue name-lock acquisition this thread makes, at the contended lock itself."""
    waits, name_lock, reader = [], store.name_lock, threading.get_ident()

    def observed(root, filename, *, timeout_sec, **kwargs):
        if filename == dialogue_store.LOCK_NAME and threading.get_ident() == reader:
            waits.append(timeout_sec)
        return name_lock(root, filename, timeout_sec=timeout_sec, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(store, "name_lock", observed)
        yield waits


@pytest.mark.parametrize("boundary", ["later", "birth"])
def test_a_held_writer_leaves_carried_files_pending_until_a_drain_reads_them(tmp_path, monkeypatch, boundary):
    """AK6: while a progress commit holds the dialogue, a carried correction with a file reaches a helper (an empty
    selection still owns later files) at the next drain without waiting: its words show once, the file is named
    pending, nothing is copied and the entry is acknowledged. The duty rides the held row, not the mailbox: a drain
    that still cannot read keeps it, and the first drain that reads decides once, without the words again: a later
    row stages its copy and shows the delivery, a birth row gets the birth receipt. Only that drain asks one round
    for the decision (``agent_note``), which is no arrival of my human's. The carried fact records the
    decision: the frame's header quoted in the transcript does not stand for it, and a stale copy of the duty (an
    unlanded write-back, a restored record) merged in either order never reopens it. A further drain reads nothing."""
    import copy

    from ouroboros.chat_uploads import NOT_GIVEN, claim_refs, store_upload
    from ouroboros.loop_messages import _extract_plain_text_from_content as plain
    from ouroboros.owner_held_state import (ATTACHMENT_SELECTION_UPPER, FILES_UNDECIDED, PENDING_COPY, files_undecided,
                                            merge_row)
    from ouroboros.owner_relay import owner_quote, owner_row_address
    from ouroboros.store_import import ensure_current_store

    _name_tier(tmp_path, monkeypatch)
    ensure_current_store(tmp_path)  # boot imports the data root before any producer; no drain is its first touch
    _, ref = store_upload(b"owner evidence", "evidence.txt", data_dir=tmp_path)
    claim_refs([ref], tmp_path)
    row, _ = source(tmp_path)
    before = dialogue_store.stream_end(tmp_path, "chat")
    stored = dialogue_store.append(tmp_path, "chat", {**row, "client_message_id": "owner-file", "attachments": [ref]})
    row, address = stored.row, owner_row_address(stored.row)
    child = tmp_path / "child"
    child.mkdir()
    _carried_entry(tmp_path, child, "helper", owner_quote(tmp_path, row, address=address))
    helper = _helper(child)
    helper.budget_drive_root = tmp_path
    helper.task_contract = {"inherited_attachment_paths": []}
    helper.task_metadata[ATTACHMENT_SELECTION_UPPER] = (
        before if boundary == "later" else dialogue_store.stream_end(tmp_path, "chat"))
    copied = child / "task_results/artifacts/helper/attachments" / ref["upload"]
    messages, seen = [{"role": "user", "content": "Your assignment."}], set()

    def drain():
        return _drain_incoming_messages(messages, queue.Queue(), child, "helper", None, seen, owner_ctx=helper)

    with _held_dialogue_writer(tmp_path, monkeypatch), _dialogue_lock_waits(monkeypatch) as waits:
        assert drain()["owner_carried_addressed"] == [address]
        assert waits and set(waits) == {0}  # the boundary was asked for and never waited for
        [_, shown] = messages
        words = plain(shown["content"])
        assert row["text"] in words and PENDING_COPY in words
        assert NOT_GIVEN not in words and "[Host attachment delivery]" not in words
        assert not copied.exists() and not drain_owner_entries(child, "helper")  # no new rights; the words are read
        assert held_owner_messages(helper)[address]["carried"][FILES_UNDECIDED] is True
        stale = copy.deepcopy(held_owner_messages(helper)[address])  # the duty as a record not yet rewritten keeps it
        asked = len(waits)
        still = drain()  # still unreadable: the duty stays, the words stay once, no round is asked for
        assert not still.get("owner_carried_addressed") and not still.get("agent_note")
        assert len(waits) > asked and set(waits) == {0} and len(messages) == 2 and not copied.exists()
        assert held_owner_messages(helper)[address]["carried"][FILES_UNDECIDED] is True

    header = f"[Host fact: the files of the row {address}, pending under its words, are decided]"
    messages.append({"role": "user", "content": f"Quoted from another work: {header}"})  # text, not the fact
    controls = drain()  # the decision is new material for a round before any final; my human wrote nothing new
    assert controls.get("agent_note") is True and not controls.get("owner_carried_addressed")
    [_, _, _, decided] = messages
    frame = plain(decided["content"])
    assert header in frame and "Quoted from another work" not in frame
    held = held_owner_messages(helper)
    assert row["text"] not in frame and held[address]["carried"][FILES_UNDECIDED] is False
    if boundary == "later":
        assert "[Host attachment delivery]" in frame and copied.read_bytes() == b"owner evidence"
    else:
        assert "evidence.txt" in frame and NOT_GIVEN in frame and not copied.exists()
    assert not any(files_undecided(merge_row(*pair)) for pair in ((stale, held[address]), (held[address], stale)))
    held[address] = merge_row(stale, held[address])  # as a resumed or write-back merge joins them
    with _dialogue_lock_waits(monkeypatch) as waits:
        assert not drain().get("agent_note")
    assert waits == [] and len(messages) == 4  # decided once: no second read, no second frame, no second round


@pytest.mark.parametrize("boundary", ["later", "birth", "legacy"])
@pytest.mark.parametrize("view", ["restored-context", "starting-words"])
def test_a_held_writer_keeps_the_file_duty_of_words_already_in_view(tmp_path, monkeypatch, view, boundary):
    """AK6 for words already in view: a restored transcript's context row, or a helper's pinned starting words, is
    now addressed to this work while a progress commit holds the dialogue. The words never show again and the host
    fact says the row was addressed; the entry is acknowledged, so the files' duty rides the held row. The first
    drain that reads the cut decides once: a later row stages its copy, a birth row is named under the explicit
    selection that left it out (nothing copied), and only that drain asks one round, no arrival of my human's. A
    selection recorded with no cut (``legacy``) reads nothing behind the writer and owes nothing, as before."""
    from ouroboros.chat_uploads import NOT_GIVEN, claim_refs, store_upload
    from ouroboros.loop_messages import _extract_plain_text_from_content as plain
    from ouroboros.owner_held_state import ATTACHMENT_SELECTION_UPPER, FILES_UNDECIDED
    from ouroboros.owner_relay import owner_quote, owner_row_address, owner_row_identity
    from ouroboros.store_import import ensure_current_store

    _name_tier(tmp_path, monkeypatch)
    ensure_current_store(tmp_path)
    _, ref = store_upload(b"owner evidence", "evidence.txt", data_dir=tmp_path)
    claim_refs([ref], tmp_path)
    row, _ = source(tmp_path)
    before = dialogue_store.stream_end(tmp_path, "chat")
    stored = dialogue_store.append(tmp_path, "chat", {**row, "client_message_id": "owner-file", "attachments": [ref]})
    row, address = stored.row, owner_row_address(stored.row)
    child = tmp_path / "child"
    child.mkdir()
    helper = _helper(child)
    helper.budget_drive_root = tmp_path
    helper.task_contract = {"inherited_attachment_paths": []}
    if boundary != "legacy":  # an older selection recorded no cut
        helper.task_metadata[ATTACHMENT_SELECTION_UPPER] = (
            before if boundary == "later" else dialogue_store.stream_end(tmp_path, "chat"))
    copied = child / "task_results/artifacts/helper/attachments" / ref["upload"]
    messages, seen = [{"role": "user", "content": "Your assignment."}], set()

    def drain():
        return _drain_incoming_messages(messages, queue.Queue(), child, "helper", None, seen, owner_ctx=helper)

    if view == "restored-context":
        _carried_entry(tmp_path, child, "helper", owner_quote(tmp_path, row, address=address), went_to="sibling")
        assert not drain().get("owner_carried_addressed") and row["text"] in plain(messages[-1]["content"])
        helper._restore_accepted_owner_mail = True  # recovered: the transcript's producer stamps say what it shows
    entry, _ = _carried_entry(tmp_path, child, "helper", owner_quote(tmp_path, row, address=address))
    if view == "starting-words":
        helper._historical_author_inputs = {"task_id": "helper", "anchors": [{
            "position": "first", "status": "captured", "physical_source_status": "observed_projection",
            "source_ref": "context_checkpoints/first",
            "helper_owner_rows": {owner_row_identity(entry["owner_rows"][0])["row_sha256"]: "context"}}]}
        messages.insert(0, {"role": "system", "content": row["text"]})
    location = "context" if view == "restored-context" else "starting words"
    shown = len(messages)
    with _held_dialogue_writer(tmp_path, monkeypatch):
        controls = drain()
        assert controls["owner_carried_addressed"] == [address] and not controls.get("agent_note")
        assert len(messages) == shown + 1 and not copied.exists()
        assert f"the row {address} in your {location} was addressed to this work" in plain(messages[-1]["content"])
        assert not drain_owner_entries(child, "helper")  # acknowledged: the mailbox no longer holds the files
        duty = held_owner_messages(helper)[address]["carried"].get(FILES_UNDECIDED)
        assert duty is (None if boundary == "legacy" else True)
    controls = drain()
    if boundary == "legacy":  # no cut to read: nothing pending, nothing decided, no round asked
        assert not controls.get("agent_note") and len(messages) == shown + 1 and not copied.exists()
        return
    assert controls.get("agent_note") is True and not controls.get("owner_carried_addressed")
    frame = plain(messages[-1]["content"])
    assert f"[Host fact: the files of the row {address}, pending under its words, are decided]" in frame
    assert held_owner_messages(helper)[address]["carried"][FILES_UNDECIDED] is False
    if boundary == "later":
        assert "[Host attachment delivery]" in frame and copied.read_bytes() == b"owner evidence"
    else:
        assert "evidence.txt" in frame and NOT_GIVEN in frame and not copied.exists()
    assert not drain().get("agent_note") and len(messages) == shown + 2
    assert sum(row["text"] in plain(message["content"]) for message in messages) == 1  # the words, once


def test_a_file_decided_by_the_closing_drain_holds_the_final_once(tmp_path, monkeypatch):
    """AK6 at the close: the words were shown with their file pending behind a held writer and the model answered;
    the delivery's own drain now reads the cut. The decided file stands after the provisional answer and the final
    is held once (``agent_note``): one round's context, no owner directive, no revision; the next drain owes nothing."""
    from ouroboros import loop
    from ouroboros.chat_uploads import claim_refs, store_upload
    from ouroboros.loop_delivery import _no_tool_final_answer
    from ouroboros.loop_messages import _extract_plain_text_from_content as plain
    from ouroboros.owner_held_state import ATTACHMENT_SELECTION_UPPER, FILES_UNDECIDED, PENDING_COPY
    from ouroboros.owner_relay import owner_quote, owner_row_address
    from ouroboros.store_import import ensure_current_store

    _name_tier(tmp_path, monkeypatch)
    ensure_current_store(tmp_path)
    _, ref = store_upload(b"owner evidence", "evidence.txt", data_dir=tmp_path)
    claim_refs([ref], tmp_path)
    row, _ = source(tmp_path)
    before = dialogue_store.stream_end(tmp_path, "chat")
    stored = dialogue_store.append(tmp_path, "chat", {**row, "client_message_id": "owner-file", "attachments": [ref]})
    row, address = stored.row, owner_row_address(stored.row)
    child = tmp_path / "child"
    child.mkdir()
    _carried_entry(tmp_path, child, "helper", owner_quote(tmp_path, row, address=address))
    helper = _helper(child)
    helper.budget_drive_root = tmp_path
    helper.task_contract = {"inherited_attachment_paths": []}
    helper.task_metadata[ATTACHMENT_SELECTION_UPPER] = before
    agent = SimpleNamespace(_busy=True, _current_task_id="helper", _accepting_owner_messages=True)
    helper.owner_message_admission_lock, helper.owner_message_admission_agent = threading.RLock(), agent
    messages, seen, held = [{"role": "user", "content": "Your assignment."}], set(), []
    with _held_dialogue_writer(tmp_path, monkeypatch):
        _drain_incoming_messages(messages, queue.Queue(), child, "helper", None, seen, owner_ctx=helper)
    assert PENDING_COPY in plain(messages[-1]["content"])
    assert held_owner_messages(helper)[address]["carried"][FILES_UNDECIDED] is True
    limit = SimpleNamespace(messages=messages, task_id="helper", drive_root=child, drive_logs=child,
                            event_queue=None, accumulated_usage={})
    monkeypatch.setattr("ouroboros.loop_delivery._prepare_delivery_candidate", lambda content, *_a, **_k: (True, content))
    monkeypatch.setattr("ouroboros.loop_delivery._unread_review_updates", lambda *_a, **_k: ([], False))
    monkeypatch.setattr("ouroboros.loop_delivery.observe_completion_hold", lambda *args: held.append(args[3]))
    for name in ("_enforce_plan_gate", "_compute_subagent_handoff", "_maybe_inject_finalization_nudges",
                 "_finalize_task_services", "_project_child_result_dispositions"):
        monkeypatch.setattr(loop, name, lambda *_a, **_k: None)
    for name in ("_plan_gate_disclosure", "_forced_orphan_note"):
        monkeypatch.setattr(loop, name, lambda *_a, **_k: "")
    monkeypatch.setattr("ouroboros.tools.review_result.result_review_at_delivery", lambda *_a, **_k: False)
    answer = "Answered before the file could be read."
    assert _no_tool_final_answer(answer, limit, {}, SimpleNamespace(_ctx=helper), queue.Queue(), seen,
                                 lambda _: None) is None
    assert held == ["agent_note"] and agent._accepting_owner_messages is True and helper._owner_directives == []
    [*_, provisional, decided] = messages
    assert provisional == {"role": "assistant", "content": answer}
    frame = plain(decided["content"])
    assert "[Host attachment delivery]" in frame and row["text"] not in frame
    assert (child / "task_results/artifacts/helper/attachments" / ref["upload"]).read_bytes() == b"owner evidence"
    assert not _drain_incoming_messages(messages, queue.Queue(), child, "helper", None, seen,
                                        owner_ctx=helper).get("agent_note")


def _helper_loop_with_held_files(tmp_path, monkeypatch, opens):
    """A helper's real loop (scripted model) whose first drain shows my human's carried correction with its file
    pending: the cut read answers ``None``, as ``files_after_cut`` does behind the real held writer (the tests above
    hold the real lock), until ``opens(turn)`` says the writer has gone; from then on the real read decides. Returns
    the turn, the decision's header and the path of the file's copy."""
    from ouroboros import owner_held_state
    from ouroboros.chat_uploads import claim_refs, store_upload
    from ouroboros.owner_relay import owner_quote, owner_row_address
    from ouroboros.store_import import ensure_current_store
    from tests.test_completion_hold_observation import runner

    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    ensure_current_store(tmp_path)
    _, ref = store_upload(b"owner evidence", "evidence.txt", data_dir=tmp_path)
    claim_refs([ref], tmp_path)
    row, _ = source(tmp_path)
    before = dialogue_store.stream_end(tmp_path, "chat")
    stored = dialogue_store.append(tmp_path, "chat", {**row, "client_message_id": "owner-file", "attachments": [ref]})
    row, address = stored.row, owner_row_address(stored.row)
    _carried_entry(tmp_path, tmp_path, "helper", owner_quote(tmp_path, row, address=address))
    turn = runner(tmp_path, monkeypatch, task_id="helper")
    ctx = turn.registry._ctx
    ctx.is_direct_chat = False
    ctx.task_metadata = {"delegation_role": "subagent", "root_task_id": "root", "parent_task_id": "root",
                         owner_held_state.ATTACHMENT_SELECTION_UPPER: before}
    ctx.task_contract = {"inherited_attachment_paths": []}
    ctx.owner_message_admission_lock = threading.Lock()
    ctx.owner_message_admission_agent = SimpleNamespace(_busy=True, _current_task_id="helper",
                                                        _accepting_owner_messages=True)
    read = owner_held_state.files_after_cut
    monkeypatch.setattr(owner_held_state, "files_after_cut", lambda *args: read(*args) if opens(turn) else None)
    return (turn, f"[Host fact: the files of the row {address}, pending under its words, are decided]",
            tmp_path / "task_results/artifacts/helper/attachments" / ref["upload"])


def test_a_finish_chosen_before_its_files_were_decided_is_held_at_the_next_round_top_once(tmp_path, monkeypatch):
    """AK6 after ``finish_task``: the author saw the words with their file pending and chose a finish; the writer went
    while it thought. The round-top drain decides the file (its one-shot ``agent_note``), and the selection the tool
    tail would close is held there once and cleared: no closing drain could see that note again, and no later round
    may deliver the stale answer. The next round reads the file; its own finish is delivered and asks nothing more."""
    from ouroboros.loop_messages import _extract_plain_text_from_content as plain
    from ouroboros.owner_held_state import PENDING_COPY
    from tests.test_completion_hold_observation import facts, finish, holds, sha

    turn, header, copied = _helper_loop_with_held_files(tmp_path, monkeypatch, lambda turn: bool(turn.calls))
    text, _usage, _trace = turn.run([finish("Answer before the file"), finish("Answer after the file")])

    assert text == "Answer after the file" and len(turn.calls) == 2
    assert [facts(held) for held in holds(tmp_path)] == [
        (1, "selection", "agent_note", None, sha("Answer before the file"))]
    first, second = ([plain(m.get("content")) for m in call] for call in turn.calls)
    assert any(PENDING_COPY in row for row in first) and not any(header in row for row in first)
    decided = [i for i, row in enumerate(second) if header in row]
    notice = [i for i, row in enumerate(second) if "Completion held: context arrived" in row]
    assert decided and notice and decided[0] <= notice[0] and copied.read_bytes() == b"owner evidence"
    assert not [m for m in turn.calls[1] if m.get("role") == "assistant"
                and plain(m.get("content")) == "Answer before the file"]  # no prose turn is made up for the hold


@pytest.mark.parametrize("decided_at", ["stop_drain", "closing_drain", "never"])
def test_an_authored_stop_waits_one_round_for_files_decided_after_it(tmp_path, monkeypatch, decided_at):
    """AK6 for ``finish_task(action="stop")``: the file shown pending is decided by the stop's own drain after its batch
    (the writer went while the author thought) or only by the delivery's closing drain (the writer held until that
    last attempt). My human's file is read before the stop is published: held once (``agent_note``), the next
    round reads it and its stop is published. At the stop's drain the held selection gets a notice and no made-up
    prose turn; at the closing drain the stop's words stay where they were said, before the file. A writer held past
    that last attempt leaves the file pending: the stop goes out at once, as before, with no wait and no new call."""
    from ouroboros.loop_messages import _extract_plain_text_from_content as plain
    from tests.test_completion_hold_observation import facts, finish, holds, sha

    def opens(turn):
        if decided_at != "closing_drain":
            return decided_at == "stop_drain" and bool(turn.calls)
        return turn.registry._ctx.owner_message_admission_agent._accepting_owner_messages is False  # the close

    turn, header, copied = _helper_loop_with_held_files(tmp_path, monkeypatch, opens)
    text, _usage, trace = turn.run([finish("Partial", action="stop", rationale="Unfinished"),
                                    finish("Partial", action="stop", rationale="Unfinished")])

    assert text == "Partial" and trace["task_completion"]["action"] == "stop"
    if decided_at == "never":
        assert len(turn.calls) == 1 and holds(tmp_path) == [] and not copied.exists()
        return
    assert len(turn.calls) == 2
    assert [facts(held) for held in holds(tmp_path)] == [(1, "selection", "agent_note", None, sha("Partial"))]
    second = turn.calls[1]
    said = [i for i, m in enumerate(second) if m.get("role") == "assistant" and plain(m.get("content")) == "Partial"]
    shown = [i for i, m in enumerate(second) if header in plain(m.get("content"))]
    assert shown and copied.read_bytes() == b"owner evidence"
    if decided_at == "stop_drain":
        later = [plain(m.get("content")) for m in second[shown[0]:]]
        assert not said and any("Completion held: context arrived" in row for row in later)
    else:
        assert said and said[-1] < shown[0]


def test_a_hard_rail_met_at_the_stops_drain_keeps_its_forced_end_over_files_decided_there(tmp_path, monkeypatch):
    """The stop's drain decides the file while a hard rail is met at the same drain (here the authored completion's
    budget): the rail's forced end stands as before, with no hold and no further model call."""
    from ouroboros import loop, loop_budget
    from tests.test_completion_hold_observation import finish, holds

    turn, _header, copied = _helper_loop_with_held_files(tmp_path, monkeypatch, lambda turn: bool(turn.calls))
    fallback, rails = loop._forced_fallback_result, []

    def record_rail(*args, **kwargs):
        rails.append(kwargs["source"])
        return fallback(*args, **kwargs)

    monkeypatch.setattr(loop, "_forced_fallback_result", record_rail)
    monkeypatch.setattr(loop_budget, "authored_completion_budget_exhausted", lambda *a: True)
    turn.run([finish("Partial", action="stop", rationale="Unfinished")])
    assert len(turn.calls) == 1 and rails == ["authored_stop_at_hard_rail"] and holds(tmp_path) == []
    assert copied.read_bytes() == b"owner evidence"  # decided by that very drain


@pytest.mark.parametrize("slot, chosen, controls, pending, expect", [
    ("_completion_selected", {"action": "finish"}, {"agent_note": True}, False, ("selection", "agent_note")),
    ("_completion_selected", {"action": "finish"}, {"agent_note": True}, True, ("resume", "agent_note")),
    ("_completion_selected", {"action": "stop"}, {"agent_note": True}, False, None),
    ("_completion_selected", {"action": "stop"}, {"agent_note": True, "files_decided": True}, False,
     ("selection", "agent_note")),
    ("_completion_selected", {"action": "finish"}, {"owner_carried_addressed": ["row"]}, False,
     ("selection", "owner_followup", "owner_carried")),
    ("_completion_selected", {"action": "stop"}, {"owner_carried_addressed": ["row"]}, False,
     ("selection", "owner_followup", "owner_carried")),
    ("_completion_selected", {"action": "finish"}, {"agent_note": True, "owner_carried_addressed": ["row"]}, False,
     ("selection", "owner_followup", "owner_carried")),
    ("_completion_request", {"action": "finish", "reply_later": True}, {"agent_note": True}, False, None),
    ("_completion_request", {"action": "finish", "reply_later": True}, {"owner_carried_addressed": ["row"]}, False, None),
    ("_completion_selected", {"action": "finish"}, {}, False, None),
], ids=["finish-note", "resumed-finish-note", "stop-note", "stop-files", "finish-row", "stop-row",
        "finish-note-and-row", "reply-later", "reply-later-row", "nothing-shown"])
def test_round_top_mail_holds_a_ready_selection_only_for_what_it_showed(tmp_path, monkeypatch, slot, chosen,
                                                                       controls, pending, expect):
    """The round-top drain's hold alone: what it showed (my human's words carried to this work, their files decided now,
    an agent's note) holds a ready selection once: it is cleared, a notice and a fresh selection control follow, one hold
    names whose words it waits for. A stop stands for an agent's note and waits for my human's words and files; a
    reply_later staging is not ready; nothing shown holds nothing. (A finish a restart left staged is taken before the
    drain: ``test_completion_selection.test_a_saved_finish_is_taken_first_and_held_for_words_the_restart_brought``.)"""
    from ouroboros.loop_completion_schema import drain_before_completion

    held, armed = [], []
    monkeypatch.setattr("ouroboros.loop_delivery.observe_completion_hold",
                        lambda _tools, _ctx, origin, *reason: held.append((origin, *reason)))
    monkeypatch.setattr("ouroboros.loop_delivery._arm_delivery_control",
                        lambda *_a, control="awaiting_control", **_k: armed.append(control))
    live = _helper(tmp_path)
    setattr(live, slot, chosen)
    limit = SimpleNamespace(messages=[], incoming_messages=queue.Queue(), drive_root=tmp_path, task_id="helper",
                            event_queue=None, owner_msg_seen=set(), llm_trace={})
    assert drain_before_completion(SimpleNamespace(_ctx=live), limit, pending_candidate=pending,
                                   drain=lambda *_a, **_k: dict(controls)) == controls
    if expect is None:
        assert getattr(live, slot) is chosen and held == armed == [] and limit.messages == []
        return
    assert getattr(live, "_completion_selected", None) is None and getattr(live, "_completion_request", None) is None
    words = "owner_carried" in expect
    assert held == [expect] and armed == ["owner_revision_required" if words else "awaiting_control"]
    assert limit.messages[-1]["content"].startswith("[SYSTEM NOTICE] Completion held: " + (
        "new words for this work arrived" if words else "context arrived"))


@pytest.mark.parametrize("selection", ["none", "exact", "changed", "different-upload"])
def test_a_separately_carried_opening_file_names_only_its_verified_selected_copy(tmp_path, selection):
    from ouroboros.artifacts import stage_task_attachments, task_artifact_dir_path
    from ouroboros.chat_uploads import NOT_GIVEN, store_upload, upload_specs
    from ouroboros.owner_held_state import ATTACHMENT_SELECTION_UPPER
    from ouroboros.owner_relay import owner_quote, owner_row_address, owner_row_source
    from ouroboros.project_dialogue import owner_message_entry

    data = b"owner evidence"
    _, ref = store_upload(data, "report.txt", data_dir=tmp_path)
    row = dialogue_store.append(tmp_path, "chat", {"chat_id": 1, "direction": "in", "source": "web",
        "text": "See this report.", "ts": "2026-10-01T00:00:00Z", "client_message_id": "owner-report",
        "attachments": [ref]}).row
    address = owner_row_address(row)
    child = tmp_path / "child"
    helper = _helper(child)
    helper.budget_drive_root = tmp_path
    helper.task_metadata[ATTACHMENT_SELECTION_UPPER] = dialogue_store.stream_end(tmp_path, "chat")
    manifest = []
    if selection != "none":
        other = store_upload(data, "report.txt", data_dir=tmp_path)[1] if selection == "different-upload" else ref
        manifest = stage_task_attachments(child, "helper", upload_specs({"attachments": [other]}, tmp_path))
        [copied] = manifest
        assert copied["status"] == "staged", copied
        if selection == "changed":
            (task_artifact_dir_path(child, "helper") / copied["relpath"]).write_bytes(b"X" * len(data))
    helper.task_contract = {"attachment_manifest": manifest,
                            "inherited_attachment_paths": [item["relpath"] for item in manifest]}
    assert _carried_entry(tmp_path, child, "helper", owner_quote(tmp_path, row, address=address))[1]

    messages = []  # no earlier projection to name the copy or say it was withheld
    controls = _drain_incoming_messages(messages, queue.Queue(), child, "helper", None, set(), owner_ctx=helper)
    assert controls["owner_carried_addressed"] == [address]
    text = "\n".join(str(message["content"]) for message in messages)
    assert row["text"] in text and "[Host-retained attachments: report.txt (" in text
    assert "[Host-retained attachments]\n" not in text and "[Host attachment delivery]" not in text
    if selection == "exact":
        assert f"read_file(root='artifact_store', path='{copied['relpath']}')" in text
        assert NOT_GIVEN not in text
    else:
        assert f"{NOT_GIVEN}: no selected copy for this work" in text
        assert "read_file(root='artifact_store'" not in text
    store = task_artifact_dir_path(child, "helper") / "attachments"
    actual = sorted(path.name for path in store.iterdir()) if store.exists() else []
    assert actual == [item["relpath"].rsplit("/", 1)[-1] for item in manifest]
    held = held_owner_messages(helper)[address]
    assert owner_row_address(held) == address
    assert held["attachments"] == owner_message_entry(tmp_path, owner_row_source(row)[0]).row["attachments"] == [ref]


def test_resumed_api_helper_copies_later_files_even_in_the_rebuilt_view(tmp_path):
    from ouroboros import context_input_selection, owner_wait
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.chat_uploads import claim_refs, store_upload
    from ouroboros.owner_held_state import ATTACHMENT_SELECTION_UPPER
    from ouroboros.owner_relay import owner_quote, owner_row_identity

    child = tmp_path / "child"
    original = _helper(child)
    original.task_contract = {"inherited_attachment_paths": []}
    messages = [{"role": "system", "content": "Birth view"}, {"role": "user", "content": "Assignment."}]
    copies = task_artifact_dir_path(child, "helper") / "attachments"
    rows = {}
    for label in ("initial", "later"):
        _, upload = store_upload(label.encode(), f"{label}.txt", data_dir=tmp_path)
        claim_refs([upload], tmp_path)
        row = {"chat_id": 1, "direction": "in", "client_message_id": "same-client-id",
               "ts": "2026-10-01T00:00:00Z", "text": "Check the totals.", "attachments": [upload]}
        address = format_address(row_address(row))
        rows[label] = (row, address, owner_row_identity(row)["row_sha256"], upload["upload"])

    initial_row, initial_addr, initial, initial_file = rows["initial"]
    later_row, later_addr, later, later_file = rows["later"]
    original.task_metadata["budget_drive_root"] = str(tmp_path)
    original.task_metadata[ATTACHMENT_SELECTION_UPPER] = _legacy_attachment_cut(tmp_path, initial_row, later_row)
    original._historical_author_inputs = {"task_id": "helper", "anchors": [{
        "position": "first", "source_ref": "context_checkpoints/first", "status": "captured",
        "physical_source_status": "observed_projection", "helper_owner_rows": {initial: "context"},
    }]}
    state = owner_wait.continuation_state(original, messages, {}, {}, 1, [], set())
    resumed = _helper(child)
    resumed.task_contract = original.task_contract
    resumed.task_metadata = original.task_metadata
    seen = set()
    owner_wait.restore_continuation_state(SimpleNamespace(_ctx=resumed), state, messages, {}, {}, seen)
    assert resumed._restore_accepted_owner_mail
    rebuilt = "initial\nlater"
    messages[0] = {"role": "system", "content": [{"type": "text", "text": rebuilt}]}
    state = json.loads(json.dumps(owner_wait.continuation_state(resumed, messages, {}, {}, 2, [], seen)))
    resumed = _helper(child)
    resumed.task_contract = original.task_contract
    resumed.task_metadata = original.task_metadata
    messages, seen = [], set()
    owner_wait.restore_continuation_state(SimpleNamespace(_ctx=resumed), state, messages, {}, {}, seen)
    view = SimpleNamespace(spec=SimpleNamespace(role="child"), owner_words=rebuilt, owner_words_sources={"rows": [
        {"source": "room_message", "carrier": "room", "row_sha256": digest} for digest in (initial, later)]})
    core = SimpleNamespace(memory_view=view, section_task_id="helper", dynamic_head_sections=(), dynamic_head_text="")
    projection = SimpleNamespace(system_message=lambda: messages[0], memory_facts={})
    resumed.context_fit_plan = SimpleNamespace(core=core, initial_mode="full", projection=lambda _: projection)
    assert context_input_selection.helper_owner_rows_in_system(resumed, messages) == {initial: "context", later: "context"}
    for row, address in ((initial_row, initial_addr), (later_row, later_addr)):
        assert _carried_entry(tmp_path, child, "helper", owner_quote(tmp_path, row, address=address))[1]

    controls = _drain_incoming_messages(messages, queue.Queue(), child, "helper", None, seen, owner_ctx=resumed)
    assert set(controls["owner_carried_addressed"]) == {initial_addr, later_addr}
    assert "in your starting words was addressed" in str(messages)
    assert str(messages[2:]).count(later_row["text"]) == 1
    assert not (copies / initial_file).exists()
    assert (copies / later_file).read_bytes() == b"later"


def _nanny_owner_input(root, data, name):
    from ouroboros import owner_words
    from ouroboros.chat_uploads import claim_refs, store_upload

    _, upload = store_upload(data, name, data_dir=root)
    claim_refs([upload], root)
    # Legacy dialogue can hold repeated client ids; new ingress deduplicates them.
    row = {"chat_id": 1, "direction": "in", "ts": "2026-10-01T00:00:00Z", "text": "Check the totals.",
           "client_message_id": "same-client-id", "attachments": [upload]}
    address = format_address(row_address(row))
    words = owner_words._chat_words(row, key=address, carrier="room", source="room_message", root=root)
    return row, address, words, upload


def _legacy_attachment_cut(root, older, later):
    """Give the tests canonical positions for distinct legacy rows with the same client id and time."""
    from ouroboros.chat_chain import resolve_row

    dialogue_test.seed(root, live={"chat": [older, later]})
    dialogue_test.import_all(root)
    _, before = resolve_row(root, row_address(older))
    _, after = resolve_row(root, row_address(later))
    assert before["seq"] < after["seq"]
    return after["seq"]


def _nanny_owner_view(ctx, rows):
    from ouroboros import owner_words

    opening = owner_words.render_owner_words(rows, audience="child")
    system = {"role": "system", "content": [{"type": "text", "text": opening}]}
    view = SimpleNamespace(spec=SimpleNamespace(role="nanny"), owner_words=opening, owner_words_sources={"rows": rows})
    core = SimpleNamespace(memory_view=view, section_task_id=ctx.task_id, dynamic_head_sections=(), dynamic_head_text="")
    projection = SimpleNamespace(system_message=lambda: system, memory_facts={})
    ctx.context_fit_plan = SimpleNamespace(core=core, initial_mode="full", projection=lambda _: projection)
    return system


@pytest.mark.parametrize("source_kind", ["nanny-view", "session-order", "prior-passive-carriage", "selector-omitted"])
def test_paused_session_nanny_distinguishes_later_files_from_the_opening_row(tmp_path, source_kind):
    from ouroboros import owner_held_state, owner_wait, owner_words
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.owner_relay import owner_quote
    from ouroboros.subagent_work_order import compile_external_work_order

    birth, birth_address, birth_words, birth_upload = _nanny_owner_input(tmp_path, b"earlier upload", "earlier.txt")
    new, new_address, new_words, new_upload = _nanny_owner_input(tmp_path, b"later upload", "new.txt")
    cut = _legacy_attachment_cut(tmp_path, birth, new)
    child = tmp_path / "child"
    nanny = _helper(child)
    nanny.task_metadata["budget_drive_root"] = str(tmp_path)
    nanny._configured_subagent_route_kind = "agent_session"
    if source_kind != "selector-omitted":
        nanny.task_metadata["task_contract"] = {"inherited_attachment_paths": []}
        nanny.task_metadata[owner_held_state.ATTACHMENT_SELECTION_UPPER] = cut
    frozen_in_order = source_kind in ("session-order", "prior-passive-carriage")
    if frozen_in_order:
        nanny.task_metadata[owner_words.ROOM_FIELD] = birth_words
        order = compile_external_work_order({"id": "helper", "objective": "Read the selected evidence.",
                                             "metadata": nanny.task_metadata})
        assert birth["text"] in order
    messages = [_nanny_owner_view(nanny, [] if frozen_in_order else birth_words), {"role": "user", "content": "Your assignment."},
                {"role": "assistant", "content": "Waiting for the owner."}]
    seen = set()
    previously_carried = source_kind == "prior-passive-carriage"
    if previously_carried:
        assert write_relay(child, "helper", relay_id=f"carry-context:{birth_address}", note="",
                           quotes=[owner_quote(tmp_path, birth, address=birth_address)], chat_id=1,
                           teller_task_id="root", canonical_root=tmp_path,
                           host_carried={"went_to": "sibling", "context_only": True})[1]
        _drain_incoming_messages(messages, queue.Queue(), child, "helper", None, seen, owner_ctx=nanny)
        assert birth["text"] in messages[-1]["content"]
    state = owner_wait.continuation_state(nanny, messages, {}, {}, 1, [], seen)
    assert new_address != birth_address and new_words[0]["ref"] == birth_words[0]["ref"]

    def restore(state):
        resumed = _helper(child)
        resumed._configured_subagent_route_kind = "agent_session"
        resumed.task_metadata = nanny.task_metadata
        messages, seen = [], set()
        owner_wait.restore_continuation_state(SimpleNamespace(_ctx=resumed), state, messages, {}, {}, seen)
        return resumed, messages, seen

    resumed, messages, seen = restore(state)
    # A later row appears in the refreshed view before its addressed file delivery and a second restore.
    messages[0] = _nanny_owner_view(resumed, new_words)
    state = json.loads(json.dumps(owner_wait.continuation_state(resumed, messages, {}, {}, 2, [], seen)))
    resumed, messages, seen = restore(state)
    _nanny_owner_view(resumed, new_words)  # recovery also has a rebuilt plan for the later view
    for row, address in ((birth, birth_address), (new, new_address)):
        assert _carried_entry(tmp_path, child, "helper", owner_quote(tmp_path, row, address=address))[1]
    assert resumed._restore_accepted_owner_mail
    boundary = len(messages)
    controls = _drain_incoming_messages(messages, queue.Queue(), child, "helper", None, seen, owner_ctx=resumed)
    assert controls["owner_carried_addressed"] == [birth_address, new_address]
    delivered = "\n".join(str(message["content"]) for message in messages[boundary:])
    assert delivered.count(new["text"]) == (1 if previously_carried else 2)
    assert ("in your context was addressed" in delivered) == previously_carried
    assert set(held_owner_messages(resumed)) == {birth_address, new_address}
    copies = task_artifact_dir_path(child, "helper") / "attachments"
    assert (copies / new_upload["upload"]).read_bytes() == b"later upload"
    earlier_copy = copies / birth_upload["upload"]
    if source_kind == "selector-omitted":
        assert earlier_copy.read_bytes() == b"earlier upload"
    else:
        assert not earlier_copy.exists()

    state = json.loads(json.dumps(owner_wait.continuation_state(resumed, messages, {}, {}, 3, [], seen)))
    resumed, messages, seen = restore(state)
    assert write_relay(child, "helper", relay_id=f"repeat:{new_address}", note="",
                       quotes=[owner_quote(tmp_path, new, address=new_address)], chat_id=1,
                       teller_task_id="root", canonical_root=tmp_path, host_carried={"went_to": ""})[1]
    boundary = len(messages)
    controls = _drain_incoming_messages(messages, queue.Queue(), child, "helper", None, seen, owner_ctx=resumed)
    assert not controls.get("owner_carried_addressed")
    assert new["text"] not in str(messages[boundary:])


def test_live_nanny_credits_only_the_exact_row_in_the_opening_view(tmp_path):
    from ouroboros import owner_held_state
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.owner_relay import owner_quote

    child = tmp_path / "child"
    nanny = _helper(child)
    nanny.task_metadata["budget_drive_root"] = str(tmp_path)
    nanny._configured_subagent_route_kind = "agent_session"
    nanny.task_metadata["task_contract"] = {"inherited_attachment_paths": []}
    birth, first_address, rows, first = _nanny_owner_input(tmp_path, b"earlier upload", "earlier.txt")
    later, second_address, _, second = _nanny_owner_input(tmp_path, b"later upload", "later.txt")
    nanny.task_metadata[owner_held_state.ATTACHMENT_SELECTION_UPPER] = _legacy_attachment_cut(tmp_path, birth, later)
    messages = [_nanny_owner_view(nanny, rows), {"role": "user", "content": "Your assignment."}]
    for row, address in ((birth, first_address), (later, second_address)):
        assert _carried_entry(tmp_path, child, "helper", owner_quote(tmp_path, row, address=address))[1]

    controls = _drain_incoming_messages(messages, queue.Queue(), child, "helper", None, set(), owner_ctx=nanny)
    assert controls["owner_carried_addressed"] == [first_address, second_address]
    assert str(messages[1:]).count(birth["text"]) == 1
    assert "in your starting words was addressed" in str(messages[1:])
    copies = task_artifact_dir_path(child, "helper") / "attachments"
    assert not (copies / first["upload"]).exists()
    assert (copies / second["upload"]).read_bytes() == b"later upload"


@pytest.mark.parametrize("selected", [False, True], ids=["plain", "selected-reply"])
def test_a_carried_row_told_on_keeps_the_address_its_store_answers_to(tmp_path, selected):
    """A row the host carried is held with its carriage fact beside it. Told on to another work, and on again, it
    is the same stored row: each holder keeps it under the address the store's sha-checked read answers to, as a
    row that reached that work, and a selected reply keeps its passage."""
    from ouroboros.chat_chain import resolve_row
    from ouroboros.owner_relay import inject_relay, owner_quote, owner_row_address

    excerpt = {"text": "owner", "start_utf16": 6}
    _, replied = source(tmp_path)
    reply = {"reply_to": {"address": replied, "role": "user", "author_label": "You", "excerpt": excerpt}} if selected else {}
    stored = dialogue_store.append(tmp_path, "chat", {"chat_id": 1, "direction": "in", "ts": "2026-10-01T00:01:00Z",
                                                     "text": "Carry this on.", "client_message_id": "owner-2", **reply}).row
    address = format_address(row_address(stored))
    assert resolve_row(tmp_path, address)[0] == stored
    child = tmp_path / "child"
    child.mkdir()
    _carried_entry(tmp_path, child, "helper", owner_quote(tmp_path, stored, address=address), went_to="sibling")
    holder = _helper(child)
    _drain_incoming_messages([], queue.Queue(), child, "helper", None, set(), owner_ctx=holder)
    carried = held_owner_messages(holder)[address]
    assert carried["carried"]["went_to"] == "sibling" and owner_row_address(carried) == address
    for hop in ("second", "third"):
        quotes, error = quote_rows(holder, [address])
        assert not error
        entry, created = write_relay(tmp_path, hop, relay_id=f"onward-{hop}", note="note", quotes=quotes, chat_id=1,
                                     teller_task_id=holder.task_id)
        assert created
        assert all("carried" not in owned for owned in entry["owner_rows"]), "where it reached the sender stays with the sender"
        holder, frames = context(tmp_path), []
        holder.task_id = hop
        inject_relay(holder, entry, frames)
        held = held_owner_messages(holder)
        assert list(held) == [address] and "carried" not in held[address]
        assert [row["msg_id"] for row in holder._owner_directives] == [address]
        assert resolve_row(tmp_path, next(iter(held)))[0] == stored, "the address is the stored row's own"
        quote = frames[int(selected)]["content"]  # a passage's source stands in its own row before the quote
        assert f"handle {address}]" in quote
        if selected:
            assert holder._owner_directives[0]["reply_to"]["excerpt"] == excerpt
            assert f"Sender-selected passage of You at {replied}" in quote
            assert frames[0]["content"].startswith("[Full source from ") and f" at {replied}]\n" in frames[0]["content"]


def test_one_address_is_one_entry_and_a_row_held_under_the_same_fact_renders_nothing(tmp_path):
    """Two drains of a root write the member identical bytes under one id, whichever name the project has by then;
    an entry delivered again (a crash before its ack) renders nothing more; a context entry after the addressed one
    renders nothing; an addressed entry after a context one flips the fact and is shown once."""
    from ouroboros.owner_relay import carry_to_members, inject_relay, owner_quote, retain_owner_message
    from ouroboros.projects_registry import create_project, update_project
    from ouroboros.task_results import write_task_result
    project = create_project(tmp_path, "alpha", name="Alpha")
    row = {"chat_id": project["chat_id"], "direction": "in", "ts": "2026-10-01T00:00:00Z", "text": "exact words",
           "client_message_id": "owner-1"}
    dialogue_store.append(tmp_path, "chat", row)
    address = format_address(row_address(row))
    write_task_result(tmp_path, "member", "running", delegation_role="subagent", parent_task_id="root", root_task_id="root")
    root = context(tmp_path)
    root.task_id = "root"
    retain_owner_message(root, row)
    carry_to_members(root, delivered=True)
    update_project(tmp_path, project["id"], name="Beta")
    carry_to_members(root, delivered=True)  # the member holds the id: no second write, whatever the room is called now
    [entry] = drain_owner_entries(tmp_path, "member")
    assert entry["msg_id"] == f"relay:carry:{address}:member" and entry["source_task_id"] == "root"
    assert entry["relay"]["source"]["label"] == "Alpha" and entry["host_carried"] == {"went_to": ""}
    quote = owner_quote(tmp_path, row, address=address)
    member, messages = _helper(tmp_path, "member"), []
    assert inject_relay(member, entry, messages) == [address] and len(messages) == 1
    assert inject_relay(member, entry, messages) == [] and len(messages) == 1  # delivered again: no second line
    context_entry, _ = _carried_entry(tmp_path, tmp_path, "member", quote, went_to="sibling")
    assert inject_relay(member, context_entry, messages) == [] and len(messages) == 1
    assert held_owner_messages(member)[address]["carried"]["went_to"] == ""  # never downgraded to context
    # The other direction: a row held as context, addressed since, is shown once more and its fact flips.
    second = {**row, "client_message_id": "owner-2", "text": "second words", "ts": "2026-10-01T00:02:00Z"}
    dialogue_store.append(tmp_path, "chat", second)
    second_address = format_address(row_address(second))
    second_quote = owner_quote(tmp_path, second, address=second_address)
    as_context, _ = _carried_entry(tmp_path, tmp_path, "member", second_quote, went_to="sibling")
    assert inject_relay(member, as_context, messages) == [] and len(messages) == 2
    assert "went to sibling" in str(messages[1]["content"])
    assert held_owner_messages(member)[second_address]["carried"]["went_to"] == "sibling"
    addressed, _ = _carried_entry(tmp_path, tmp_path, "member", second_quote)
    assert inject_relay(member, addressed, messages) == [second_address] and len(messages) == 3
    assert "reached this work" in str(messages[2]["content"])
    assert held_owner_messages(member)[second_address]["carried"]["went_to"] == ""
    assert inject_relay(member, as_context, messages) == [] and len(messages) == 3


def test_a_failed_write_stops_no_other_member_and_the_next_drain_writes_it_once(tmp_path, monkeypatch):
    """The carriage keeps no delivery state: a write that raises for one member leaves the others written, the next
    drain (of a restarted drainer, with nothing kept in the process) writes exactly the missing entry, a root's
    quiet drain writes a grandchild born below a settled child, and a quiet drain of a helper reads no member while
    a drain that delivered, scheduled a helper or follows a failed write runs the pass."""
    from ouroboros import owner_relay
    from ouroboros.owner_relay import carry_to_members, retain_owner_message
    from ouroboros.task_results import write_task_result
    row, address = source(tmp_path)
    root = context(tmp_path, row)
    root.task_id = "root"
    retain_owner_message(root, row)
    for member in ("a", "b"):
        write_task_result(tmp_path, member, "running", delegation_role="subagent", parent_task_id="root", root_task_id="root")
    write_task_result(tmp_path, "done", "completed", delegation_role="subagent", parent_task_id="root", root_task_id="root")
    real = owner_relay.write_relay

    def failing(drive, task_id, **kwargs):
        if task_id == "a":
            raise OSError("injected mailbox outage")
        return real(drive, task_id, **kwargs)

    monkeypatch.setattr(owner_relay, "write_relay", failing)
    carry_to_members(root, delivered=True)
    assert not drain_owner_entries(tmp_path, "a") and len(drain_owner_entries(tmp_path, "b")) == 1
    assert not drain_owner_entries(tmp_path, "done") and root._carriage_memo["failed"] is True
    monkeypatch.setattr(owner_relay, "write_relay", real)
    restarted = context(tmp_path, row)  # the drainer restarted: a fresh context, no memo, the same retained row
    restarted.task_id = "root"
    retain_owner_message(restarted, row)
    carry_to_members(restarted, delivered=False)
    assert [entry["msg_id"] for entry in drain_owner_entries(tmp_path, "a")] == [f"relay:carry:{address}:a"]
    assert len(drain_owner_entries(tmp_path, "b")) == 1 and restarted._carriage_memo["failed"] is False
    monkeypatch.setattr(owner_relay, "write_relay", lambda *a, **k: (_ for _ in ()).throw(AssertionError("written twice")))
    carry_to_members(root, delivered=True)  # the process that failed, a drain that delivered: nothing is missing
    assert root._carriage_memo["failed"] is False
    # A grandchild born below a child that settled since the last pass: the root's quiet drain writes it, once.
    monkeypatch.setattr(owner_relay, "write_relay", real)
    write_task_result(tmp_path, "b", "completed", delegation_role="subagent", parent_task_id="root", root_task_id="root")
    write_task_result(tmp_path, "grand", "running", delegation_role="subagent", parent_task_id="b", root_task_id="root")
    carry_to_members(root, delivered=False)
    assert [entry["msg_id"] for entry in drain_owner_entries(tmp_path, "grand")] == [f"relay:carry:{address}:grand"]
    assert len(drain_owner_entries(tmp_path, "b")) == 1 and root._carriage_memo["members"] == {"a", "grand"}
    carry_to_members(root, delivered=False)
    assert len(drain_owner_entries(tmp_path, "grand")) == 1
    # The skip rule at a helper, both ways: a quiet drain reads no member; delivery, a new helper or a failed write does.
    reads = []
    monkeypatch.setattr("ouroboros.task_status.find_child_tasks", lambda *a, **k: reads.append(k) or [])
    helper = context(tmp_path, row)
    helper.task_id, helper.task_metadata = "b", {"delegation_role": "subagent", "root_task_id": "root"}
    carry_to_members(helper, delivered=False)  # the attempt's first pass reads
    carry_to_members(helper, delivered=False)
    assert len(reads) == 1 and reads[0]["scope"] == "direct"
    carry_to_members(helper, delivered=True)
    helper._last_scheduled_subagents = [{"task_id": "c"}]
    carry_to_members(helper, delivered=False)
    helper._carriage_memo["failed"] = True
    carry_to_members(helper, delivered=False)
    carry_to_members(helper, delivered=False)
    assert len(reads) == 4


def test_quoteless_relay_to_child_drive_labels_source_from_canonical_registry(tmp_path):
    from ouroboros.projects_registry import create_project

    canonical = tmp_path / "canonical"
    child = tmp_path / "child"
    project = create_project(canonical, "nova", name="Nova")
    args = dict(relay_id="cross-drive", note="A project note", quotes=[], chat_id=project["chat_id"],
                teller_task_id="teller", canonical_root=canonical)
    entry, created = write_relay(child, "receiver", **args)
    assert created
    assert entry["relay"]["source"]["label"] == "Nova"
    assert entry["relay"]["source"]["chat_id"] == project["chat_id"]
    assert entry["relay_canonical_root"] == str(canonical)
    assert write_relay(child, "receiver", **args) == (entry, False)
    assert len(drain_owner_entries(child, "receiver")) == 1


@pytest.mark.parametrize("source_count", [1, 2])
@pytest.mark.parametrize("revoked", [False, True])
def test_forwarded_rows_keep_each_source_through_pending_read_delivery_and_continue(tmp_path, source_count, revoked):
    """A→B→C may combine sources. Each row keeps its own authority, full reply and attached bytes at every hop."""
    from ouroboros import places, owner_words
    from ouroboros.chat_references import reference_from_row
    from ouroboros.chat_uploads import store_upload, claim_refs
    from ouroboros.owner_continue import owner_sources, owner_corpus_rows, declared_inputs
    from ouroboros.owner_relay import inject_relay, owner_row_address
    from tests.test_place_owner_author import _place_row

    middle_root, final_root = tmp_path / "middle", tmp_path / "final"
    middle, rows, roots, handles, uploads = context(middle_root), [], [], [], []
    for index in range(source_count):
        root = tmp_path / f"source-{index}"
        place = places.connect_place(root, connector="bridge", provider="chat", account_id="qa", label="Source")
        places.edit_place(root, place.place_id, "confirm_owner_account", author="owner",
                          platform_actor_id="anton", account_id="qa")
        target = {"chat_id": 1, "direction": "out", "ts": "2026-09-30T05:40:00Z",
                  "text": f"Proposal {index}. " * 100, "client_message_id": "proposal"}
        dialogue_store.append(root, "chat", target)
        _path, upload = store_upload(f"attachment {index}".encode(), "note.txt", data_dir=root)
        claim_refs([upload], root)
        row = _place_row(place.place_id, text=f"owner words {index}", client_message_id=f"owner-{index}",
                         reply_to=reference_from_row(target), attachments=[upload])
        dialogue_store.append(root, "chat", row)
        stored = next(item.row for item in dialogue_store.rows_by_client_id(root, f"owner-{index}"))
        handle = owner_row_address(stored)
        quotes, error = quote_rows(context(root, stored), [handle])
        assert not error
        entry, _ = write_relay(middle_root, middle.task_id, relay_id=f"first-{index}", note="context", quotes=quotes,
                                chat_id=1, teller_task_id="first", canonical_root=root)
        inject_relay(middle, entry, [])
        rows.append((stored, target)); roots.append((root, place)); handles.append(handle); uploads.append(upload)
    quotes, error = quote_rows(middle, handles)
    assert not error and len(quotes) == source_count
    entry, _ = write_relay(final_root, "final", relay_id="forwarded", note="context", quotes=quotes,
                            chat_id=1, teller_task_id=middle.task_id, canonical_root=middle_root)
    if revoked:
        root, place = roots[0]
        places.edit_place(root, place.place_id, "revoke_owner_account", author="owner",
                          platform_actor_id="anton", account_id="qa")
    expected = rows[1:] if revoked else rows
    pending, _ = owner_words.task_owner_words(final_root, "final", task={"id": "final"})
    assert [r["text"] for r in pending if r["source"] != owner_words.REPLY_TARGET] == [r[0]["text"] for r in expected]
    assert [r["text"] for r in pending if r["source"] == owner_words.REPLY_TARGET] == [r[1]["text"] for r in expected]
    record = {"origin_message_text": "Original work", "origin_message_ref": {},
              "owner_mailbox": {"rows": [], "read_complete": True}}
    before_drain = owner_sources(final_root, record, "final")
    inputs = declared_inputs("final", record, before_drain)
    assert len(inputs) == len(expected)
    for item, index in zip(inputs, range(1 if revoked else 0, source_count)):
        assert item["status"] == "staged"
        from pathlib import Path
        assert Path(item["abs_path"]).read_bytes() == f"attachment {index}".encode()
    final = context(final_root); final.task_id = "final"
    events = queue.Queue()
    _drain_incoming_messages([], queue.Queue(), final_root, "final", events, set(), owner_ctx=final)
    assert [r["content"] for r in getattr(final, "_owner_directives", [])] == [r[0]["text"] for r in expected]
    assert not select_return(final, "forwarded")[0], "nobody in a place reads an answer left in its room"
    if expected:
        saved_ack = events.get_nowait()["relay_ack"]
        assert [q["source"]["address"] for q in saved_ack["quotes"]] == handles[1 if revoked else 0:]
        assert saved_ack["source"]["address"] == handles[1 if revoked else 0]
    for index in range(1 if revoked else 0, source_count):
        delivered = final_root / "task_results/artifacts/final/attachments" / uploads[index]["upload"]
        assert delivered.read_bytes() == f"attachment {index}".encode()
    continued = owner_sources(final_root, {"origin_message_text": "Original work", "origin_message_ref": {},
                                         "owner_mailbox": {"rows": [], "read_complete": True}}, "final")
    assert not continued["gaps"]
    assert [r["content"] for r in continued["later"]] == [r[0]["text"] for r in expected]
    assert [r["reply_to"]["text"] for r in continued["later"]] == [r[1]["text"] for r in expected]
    assert [r["content"] for r in owner_corpus_rows(continued)][1:] == [r[0]["text"] for r in expected]
    if not revoked:
        from ouroboros.project_dialogue import chat_annotation_receipt
        from ouroboros.owner_relay import publish_relay_ack
        for index, (root, _place) in enumerate(roots):
            assert chat_annotation_receipt(root, f"owner-{index}", "forwarded")["status"] == "read"
        sent = []
        publish_relay_ack(final_root, "final", saved_ack, SimpleNamespace(send_routing_ack=lambda *a, **kw: sent.append(kw)))
        assert {row["client_message_id"] for row in sent} == {f"owner-{i}" for i in range(source_count)}


@pytest.mark.parametrize("revoked", ["before", "after", "none"])
@pytest.mark.parametrize("addressed", [False, True], ids=["peer-quote", "addressed-reply"])
def test_relay_ack_and_return_name_only_owner_rows_that_entered_the_transcript(tmp_path, revoked, addressed):
    from copy import deepcopy

    from ouroboros import places
    from ouroboros.owner_mailbox import acknowledge_transcript_entry
    from ouroboros.owner_relay import inject_relay, publish_relay_ack, task_words_text
    from ouroboros.owner_words import FIELD, carried_owner_corpus, governing_words_for_schedule, safety_owner_ids, safety_sources
    from ouroboros.project_dialogue import chat_annotation_receipt
    from ouroboros.safety_evidence import locate_safety_quote, with_author
    from tests.test_place_owner_author import _place_row

    source_root, target_root = tmp_path / "source", tmp_path / "recipient"
    place = places.connect_place(source_root, connector="bridge", provider="chat", account_id="qa", label="Team")
    places.edit_place(source_root, place.place_id, "confirm_owner_account", author="owner",
                      platform_actor_id="anton", account_id="qa")
    row = _place_row(place.place_id)
    dialogue_store.append(source_root, "chat", row)
    stored = next(item.row for item in dialogue_store.iter_rows(source_root, "chat"))
    quotes, error = quote_rows(context(source_root, stored), [format_address(row_address(stored))])
    assert not error
    entry, _ = write_relay(target_root, "receiver", relay_id="revoke", note="" if addressed else "Peer note",
                            quotes=quotes, chat_id=stored["chat_id"] if addressed else 1,
                            teller_task_id="" if addressed else "teller", canonical_root=source_root, work_reply=addressed)
    def revoke():
        places.edit_place(source_root, place.place_id, "revoke_owner_account", author="owner",
                          platform_actor_id="anton", account_id="qa")
    if revoked == "before":
        revoke()
    receiver = context(target_root); receiver.task_id = "receiver"
    messages = []
    inject_relay(receiver, entry, messages)
    if revoked != "before":
        [saved] = receiver._owner_directives
        assert not saved.get("mail_kind"), "confirmation at delivery is not a permanent writer's kind"
        assert safety_sources(receiver)[0]["mail_kind"] == "owner_text"  # live proof, against the original store
        assert safety_owner_ids(receiver)
        # Read the same delivery after loading an earlier corpus and helper field; both used to keep owner_text.
        receiver.task_metadata.update(governing_words_for_schedule(receiver))
        [inherited] = receiver.task_metadata[FIELD]
        assert not inherited.get("mail_kind")
        saved["mail_kind"] = inherited["mail_kind"] = "owner_text"
        historical = deepcopy((receiver._owner_directives, receiver.task_metadata, messages, entry["_relay_delivery"]))
    if revoked == "after":
        revoke()  # actual prior delivery remains a fact even if authority changes before acknowledgement
    assert acknowledge_transcript_entry(target_root, "receiver", entry)
    annotation = chat_annotation_receipt(source_root, stored["client_message_id"], "revoke")
    if revoked == "before":
        assert not getattr(receiver, "_owner_directives", []) and not annotation
        assert not receiver._open_relays
        if addressed:
            assert not messages  # a work Reply carries no independent peer note
        else:
            assert "Peer note" in str(messages)
    else:
        assert [r["content"] for r in receiver._owner_directives] == [stored["text"]]
        assert ("revoke" in receiver._open_relays) is addressed, "a place's room is no way back but for a direct Reply"
        if addressed:  # a direct Reply owes a response, not a peer's routing annotation
            assert not annotation and receiver._open_relays["revoke"]["work_reply"] is True
        else:
            assert annotation["status"] == "read"
        assert ("The owner addressed this work directly" in str(messages)) is addressed
        fresh = governing_words_for_schedule(receiver).get(FIELD, [])
        report = task_words_text(target_root, {"id": "child", "metadata": receiver.task_metadata,
                                               "held_owner_messages": receiver._held_owner_messages})
        live = safety_sources(receiver)
        assert any(r["content"] == stored["text"] for r in live)  # the checker still has its text as context
        bundle = {"occasion": {"retained_host_sources": True, "sources": [with_author(r, {}) for r in live]}}
        hit = locate_safety_quote(stored["text"], bundle)
        if revoked == "after":
            assert all(r.get("source") == "unconfirmed_place_message" and "mail_kind" not in r for r in live)
            assert hit["kind"] == "other" and not safety_owner_ids(receiver) and not fresh and not carried_owner_corpus(receiver)
            assert stored["text"] not in report
        else:
            assert hit["kind"] == "owner" and [r["text"] for r in fresh] == [stored["text"]] and stored["text"] in report
            assert not fresh[0].get("mail_kind")
            assert [r["content"] for r in carried_owner_corpus(receiver)] == [stored["text"]]
        assert (receiver._owner_directives, receiver.task_metadata, messages, entry["_relay_delivery"]) == historical
    if not addressed:
        sent = []
        publish_relay_ack(target_root, "receiver", entry.get("_relay_delivery", entry["relay"]),
                          SimpleNamespace(send_routing_ack=lambda *a, **kw: sent.append(kw)))
        assert len(sent) == (0 if revoked == "before" else 1)


@pytest.mark.parametrize("revoked", [False, True])
def test_tree_mail_rechecks_place_confirmation_at_the_fresh_child_delivery(tmp_path, revoked):
    from ouroboros import places
    from ouroboros.owner_relay import inject_carried, owner_quote, owner_row_address
    from tests.test_place_owner_author import _place_row

    source_root, target_root = tmp_path / "source", tmp_path / "child"
    place = places.connect_place(source_root, connector="bridge", provider="chat", account_id="qa", label="Team")
    binding = dict(author="owner", platform_actor_id="anton", account_id="qa")
    places.edit_place(source_root, place.place_id, "confirm_owner_account", **binding)
    row = _place_row(place.place_id)
    quote = owner_quote(source_root, row)
    entry, _ = write_relay(target_root, "child", relay_id="tree-words", note="", quotes=[quote],
                           chat_id=1, teller_task_id="parent", canonical_root=source_root, host_carried={"went_to": ""})
    if revoked:
        places.edit_place(source_root, place.place_id, "revoke_owner_account", **binding)
    ctx = context(target_root)
    ctx.task_id = "child"
    messages = []
    assert inject_carried(ctx, entry, messages) == ([] if revoked else [owner_row_address(row)])
    assert (row["text"] in str(messages)) is not revoked
    assert (owner_row_address(row) in held_owner_messages(ctx)) is not revoked


def test_cross_root_return_reference_survives_continue(tmp_path):
    from ouroboros.owner_continue import owner_sources
    from ouroboros.tools.control_runtime import _send_user_message

    source_root, target_root = tmp_path / "source", tmp_path / "target"
    row, handle = source(source_root)
    quotes, error = quote_rows(context(source_root, row), [handle])
    assert not error
    write_relay(target_root, "receiver", relay_id="return", note="context", quotes=quotes,
                chat_id=1, teller_task_id="teller", canonical_root=source_root)
    receiver = context(target_root); receiver.task_id = "receiver"
    _drain_incoming_messages([], queue.Queue(), target_root, "receiver", None, set(), owner_ctx=receiver)
    sources = owner_sources(target_root, {"origin_message_text": "Work", "origin_message_ref": {},
                                          "held_owner_messages": receiver._held_owner_messages,
                                          "open_relays": receiver._open_relays,
                                          "owner_mailbox": {"rows": [], "read_complete": True}}, "receiver")
    successor = context(target_root); successor.task_id = "successor"
    successor.task_metadata = continuation_metadata("receiver", sources)
    held_owner_messages(successor)
    assert _send_user_message(successor, "Done", reply_to_relay="return").startswith("OK:")
    [event] = successor.pending_events
    assert event["progress_meta"]["reply_to"]["snippet"] == "exact owner words"


def _dispatch_ctx(tmp_path, task_id="asker"):
    """A work's loop context as the agent builds one at dispatch: its dispatch metadata carries no held map."""
    from tests._budget_pause_exact_helpers import _loop_ctx

    ctx, _limit = _loop_ctx(tmp_path, task_id)
    ctx.budget_drive_root, ctx.task_metadata, ctx._loop_mailbox_seen_ids = tmp_path, {"root_task_id": task_id}, set()
    ctx.current_chat_id, ctx.pending_events, ctx.drive_logs = 1, [], lambda: tmp_path / "logs"
    (tmp_path / "logs").mkdir(parents=True, exist_ok=True)
    return ctx


def test_a_new_dispatch_of_a_work_keeps_its_held_words_and_open_relays_on_its_record(tmp_path, monkeypatch):
    """The work holds the owner's answer to its card and another work's relay quoting an owner row; both sit on its
    record. It parks and resumes in a new dispatch of the same id: the agent builds the context first
    (``build_runtime_section``: ``owner_quote_handles``), then the loop restores the continuation. The record must still
    hold both rows and the open relay at the end, and a Continue of the work must inherit them: a first build that
    replaced the record from the dispatch metadata alone emptied the quote handles of three works on 13 Nov."""
    import json

    from ouroboros import owner_wait
    from ouroboros.context import build_runtime_section
    from ouroboros.owner_continue import owner_sources
    from ouroboros.owner_relay import flush_held_state
    from ouroboros.task_results import load_task_result
    from ouroboros.working_checkpoint import flush_content_acks
    from tests._context_shared import _make_health_env
    from tests.test_question_answer_routing import answer, runtime

    app, _bridge, _q, _task = runtime(tmp_path, monkeypatch)
    row, relayed = source(tmp_path)
    quotes, error = quote_rows(context(tmp_path, row), [relayed])
    assert not error
    write_relay(tmp_path, "asker", relay_id="r1", note="Another work's note", quotes=quotes, chat_id=1,
                teller_task_id="teller")
    first = _dispatch_ctx(tmp_path)
    assert answer(app).status_code == 200
    _drain_incoming_messages([], queue.Queue(), tmp_path, "asker", None, first._loop_mailbox_seen_ids,
                             owner_ctx=first, defer_content_ack=True)
    flush_content_acks(first)
    held = set(first._held_owner_messages)
    assert relayed in held and len(held) == 2 and "r1" in first._open_relays
    assert set(load_task_result(tmp_path, "asker")["held_owner_messages"]) == held, "baseline: the durable copy"
    saved = json.loads(json.dumps(owner_wait.continuation_state(first, [], {}, {}, 1, [], set())))  # the park's source

    second = _dispatch_ctx(tmp_path)  # the same task id in a new dispatch: a fresh context, no held map in metadata
    build_runtime_section(_make_health_env(tmp_path / "env"), {"id": "asker", "metadata": second.task_metadata},
                          ctx=second)  # agent._prepare_task_context -> build_llm_messages, before the loop runs
    at_build = load_task_result(tmp_path, "asker") or {}
    assert set(at_build.get("held_owner_messages") or {}) == held and "r1" in (at_build.get("open_relays") or {})
    owner_wait.restore_continuation_state(SimpleNamespace(_ctx=second), saved, [], {}, {}, set())
    assert set(second._held_owner_messages) == held and "r1" in second._open_relays, "memory is whole again"
    flush_held_state(second)  # what the terminal save (working_checkpoint.save_terminal) adds

    after = load_task_result(tmp_path, "asker") or {}
    assert set(after.get("held_owner_messages") or {}) == held and "r1" in (after.get("open_relays") or {})
    assert set(owner_sources(tmp_path, after, "asker")["held_owner_messages"]) == held, "a Continue inherits them"


@pytest.mark.parametrize("parks", [False, True])
def test_an_answered_relay_stays_closed_when_the_same_continue_successor_starts_again(tmp_path, monkeypatch, parks):
    """A Continue successor inherits an open relay (``metadata.continuation.owner_sources``) and answers it, so the
    relay leaves its map and its record. It then starts again under the same id (a cold resume or a restart): its own
    present, empty map is its state, so the unchanged metadata does not reopen the relay; the quoted row stays held.
    A start whose first read of the record fails does not replace it from the inherited view (``_settle_seed``), in
    its own process or after it parks with that view and resumes (the continuation keeps the view partial)."""
    from ouroboros.owner_continue import owner_sources
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.tools.control_runtime import _send_user_message

    row, handle = source(tmp_path)
    quotes, error = quote_rows(context(tmp_path, row), [handle])
    assert not error
    write_relay(tmp_path, "receiver", relay_id="return", note="context", quotes=quotes, chat_id=1,
                teller_task_id="teller")
    receiver = context(tmp_path); receiver.task_id = "receiver"
    _drain_incoming_messages([], queue.Queue(), tmp_path, "receiver", None, set(), owner_ctx=receiver)
    sources = owner_sources(tmp_path, {"origin_message_text": "Work", "origin_message_ref": {},
                                       "held_owner_messages": receiver._held_owner_messages,
                                       "open_relays": receiver._open_relays,
                                       "owner_mailbox": {"rows": [], "read_complete": True}}, "receiver")
    assert "return" in sources["open_relays"]
    write_task_result(tmp_path, "successor", "running")

    def dispatch():
        ctx = context(tmp_path)
        ctx.task_id, ctx.task_metadata = "successor", continuation_metadata("receiver", sources)
        held_owner_messages(ctx)  # this dispatch's first context build
        return ctx

    first = dispatch()
    assert "return" in first._open_relays
    assert _send_user_message(first, "Done", reply_to_relay="return").startswith("OK:")
    assert (load_task_result(tmp_path, "successor") or {}).get("open_relays") == {}, "answered on the record"
    again = dispatch()
    assert again._open_relays == {}, "not reopened from the unchanged metadata"
    assert set(again._held_owner_messages) == set(first._held_owner_messages) and again._held_owner_messages

    # The same start with the store too busy to read the record: its first build sees only the inherited view, so
    # no write may replace the record from it; once a read lands the record keeps its rows and its closed relay.
    from ouroboros import task_store
    from ouroboros.owner_relay import flush_held_state, retain_owner_message
    from ouroboros.store import StoreBusy

    real_read, busy = task_store.read_document, {"on": True}

    def read(root, task_id, **kwargs):
        if busy["on"] and task_id == "successor":
            raise StoreBusy("controlled busy read", reason="test")
        return real_read(root, task_id, **kwargs)

    monkeypatch.setattr(task_store, "read_document", read)
    blind = dispatch()
    assert "return" in blind._open_relays, "the inherited view only"
    later = {"chat_id": 1, "direction": "in", "ts": "2026-10-02T00:00:00Z", "text": "later owner words",
             "client_message_id": "owner-2", "attachments": []}
    dialogue_store.append(tmp_path, "chat", later)
    assert retain_owner_message(blind, later)
    busy["on"] = False
    record = load_task_result(tmp_path, "successor") or {}
    assert record.get("open_relays") == {} and set(record["held_owner_messages"]) == set(first._held_owner_messages)
    if parks:  # it parks with that partial view and resumes in a new dispatch that can read the record
        import json

        from ouroboros import owner_wait

        saved = json.loads(json.dumps(owner_wait.continuation_state(blind, [], {}, {}, 1, [], set())))
        blind = dispatch()
        owner_wait.restore_continuation_state(SimpleNamespace(_ctx=blind), saved, [], {}, {}, set())
    flush_held_state(blind)  # the terminal save: the record reads now
    record = load_task_result(tmp_path, "successor") or {}
    assert record.get("open_relays") == {} == blind._open_relays, "the answered relay stays closed"
    assert set(record["held_owner_messages"]) == set(first._held_owner_messages) | set(blind._held_owner_messages)
    assert len(record["held_owner_messages"]) == len(first._held_owner_messages) + 1, "the later row joins them"


def test_running_work_content_contract_delivers_its_room_to_root_child_and_nanny(tmp_path, monkeypatch):
    """Ingress -> addressed mailbox -> next drain -> every member, without cross-room broadcast.

    The first-request contract lives in test_memory_view_content_contract. This is
    the already-running half: real routing and drains, exact words and provenance,
    append-only requests and a quiet repeat. Marks have a separate contract.
    """
    from copy import deepcopy

    from ouroboros import server_owner_routing
    from ouroboros.project_dialogue import build_owner_message_ref
    from ouroboros.projects_registry import create_project
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.registry import ToolContext
    from supervisor import queue as supervisor_queue
    from tests.test_project_routing_v664 import _ctx

    room = create_project(tmp_path, "contract-running", name="Running compass")
    other = create_project(tmp_path, "contract-unrelated", name="Unrelated orchard")
    tasks = {
        "root": {"id": "running-root", "root_task_id": "running-root", "delegation_role": "root"},
        "child": {"id": "running-child", "parent_task_id": "running-root", "root_task_id": "running-root",
                  "delegation_role": "subagent", "configured_subagent": {"id": "child", "route": {"kind": "api_model"}}},
        "nanny": {"id": "running-nanny", "parent_task_id": "running-root", "root_task_id": "running-root",
                  "delegation_role": "subagent", "configured_subagent": {"id": "nanny", "route": {"kind": "agent_session"}}},
        "other": {"id": "unrelated-root", "root_task_id": "unrelated-root", "delegation_role": "root"},
    }
    actors, messages, seen = {}, {}, {}
    prefix = [{"role": "system", "content": "Captured start view stays unchanged."},
              {"role": "user", "content": "The original assignment."},
              {"role": "assistant", "content": "I have started the work."}]
    for role, task in tasks.items():
        project = other if role == "other" else room
        task.update(chat_id=project["chat_id"], project_id=project["id"], drive_root=str(tmp_path))
        write_task_result(tmp_path, task["id"], "running", **{key: value for key, value in task.items() if key != "id"})
        actors[role] = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=task["id"],
                                  current_chat_id=task["chat_id"], project_id=task["project_id"], task_metadata=task)
        messages[role], seen[role] = deepcopy(prefix), set()
    running = {task["id"]: {"task": task, "started_at": 1.0} for task in tasks.values()}
    host = _ctx(tmp_path, running=running, direct=lambda *_a, **_kw: pytest.fail("a sole room reader takes this message"))
    monkeypatch.setattr(supervisor_queue, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(supervisor_queue, "ACCEPTANCE_FENCES", {})

    def arrives(project, ident, text, stamp):
        row = {"chat_id": project["chat_id"], "client_message_id": ident, "text": text,
               "ts": stamp, "direction": "in"}
        assert dialogue_store.append(tmp_path, "chat", row) is not None
        server_owner_routing._route_owner_message(object(), host, {
            "chat_id": row["chat_id"], "text": text, "log_text": text, "client_message_id": ident,
            "origin_message_ref": build_owner_message_ref(chat_id=row["chat_id"], client_message_id=ident,
                                                          ts=stamp, text=text),
        })
        return row

    def drain(role):
        _drain_incoming_messages(messages[role], queue.Queue(), tmp_path, tasks[role]["id"],
                                 None, seen[role], owner_ctx=actors[role])
        assert messages[role][:len(prefix)] == prefix
        return "\n".join(message["content"] for message in messages[role][len(prefix):])

    foreign = arrives(other, "late-orchard", "Leave the unrelated orchard open.", "2026-11-10T10:01:00+00:00")
    assert "Leave the unrelated orchard open." in drain("other")  # ingress really delivered somewhere
    for role in ("root", "child", "nanny"):
        assert drain(role) == "" and not held_owner_messages(actors[role])
    own = arrives(room, "late-compass", "  Keep north exactly here; do not rotate it.  ", "2026-11-10T10:02:00+00:00")
    address = format_address(row_address(own))
    root_text = drain("root")  # this very drain carries the row to the children
    assert "[Message from my human]" in root_text and own["text"] in root_text
    assert address in root_text  # the printed source address carries the exact room and timestamp
    assert f"row:{room['chat_id']}@2026-11-10T10:02:00+00:00#" in root_text
    for role in ("child", "nanny"):
        text = drain(role)
        assert (f"[Owner words quoted verbatim; 2026-11-10T10:02:00+00:00; Running compass; "
                f"carried to this work by the host (reached this work); handle {address}]\n{own['text']}") in text
    for role in ("root", "child", "nanny"):
        text = "\n".join(message["content"] for message in messages[role])
        assert text.count(own["text"]) == 1 and foreign["text"] not in text
        held = held_owner_messages(actors[role])[address]
        assert (held["text"], held["chat_id"], held["ts"]) == (own["text"], room["chat_id"], own["ts"])
        before = deepcopy(messages[role])
        drain(role)
        assert messages[role] == before
    assert own["text"] not in drain("other")


@pytest.mark.parametrize("comment", ["", "  when the tide turns  "])
def test_history_of_a_relay_preserves_the_act_or_exact_words(tmp_path, comment):
    from ouroboros.dialogue_provenance import relation_text
    from ouroboros.owner_relay import owner_quote, relay_envelope

    card = {"quiz_id": "tide-card", "state": "answered", "question": "Which chart?", "assumption": "Last year's chart",
            "options": ["Use the tide chart"], "answered_index": 0, "comment": comment}
    row = {"type": "quiz_answer", "task_id": "chart-maker", "quiz": card, "chat_id": 1, "ts": "2040-02-11T12:00:00Z"}
    quote = owner_quote(tmp_path, row)
    relay = relay_envelope("chart-handoff", [quote], chat_id=1)
    assert relay["text"] == (comment or "1. Use the tide chart")
    frame = relation_text({"relay": relay})
    assert quote["source"]["address"] in frame
    if comment:
        assert "Owner words quoted" in frame and frame.endswith("\n" + comment)
    else:
        assert "pressed" in frame and "Use the tide chart" in frame and "chart-maker" in frame
        assert "Owner words quoted" not in frame
    # The kept frame says "you" to the task that asked: every reader is told whose "you" that is beside its address, by
    # the asker's name where the answer's own id holds it. My human's words and a living card's frame carry no such note.
    whose, [kept] = "; the host's \"you\" is ", relay["quotes"]
    assert relation_text({"relay": relay}, model=True) == frame
    assert ("You continued under the assumption" in frame) is (whose in frame) is not bool(comment)
    assert comment or frame.endswith("]\n" + kept["question_frame"])  # the stored bytes, whole
    named = {**kept, "source": {**kept["source"], "client_message_id": "quiz_answer:chart-maker:tide-card"}}
    assert (whose + "task chart-maker" in relation_text({"relay": {"quotes": [named]}})) is not bool(comment)
    untyped = {key: value for key, value in kept.items() if key != "input_source"}  # as kept before acts were typed
    assert whose in relation_text({"relay": {"quotes": [untyped]}})
    button = {**kept, "input_source": "owner_press", "card_id": "tide-buttons", "form": False}
    assert whose not in relation_text({"relay": {"quotes": [button]}})
    assert relation_text({"relay": {"quotes": [{**button, "text": ""}]}}) == ""


@pytest.mark.parametrize("answer", [{"attachments": [{"name": "chart.pdf", "upload": "stored-id", "mime": "application/pdf", "size": 12}]},
                                    {"answered_index": 0}], ids=["files-alone", "press"])
def test_room_readers_show_a_relayed_answer_without_words_whole_and_say_whom_its_frame_calls_you(tmp_path, answer):
    """A note that passes on an answer in which my human wrote nothing. Whoever opens that row (``memory_read``) or
    searches the conversation (``chat_history``) reads the question and the act or the files, as the host's record and
    not as my human's words, and learns that its "you" is the task that asked. Every stored byte stays."""
    from supervisor.message_bus import log_chat

    from ouroboros.dialogue_provenance import quote_words
    from ouroboros.memory import Memory
    from ouroboros.owner_quiz import recorded_answer_frame
    from ouroboros.owner_relay import owner_quote
    from ouroboros.tools.chronicle import _memory_read
    from ouroboros.tools.registry import ToolContext

    card = {"quiz_id": "tide-card", "state": "answered", "question": "Which chart?", "assumption": "Last year's chart",
            "options": ["Use the tide chart"], "asked_at": "2040-02-11T09:00:00Z", "answered_at": "2040-02-11T12:00:00Z",
            **answer}
    frame = recorded_answer_frame(card, asker="chart-maker")
    assert "\nYou continued under the assumption: Last year's chart" in frame
    answered = {"type": "quiz_answer", "source": "owner_quiz_answer", "direction": "system", "task_id": "chart-maker",
                "quiz": card, "chat_id": 1, "ts": card["answered_at"], "text": frame,
                "client_message_id": "quiz_answer:chart-maker:tide-card"}
    dialogue_store.append(tmp_path, "chat", answered)
    entry, _ = write_relay(tmp_path, "receiver", relay_id="tide", note="Please redraw it", chat_id=1,
                           quotes=[owner_quote(tmp_path, answered)], teller_task_id="teller")
    log_chat("out", 1, 0, entry["text"], ts=entry["ts"], task_id="receiver", record_type="relay_entry",
             client_message_id=entry["msg_id"], message_meta={"relay": entry["relay"]}, drive_root=tmp_path,
             require_write=True)
    [stored] = [found.row for found in dialogue_store.rows_by_client_id(tmp_path, entry["msg_id"])]
    address, told = format_address(row_address(stored)), "the host's \"you\" is task chart-maker, which asked"
    whole = (f"Please redraw it\n[Owner card answer from Main {format_address(row_address(answered))}; {told}]\n{frame}")

    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="reader01", current_chat_id=1)
    opened = _memory_read(ctx, room_id="1", rows=True, **{"from": address, "to": address})
    found = Memory(tmp_path).chat_history(count=10, search="Please redraw it")
    # chat_history indents the row under its heading. memory_read prints its text as kept.
    for read, text in ((opened, whole), (found, "\n  " + whole.replace("\n", "\n  "))):
        assert text in read and read.count("Which chart?") == 1, read
        assert "Owner words quoted" not in read and ("chart.pdf" in read) is ("attachments" in answer)
    # The answer's own row in that conversation carries the same frame, and under it whom the frame addresses.
    own = f" · Owner [source=owner_quiz_answer]\n{frame}\n[{told}]".replace("\n", "\n  ")
    assert own in Memory(tmp_path).chat_history(count=10, search="Which chart?")
    # The label is the reader's: the row, its quote and what may be cited from the note are what they were.
    assert stored["relay"]["quotes"][0]["question_frame"] == frame and stored["text"] == "Please redraw it"
    assert quote_words(stored, tmp_path) == "Please redraw it"


@pytest.mark.parametrize("shape", ["captured", "reconstructed", "unnamed"])
@pytest.mark.parametrize("has_data", [True, False], ids=["nonblank-data", "empty-data"])
def test_history_of_a_legacy_relayed_form_keeps_its_data_choice_and_card(tmp_path, shape, has_data):
    """Read retained data, including empty fields and line breaks, under the exact original address."""
    import json

    from ouroboros.dialogue_provenance import relation_text
    from ouroboros.owner_relay import owner_quote, owner_row_address, relay_envelope

    values = {"ink": "teal", "size": "", "note": "line one\nline two"} if has_data else {"ink": "", "size": ""}
    recorded = "teal\nline one\nline two" if has_data else "Apply"
    card_id, stamp = "card_0123456789abcdef", "2040-03-01T09:00:00Z"
    if shape == "captured":
        row = {"direction": "in", "chat_id": 1, "ts": stamp, "client_message_id": "ink-form",
               "text": "Apply", "card_press": {"task_id": "designer", "card_id": card_id, "request_id": "ink-1",
                   "submission": {"label": "Apply", "title": "Ink for the club flyer", "values": values}}}
    else:
        card = {"address": f"card {card_id} of task designer", "author": "Ouroboros, task designer", "card_id": card_id,
                "text": "Ink for the club flyer\nSave", "pressed_label": "Apply"}
        row = {"direction": "in", "chat_id": 1, "ts": stamp, "text": recorded, "corpus_answer": {
            "source": "owner_mailbox" if has_data else "owner_press", "source_task_id": "designer",
            "reply_to": card if shape == "unnamed" else {**card, "submitted_values": values}}}
    quote = owner_quote(tmp_path, row)
    address = owner_row_address(row)
    assert quote["source"]["address"] == address and quote["source"]["ts"] == stamp
    assert quote["card_id"] == card_id and "entered_fields" not in quote
    history = relation_text({"relay": relay_envelope("ink-form", [quote], chat_id=1)})
    assert address in history
    head = "[Host record: submitted fields (JSON): "
    fields = [line[len(head):-1].rsplit("; independently entered fields: ", 1)
              for line in history.split("\n") if line.startswith(head)]
    assert [(json.loads(data), names) for data, names in fields] == (
        [] if shape == "unnamed" else [(values, "not recorded")])
    assert quote["input_source"] == "owner_card_input"
    assert "[Owner words quoted from" not in history and "[Owner card answer from" not in history
    assert "[Owner card input from" in history and "not recorded" in history
    assert "wrote no words" not in history
    if has_data:
        assert history.count(recorded) == (1 if shape == "unnamed" else 0)
    assert "Ink for the club flyer" in history and "task designer" in history
    assert ("[Host note: " in history) is (shape != "captured")
    if shape == "captured":
        assert "Ink for the club flyer\nApply" in history
    else:
        assert "pressed «Apply»" in history and "Ink for the club flyer\nSave" in history


def test_passive_card_selection_leaves_an_ordinary_answer_and_its_file_together():
    from ouroboros.answer_facts import late_quiz_input, selected_card_reading

    block = {"quiz_id": "tea", "state": "answered", "question": "Which tea?", "options": ["Green tea"],
             "answered_index": 0, "comment": "After lunch", "attachments": [{"name": "tea.txt", "unavailable": "missing"}]}
    fact = late_quiz_input({"task_id": "tea-tray", "quiz_id": "tea"}, block, "owner_quiz_answer")
    assert fact["pressed"] == "1. Green tea" and fact["attachments"][0]["name"] == "tea.txt"
    assert "Which tea?" in fact["reply_to"]["text"]
    for missing in (None, {}):
        assert selected_card_reading(missing, ()) == {}
    assert selected_card_reading(fact, ()) == fact


def test_history_reads_old_tea_form_fields_without_quoting_them():
    from ouroboros.dialogue_provenance import relation_text

    quote = {"source": {"label": "Tea room", "address": "tea-input"}, "input_source": "owner_mailbox",
             "text": "Green tea", "card_id": "tea-card", "submitted_values": {"tea": "Green tea"},
             "question_frame": "Tea order\nSend"}
    for extra, typing in (({}, "not recorded"), ({"entered_fields": [], "input_source": "owner_press"}, "[]")):
        history = relation_text({"relay": {"quotes": [{**quote, **extra}]}})
        assert "[Owner words quoted from" not in history
        assert f'{{"tea": "Green tea"}}; independently entered fields: {typing}]' in history
        assert "Tea order\nSend" in history and "tea-input" in history
    assert "entered_fields" not in quote and quote["text"] == "Green tea"


def test_relay_puts_last_local_words_on_each_press_and_excludes_carried_words(tmp_path):
    import queue
    from ouroboros.answer_facts import last_own_words
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_relay import owner_quote, write_relay

    ctx = context(tmp_path)
    local = {"source": "direct_incoming", "content": "Keep the blue bowl", "client_message_id": "local-blue",
             "chat_id": "1", "ts": "2040-01-01T01:00:00Z"}
    other = {**local, "client_message_id": "other-blue", "carried": True, "ts": "2040-01-02T01:00:00Z"}
    ctx._owner_directives = [other]
    assert last_own_words(ctx) == ""
    ctx._owner_directives = [local, other]
    line = last_own_words(ctx)
    assert "local-blue" in line
    card = {"quiz_id": "bowl", "state": "answered", "question": "Which bowl?", "options": ["Blue"], "answered_index": 0}
    quotes = []
    for index, comment in enumerate(("", "", "  here  ")):
        row = {"type": "quiz_answer", "direction": "system", "source": "owner_quiz_answer", "task_id": "bowl-maker",
               "quiz": {**card, "comment": comment}, "chat_id": 1, "ts": local["ts"], "client_message_id": f"bowl-{index}"}
        quotes.append(owner_quote(tmp_path, row))
    assert write_relay(tmp_path, ctx.task_id, relay_id="bowl-delivery", note="Read the cards",
                       quotes=quotes, chat_id=1, teller_task_id="bowl-runner")[1]
    messages = []
    _drain_incoming_messages(messages, queue.Queue(), tmp_path, ctx.task_id, None, set(), owner_ctx=ctx)
    owner_rows = [m for m in messages if m.get("_host_context_kind") == "owner_words"]
    assert [line in m["content"] for m in owner_rows] == [True, True, False]
    assert all(line not in m["content"] for m in messages if m not in owner_rows)


def test_a_carried_corpus_answer_keeps_its_card_without_a_room_row(tmp_path):
    from ouroboros.owner_relay import _rows_to_carry, inject_relay
    from ouroboros.owner_words import answered_card_reply

    ctx = context(tmp_path)
    card = {"quiz_id": "reed-option", "question": "Which reed?", "options": ["Tall reed"],
            "answered_index": 0}
    target = answered_card_reply(card, "reed-maker")
    ctx._owner_directives = [
        {"source": "owner_press", "content": "1. Tall reed", "reply_to": target, "source_task_id": "reed-maker",
         "quiz_id": "reed-option", "client_message_id": "reed-press", "chat_id": "1"},
        {"source": "owner_mailbox", "content": "  before dusk  ", "client_message_id": "reed-text", "chat_id": "1"}]
    child = _helper(tmp_path, "reed-reader")
    frames = []
    for _, _, quote, *_rest in _rows_to_carry(ctx, tmp_path):
        assert quote["owner_row"]["_owner_corpus_rebuilt"] is True
        entry, created = _carried_entry(tmp_path, tmp_path, child.task_id, quote, went_to=ctx.task_id)
        assert created
        inject_relay(child, entry, frames)
    assert len(frames) == 2
    press, words = (row["content"] for row in frames)
    assert "Owner words quoted verbatim" not in press and "pressed" in press
    assert "Which reed?" in press and "reed-maker" in press
    assert "Owner words quoted verbatim" in words and words.endswith("  before dusk  ")
    assert not getattr(child, "_owner_directives", None)


def test_a_relay_built_before_act_labels_still_renders_a_press_as_a_press(tmp_path):
    from ouroboros.owner_relay import inject_relay, owner_quote, relay_envelope
    from ouroboros.dialogue_provenance import relation_text

    card = {"quiz_id": "paper-choice", "question": "Which paper?", "state": "answered",
            "options": ["Green paper"], "answered_index": 0}
    row = {"type": "quiz_answer", "source": "owner_quiz_answer", "direction": "system", "task_id": "paper-maker",
           "quiz": card, "chat_id": 1, "ts": "2040-01-01T00:00:00Z"}
    quote = owner_quote(tmp_path, row)
    quote.pop("input_source", None)
    envelope = relay_envelope("paper-mail", [quote], chat_id=1)
    messages = []
    ctx = context(tmp_path)
    inject_relay(ctx, {"kind": "relay_entry", "relay": envelope, "source_task_id": "paper-courier",
                       "owner_rows": [row], "text": "From the maker"}, messages)
    assert "Owner card press" in messages[0]["content"] and "Owner words quoted verbatim" not in messages[0]["content"]
    assert "paper-maker" in messages[0]["content"] and "pressed" in relation_text({"relay": envelope})
    [act] = ctx._owner_directives
    assert act["source_task_id"] == "paper-maker" and act["relayed_from_task_id"] == "paper-courier"


@pytest.mark.parametrize("kind", ["press", "comment", "unavailable"])
def test_reference_only_answer_uses_its_source_store_for_history_and_receipt(tmp_path, kind):
    from ouroboros.dialogue_provenance import quote_words, relation_text
    from ouroboros.owner_quiz import record_answered, record_asked
    from ouroboros.owner_relay import inject_relay, owner_quote
    from ouroboros.owner_words import owner_words_contain

    source_root, asker, quiz = tmp_path / "source", "reed-desk", "reed-choice"
    label, comment = "Use the reed map", "  after dusk  " if kind == "comment" else ""
    # The recipient has a different card under the same task and quiz ids.
    for root, value in ((tmp_path, "unrelated answer"), (source_root, comment)):
        if root == source_root and kind == "unavailable":
            continue
        record_asked(root, asker, quiz_id=quiz, question="Which map?", options=[label])
        record_answered(root, asker, quiz_id=quiz, option_index=0, comment=value, request_id="reed-answer")
    row = {"direction": "in", "text": comment or "1. " + label, "chat_id": 1, "ts": "2040-01-01T03:00:00Z",
           "client_message_id": "reed-late", "late_answer": {"task_id": asker, "quiz_id": quiz},
           "_owner_source_root": str(source_root)}
    quote = owner_quote(tmp_path, row)
    entry, created = write_relay(tmp_path, "reed-reader", relay_id="reed-relay", note="Read the choice",
                                 quotes=[quote], teller_task_id="reed-teller", chat_id=1)
    assert created
    history = relation_text({"relay": entry["relay"]})
    ctx, frames = context(tmp_path), []
    inject_relay(ctx, entry, frames)
    [received] = ctx._owner_directives
    assert quote_words(row, source_root) == comment
    assert not owner_words_contain(ctx, label) and not owner_words_contain(ctx, "unrelated answer")
    assert ("Owner words quoted" in history) == bool(comment)
    expected = {"press": "owner_press", "comment": "owner_mailbox", "unavailable": "owner_card_input"}[kind]
    assert received["source"] == quote["input_source"] == expected
    if kind != "unavailable":
        assert received["content"] == row["text"] and received["reply_to"]["address"] == "quiz reed-choice of task reed-desk"
        assert "Which map?" in quote["question_frame"] and "Which map?" in frames[0]["content"]


def test_a_lost_submission_stays_an_input_through_carriage_and_onward_relay(tmp_path):
    from ouroboros.loop_messages import owner_input_revision, owner_reply_owed
    from ouroboros.owner_mailbox import KIND_CARD_INPUT, write_owner_message
    from ouroboros.owner_relay import _rows_to_carry, inject_relay, owner_quote
    from ouroboros.owner_words import cited_owner_basis, owner_words_contain

    ctx = context(tmp_path)
    assert write_owner_message(tmp_path, "An old card frame", ctx.task_id, kind=KIND_CARD_INPUT,
                               msg_id="card_input:card_0123456789abcdef:elm")
    _drain_incoming_messages([], queue.Queue(), tmp_path, ctx.task_id, None, set(), owner_ctx=ctx)
    [lost] = ctx._owner_directives
    words = lost["content"]
    assert owner_input_revision(ctx) == 1 and owner_reply_owed(ctx) and not owner_words_contain(ctx, words)
    child = _helper(tmp_path, "elm-reader")
    [(_, _, quote, *_rest)] = _rows_to_carry(ctx, tmp_path)
    entry, created = _carried_entry(tmp_path, tmp_path, child.task_id, quote, went_to=ctx.task_id)
    assert created
    frames = []
    inject_relay(child, entry, frames)
    assert "Owner card input" in frames[0]["content"] and "Owner words quoted" not in frames[0]["content"]
    receiver = context(tmp_path)
    held = next(iter(held_owner_messages(child).values()))
    from ouroboros.dialogue_provenance import quote_words
    assert quote_words(held, tmp_path) == ""
    ordinary, _ = source(tmp_path)
    onward, created = write_relay(tmp_path, "elm-receiver", relay_id="elm-onward", note="Two inputs",
                                  quotes=[owner_quote(tmp_path, held), owner_quote(tmp_path, ordinary)],
                                  teller_task_id=child.task_id, chat_id=1)
    assert created
    inject_relay(receiver, onward, [])
    assert receiver._owner_directives[0]["source"] == "owner_card_input"
    assert not owner_words_contain(receiver, words) and not cited_owner_basis(receiver, words)[0]
    assert owner_words_contain(receiver, ordinary["text"])


@pytest.mark.parametrize("first_available", [False, True], ids=["gap-first", "answer-first"])
@pytest.mark.parametrize("comment", ["", "  after moonrise  "], ids=["press", "comment"])
def test_reference_only_relay_quotes_one_read_of_the_askers_store(tmp_path, monkeypatch, first_available, comment):
    from ouroboros import owner_quiz
    from ouroboros.dialogue_provenance import relation_text
    from ouroboros.owner_relay import owner_quote, relay_envelope

    source_drive, asker, quiz = tmp_path / "elm-room", "elm-desk", "reed-map"
    label, question = "File the reed map", "Which map?"
    owner_quiz.record_asked(source_drive, asker, quiz_id=quiz, question=question, options=[label])
    owner_quiz.record_answered(source_drive, asker, quiz_id=quiz, option_index=0, comment=comment, request_id="elm-answer")
    row = {"direction": "in", "chat_id": 3, "client_message_id": "elm-late", "text": comment or "1. " + label,
           "late_answer": {"task_id": asker, "quiz_id": quiz}, "_owner_source_root": str(source_drive)}
    original, reads = owner_quiz.quiz_states, []

    def alternating(drive, task, **kwargs):
        reads.append((str(drive), task))
        return original(drive, task, **kwargs) if (len(reads) == 1) == first_available else {}

    monkeypatch.setattr(owner_quiz, "quiz_states", alternating)
    quote = owner_quote(tmp_path / "recipient", row)
    history = relation_text({"relay": relay_envelope("reed-relay", [quote], chat_id=3)})
    if first_available:
        assert quote["input_source"] == ("owner_mailbox" if comment else "owner_press")
        assert quote["text"] == row["text"] and question in quote["question_frame"]
        assert ("Owner words quoted" in history) is bool(comment)
        assert (comment or label) in history
    else:
        assert quote["input_source"] == "owner_card_input" and "question_frame" not in quote
        assert "accepted answer is unavailable" in quote["text"] and quote["text"] in history
        assert "Owner words quoted" not in history
    assert reads == [(str(source_drive), asker)]


@pytest.mark.parametrize("born_as, passive", [("went to root", True), ("went to root", False), ("held", False)],
                         ids=["reply-copy-written-before", "other-context", "reply-now"])
def test_a_copy_that_completes_a_citation_born_with_a_helper_keeps_the_rows_standing_for_the_helpers_below(
        tmp_path, born_as, passive):
    """A helper born holding my human's row by value with its selected passage unread takes the source from a later copy
    once; the row it then holds keeps the standing it was born with. A Reply to its root born as the passive context
    the code before this change handed (``went to root``, ``context_only``) stays context, carried nothing further
    down; context carried plainly is carried on as context; the same Reply born now, a row of the tree (``held``), is
    carried on below as a row that reached the work."""
    from ouroboros.owner_relay import _rows_to_carry, inject_relay, owner_quote, owner_row_address, owner_row_identity
    from ouroboros.owner_relay import relay_envelope
    from ouroboros.owner_words import FIELD

    excerpt = {"text": "North", "start_utf16": 0}
    reference = {"address": "row:1@source#0123456789ab", "author_label": "Mira", "role": "user", "excerpt": excerpt}
    owner = {"chat_id": 1, "direction": "in", "source": "web", "user_id": 1, "ts": "2026-11-04T09:01:00Z",
             "client_message_id": "owner-held", "text": "Which trail?", "reply_to": reference}
    address, digest = owner_row_address(owner), owner_row_identity(owner)["row_sha256"]
    full = {"address": reference["address"], "author": "Mira", "excerpt": excerpt, "role": "user", "text": "North trail."}
    born = {"text": "Which trail?", "source": "owner_mailbox", "carrier": born_as, "task_id": "root", "ts": owner["ts"],
            "ref": "chat 1 / owner-held", "row_sha256": digest,
            "reply_citation": {"address": reference["address"], "author": "Mira", "excerpt": excerpt, "role": "user",
                               "reply_view": "unread"}}
    went = born_as.removeprefix("went to ") if born_as.startswith("went to ") else ""
    quote = owner_quote(tmp_path, {**owner, "_owner_source_root": str(tmp_path), "_owner_reply_target": full}, address=address)
    fact = {"went_to": went, "enrich": True, **({"context_only": True} if passive else {})}
    entry = {"kind": "relay_entry", "msg_id": f"relay:carry-source:{address}:helper", "ts": "2026-11-04T09:03:00Z", "text": "",
             "relay": relay_envelope("carry-source", [quote], chat_id=1), "owner_rows": [quote["owner_row"]],
             "source_task_id": "root", "relay_canonical_root": str(tmp_path), "host_carried": fact}
    helper = _helper(tmp_path)
    helper.task_metadata = {**helper.task_metadata, FIELD: [born]}
    messages = []
    inject_relay(helper, entry, messages)
    held = held_owner_messages(helper)[address]
    assert held["_owner_reply_target"]["text"] == "North trail." and messages == [], "the source moved; no words again"
    assert held["carried"] == {"went_to": went, **({"context_only": True} if passive else {})}
    below = _rows_to_carry(helper, tmp_path)
    assert [(item[1], item[3], item[5]) for item in below] == ([] if passive else [(address, went, {})])


def test_a_held_selection_with_only_a_preview_takes_a_later_source_once_and_an_addressed_flip_keeps_it(tmp_path):
    """A carried entry that completes a held selected reply keys on the source itself: a held ``_owner_reply_target``
    with preview fields only is completed like one with none, by a copy of the same address and passage alone, once.
    Another passage's source, or an address this work never held, changes nothing; a context row an addressed copy
    flips keeps the source it already held. The row's standing never moves with its source."""
    from ouroboros.owner_relay import inject_relay, owner_quote, owner_row_address, relay_envelope

    excerpt = {"text": "North", "start_utf16": 0}
    reference = {"address": "row:1@source#0123456789ab", "author_label": "Mira", "role": "user",
                 "snippet": "North trail…", "excerpt": excerpt}
    owner = {"chat_id": 1, "direction": "in", "source": "web", "user_id": 1, "ts": "2026-11-04T09:01:00Z",
             "client_message_id": "owner-held", "text": "Which trail?", "reply_to": reference}
    address = owner_row_address(owner)
    files = [{"name": "trail.pdf", "mime": "application/pdf", "size": 55}]
    full = {"address": reference["address"], "author": "Mira", "excerpt": excerpt, "role": "user",
            "text": "North trail. The full body.", "attachments": files}
    preview = {"address": reference["address"], "author": "Mira", "excerpt": excerpt, "role": "user", "snippet": "North trail…"}
    standing = {"from": "root", "went_to": "routed:head", "at": "2026-11-04T09:02:00Z"}

    def entry(*, went, enrich, target):
        quote = owner_quote(tmp_path, {**owner, "_owner_source_root": str(tmp_path),
                                       **({"_owner_reply_target": target} if target else {})}, address=address)
        return {"kind": "relay_entry", "msg_id": f"relay:carry-source:{address}:member", "ts": "2026-11-04T09:03:00Z", "text": "",
                "relay": relay_envelope("carry-source", [quote], chat_id=1), "owner_rows": [quote["owner_row"]],
                "source_task_id": "root", "relay_canonical_root": str(tmp_path),
                "host_carried": {"went_to": went, **({"enrich": True} if enrich else {})}}

    member = context(tmp_path)
    member.task_id = "member"
    member._held_owner_messages = {address: {**owner, "_owner_reply_target": preview, "carried": dict(standing)}}
    messages = []
    inject_relay(member, entry(went="", enrich=True, target=full), messages)
    held = member._held_owner_messages[address]
    assert held["_owner_reply_target"] == full and held["carried"] == standing, "the source moved; the standing did not"
    assert messages == [], "no words are shown again"
    inject_relay(member, entry(went="routed:head", enrich=True, target={**full, "text": "A different body."}), messages)
    assert member._held_owner_messages[address]["_owner_reply_target"] == full, "once: the held source is not replaced"

    member._held_owner_messages = {address: {**owner, "carried": dict(standing)}}
    other_passage = {**full, "excerpt": {"text": "trail", "start_utf16": 6}}
    inject_relay(member, entry(went="routed:head", enrich=True, target=other_passage), messages)
    assert "_owner_reply_target" not in member._held_owner_messages[address], "another passage's source completes nothing"

    member._held_owner_messages = {}
    inject_relay(member, entry(went="", enrich=True, target=full), messages)
    assert member._held_owner_messages == {} and messages == [], "an address this work never held: nothing held or shown"

    member._held_owner_messages = {address: {**owner, "_owner_reply_target": full, "carried": dict(standing)}}
    inject_relay(member, entry(went="", enrich=False, target=None), messages)
    flipped = member._held_owner_messages[address]
    assert flipped["carried"]["went_to"] == "" and flipped["_owner_reply_target"] == full, "addressed now, source kept"
    assert "Which trail?" in str(messages), "the flip shows its words once, as it always did"


# --- files of the message a work answers: inherited by value, named when they cannot be copied ------------------

def _held_file(root, name, data, **row):
    from ouroboros.chat_uploads import store_upload

    _path, ref = store_upload(data, name, data_dir=root)
    return {"chat_id": 1, "direction": "in", "ts": "2024-04-08T13:45:00+00:00", "client_message_id": "owner-b",
            "text": "Check the totals in the seed table", "attachments": [ref], **row}


def test_a_file_of_another_store_is_inherited_only_from_the_callers_own_verified_copy(tmp_path):
    """B lives in another data root: the snapshot a start carries names its file without an upload id. Work the
    first work starts receives the first work's own staged copy of exactly those bytes, and the work that one
    starts receives the second's (a chain); a later file of the caller never travels. Without such a copy, with one
    of other bytes, or with one gone by the admission, the file is named ``outside_store``."""
    import pathlib

    from ouroboros.artifacts import attachment_manifest_projection, stage_task_attachments
    from ouroboros.chat_uploads import store_upload, upload_specs
    from ouroboros.owner_relay import origin_snapshot, source_upload_specs

    teller, recipient = tmp_path / "teller", tmp_path / "recipient"
    row = _held_file(teller, "seed-counts.csv", b"bed,seeds\nwest,3\n", _owner_source_root=str(teller))
    [ref] = origin_snapshot(row, recipient)["attachments"]
    assert ref["unavailable"] == "outside_store" and "upload" not in ref
    later_path, _later = store_upload(b"bed,seeds\neast,1\n", "seed-counts.csv", data_dir=recipient)
    first = stage_task_attachments(recipient, "first-work", [*upload_specs(row, teller), {"path": str(later_path)}])
    assert [item["status"] for item in first] == ["staged", "staged"]

    def caller(task_id, manifest):
        return SimpleNamespace(drive_root=recipient, task_id=task_id,
                               task_contract=attachment_manifest_projection(recipient, task_id, manifest))

    holder = first
    for task_id, new_id in (("first-work", "second-work"), ("second-work", "third-work")):
        [spec] = source_upload_specs(caller(task_id, holder), [ref])
        assert pathlib.Path(spec["path"]).samefile(holder[0]["abs_path"])
        assert (spec["label"], spec["inherited"], spec["path_only"]) == ("seed-counts.csv", True, True)
        holder = stage_task_attachments(recipient, new_id, [spec])
        assert [(item["status"], item["label"]) for item in holder] == [("staged", "seed-counts.csv")]
        assert pathlib.Path(holder[0]["abs_path"]).read_bytes() == b"bed,seeds\nwest,3\n"
    [spec] = source_upload_specs(caller("third-work", holder), [ref])
    pathlib.Path(spec["path"]).unlink()  # the caller's copy is gone by the new work's admission
    [gone] = stage_task_attachments(recipient, "fourth-work", [spec])
    assert (gone["status"], gone["reason"]) == ("rejected", "outside_store")
    for bare in (SimpleNamespace(drive_root=recipient, task_id="other-work", task_contract={}),
                 caller("third-work", holder)):  # no copy declared; then a declared copy that is gone
        [spec] = source_upload_specs(bare, [ref])
        assert spec["path"] == "" and spec["unavailable"] == "outside_store"
        [named] = stage_task_attachments(recipient, "fifth-work", [spec])
        assert (named["status"], named["reason"], named["label"]) == ("rejected", "outside_store", "seed-counts.csv")
    pathlib.Path(first[0]["abs_path"]).write_bytes(b"other bytes under the same name")
    [spec] = source_upload_specs(caller("first-work", first), [ref])
    assert spec["path"] == "", "a copy of other bytes is not that file"


def test_a_local_upload_is_inherited_by_its_id_and_a_missing_one_is_named(tmp_path):
    """The snapshot's ref of a file saved in this store stages from that upload by its id and saved identity; a ref
    that names no saved upload is named ``missing``; nothing is looked up by the message's text or client id."""
    import pathlib

    from ouroboros.artifacts import stage_task_attachments
    from ouroboros.chat_uploads import unavailable_ref, uploads_dir
    from ouroboros.owner_relay import origin_snapshot, source_upload_specs

    row = _held_file(tmp_path, "seed-counts.csv", b"bed,seeds\nnorth,8\n")
    [ref] = origin_snapshot(row, tmp_path)["attachments"]
    ctx = SimpleNamespace(drive_root=tmp_path, task_id="first-work")
    saved, lost = source_upload_specs(ctx, [ref, unavailable_ref("old-notes.txt")])
    assert pathlib.Path(saved["path"]).samefile(uploads_dir(tmp_path) / ref["upload"]) and "unavailable" not in saved
    assert (lost["path"], lost["unavailable"], lost["inherited"]) == ("", "missing", True)
    staged, named = stage_task_attachments(tmp_path, "second-work", [saved, lost])
    assert staged["status"] == "staged" and pathlib.Path(staged["abs_path"]).read_bytes() == b"bed,seeds\nnorth,8\n"
    assert (named["status"], named["reason"], named["label"]) == ("rejected", "missing", "old-notes.txt")
    assert stage_task_attachments(tmp_path, "third-work", [{"path": "", "label": "bare"}])[0]["reason"] == "invalid_path"


def test_a_helper_copies_every_row_it_copied_before_and_leaves_only_the_displaced_source_named(tmp_path):
    """At a helper's birth the files of its tree rows, held rows of both kinds, room rows, Project origin rows and
    marked rows are staged on its own drive as before. Only the message its root's start displaced (carried in
    beside the one the work answers) keeps its file named with the host's mark and the act that gives it."""
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.chat_uploads import NOT_GIVEN, stage_birth_files, store_upload
    from ouroboros.owner_relay import mark_context_files
    from ouroboros.owner_words import attachments_line

    def row(carrier, source, name, data):
        _path, ref = store_upload(data, name, data_dir=tmp_path)
        return {"text": f"words of {name}", "source": source, "carrier": carrier, "task_id": "root", "ts": "t",
                "ref": f"chat 1 / {name}", "attachments": [ref]}

    copied = [row("ctx", "origin_message", "source.csv", b"source"), row("held", "owner_mailbox", "held.csv", b"held"),
              row("went to other-work", "owner_mailbox", "context.csv", b"context"),
              row("room", "room_message", "room.csv", b"room"), row("origin", "origin_message", "project.csv", b"project"),
              row("marked", "marked_message", "marked.csv", b"marked")]
    displaced = row("ctx", "origin_message", "displaced.csv", b"displaced")
    opening = {"client_message_id": "owner-b", "chat_id": "1", "ts": "2024-04-08T13:45:00+00:00", "row_sha256": "b" * 64}
    item = {"source": "origin_message", "client_message_id": "owner-a", "chat_id": "1", "carried": True,
            "ts": "2024-04-08T13:20:00+00:00", "row_sha256": "a" * 64}
    mark_context_files([({**opening, "source": "origin_message", "carried": True}, copied[0]), (item, displaced)], opening)
    assert "staged" not in copied[0]["attachments"][0], "the message the work answers is never marked"
    handle = "row:1@2024-04-08T13:20:00+00:00#aaaaaaaaaaaa"
    assert displaced["attachments"][0]["staged"] == (
        f"{NOT_GIVEN}: owner_source='{handle}' at start_task, or tell_task(quote=['{handle}']) to a running work, gives it")
    held = {**item, "row_sha256": "c" * 64}
    reached = row("ctx", "origin_message", "relayed.csv", b"relayed")
    mark_context_files([(held, reached)], opening, {"c" * 64})
    assert "staged" not in reached["attachments"][0], "a row the work holds had its files staged here"
    child = tmp_path / "child"
    stage_birth_files(tmp_path, child, "helper", [*copied, displaced])
    store = task_artifact_dir_path(child, "helper") / "attachments"
    assert sorted(path.read_bytes() for path in store.iterdir()) == sorted(
        [b"source", b"held", b"context", b"room", b"project", b"marked"])
    assert all(item["attachments"][0]["staged"].startswith("read_file(root='artifact_store', path='attachments/")
               for item in copied)
    line = attachments_line(displaced["attachments"])
    assert line.startswith("[Host-retained attachments: displaced.csv (") and NOT_GIVEN in line


def test_a_helper_holds_its_roots_inherited_file_once_and_a_rejected_root_row_as_a_gap(tmp_path):
    """The root's input manifest reaches a helper through the existing parent-manifest inheritance: the staged copy
    once, a row the root could not stage as the same named gap, never a refused start. The helper's birth staging of
    the source row then finds that copy and adds no second file."""
    from ouroboros.artifacts import materialize_inherited_attachment_manifest, stage_task_attachments, task_artifact_dir_path
    from ouroboros.chat_uploads import stage_birth_files
    from ouroboros.owner_relay import origin_snapshot, source_upload_specs

    row = _held_file(tmp_path, "seed-counts.csv", b"bed,seeds\nnorth,8\n")
    refs = [*origin_snapshot(row, tmp_path)["attachments"], {"name": "old-notes.txt", "unavailable": "outside_store"}]
    root = stage_task_attachments(tmp_path, "root-work", source_upload_specs(
        SimpleNamespace(drive_root=tmp_path, task_id="caller"), refs))
    assert [(item["status"], item["reason"]) for item in root] == [("staged", ""), ("rejected", "outside_store")]
    copied, error = materialize_inherited_attachment_manifest(root, tmp_path, "helper")
    assert not error and [(item["status"], item["reason"]) for item in copied] == [("staged", ""), ("rejected", "outside_store")]
    source = {"text": row["text"], "source": "origin_message", "carrier": "ctx", "task_id": "root-work", "ts": row["ts"],
              "ref": "chat 1 / owner-b", "attachments": [dict(row["attachments"][0])]}
    stage_birth_files(tmp_path, tmp_path, "helper", [source])
    store = task_artifact_dir_path(tmp_path, "helper") / "attachments"
    assert [path.read_bytes() for path in store.iterdir()] == [b"bed,seeds\nnorth,8\n"], "one copy, not a second"
    assert source["attachments"][0]["staged"] == f"read_file(root='artifact_store', path='{copied[0]['relpath']}')"


def test_a_relayed_quote_that_carried_only_a_file_keeps_its_descriptor_in_the_corpus(tmp_path):
    """The quote's row enters the recipient's corpus with its file named by saved identity, no path; carried on
    into work the recipient starts, that file is named as not given."""
    from ouroboros.chat_uploads import claim_refs, store_upload
    from ouroboros.owner_relay import NOT_GIVEN, mark_context_files, retain_owner_message
    from ouroboros.owner_words import carried_owner_corpus
    _path, ref = store_upload(b"bed,seeds\nwest,3\n", "seed-counts.csv", data_dir=tmp_path)
    claim_refs([ref], tmp_path)
    row = {"chat_id": 1, "direction": "in", "ts": "2026-10-01T00:00:00Z", "text": "(file attached)",
           "text_placeholder": True, "client_message_id": "owner-file", "attachments": [ref]}
    dialogue_store.append(tmp_path, "chat", row)
    sender = context(tmp_path)
    retain_owner_message(sender, row)
    quotes, error = quote_rows(sender, [format_address(row_address(row))])
    assert not error
    write_relay(tmp_path, "receiver", relay_id="file-only", note="context", quotes=quotes, chat_id=1, teller_task_id="teller")
    receiver = context(tmp_path)
    receiver.task_id = "receiver"
    _drain_incoming_messages([], queue.Queue(), tmp_path, "receiver", None, set(), owner_ctx=receiver)
    [kept] = receiver._owner_directives
    assert (kept["source"], kept["content"], kept["carried"]) == ("owner_mailbox", "", True)
    [named] = kept["attachments"]
    assert (named["name"], named["upload"]) == ("seed-counts.csv", ref["upload"]) and not {"path", "abs_path"} & set(named)
    [carried] = carried_owner_corpus(receiver)
    assert carried["content"] == "" and carried["attachments"] == kept["attachments"]
    shown = {"attachments": [dict(named)]}
    mark_context_files([(carried, shown)], {"client_message_id": "owner-b", "chat_id": "1", "row_sha256": "b" * 64})
    assert shown["attachments"][0]["staged"].startswith(NOT_GIVEN)


@pytest.mark.parametrize("carried", [False, True], ids=["held", "carried-without-row-sha"])
def test_file_only_quiz_answer_opens_start_task_by_owner_source_with_empty_owner_words(tmp_path, monkeypatch, carried):
    """An ordinary answered quiz row carrying only a measured file (no option, no caption) works as start_task's
    explicit owner_source (held or carried), stages its file, binds cross-room cleanly, and keeps owner words empty."""
    import json
    import pathlib

    from ouroboros.agent_startup_checks import validate_task_authority_sources
    from ouroboros.chat_uploads import claim_refs, store_upload
    from ouroboros.owner_relay import (
        owner_row_address,
        owner_row_source,
        retain_owner_message,
        source_placeholder_text,
        source_words,
    )
    from ouroboros.owner_words import REPLY_TARGET, task_owner_words
    from ouroboros.project_dialogue import (
        _entry_source_identities,
        _text_sha256,
        opening_view,
        opening_words,
        project_origin_rows,
        resolve_owner_message_source,
    )
    from ouroboros.projects_registry import create_project, project_binding_for_task
    from ouroboros.task_results import load_task_result
    from ouroboros.tools.control_routing import _start_task
    from ouroboros.utils import atomic_write_json
    from supervisor import queue as task_queue, workers
    from supervisor.events import _handle_promote_chat_to_task

    payload = b"bed,seeds\nsouth,4\n"
    _path, ref = store_upload(payload, "counts.csv", data_dir=tmp_path)
    claim_refs([ref], tmp_path)
    opening_row, _ = source(tmp_path)
    quiz_block = {
        "quiz_id": "q-file", "question": "Send the seed table", "options": ["Skip"],
        "state": "answered", "comment": "", "answered_at": "2026-11-20T12:00:00+00:00", "attachments": [ref],
    }
    quiz_row = {
        "direction": "system", "chat_id": 1, "user_id": 0,
        "text": "[Owner quiz answer] Host frame for q-file",
        "ts": "2026-11-20T12:00:00+00:00", "source": "owner_quiz_answer", "task_id": "asker-1",
        "client_message_id": "quiz_answer:asker-1:q-file", "type": "quiz_answer", "quiz": quiz_block,
    }
    dialogue_store.append(tmp_path, "chat", quiz_row)
    handle = owner_row_address(quiz_row)
    project = create_project(tmp_path, "seed-audit", name="Seed Audit")

    monkeypatch.setattr(workers, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(workers, "WORKERS", {0: SimpleNamespace()})
    monkeypatch.setattr(task_queue, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(task_queue, "PENDING", [])
    monkeypatch.setattr(task_queue, "RUNNING", {})
    atomic_write_json(tmp_path / "state" / "queue_snapshot.json", {"worker_total": 1, "pending": [], "running": []})
    host = SimpleNamespace(
        DRIVE_ROOT=tmp_path, WORKERS={0: SimpleNamespace()}, PENDING=task_queue.PENDING, bridge=None,
        append_jsonl=lambda *_a, **_kw: None, persist_queue_snapshot=lambda **_kw: True,
        enqueue_task=task_queue.enqueue_task, load_state=lambda: {"owner_chat_id": 1},
    )

    emitted = []
    ctx = context(tmp_path, opening_row)
    ctx.event_queue = SimpleNamespace(put_nowait=lambda evt: (emitted.append(dict(evt)),
                                                              _handle_promote_chat_to_task(evt, host))[1])
    if carried:
        held_owner_messages(ctx)[handle] = {
            **quiz_row, "_owner_source_root": str(tmp_path),
            "carried": {"from": "root", "went_to": "", "at": "2026-11-20T12:01:00+00:00"},
        }
    else:
        assert retain_owner_message(ctx, quiz_row) is not None

    out = _start_task(
        ctx, "Audit the seed counts", title="Seed counts audit",
        project_id=project["id"], workspace="none", owner_source=handle,
    )
    assert out.startswith("Queued to start: separate task"), out
    assert "(no words of theirs)" in out and "counts.csv (pending with its admission)" in out
    assert "(file attached)" not in out and "Host frame" not in out and "unavailable" not in out

    [evt] = emitted
    [task] = task_queue.PENDING
    assert evt["source_text"] == "(file attached)"
    assert evt["source_ref"]["text_sha256"] == _text_sha256("(file attached)") and "row_sha256" in evt["source_ref"]
    assert resolve_owner_message_source(tmp_path, evt["source_ref"]) is not None
    assert _text_sha256(quiz_row["text"]) not in {key[3] for key in _entry_source_identities(quiz_row)}

    # File is staged; owner words stay empty everywhere.
    [staged] = task["attachments"]
    assert staged["status"] == "staged" and staged["label"] == "counts.csv"
    assert pathlib.Path(staged["abs_path"]).read_bytes() == payload
    assert task["origin_message_text"] == ""
    assert load_task_result(tmp_path, task["id"])["origin_message_text"] == ""
    opening_corpus = task["metadata"]["owner_corpus"][0]
    assert (opening_corpus["source"], opening_corpus["content"], opening_corpus["quiz_id"]) == (
        "owner_quiz_answer", "", "q-file")
    assert opening_corpus["source_task_id"] == "asker-1" and opening_corpus["attachments"][0]["name"] == "counts.csv"
    owner_rows = [row for row in task_owner_words(tmp_path, task["id"], task=task)[0]
                  if row["source"] != REPLY_TARGET]
    assert owner_rows and owner_rows[0]["text"] == "" and owner_rows[0]["source"] == "owner_quiz_answer"
    assert owner_rows[0]["attachments"][0]["name"] == "counts.csv"

    # Cross-room Project origin projection keeps empty owner words and exact card attribution.
    binding = project_binding_for_task(tmp_path, task["id"])
    assert binding["source_text_placeholder"] is True and binding["source_projectable"] is True
    assert binding["source_input"] == {"source": "owner_quiz_answer", "source_task_id": "asker-1",
                                       "content": "", "quiz_id": "q-file", "answer_accepted_at": quiz_block["answered_at"]}
    [origin] = project_origin_rows(tmp_path, project["chat_id"])
    assert opening_words(origin)["content"] == "" and opening_words(origin)["source"] == "owner_quiz_answer"
    assert opening_view(origin)["text"] == "" and origin["attachments"][0]["name"] == "counts.csv"

    # Resume check passes with empty owner text.
    env = SimpleNamespace(drive_root=tmp_path, budget_drive_root=tmp_path)
    resumed = json.loads(json.dumps({key: value for key, value in task.items() if not key.startswith("_")}))
    assert "unavailable" not in str(validate_task_authority_sources(env, resumed)), resumed
    assert resumed["origin_message_text"] == ""

    # Negative controls and unchanged non-file / option / comment / secret semantics.
    empty_row = {**quiz_row, "client_message_id": "quiz_answer:asker-1:q-empty",
                 "quiz": {**quiz_block, "quiz_id": "q-empty", "attachments": []}}
    assert source_placeholder_text(empty_row) == "" and source_words(empty_row) is None
    assert _entry_source_identities(empty_row) == set()
    assert resolve_owner_message_source(tmp_path, owner_row_source(empty_row)[0]) is None
    empty_handle = owner_row_address(empty_row)
    held_owner_messages(ctx)[empty_handle] = {**empty_row, "_owner_source_root": str(tmp_path)}
    _start_task(ctx, "Should refuse", title="Refuse", owner_source=empty_handle)
    assert load_task_result(tmp_path, emitted[-1]["task_id"])["promotion_admission"]["status"] == "rejected"
    assert len(task_queue.PENDING) == 1

    option_row = {**quiz_row, "quiz": {**quiz_block, "answered_index": 0, "attachments": []}}
    pressed_oob_row = {**quiz_row, "quiz": {**quiz_block, "answered_index": 5}}
    comment_row = {**quiz_row, "quiz": {**quiz_block, "comment": "Use option two", "attachments": []}}
    secret_row = {**quiz_row, "quiz": {**quiz_block, "secret_request": {"plugin_name": "x"}}}
    secret_outcome_row = {**quiz_row, "quiz": {**quiz_block, "secret_outcome": {"event": "secret_filled"}}}
    assert source_placeholder_text(option_row) == "" and source_words(option_row) == "1. Skip"
    assert source_placeholder_text(pressed_oob_row) == "" and source_words(pressed_oob_row) is None
    assert source_placeholder_text(comment_row) == "" and source_words(comment_row) == "Use option two"
    assert source_placeholder_text(secret_row) == "" and source_words(secret_row) is None
    assert source_placeholder_text(secret_outcome_row) == "" and source_words(secret_outcome_row) is None
    assert _entry_source_identities(secret_row) == _entry_source_identities(secret_outcome_row) == set()


def test_retained_card_input_projects_verified_attachments_for_captioned_and_file_only_quiz_answers(
        tmp_path, monkeypatch):
    """One canonical projection (answer_facts.retained_card_input) preserves verified attachment evidence for both
    captioned and file-only quiz_answer rows without duplicate file-only workarounds, while rejecting display-only,
    empty, out-of-range-press, and secret rows."""
    import json
    import pathlib

    from ouroboros import project_dialogue
    from ouroboros.agent_startup_checks import validate_task_authority_sources
    from ouroboros.answer_facts import OWNER_CARD_INPUT, OWNER_PRESS, retained_card_input
    from ouroboros.chat_uploads import claim_refs, store_upload
    from ouroboros.owner_relay import owner_row_address, retain_owner_message
    from ouroboros.owner_words import REPLY_TARGET, task_owner_words
    from ouroboros.project_dialogue import opening_input, opening_view, opening_words, project_origin_rows
    from ouroboros.projects_registry import create_project, project_binding_for_task
    from ouroboros.task_results import load_task_result
    from ouroboros.tools.control_routing import _start_task
    from ouroboros.utils import atomic_write_json
    from supervisor import queue as task_queue, workers
    from supervisor.events import _handle_promote_chat_to_task

    assert not hasattr(project_dialogue, "file_only_quiz_answer_input")
    payload = b"bed,seeds\neast,7\n"
    _path, ref = store_upload(payload, "east-counts.csv", data_dir=tmp_path)
    claim_refs([ref], tmp_path)

    base_block = {
        "quiz_id": "q-canonical", "question": "Send the east counts", "options": ["Skip"],
        "state": "answered", "answered_at": "2026-11-20T12:10:00+00:00",
    }

    def quiz_row(block):
        return {
            "direction": "system", "chat_id": 1, "user_id": 0,
            "text": "[Owner quiz answer] Host frame",
            "ts": "2026-11-20T12:11:00+00:00", "source": "owner_quiz_answer", "task_id": "asker-2",
            "client_message_id": f"quiz_answer:asker-2:{block['quiz_id']}", "type": "quiz_answer", "quiz": block,
        }

    file_only = retained_card_input(quiz_row({**base_block, "comment": "", "attachments": [ref]}), tmp_path)
    assert (file_only["source"], file_only["content"], file_only["quiz_id"], file_only["source_task_id"]) == (
        "owner_quiz_answer", "", "q-canonical", "asker-2")
    assert file_only["attachments"] == [ref] and file_only["reply_to"]["address"] == "quiz q-canonical of task asker-2"

    captioned_row = quiz_row({**base_block, "quiz_id": "q-cap", "comment": "Check east counts", "attachments": [ref]})
    captioned = retained_card_input(captioned_row, tmp_path)
    assert (captioned["source"], captioned["content"], captioned["quiz_id"], captioned["source_task_id"]) == (
        "owner_quiz_answer", "Check east counts", "q-cap", "asker-2")
    assert captioned["attachments"] == [ref]

    press_with_file = retained_card_input(
        quiz_row({**base_block, "answered_index": 0, "comment": "", "attachments": [ref]}), tmp_path)
    assert (press_with_file["source"], press_with_file["content"], press_with_file["pressed"]) == (
        OWNER_PRESS, "1. Skip", "1. Skip")
    assert press_with_file["attachments"] == [ref]

    press_and_caption = retained_card_input(
        quiz_row({**base_block, "answered_index": 0, "comment": "Use row 2", "attachments": [ref]}), tmp_path)
    assert (press_and_caption["source"], press_and_caption["content"], press_and_caption["pressed"]) == (
        "owner_quiz_answer", "Use row 2", "1. Skip")
    assert press_and_caption["attachments"] == [ref]

    for bad_block in (
        {**base_block, "comment": "", "attachments": []},
        {**base_block, "comment": "", "attachments": [{"name": "display-only.csv"}]},
        {**base_block, "answered_index": 5, "comment": "", "attachments": [ref]},
        {**base_block, "secret_request": {"plugin_name": "x"}, "attachments": [ref]},
        {**base_block, "secret_outcome": {"event": "secret_filled"}, "attachments": [ref]},
    ):
        assert retained_card_input(quiz_row(bad_block), tmp_path)["source"] == OWNER_CARD_INPUT

    assert opening_input(quiz_row({**base_block, "comment": "", "attachments": [ref]}), tmp_path) == {
        "source": "owner_quiz_answer", "source_task_id": "asker-2", "content": "", "quiz_id": "q-canonical",
        "answer_accepted_at": base_block["answered_at"],
    }
    assert opening_input(captioned_row, tmp_path) == {
        "source": "owner_quiz_answer", "source_task_id": "asker-2", "content": "Check east counts", "quiz_id": "q-cap",
        "answer_accepted_at": base_block["answered_at"],
    }

    # End-to-end explicit owner_source start with a captioned + file quiz_answer row.
    opening_row, _ = source(tmp_path)
    dialogue_store.append(tmp_path, "chat", captioned_row)
    handle = owner_row_address(captioned_row)
    project = create_project(tmp_path, "east-audit", name="East Audit")

    monkeypatch.setattr(workers, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(workers, "WORKERS", {0: SimpleNamespace()})
    monkeypatch.setattr(task_queue, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(task_queue, "PENDING", [])
    monkeypatch.setattr(task_queue, "RUNNING", {})
    atomic_write_json(tmp_path / "state" / "queue_snapshot.json", {"worker_total": 1, "pending": [], "running": []})
    host = SimpleNamespace(
        DRIVE_ROOT=tmp_path, WORKERS={0: SimpleNamespace()}, PENDING=task_queue.PENDING, bridge=None,
        append_jsonl=lambda *_a, **_kw: None, persist_queue_snapshot=lambda **_kw: True,
        enqueue_task=task_queue.enqueue_task, load_state=lambda: {"owner_chat_id": 1},
    )
    ctx = context(tmp_path, opening_row)
    ctx.event_queue = SimpleNamespace(put_nowait=lambda evt: _handle_promote_chat_to_task(evt, host))
    assert retain_owner_message(ctx, captioned_row) is not None

    out = _start_task(ctx, "Audit east counts", title="East counts audit",
                      project_id=project["id"], workspace="none", owner_source=handle)
    assert out.startswith("Queued to start: separate task") and "east-counts.csv (pending with its admission)" in out, out
    assert "Check east counts" in out and "(no words of theirs)" not in out

    [task] = task_queue.PENDING
    [staged] = task["attachments"]
    assert staged["status"] == "staged" and staged["label"] == "east-counts.csv"
    assert pathlib.Path(staged["abs_path"]).read_bytes() == payload
    assert task["origin_message_text"] == "Check east counts"
    assert load_task_result(tmp_path, task["id"])["origin_message_text"] == "Check east counts"
    opening_corpus = task["metadata"]["owner_corpus"][0]
    assert (opening_corpus["source"], opening_corpus["content"], opening_corpus["quiz_id"]) == (
        "owner_quiz_answer", "Check east counts", "q-cap")
    assert opening_corpus["attachments"][0]["name"] == "east-counts.csv"
    owner_rows = [row for row in task_owner_words(tmp_path, task["id"], task=task)[0] if row["source"] != REPLY_TARGET]
    assert owner_rows[0]["source"] == "owner_quiz_answer" and owner_rows[0]["text"] == "Check east counts"
    assert owner_rows[0]["attachments"][0]["name"] == "east-counts.csv"

    binding = project_binding_for_task(tmp_path, task["id"])
    assert not binding.get("source_text_placeholder") and binding["source_projectable"] is True
    assert binding["source_input"] == {"source": "owner_quiz_answer", "source_task_id": "asker-2",
                                       "content": "Check east counts", "quiz_id": "q-cap",
                                       "answer_accepted_at": base_block["answered_at"]}
    [origin] = project_origin_rows(tmp_path, project["chat_id"])
    assert opening_words(origin)["content"] == "Check east counts" and opening_view(origin)["text"] == "Check east counts"
    assert origin["attachments"][0]["name"] == "east-counts.csv"

    env = SimpleNamespace(drive_root=tmp_path, budget_drive_root=tmp_path)
    resumed = json.loads(json.dumps({key: value for key, value in task.items() if not key.startswith("_")}))
    assert "unavailable" not in str(validate_task_authority_sources(env, resumed)), resumed
def _replies(tmp_path, *words):
    """My human's rows in Main, each with its address."""
    rows = []
    for index, text in enumerate(words):
        row = {"chat_id": 1, "direction": "in", "ts": f"2026-11-23T10:0{index}:00Z", "text": text,
               "client_message_id": f"reply-{index}", "attachments": []}
        dialogue_store.append(tmp_path, "chat", row)
        rows.append((row, format_address(row_address(row))))
    return rows


def test_each_direct_work_reply_is_owed_its_own_answer_and_reaches_the_tree_as_any_row(tmp_path):
    """My human's Reply addressed to this work is its own input, unlike a teller's quote: two Replies stay owed
    until an answer goes out to each one's relay (a self-started run cannot finish silent over the first while the
    second is open), and the tree below hears them as any row that reached the work, with no passive fact, while this
    work alone owes the answers. Beside them, a row the source room answered while the work could not goes down as
    passive context."""
    from ouroboros.loop_messages import owner_input_revision, owner_reply_owed
    from ouroboros.owner_relay import ROUTED_BY_HEAD, _rows_to_carry, owner_quote
    from ouroboros.tools.control_runtime import _send_user_message

    *rows, (answered, handled) = _replies(tmp_path, "Change the priority?", "And drop the chart.", "Said while paused")
    root = context(tmp_path)
    root.task_id, root.event_queue, root._owner_directives = "planned-root", queue.Queue(), []
    root.task_metadata, root.messages = {"root_task_id": "planned-root"}, []
    relays = []
    for row, address in rows:
        entry, fresh = write_relay(tmp_path, root.task_id, relay_id=f"work-reply:{address}", note="",
                                   quotes=[owner_quote(tmp_path, row, address=address)], chat_id=1, teller_task_id="",
                                   canonical_root=tmp_path, work_reply=True)
        assert fresh
        relays.append(entry["relay"]["relay_id"])
    write_relay(tmp_path, root.task_id, relay_id=f"handled:work-reply:{handled}", note="", chat_id=1, teller_task_id="",
                quotes=[owner_quote(tmp_path, answered, address=handled)], canonical_root=tmp_path,
                host_carried={"went_to": ROUTED_BY_HEAD, "handled_by_source_room": True})
    messages = []
    _drain_incoming_messages(messages, queue.Queue(), tmp_path, root.task_id, None, set(), owner_ctx=root)
    assert str(messages).count("The owner addressed this work directly") == 2
    assert owner_input_revision(root) == 2 and owner_reply_owed(root)
    assert all(not row.get("carried") for row in root._owner_directives)
    held = held_owner_messages(root)
    assert all(held[address]["carried"] == {"went_to": "", "work_reply": True} for _, address in rows)
    carried = {item[1]: (item[3], item[5]) for item in _rows_to_carry(root, tmp_path)}
    assert carried == {**{address: ("", {}) for _, address in rows},
                       handled: (ROUTED_BY_HEAD, {"handled_by_source_room": True})}
    assert _send_user_message(root, "Both are done.", reply_to_relay=relays[1]).startswith("OK:")
    assert root.event_queue.qsize() == 1 and set(root._open_relays) == {relays[0]}
    assert owner_reply_owed(root), "one answer retires its own relay only; the first Reply stays owed"
    assert _send_user_message(root, "An ordinary word to the room.", reply_to_relay=None).startswith("OK:")
    assert set(root._open_relays) == {relays[0]} and owner_reply_owed(root), "an ordinary send is not this relay's answer"
    assert _send_user_message(root, "Answering the first now.", reply_to_relay=relays[0]).startswith("OK:")
    assert not root._open_relays and not owner_reply_owed(root), "the last debt lifted, silence is allowed again"


def test_only_a_row_its_source_room_answered_reaches_the_holder_s_tree_and_never_wakes_it(tmp_path):
    """A paused addressee holds the room's answered row (``handled_by_source_room``); after Resume its tree hears it
    as context, waking no one and owing nothing. Another work's context (``context_only``) stays with its holder."""
    from ouroboros.loop_messages import owner_authority_kinds, owner_reply_owed
    from ouroboros.model_sleep import wake_reason
    from ouroboros.owner_mailbox import OwnerMailboxPeek, _mailbox_path
    from ouroboros.owner_relay import ROUTED_BY_HEAD, _carry_to_member, _rows_to_carry, owner_quote

    (answered, answered_at), (watched, watched_at) = _replies(tmp_path, "Paused while I asked", "Said to another work")
    root = context(tmp_path)
    root.task_id, root._owner_directives, root.task_metadata = "resumed-root", [], {"root_task_id": "resumed-root"}
    for row, address, fact in [(answered, answered_at, {"went_to": ROUTED_BY_HEAD, "handled_by_source_room": True}),
                               (watched, watched_at, {"went_to": "other-root", "context_only": True})]:
        write_relay(tmp_path, root.task_id, relay_id=f"context:{address}", note="", chat_id=1, teller_task_id="",
                    quotes=[owner_quote(tmp_path, row, address=address)], canonical_root=tmp_path, host_carried=fact)
    _drain_incoming_messages([], queue.Queue(), tmp_path, root.task_id, None, set(), owner_ctx=root)
    assert not owner_reply_owed(root) and root._owner_directives == []
    [(_, address, quote, went, before, quiet)] = _rows_to_carry(root, tmp_path)
    assert (address, went, quiet) == (answered_at, ROUTED_BY_HEAD, {"handled_by_source_room": True})
    child = tmp_path / "child"
    child.mkdir()
    rows = [(set(), address, quote, went, before, quiet)]
    for _ in range(2):  # the receipt's write and a drain's catch-up: one entry
        _carry_to_member(tmp_path, child, "helper", {"task_id": "helper"}, rows, root.task_id)
    [entry] = drain_owner_entries(child, "helper")
    assert entry["host_carried"] == {"went_to": ROUTED_BY_HEAD, "handled_by_source_room": True}
    assert _mailbox_path(child, "helper").read_text(encoding="utf-8").count("\n") == 1
    assert owner_authority_kinds([entry]) == [] and not OwnerMailboxPeek(waking_only=True).pending(child, "helper", set(), 1)
    helper, shown = _helper(child), []
    helper.task_attempt = 1
    assert not wake_reason(helper, {"any_mail": True})
    _drain_incoming_messages(shown, queue.Queue(), child, "helper", None, set(), owner_ctx=helper)
    assert "the source room handles the answer; context only" in str(shown)
    assert helper._owner_directives == [] and not owner_reply_owed(helper) and not getattr(helper, "_open_relays", None)


@pytest.mark.parametrize("torn", [b'{"kind": "relay_entry", "msg_id": "relay:work-reply:a:root", "text": "\xd0',
                                  b'not json at all'], ids=["torn-character", "foreign-bytes"])
def test_an_unreadable_earlier_row_costs_only_itself_and_the_next_relay_is_written_once(tmp_path, torn):
    """A torn earlier append keeps its bytes; it never makes every later relay to the work unwritable (an exact
    Reply would then answer in Main for good) and never hides a whole one from dedupe."""
    from ouroboros.owner_mailbox import _mailbox_path
    from ouroboros.owner_relay import owner_quote

    [(row, address)] = _replies(tmp_path, "After the torn row")
    path = _mailbox_path(tmp_path, "root")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(torn)
    args = dict(relay_id="work-reply:a", note="", quotes=[owner_quote(tmp_path, row, address=address)], chat_id=1,
                teller_task_id="", canonical_root=tmp_path, work_reply=True)
    entry, fresh = write_relay(tmp_path, "root", **args)
    again, repeated = write_relay(tmp_path, "root", **args)
    assert fresh and not repeated and again == entry
    raw = path.read_bytes()
    assert raw.startswith(torn + b"\n") and raw.count(b"\n") == 2
    assert [item["msg_id"] for item in drain_owner_entries(tmp_path, "root")] == ["relay:work-reply:a:root"]


@pytest.mark.parametrize("first", ["owed", "delivered", "exhausted"])
def test_a_work_reply_keeps_one_first_answer_across_continue_and_retry(tmp_path, monkeypatch, first):
    """My human's Reply to a work is owed one answer (R3: two owed rows after a Continue). The first answer is owed
    under the accepted relay alone, so a Continue successor (by the forced path) and a new dispatch of the same attempt
    (by a tool call) that still hold the relay open, the close never having reached the record, meet that answer as
    registered and send none of their own words: the outbox keeps the first words, author and source row and replays
    exactly those, the id stays delivered, or a given-up delivery stays given up and unconfirmed, never reopened. Each
    closes the relay on its record; the receipt and the forced record name the registered id and its standing."""
    import copy
    from collections import deque

    from ouroboros.loop_messages import owner_reply_owed
    from ouroboros.owner_continue import owner_sources
    from ouroboros.owner_relay import owner_quote
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.task_store import patch_document
    from ouroboros.terminal_outbox import _exhausted_row
    from ouroboros.tools.control_runtime import _send_user_message, commit_forced_work_replies
    from ouroboros.tools.registry import ToolRegistry
    from ouroboros.utils import update_json_locked
    from supervisor import events_chat_delivery, terminal_delivery

    monkeypatch.setattr(events_chat_delivery, "_DELIVERED_MESSAGE_IDS", deque(maxlen=256))
    registry_path = tmp_path / "state" / "terminal_deliveries.json"
    [(row, address)] = _replies(tmp_path, "Which order for the migration?")
    rid = f"work-reply:{address}"
    did = f"relay-return:{rid}"
    first_answer = ("Schema first, then backfill.", "first-attempt", address, "relay_reply")
    first_attempt = context(tmp_path)
    first_attempt.task_id, first_attempt.event_queue, first_attempt._owner_directives = "first-attempt", queue.Queue(), []
    first_attempt.task_metadata = {"root_task_id": "first-attempt"}
    write_task_result(tmp_path, "first-attempt", "running")
    write_relay(tmp_path, "first-attempt", relay_id=rid, note="", quotes=[owner_quote(tmp_path, row, address=address)],
                chat_id=1, teller_task_id="", canonical_root=tmp_path, work_reply=True)
    _drain_incoming_messages([], queue.Queue(), tmp_path, "first-attempt", None, set(), owner_ctx=first_attempt)
    stale, checkpoint = copy.deepcopy(first_attempt._open_relays), copy.deepcopy(first_attempt._owner_directives)
    assert set(stale) == {rid}
    assert _send_user_message(first_attempt, first_answer[0], reply_to_relay=rid).startswith(
        f"OK: answer to relay {rid} owed to Main (delivery {did});")
    [answer] = list(first_attempt.event_queue.queue)
    assert answer["delivery_id"] == did and not first_attempt._open_relays
    if first == "delivered":
        sent = []
        events_chat_delivery._send_message(dict(answer), SimpleNamespace(
            DRIVE_ROOT=tmp_path, RUNNING={}, append_jsonl=lambda *_a, **_k: None,
            send_with_budget=lambda chat, text, **kw: sent.append((chat, text, kw["task_id"])) or {"chat_id": chat}))
        assert sent == [(1, first_answer[0], "first-attempt")]
    elif first == "exhausted":  # the outbox gave its delivery up unconfirmed; the payload stays, the debt is not reopened
        update_json_locked(registry_path, lambda current: {**current, "pending": {}, "exhausted": {
            did: _exhausted_row(current["pending"][did], reason="replay_exhausted")}})
    patch_document(tmp_path, "first-attempt", lambda current: {**current, "open_relays": stale})  # a lost close
    sources = owner_sources(tmp_path, {"origin_message_text": "Work", "origin_message_ref": {},
                                       "held_owner_messages": first_attempt._held_owner_messages, "open_relays": stale,
                                       "owner_mailbox": {"rows": [], "read_complete": True}}, "first-attempt")
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    successor = registry._ctx
    successor.task_id, successor.current_chat_id, successor.event_queue = "successor", 1, queue.Queue()
    successor.task_metadata = {"root_task_id": "successor", **continuation_metadata("first-attempt", sources)}
    write_task_result(tmp_path, "successor", "running")
    retry = context(tmp_path)
    retry.task_id, retry.event_queue, retry.task_metadata = "first-attempt", queue.Queue(), {"root_task_id": "first-attempt"}
    retry._owner_directives = checkpoint  # restored from a save before the send: the Reply's row is still owed
    for later in (successor, retry):
        held_owner_messages(later)
        assert set(later._open_relays) == {rid}, "both start holding the answered relay open"

    trace = {}
    successor._forced_work_replies_pending = ({rid: "Backfill first, then the schema."}, [])
    commit_forced_work_replies(registry, trace)
    assert trace["forced_work_replies"] == [{"relay_id": rid, "status": "ok", "code": "OK", "delivery_id": did,
                                             "delivery_state": first, "answered_earlier": True}]
    said = {"owed": "owed: the outbox retries it until sent", "delivered": "delivered",
            "exhausted": "not confirmed as sent; a copy is saved"}[first]
    assert owner_reply_owed(retry)
    assert _send_user_message(retry, "Actually: backfill first.", reply_to_relay=rid) == (
        f"OK: relay {rid} already has its first answer (delivery {did}, {said}); "
        "these words were not sent and the relay is closed.")
    assert not owner_reply_owed(retry), "the first answer the outbox holds answers the restored Reply's own row"
    for later in (successor, retry):
        assert later.event_queue.empty() and not later.pending_events and not later._open_relays
        assert (load_task_result(tmp_path, later.task_id) or {}).get("open_relays") == {}

    owed = {item["delivery_id"]: item for item in terminal_delivery.pending_deliveries(tmp_path)}
    if first != "owed":
        assert owed == {} and terminal_delivery.already_delivered(tmp_path, did) is (first == "delivered")
        if first == "exhausted":
            given_up = terminal_delivery._read_registry(tmp_path)["exhausted"][did]
            assert (given_up["text"], given_up["task_id"], given_up["progress_meta"]["reply_to"]["address"],
                    given_up["system_type"]) == first_answer
        return
    assert list(owed) == [did]
    assert (owed[did]["text"], owed[did]["task_id"], owed[did]["progress_meta"]["reply_to"]["address"],
            owed[did]["system_type"]) == first_answer

    def aged(current):  # its send presumed lost: the outbox replays exactly the first answer
        current["pending"][did]["registered_at"] = "2026-01-01T00:00:00+00:00"
        return current

    update_json_locked(registry_path, aged)
    bus = []
    assert terminal_delivery.replay_pending_deliveries(tmp_path, event_queue=SimpleNamespace(
        put_unless_outstanding=lambda event: bus.append(event) or True)) == [did]
    [again] = bus
    assert (again["text"], again["task_id"], again["progress_meta"]["reply_to"]["address"],
            again["system_type"]) == first_answer


def test_distinct_replies_owe_their_own_answers_and_an_ordinary_relay_keeps_its_per_attempt_return(tmp_path):
    """One answer per accepted Reply, not one for all: a successor holding an answered first Reply and an open second
    one owes only the second, under its own id, with its own words and author. A teller's relay is no work Reply: its
    return keeps the answering attempt in its id, so each attempt that answers it owes and sends its own, as before."""
    from ouroboros.owner_relay import owner_quote
    from ouroboros.tools.control_runtime import _send_user_message
    from supervisor.terminal_delivery import pending_deliveries

    (row1, addr1), (row2, addr2) = _replies(tmp_path, "First question to the work", "Second question to the work")
    r1, r2 = f"work-reply:{addr1}", f"work-reply:{addr2}"
    told, handle = source(tmp_path)
    quotes, error = quote_rows(context(tmp_path, told), [handle])
    assert not error

    def attempt(task_id):
        ctx = context(tmp_path)
        ctx.task_id, ctx.event_queue, ctx._owner_directives = task_id, queue.Queue(), []
        ctx.task_metadata = {"root_task_id": task_id}
        return ctx

    first = attempt("first-attempt")
    for rid, row, address in ((r1, row1, addr1), (r2, row2, addr2)):
        write_relay(tmp_path, first.task_id, relay_id=rid, note="", quotes=[owner_quote(tmp_path, row, address=address)],
                    chat_id=1, teller_task_id="", canonical_root=tmp_path, work_reply=True)
    write_relay(tmp_path, first.task_id, relay_id="told", note="context", quotes=quotes, chat_id=1, teller_task_id="teller")
    _drain_incoming_messages([], queue.Queue(), tmp_path, first.task_id, None, set(), owner_ctx=first)
    inherited = dict(first._open_relays)
    assert set(inherited) == {r1, r2, "told"}
    for rid, words in ((r1, "First answer."), ("told", "Told answer by the first attempt.")):
        assert _send_user_message(first, words, reply_to_relay=rid).startswith(f"OK: answer to relay {rid} owed")
    successor = attempt("successor")
    successor._open_relays = inherited
    assert "these words were not sent" in _send_user_message(successor, "Other words.", reply_to_relay=r1)
    for rid, words in ((r2, "Second answer."), ("told", "Told answer by the successor.")):
        assert _send_user_message(successor, words, reply_to_relay=rid).startswith(f"OK: answer to relay {rid} owed")
    assert {row["delivery_id"]: (row["text"], row["task_id"]) for row in pending_deliveries(tmp_path)} == {
        f"relay-return:{r1}": ("First answer.", "first-attempt"),
        "relay-return:told:first-attempt": ("Told answer by the first attempt.", "first-attempt"),
        f"relay-return:{r2}": ("Second answer.", "successor"),
        "relay-return:told:successor": ("Told answer by the successor.", "successor")}
    assert [(event["progress_meta"]["reply_to_relay"], event["text"]) for event in successor.event_queue.queue] == [
        (r2, "Second answer."), ("told", "Told answer by the successor.")]


def test_a_continue_after_the_outbox_forgot_the_answer_finds_it_in_history_and_sends_nothing(tmp_path, monkeypatch):
    """The outbox keeps only its newest ids (512; two here), so an ordinary Continue holding a Reply answered before its
    id was pushed out learns nothing from the registry. The answer was saved in history under its own name, the delivery
    id, so one indexed read finds it: the successor's different words are not sent, nothing new is owed, and the receipt
    says the answer is in history while its transport receipt is no longer kept. A fresh Reply answered after the same
    eviction is owed as usual; with history unreadable as well, the answer is refused as unknown and the relay stays."""
    from collections import deque

    from ouroboros import dialogue_store, terminal_outbox
    from ouroboros.owner_relay import owner_quote
    from ouroboros.tools.control_runtime import _send_user_message
    from supervisor import events_chat_delivery, terminal_delivery
    from supervisor.message_ingress import log_chat

    monkeypatch.setattr(events_chat_delivery, "_DELIVERED_MESSAGE_IDS", deque(maxlen=256))
    monkeypatch.setattr(terminal_outbox, "_REGISTRY_CAP", 2)
    (old_row, old_address), (new_row, new_address) = _replies(tmp_path, "Was the backfill run?", "One more question")
    old_rid, new_rid = f"work-reply:{old_address}", f"work-reply:{new_address}"
    old_did, new_did = f"relay-return:{old_rid}", f"relay-return:{new_rid}"

    def attempt(task_id):
        ctx = context(tmp_path)
        ctx.task_id, ctx.event_queue, ctx._owner_directives = task_id, queue.Queue(), []
        ctx.task_metadata = {"root_task_id": task_id}
        return ctx

    first = attempt("first-attempt")
    for rid, row, address in ((old_rid, old_row, old_address), (new_rid, new_row, new_address)):
        write_relay(tmp_path, first.task_id, relay_id=rid, note="", quotes=[owner_quote(tmp_path, row, address=address)],
                    chat_id=1, teller_task_id="", canonical_root=tmp_path, work_reply=True)
    _drain_incoming_messages([], queue.Queue(), tmp_path, first.task_id, None, set(), owner_ctx=first)
    inherited = dict(first._open_relays)
    assert _send_user_message(first, "Yes, the backfill ran.", reply_to_relay=old_rid).startswith(
        f"OK: answer to relay {old_rid} owed")
    [answer] = list(first.event_queue.queue)
    events_chat_delivery._send_message(dict(answer), SimpleNamespace(
        DRIVE_ROOT=tmp_path, RUNNING={}, append_jsonl=lambda *_a, **_k: None,
        send_with_budget=lambda chat, text, **kw: log_chat(  # the send seam's history write (message_bus.send_with_budget)
            "out", chat, 0, text, drive_root=tmp_path, task_id=kw["task_id"], ts=kw["ts"], record_type=kw["system_type"],
            message_meta=kw["progress_meta"], require_write=True) and {"chat_id": chat}))
    [saved] = dialogue_store.rows_by_client_id(tmp_path, old_did)
    assert (saved.row["text"], saved.row["task_id"], saved.row["reply_to_relay"]) == (
        "Yes, the backfill ran.", "first-attempt", old_rid)
    for later in ("relay-return:later-1:t", "relay-return:later-2:t"):  # newer deliveries push the answer's id out
        terminal_delivery.register_delivery(tmp_path, later)
    assert not terminal_delivery.already_delivered(tmp_path, old_did) and not terminal_delivery.pending_deliveries(tmp_path)

    successor = attempt("successor")
    successor._open_relays = dict(inherited)  # the close never reached the record: the Continue holds the relay open
    assert _send_user_message(successor, "No, the backfill still waits.", reply_to_relay=old_rid) == (
        f"OK: relay {old_rid} already has its first answer (delivery {old_did}, in history; its transport receipt is no "
        "longer kept); these words were not sent and the relay is closed.")
    assert successor.event_queue.empty() and not terminal_delivery.pending_deliveries(tmp_path)
    assert [found.row["text"] for found in dialogue_store.rows_by_client_id(tmp_path, old_did)] == ["Yes, the backfill ran."]
    assert _send_user_message(successor, "A fresh answer.", reply_to_relay=new_rid).startswith(
        f"OK: answer to relay {new_rid} owed")
    owed = [(row["delivery_id"], row["text"], row["task_id"]) for row in terminal_delivery.pending_deliveries(tmp_path)]
    assert owed == [(new_did, "A fresh answer.", "successor")]

    unread = attempt("unread-history")
    unread._open_relays = {old_rid: inherited[old_rid]}
    readable = dialogue_store.rows_by_client_id
    monkeypatch.setattr(dialogue_store, "rows_by_client_id", lambda root, name, **kw: (_ for _ in ()).throw(
        OSError("history unreadable")) if name == old_did else readable(root, name, **kw))
    assert _send_user_message(unread, "Words with no known first answer.", reply_to_relay=old_rid).startswith(
        f"⚠️ RELAY_RETURN_UNKNOWN: whether relay {old_rid} already has its answer cannot be read now")
    assert unread.event_queue.empty() and set(unread._open_relays) == {old_rid}
    assert [row["delivery_id"] for row in terminal_delivery.pending_deliveries(tmp_path)] == [new_did]


def test_first_answer_witness_requires_verified_same_room_match_and_fails_closed_on_doubt(tmp_path, monkeypatch):
    """History recovery accepts only a verified outbound ``relay_reply`` for this Reply in its source room.
    Foreign-room rows never match or consume the room's read cap; any same-room row under the delivery id without a
    verified match (lost/conflicting link, wrong voice/type, or truncated batch) yields ``unknown`` (sends nothing,
    keeps the relay open); a genuine match still wins behind a newer non-matching row."""
    from ouroboros import dialogue_store
    from ouroboros.chat_references import resolve_reply
    from ouroboros.tools import control_runtime
    from ouroboros.tools.control_runtime import _first_answer_witness, _send_user_message
    from supervisor import terminal_delivery
    from supervisor.message_ingress import log_chat

    (_, addr), (_, other_addr) = _replies(tmp_path, "Should we migrate now?", "Other question")
    rid, did = f"work-reply:{addr}", f"relay-return:work-reply:{addr}"
    resolved = resolve_reply(tmp_path, addr)
    base = {"chat_id": 1, "direction": "out", "type": "relay_reply", "client_message_id": did,
            "delivery_id": did, "reply_to_relay": rid, "reply_to": resolved}
    event = {"chat_id": 1, "delivery_id": did, "progress_meta": {"reply_to": resolved, "reply_to_relay": rid}}
    ctx = context(tmp_path)
    ctx.task_id, ctx.event_queue, ctx.task_metadata = "root", queue.Queue(), {"root_task_id": "root"}
    ctx._open_relays = {rid: {"relay_id": rid, "work_reply": True, "source": {"chat_id": 1, "address": addr, "label": "Main"}}}

    # Foreign-room row under the same delivery id neither matches nor eats into room 1's read cap.
    dialogue_store.append(tmp_path, "chat", {**base, "chat_id": 42, "ts": "2026-11-23T10:10:00Z", "text": "Other room",
                                             "reply_to": {**resolved, "chat_id": 42}})
    with monkeypatch.context() as mp:
        mp.setattr(control_runtime, "_FIRST_ANSWER_WITNESS_LIMIT", 1)
        assert _first_answer_witness(ctx, event) == {"recorded": False}

        # Every ambiguous/mismatched same-room row under did yields unknown, never False or True.
        for bad in (
            {"direction": "in"},
            {"direction": "system", "role": "system"},
            {"type": "proactive_message"},
            {"reply_to_relay": f"work-reply:{other_addr}"},
            {"reply_to": {**resolved, "address": other_addr}},
            {"reply_to": {**resolved, "unresolved": True}},
            {"reply_to": {}},
            {"delivery_id": "relay-return:other"},
        ):
            mp.setattr(dialogue_store, "rows_by_client_id",
                       lambda *_a, _row={**base, **bad}, **_kw: [dialogue_store.Row("chat", 10, _row, None, 1)])
            assert _first_answer_witness(ctx, event) == {"recorded": None}, bad

    # Real store: outbound relay_reply with lost reply_to link -> unknown, nothing sent, relay stays open.
    dialogue_store.append(tmp_path, "chat", {**base, "reply_to": {}, "ts": "2026-11-23T10:11:00Z", "text": "Lost link"})
    assert _send_user_message(ctx, "Must not resend.", reply_to_relay=rid).startswith(
        f"⚠️ RELAY_RETURN_UNKNOWN: whether relay {rid} already has its answer cannot be read now")
    assert ctx.event_queue.empty() and set(ctx._open_relays) == {rid} and not terminal_delivery.pending_deliveries(tmp_path)

    # Genuine match wins behind a newer non-matching row, while a cap truncating before it stays unknown.
    log_chat("out", 1, 0, "Genuine answer.", drive_root=tmp_path, task_id="earlier", ts="2026-11-23T10:12:00Z",
             record_type="relay_reply",
             message_meta={"row_client_message_id": did, "delivery_id": did, "reply_to_relay": rid, "reply_to": resolved},
             require_write=True)
    dialogue_store.append(tmp_path, "chat", {**base, "type": "proactive_message", "ts": "2026-11-23T10:13:00Z", "text": "Noise"})
    with monkeypatch.context() as mp:
        mp.setattr(control_runtime, "_FIRST_ANSWER_WITNESS_LIMIT", 1)
        assert _send_user_message(ctx, "Truncated read.", reply_to_relay=rid).startswith(
            f"⚠️ RELAY_RETURN_UNKNOWN: whether relay {rid} already has its answer cannot be read now")
        assert ctx.event_queue.empty() and set(ctx._open_relays) == {rid}
    assert _send_user_message(ctx, "Different words.", reply_to_relay=rid) == (
        f"OK: relay {rid} already has its first answer (delivery {did}, in history; its transport receipt is no "
        "longer kept); these words were not sent and the relay is closed.")
    assert ctx.event_queue.empty() and not ctx._open_relays and not terminal_delivery.pending_deliveries(tmp_path)


def test_first_answer_witness_respects_post_reply_coverage_without_blocking_on_older_history(tmp_path):
    """Older pending archives or skipped lines before a new Reply do not block answering it; incomplete coverage or
    skipped lines after the Reply turn absence into ``unknown``, while a verified saved row still wins."""
    from ouroboros import dialogue_store
    from ouroboros.chat_references import resolve_reply
    from ouroboros.tools.control_runtime import _send_user_message
    from supervisor import terminal_delivery
    from supervisor.message_ingress import log_chat

    def reply_ctx(task_id, rid, addr):
        ctx = context(tmp_path)
        ctx.task_id, ctx.event_queue, ctx.task_metadata = task_id, queue.Queue(), {"root_task_id": task_id}
        ctx._open_relays = {rid: {"relay_id": rid, "work_reply": True, "source": {"chat_id": 1, "address": addr, "label": "Main"}}}
        return ctx

    early = dialogue_store.append(tmp_path, "chat", {
        "chat_id": 1, "direction": "in", "ts": "2026-11-23T09:00:00Z", "text": "Old", "client_message_id": "old-0", "attachments": []})
    new_row = {"chat_id": 1, "direction": "in", "ts": "2026-11-23T10:00:00Z", "text": "Fresh Reply",
               "client_message_id": "reply-fresh", "attachments": []}
    dialogue_store.append(tmp_path, "chat", new_row)
    new_addr = format_address(row_address(new_row))
    new_rid, new_did = f"work-reply:{new_addr}", f"relay-return:work-reply:{new_addr}"

    gap_row = {"chat_id": 1, "direction": "in", "ts": "2026-11-23T10:01:00Z", "text": "Reply before gap",
               "client_message_id": "reply-gap", "attachments": []}
    gap_receipt = dialogue_store.append(tmp_path, "chat", gap_row)
    gap_addr = format_address(row_address(gap_row))
    gap_rid, gap_did = f"work-reply:{gap_addr}", f"relay-return:work-reply:{gap_addr}"

    # Older pending segment and skipped line strictly before new_row do not block answering new_rid.
    with dialogue_store.transaction(tmp_path, write=True) as conn:
        conn.execute("INSERT INTO import_ledger (stream, name, base, size, state) VALUES ('chat', 'chat_old.jsonl', 0, ?, 'pending')",
                     (early.end,))
        conn.execute("INSERT INTO skipped (stream, seq, length, kind) VALUES ('chat', 0, 10, 'invalid')")
    assert not dialogue_store.range_coverage(tmp_path, "chat", lower=0)["imported"]
    fresh_ctx = reply_ctx("fresh-root", new_rid, new_addr)
    assert _send_user_message(fresh_ctx, "Fresh answer.", reply_to_relay=new_rid).startswith(f"OK: answer to relay {new_rid} owed")
    assert fresh_ctx.event_queue.qsize() == 1 and not fresh_ctx._open_relays

    # Post-Reply skipped line, then post-Reply pending segment -> unknown (nothing sent, relay stays open).
    gap_ctx = reply_ctx("gap-root", gap_rid, gap_addr)
    for sql, params in (
        ("INSERT INTO skipped (stream, seq, length, kind) VALUES ('chat', ?, 12, 'invalid')", (gap_receipt.end,)),
        ("INSERT INTO import_ledger (stream, name, base, size, state) VALUES ('chat', 'chat_later.jsonl', ?, 50, 'pending')",
         (gap_receipt.end,)),
    ):
        with dialogue_store.transaction(tmp_path, write=True) as conn:
            conn.execute("DELETE FROM skipped WHERE stream='chat' AND seq=?", (gap_receipt.end,))
            conn.execute(sql, params)
        assert _send_user_message(gap_ctx, "Hold across gap.", reply_to_relay=gap_rid).startswith(
            f"⚠️ RELAY_RETURN_UNKNOWN: whether relay {gap_rid} already has its answer cannot be read now")
        assert gap_ctx.event_queue.empty() and set(gap_ctx._open_relays) == {gap_rid}
        assert [row["delivery_id"] for row in terminal_delivery.pending_deliveries(tmp_path)] == [new_did]

    # A verified saved answer still wins while the later pending segment remains.
    log_chat("out", 1, 0, "Saved earlier.", drive_root=tmp_path, task_id="earlier", ts="2026-11-23T10:15:00Z",
             record_type="relay_reply",
             message_meta={"row_client_message_id": gap_did, "delivery_id": gap_did, "reply_to_relay": gap_rid,
                           "reply_to": resolve_reply(tmp_path, gap_addr)},
             require_write=True)
    assert _send_user_message(gap_ctx, "Duplicate words.", reply_to_relay=gap_rid) == (
        f"OK: relay {gap_rid} already has its first answer (delivery {gap_did}, in history; its transport receipt is no "
        "longer kept); these words were not sent and the relay is closed.")
    assert gap_ctx.event_queue.empty() and not gap_ctx._open_relays
    assert [row["delivery_id"] for row in terminal_delivery.pending_deliveries(tmp_path)] == [new_did]


def _forced_reply_json(*, relay_replies: dict[str, str], **fields):
    import json

    return {"role": "assistant", "content": json.dumps({"action": "finish", "relay_replies": relay_replies, **fields})}


def test_forced_finalization_answers_open_work_reply_in_source_room_and_keeps_project_final(tmp_path, monkeypatch):
    """Project-bound root receiving an owner Reply in Main before its last round answers under the originating Main row
    via the forced JSON-text envelope while keeping its own Project final separate."""
    import json
    import ouroboros.loop as loop
    from ouroboros.loop_messages import owner_reply_owed
    from ouroboros.owner_relay import owner_quote
    from ouroboros.projects_registry import RoomResolver, bind_task_to_project, reserved_project_chat_ids
    from ouroboros.room_membership import row_rooms
    from ouroboros.task_finalization import deliver_final_message_live
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.tools.registry import ToolRegistry
    from supervisor.events_chat_delivery import _send_message
    from supervisor.message_ingress import log_chat
    from supervisor.terminal_delivery import already_delivered, pending_deliveries

    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "1")
    tid = "proj-root-e2e"
    project_chat = int(bind_task_to_project(tmp_path, tid, "proj-alpha", origin={"absent": "system"})["project_chat_id"])
    write_task_result(tmp_path, tid, "running", chat_id=project_chat, root_task_id=tid)
    [(owner_row, address)] = _replies(tmp_path, "Can you confirm the migration order too?")
    relay_id = f"work-reply:{address}"
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    registry._ctx.current_chat_id = project_chat
    registry._ctx.task_metadata = {"root_task_id": tid}
    event_q, seen_prompts = queue.Queue(), []

    def respond(_llm, messages, *_a, **_kw):
        seen_prompts.append(json.loads(json.dumps(messages)))
        if len(seen_prompts) == 1:
            write_relay(tmp_path, tid, relay_id=relay_id, note="", chat_id=1, teller_task_id="",
                        quotes=[owner_quote(tmp_path, owner_row, address=address)], canonical_root=tmp_path, work_reply=True)
            return {"role": "assistant", "content": "Checking.", "tool_calls": [{
                "id": "r1", "type": "function", "function": {"name": "chat_history", "arguments": "{}"}}]}, 0.0
        return _forced_reply_json(answer="Project Alpha migration completed.",
                                  relay_replies={relay_id: "Yes: schema first, then backfill."}), 0.0

    monkeypatch.setattr(loop, "call_llm_with_retry", respond)
    final_text, usage, trace = loop.run_llm_loop(
        [{"role": "user", "content": "Run Alpha migration"}], registry,
        SimpleNamespace(default_model=lambda: "test-model"), tmp_path / "logs",
        lambda *_a, **_kw: None, queue.Queue(), event_queue=event_q, task_id=tid, drive_root=tmp_path)
    assert len(seen_prompts) == 2 and relay_id in seen_prompts[-1][-1]["content"]
    assert final_text == "Project Alpha migration completed." and usage.get("owner_message_sent") is True
    assert trace["forced_work_replies"] == [{  # the id the send registered: the Reply's relay alone
        "relay_id": relay_id, "status": "ok", "code": "OK", "delivery_id": f"relay-return:{relay_id}", "delivery_state": "owed"}]
    assert not registry._ctx._open_relays and not owner_reply_owed(registry._ctx)
    assert not load_task_result(tmp_path, tid).get("open_relays")

    queued = [e for e in iter(lambda: event_q.get_nowait() if not event_q.empty() else None, None)
              if e.get("type") == "send_message" and not e.get("is_progress")]
    assert len(queued) == 1 and queued[0]["system_type"] == "relay_reply" and queued[0]["chat_id"] == 1
    assert queued[0]["progress_meta"]["reply_to"]["address"] == address
    assert not queued[0]["progress_meta"]["reply_to"].get("unresolved")
    assert queued[0]["progress_meta"]["reply_to_relay"] == relay_id
    assert [row["delivery_id"] for row in pending_deliveries(tmp_path)] == [f"relay-return:{relay_id}"]

    shortcut_q = queue.Queue()
    assert deliver_final_message_live(shortcut_q, [dict(queued[0])], tid, drive_root=tmp_path) is False
    assert shortcut_q.empty()

    sent_frames = []
    sup_ctx = SimpleNamespace(
        DRIVE_ROOT=tmp_path, RUNNING={tid: {"task": {"id": tid, "chat_id": project_chat, "root_task_id": tid}}},
        append_jsonl=lambda *_a, **_kw: None,
        send_with_budget=lambda cid, txt, **kw: (
            sent_frames.append((cid, txt, kw.get("system_type", "")))
            or log_chat("system" if kw.get("role") == "system" else "out", cid, 0, txt,
                        drive_root=tmp_path, task_id=kw.get("task_id", ""), ts=kw.get("ts"),
                        fmt=kw.get("fmt", ""), record_type=kw.get("system_type", ""),
                        message_meta=kw.get("progress_meta"), require_write=bool(kw.get("require_write")))
            and {"chat_id": cid}))
    _send_message(dict(queued[0]), sup_ctx)
    _send_message(dict(queued[0]), sup_ctx)  # duplicate suppressed by delivery_id
    _send_message({"type": "send_message", "chat_id": 1, "task_id": tid, "root_task_id": tid,
                   "text": final_text, "format": "markdown", "is_progress": False, "delivery_id": f"final:{tid}:1"}, sup_ctx)
    assert sent_frames == [
        (1, "Yes: schema first, then backfill.", "relay_reply"),
        (project_chat, "Project Alpha migration completed.", ""),
    ]
    assert already_delivered(tmp_path, f"relay-return:{relay_id}", task_id=tid)
    rows = dialogue_test.chat_rows(tmp_path)
    [relay_row] = [r for r in rows if r.get("type") == "relay_reply"]
    [final_row] = [r for r in rows if r.get("delivery_id") == f"final:{tid}:1"]
    assert relay_row["reply_to"]["address"] == address and relay_row["reply_to_relay"] == relay_id and "type" not in final_row
    projects, resolver = reserved_project_chat_ids(tmp_path), RoomResolver(tmp_path)
    assert row_rooms(1, relay_row, projects, resolver) == frozenset({1, project_chat})
    assert row_rooms(project_chat, final_row, projects, resolver) == frozenset({project_chat})


def test_forced_finalization_multiple_mixed_and_retained_candidates_keep_exact_reply_isolation(tmp_path, monkeypatch):
    """A current retained answer_sha256 (created after drain) answers only valid resolvable open work_reply IDs without
    stealing tell_task, answered, duplicate, empty or missing-source relays (a stale one: test_work_reply_finish.py)."""
    import ouroboros.loop as loop
    from ouroboros.owner_relay import owner_quote
    from ouroboros.tools.control_runtime import _send_user_message
    from tests.test_acceptance_preparation_loop import _delivery_ctx

    (row1, addr1), (row2, addr2), (row3, addr3), (row_tell, addr_tell) = _replies(
        tmp_path, "First Reply", "Second Reply", "Already answered", "Relayed by teller")
    r1, r2, r3, rtell = f"work-reply:{addr1}", f"work-reply:{addr2}", f"work-reply:{addr3}", f"tell:{addr_tell}"

    # Current answer_sha256 (candidate retained AFTER draining owner Replies) -> isolated per-reply dispatch.
    trace = {"tool_calls": [], "reasoning_notes": []}
    registry, ctx = _delivery_ctx(tmp_path, trace)
    ctx.tool_schemas = registry.schemas()
    registry._ctx.current_chat_id = 1
    registry._ctx.event_queue = ctx.event_queue = queue.Queue()
    for rid, row, addr, is_wr in [(r1, row1, addr1, True), (r2, row2, addr2, True),
                                  (r3, row3, addr3, True), (rtell, row_tell, addr_tell, False)]:
        write_relay(tmp_path, ctx.task_id, relay_id=rid, note="" if is_wr else "teller note", chat_id=1,
                    teller_task_id="" if is_wr else "teller", quotes=[owner_quote(tmp_path, row, address=addr)],
                    canonical_root=tmp_path, work_reply=is_wr)
    loop._drain_forced_owner_directives(ctx, trace)
    missing_addr = "row:1@2026-11-23T00:00:00Z#deadbeefdead"
    r_missing = f"work-reply:{missing_addr}"
    registry._ctx._open_relays[r_missing] = {
        "relay_id": r_missing, "work_reply": True, "source": {"chat_id": 1, "address": missing_addr, "label": "Main"},
    }
    assert _send_user_message(registry._ctx, "Answered earlier.", reply_to_relay=r3).startswith("OK:")
    while not ctx.event_queue.empty():
        ctx.event_queue.get_nowait()
    retained = loop._replace_delivery_candidate(registry, ctx, trace, "Retained synthesis report.", control="candidate")

    raw_body = (
        '{"action":"finish","answer_sha256":"' + retained.content_sha256 + '","relay_replies":{'
        f'"{r1}":"Answer for first",'
        f'"{r2}":"First draft","{r2}":"Conflicting second draft",'
        f'"{r3}":"Do not resend answered",'
        f'"{rtell}":"Do not steal tell_task",'
        f'"{r_missing}":"Do not emit unanchored speech",'
        '"":"Never empty-key fallback",'
        '"work-reply:unknown":"Unknown id"}}'
    )
    monkeypatch.setattr(loop, "call_llm_with_retry", lambda *_a, **_kw: ({"role": "assistant", "content": raw_body}, 0.0))
    text, _, _ = loop._forced_final_answer(
        ctx, prompt="[ROUND_LIMIT]", fallback_text="fallback", reason_code="round_limit_exceeded")
    assert text == "Retained synthesis report."
    sent = [e for e in iter(lambda: ctx.event_queue.get_nowait() if not ctx.event_queue.empty() else None, None)
            if e.get("type") == "send_message" and not e.get("is_progress")]
    assert [(e["progress_meta"]["reply_to_relay"], e["progress_meta"]["reply_to"]["address"], e["text"]) for e in sent] == [
        (r1, addr1, "Answer for first")]
    assert set(registry._ctx._open_relays) == {r2, rtell, r_missing}


def test_forced_owner_refresh_discards_stale_attempt_zero_reply_and_answers_both_work_replies_once(tmp_path, monkeypatch):
    """When a second work_reply arrives during attempt 0 of forced finalization, attempt 0 emits nothing and
    [FORCED_OWNER_REFRESH] lets attempt 1 answer both open Replies once."""
    import ouroboros.loop as loop
    from ouroboros.owner_relay import owner_quote
    from tests.test_acceptance_preparation_loop import _delivery_ctx

    (row1, addr1), (row2, addr2) = _replies(tmp_path, "First late Reply", "Arrived mid-wrapup")
    r1, r2 = f"work-reply:{addr1}", f"work-reply:{addr2}"
    trace = {"tool_calls": [], "reasoning_notes": []}
    registry, ctx = _delivery_ctx(tmp_path, trace)
    ctx.tool_schemas = registry.schemas()
    registry._ctx.current_chat_id = 1
    registry._ctx.event_queue = ctx.event_queue = queue.Queue()
    write_relay(tmp_path, ctx.task_id, relay_id=r1, note="", chat_id=1, teller_task_id="",
                quotes=[owner_quote(tmp_path, row1, address=addr1)], canonical_root=tmp_path, work_reply=True)
    calls = []

    def respond(_llm, messages, *_a, **_kw):
        calls.append(messages[-1]["content"])
        if len(calls) == 1:
            write_relay(tmp_path, ctx.task_id, relay_id=r2, note="", chat_id=1, teller_task_id="",
                        quotes=[owner_quote(tmp_path, row2, address=addr2)], canonical_root=tmp_path, work_reply=True)
            return _forced_reply_json(answer="Stale draft", relay_replies={r1: "Stale answer"}), 0.0
        return _forced_reply_json(answer="Fresh final incorporating both",
                                  relay_replies={r1: "Fresh first", r2: "Fresh second"}), 0.0

    monkeypatch.setattr(loop, "call_llm_with_retry", respond)
    text, _, _ = loop._forced_final_answer(
        ctx, prompt="[ROUND_LIMIT]", fallback_text="fallback", reason_code="round_limit_exceeded")
    assert len(calls) == 2 and r1 in calls[0] and "[FORCED_OWNER_REFRESH]" in calls[1] and r2 in calls[1]
    assert text == "Fresh final incorporating both" and not registry._ctx._open_relays
    sent = [(e["progress_meta"]["reply_to_relay"], e["text"])
            for e in iter(lambda: ctx.event_queue.get_nowait() if not ctx.event_queue.empty() else None, None)
            if e.get("type") == "send_message" and not e.get("is_progress")]
    assert sent == [(r1, "Fresh first"), (r2, "Fresh second")]


def test_forced_work_reply_outbox_refusal_deferred_buffer_and_error_isolation(tmp_path, monkeypatch):
    """Outbox refusal carries real ToolResult status/code/reason_code and keeps the relay open; live-queue failure
    buffers in pending_events while retiring the owed relay once; an unexpected error on one reply leaves it untouched
    without breaking a sibling reply or the task final."""
    import ouroboros.loop as loop
    from ouroboros.loop_messages import owner_reply_owed
    from ouroboros.owner_relay import owner_quote
    from supervisor.terminal_delivery import pending_deliveries
    from tests.test_acceptance_preparation_loop import _delivery_ctx

    (row1, addr1), (row2, addr2), (row3, addr3) = _replies(
        tmp_path, "Hold open if outbox refuses", "Live queue fails to deferred", "Sibling survives error")
    r1, r2, r3 = f"work-reply:{addr1}", f"work-reply:{addr2}", f"work-reply:{addr3}"

    # 1. Outbox registration refuses -> real unavailable/CAPABILITY_UNAVAILABLE/RELAY_RETURN_NOT_OWED, relay stays open.
    tr1 = {"tool_calls": [], "reasoning_notes": []}
    reg1, ctx1 = _delivery_ctx(tmp_path, tr1)
    ctx1.task_id = reg1._ctx.task_id = ctx1.root_task_id = "outbox-refused"
    ctx1.tool_schemas = reg1.schemas()
    reg1._ctx.current_chat_id = 1
    reg1._ctx.event_queue = ctx1.event_queue = queue.Queue()
    write_relay(tmp_path, "outbox-refused", relay_id=r1, note="", chat_id=1, teller_task_id="",
                quotes=[owner_quote(tmp_path, row1, address=addr1)], canonical_root=tmp_path, work_reply=True)
    with monkeypatch.context() as mp:
        mp.setattr("supervisor.terminal_delivery.register_pending_delivery", lambda *_a, **_kw: False)
        mp.setattr(loop, "call_llm_with_retry", lambda *_a, **_kw: (
            _forced_reply_json(answer="Task result stands.", relay_replies={r1: "Attempted answer"}), 0.0))
        text1, _, out1 = loop._forced_final_answer(
            ctx1, prompt="[ROUND_LIMIT]", fallback_text="fallback", reason_code="round_limit_exceeded")
    assert text1 == "Task result stands."
    assert out1["forced_work_replies"] == [{
        "relay_id": r1, "status": "unavailable", "code": "CAPABILITY_UNAVAILABLE", "reason_code": "RELAY_RETURN_NOT_OWED"}]
    assert set(reg1._ctx._open_relays) == {r1} and owner_reply_owed(reg1._ctx) and not reg1._ctx.pending_events
    assert ctx1.event_queue.empty()

    # 2. Failing live event_queue falls back to deferred pending_events + outbox; unexpected error on one reply stays unknown.
    tr2 = {"tool_calls": [], "reasoning_notes": []}
    reg2, ctx2 = _delivery_ctx(tmp_path, tr2)
    ctx2.task_id = reg2._ctx.task_id = ctx2.root_task_id = "outbox-deferred"
    ctx2.tool_schemas = reg2.schemas()
    reg2._ctx.current_chat_id = 1
    reg2._ctx.event_queue = ctx2.event_queue = SimpleNamespace(
        put_nowait=lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("live queue full")))
    for rid, r_row, r_addr in ((r2, row2, addr2), (r3, row3, addr3)):
        write_relay(tmp_path, "outbox-deferred", relay_id=rid, note="", chat_id=1, teller_task_id="",
                    quotes=[owner_quote(tmp_path, r_row, address=r_addr)], canonical_root=tmp_path, work_reply=True)
    real_exec = reg2.execute_result
    monkeypatch.setattr(reg2, "execute_result", lambda name, args, **kw: (
        (_ for _ in ()).throw(RuntimeError("post-dispatch boom"))
        if args.get("reply_to_relay") == r2 else real_exec(name, args, **kw)))
    monkeypatch.setattr(loop, "call_llm_with_retry", lambda *_a, **_kw: (
        _forced_reply_json(answer="Deferred task result.", relay_replies={r2: "Uncertain", r3: "Buffered in outbox"}), 0.0))
    text2, usage2, out2 = loop._forced_final_answer(
        ctx2, prompt="[ROUND_LIMIT]", fallback_text="fallback", reason_code="round_limit_exceeded")
    assert text2 == "Deferred task result." and usage2.get("owner_message_sent") is True
    assert out2["forced_work_replies"] == [
        {"relay_id": r2, "status": "unknown", "error": "RuntimeError"},
        {"relay_id": r3, "status": "ok", "code": "OK", "delivery_id": f"relay-return:{r3}", "delivery_state": "owed"},
    ]
    assert set(reg2._ctx._open_relays) == {r2}
    assert [e["progress_meta"]["reply_to_relay"] for e in reg2._ctx.pending_events if e.get("system_type") == "relay_reply"] == [r3]
    assert [row["delivery_id"] for row in pending_deliveries(tmp_path)] == [f"relay-return:{r3}"]


def test_forced_work_reply_safety_stop_disabled_single_encoding_and_audience_gates(tmp_path, monkeypatch):
    """No-relay zero prompt drift, plain prose, companion tool batches / preambles / unknown native finish_task fields,
    elapsed deadlines / timeout repeats, hard Stop (direct mailbox interrupt and durable cancel intent), disabled
    send_user_message (contract and Consciousness), and non-root/hidden/Presence lanes never emit relay_reply."""
    import json
    import time
    import ouroboros.loop as loop
    from ouroboros.cancel_intents import request_cancel
    from ouroboros.consciousness_authority import apply_consciousness_authority
    from ouroboros.loop_llm_call import TIMEOUT_REPEAT_KEY
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.owner_mailbox import KIND_FINALIZE_NOW, write_owner_message
    from ouroboros.owner_relay import owner_quote
    from ouroboros.presence_authority import presence_ceiling_payload
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.control_runtime import _send_user_message, open_work_reply_ids
    from supervisor.owner_stop import REASON_OWNER_STOPPED_DIRECT_TURN
    from supervisor.terminal_delivery import pending_deliveries
    from tests.test_acceptance_preparation_loop import _delivery_ctx
    from tests.test_presence_runner import _admission

    [(row, addr)] = _replies(tmp_path, "Question near boundary")
    rid = f"work-reply:{addr}"

    def fresh_case(tid):
        tr = {"tool_calls": [], "reasoning_notes": []}
        reg, rctx = _delivery_ctx(tmp_path, tr)
        rctx.task_id = reg._ctx.task_id = rctx.root_task_id = tid
        rctx.tool_schemas = reg.schemas()
        reg._ctx.current_chat_id = 1
        reg._ctx.event_queue = rctx.event_queue = queue.Queue()
        return tr, reg, rctx

    # 1. No open work_reply -> early return before registry reads and zero prompt drift.
    tr0, reg0, rctx0 = fresh_case("case-none")
    with monkeypatch.context() as mp:
        mp.setattr(reg0, "get_schema_by_name", lambda *_a: pytest.fail("must return before registry read"))
        assert open_work_reply_ids(reg0) == () and "relay_replies" not in loop._prepare_forced_prompt(rctx0, "[ROUND_LIMIT]", tr0)

    # 2. Plain prose forced reply never auto-forwards to source room; companion batches, preambles & native finish_task fields reject.
    for cid, reply_msg, expect_final in (
        ("prose", {"role": "assistant", "content": "Plain task prose only."}, "Plain task prose only."),
        ("preamble", {"role": "assistant", "content": "Wait", "tool_calls": [
            {"id": "s1", "type": "function", "function": {
                "name": "send_user_message", "arguments": json.dumps({"reply_to_relay": rid, "text": "Leak?"})}}]}, None),
        ("paired-batch", {"role": "assistant", "content": None, "tool_calls": [
            {"id": "r1", "type": "function", "function": {
                "name": "send_user_message", "arguments": json.dumps({"reply_to_relay": rid, "text": "Nope"})}},
            {"id": "f1", "type": "function", "function": {
                "name": "finish_task", "arguments": json.dumps({"action": "finish", "answer": "Done"})}}]}, None),
        ("native-field", {"role": "assistant", "content": None, "tool_calls": [
            {"id": "f1", "type": "function", "function": {
                "name": "finish_task", "arguments": json.dumps({
                    "action": "finish", "answer": "Done", "relay_replies": {rid: "Nope"}})}}]}, None),
    ):
        tr, reg, rctx = fresh_case(f"case-{cid}")
        write_relay(tmp_path, rctx.task_id, relay_id=rid, note="", chat_id=1, teller_task_id="",
                    quotes=[owner_quote(tmp_path, row, address=addr)], canonical_root=tmp_path, work_reply=True)
        monkeypatch.setattr(loop, "call_llm_with_retry", lambda *_a, _m=reply_msg, **_kw: (_m, 0.0))
        out_text, _, _ = loop._forced_final_answer(rctx, prompt="[ROUND_LIMIT]", fallback_text="fb", reason_code="round_limit_exceeded")
        if expect_final is not None:
            assert out_text == expect_final
        assert set(reg._ctx._open_relays) == {rid} and "forced_work_replies" not in tr and rctx.event_queue.empty()

    # 3. Elapsed deadline and TIMEOUT_REPEAT_KEY buy zero model call and emit zero relay_reply.
    for mode in ("deadline", "timeout_repeat"):
        tr3, reg3, rctx3 = fresh_case(f"case-{mode}")
        write_relay(tmp_path, rctx3.task_id, relay_id=rid, note="", chat_id=1, teller_task_id="",
                    quotes=[owner_quote(tmp_path, row, address=addr)], canonical_root=tmp_path, work_reply=True)
        if mode == "deadline":
            rctx3.deadline_ts = time.time() - 5.0
        else:
            rctx3.accumulated_usage[TIMEOUT_REPEAT_KEY] = {"owed": True}
        monkeypatch.setattr(loop, "call_llm_with_retry", lambda *_a, **_kw: pytest.fail("must not call model"))
        loop._forced_final_answer(rctx3, prompt="[DEADLINE]", fallback_text="Host deadline notice", reason_code="deadline_local")
        assert set(reg3._ctx._open_relays) == {rid} and "forced_work_replies" not in tr3

    # 4a. Hard Stop on direct turn interrupting call_llm_with_retry via real mailbox finalize_now control.
    tr4a, reg4a, rctx4a = fresh_case("case-stop-direct")
    write_relay(tmp_path, "case-stop-direct", relay_id=rid, note="", chat_id=1, teller_task_id="",
                quotes=[owner_quote(tmp_path, row, address=addr)], canonical_root=tmp_path, work_reply=True)
    def stop_interrupt(*_a, **_kw):
        write_owner_message(tmp_path, REASON_OWNER_STOPPED_DIRECT_TURN, "case-stop-direct", kind=KIND_FINALIZE_NOW)
        raise ModelWaitInterrupted("finalize_requested")

    monkeypatch.setattr(loop, "call_llm_with_retry", stop_interrupt)
    _, stop_usage_a, _ = loop._forced_final_answer(rctx4a, prompt="[ROUND_LIMIT]", fallback_text="fb", reason_code="round_limit_exceeded")
    assert stop_usage_a["reason_code"] == "owner_requested_finalization"
    assert set(reg4a._ctx._open_relays) == {rid} and "forced_work_replies" not in tr4a and rctx4a.event_queue.empty()

    # 4b. Hard Stop via durable immediate cancel intent after draft returns: preserves draft bytes, sends zero relay_reply.
    tr4b, reg4b, rctx4b = fresh_case("case-stop-intent")
    write_task_result(tmp_path, "case-stop-intent", "running", chat_id=1, root_task_id="case-stop-intent")
    reg4b._ctx.model_wait_context = SimpleNamespace(
        task={"_presence_turn": True}, worker_slot_held=False, task_id="case-stop-intent", canonical_root=tmp_path)
    write_relay(tmp_path, "case-stop-intent", relay_id=rid, note="", chat_id=1, teller_task_id="",
                quotes=[owner_quote(tmp_path, row, address=addr)], canonical_root=tmp_path, work_reply=True)

    def stop_after_draft(*_a, **_kw):
        request_cancel(tmp_path, "case-stop-intent", reason="owner_stop", source="owner_ui")
        return _forced_reply_json(answer="Draft before stop", relay_replies={rid: "Must not send on Stop"}), 0.0

    monkeypatch.setattr(loop, "call_llm_with_retry", stop_after_draft)
    stop_text_b, stop_usage_b, _ = loop._forced_final_answer(
        rctx4b, prompt="[ROUND_LIMIT]", fallback_text="fb", reason_code="round_limit_exceeded")
    assert stop_text_b == "Draft before stop" and stop_usage_b["reason_code"] == "owner_requested_finalization"
    assert set(reg4b._ctx._open_relays) == {rid} and "forced_work_replies" not in tr4b
    assert not pending_deliveries(tmp_path) and rctx4b.event_queue.empty()

    # 5. Disabled send_user_message (contract disabled_tools & Consciousness dispatch-only disabled_tools) blocks send, keeps final.
    for disable_mode in ("contract_disabled", "consciousness_disabled"):
        tr5, reg5, rctx5 = fresh_case(f"case-{disable_mode}")
        if disable_mode == "contract_disabled":
            reg5._ctx.task_contract = {"disabled_tools": ["send_user_message"]}
        else:
            reg5._ctx.task_metadata = apply_consciousness_authority({
                "metadata": {"initiator": "consciousness", "consciousness_autonomy": "observe",
                             "disabled_tools": ["send_user_message"]}})["metadata"]
        rctx5.tool_schemas = reg5.schemas()
        write_relay(tmp_path, rctx5.task_id, relay_id=rid, note="", chat_id=1, teller_task_id="",
                    quotes=[owner_quote(tmp_path, row, address=addr)], canonical_root=tmp_path, work_reply=True)
        seen_p = []
        monkeypatch.setattr(loop, "call_llm_with_retry", lambda _l, msgs, *_a, _m=disable_mode, **_kw: (
            seen_p.append(msgs[-1]["content"]) or _forced_reply_json(
                answer=f"Final on {_m}", relay_replies={rid: "Blocked send"}), 0.0))
        final5, _, out5 = loop._forced_final_answer(rctx5, prompt="[ROUND_LIMIT]", fallback_text="fb", reason_code="round_limit_exceeded")
        if disable_mode == "contract_disabled":
            assert "relay_replies" not in seen_p[0]
        assert final5 == f"Final on {disable_mode}"
        assert out5["forced_work_replies"] == [{"relay_id": rid, "status": "blocked", "code": "RESOURCE_CONSTRAINT_BLOCKED"}]
        assert set(reg5._ctx._open_relays) == {rid} and not reg5._ctx.pending_events and rctx5.event_queue.empty()

    # 6. Audience & real Presence fixtures reject both prompt advertisement and direct _send_user_message return.
    adm = _admission()
    _, reg6, _ = fresh_case("case-audience")
    reg6._ctx._open_relays = {rid: {"relay_id": rid, "work_reply": True, "source": {"chat_id": 1, "address": addr}}}
    assert open_work_reply_ids(reg6) == (rid,)
    for chat_val, meta_val, contract_val in (
        (0, {}, {}),
        (None, {}, {}),
        (1, {"parent_task_id": "root-1", "root_task_id": "root-1", "delegation_role": "subagent"}, {}),
        (1, {"parent_task_id": "root-1", "root_task_id": "root-1"}, {}),
        (1, {"presence": {"binding_id": adm.binding_id}}, {"capability_ceiling": presence_ceiling_payload(adm.capability_ceiling)}),
    ):
        reg6._ctx.current_chat_id, reg6._ctx.task_metadata, reg6._ctx.task_contract = chat_val, meta_val, contract_val
        assert open_work_reply_ids(reg6) == ()
        if chat_val is not None:
            assert "OK:" not in _send_user_message(reg6._ctx, "Nope", reply_to_relay=rid)
    reg6._ctx.current_chat_id, reg6._ctx.task_metadata, reg6._ctx.task_contract = 1, {}, {}
    for bad_source_chat in (None, 0):
        reg6._ctx._open_relays = {rid: {"relay_id": rid, "work_reply": True, "source": {"chat_id": bad_source_chat, "address": addr}}}
        assert open_work_reply_ids(reg6) == ()


@pytest.mark.parametrize("came", ["room", "marked", "relay"])
@pytest.mark.parametrize("spoken", [False, True], ids=["typed", "spoken-in-a-call"])
def test_a_room_row_in_the_starting_words_addressed_later_is_told_once_whoever_wrote_it_down(tmp_path, spoken, came):
    """A room's row, or one a mark brought, stands in a work's starting words as context, typed or as speech a program recognized. When it is
    addressed to the work later, the host says so; its words are not printed a second time. A row that reached the work
    as addressed is not told again."""
    from ouroboros import owner_words
    from ouroboros.owner_relay import owner_quote, owner_row_address

    row = {"chat_id": 1, "direction": "in", "ts": "2026-10-04T06:00:00+00:00", "text": "Leave the prices out.",
           "client_message_id": "call:c1:i1" if spoken else "typed-1", "source": "live_call" if spoken else "web"}
    dialogue_store.append(tmp_path, "chat", row)
    address = owner_row_address(row)
    said = owner_words._chat_words(row, key=address, carrier=came, root=tmp_path,
                                   source={"room": "room_message", "marked": "marked_message", "relay": "owner_mailbox"}[came])
    work = _helper(tmp_path)
    work.task_metadata = {}  # a root or a peer work: its starting words are told by their stamps
    messages = [{"role": "user", "content": owner_words.render_owner_words(said, audience="child")}]
    assert _carried_entry(tmp_path, tmp_path, "helper", owner_quote(tmp_path, row, address=address))[1]
    controls = _drain_incoming_messages(messages, queue.Queue(), tmp_path, "helper", None, set(), owner_ctx=work)
    told = f"[Host fact: the row {address} in your starting words was addressed to this work]"
    assert (controls.get("owner_carried_addressed") or []) == ([address] if came != "relay" else [])
    assert (told in str(messages[1:])) is (came != "relay"), messages[1:]
    assert str(messages).count(row["text"]) == 1


def test_a_relayed_utterance_keeps_its_authority_and_says_everywhere_that_a_program_recognized_it(tmp_path):
    """My human's spoken instruction is relayed to a running work. The work may stand on it as on any words of theirs,
    and each reader of its words, the work itself, its helper and a reader of its record, sees under one stamp that a
    program recognized them, never a verbatim message."""
    from ouroboros import owner_words as ow
    from ouroboros.owner_relay import inject_relay, owner_quote, owner_row_address, owner_row_source
    from ouroboros.task_results import write_task_result

    row = {"chat_id": 1, "direction": "in", "ts": "2026-10-04T06:00:00+00:00", "text": "Leave the prices out.",
           "client_message_id": "call:c1:i1", "source": "live_call"}
    dialogue_store.append(tmp_path, "chat", row)
    write_task_result(tmp_path, "receiver", "running", origin_message_text="Write the page")
    entry, created = write_relay(tmp_path, "receiver", relay_id="r", note="From the call.", chat_id=1, teller_task_id="teller",
                                 quotes=[owner_quote(tmp_path, row, address=owner_row_address(row))], canonical_root=tmp_path)
    assert created
    ctx = context(tmp_path)
    ctx.task_id = "receiver"
    messages = []
    inject_relay(ctx, entry, messages)
    said = "owner's speech in a live call as a program recognized it, not verbatim"
    frame = f"[Owner words quoted verbatim; {row['ts']}; Main; as a program recognized their speech in a live call; "
    assert frame + f"handle {owner_row_address(row)}]" in str(messages)
    basis, error = ow.cited_owner_basis(ctx, "Leave the prices out.")
    assert not error and (basis["source"], basis["content"]) == ("owner_mailbox", row["text"])
    own = [one for one in ow.work_words(ctx)[0] if one["text"] == row["text"]]
    helper = ow.task_governing_words({ow.FIELD: json.loads(json.dumps(own))})[0]
    record = [one for one in ow.task_owner_words(tmp_path, "receiver")[0] if one["text"] == row["text"]]
    stamp = f"[{row['ts']} · {said} · owner_mailbox of task receiver · chat 1 / call:c1:i1]"
    assert [[ow.words_stamp(one) for one in rows] for rows in (own, helper, record)] == [[stamp]] * 3
    # Carried on by value into a follow-up, or opening a work itself, it says the same.
    for corpus in (ow.carried_owner_corpus(ctx), ow.carried_owner_corpus(ctx, source=row)):
        carried = ow._corpus_carrier(tmp_path, "next", {"metadata": {"owner_corpus": json.loads(json.dumps(corpus))}}, None)
        assert [said in ow.words_stamp(one) for one in carried if one["text"] == row["text"]] == [True], carried
    opened = ow._message_rows(tmp_path, "next", row["text"], owner_row_source(row)[0], "origin_message", None)
    assert [said in ow.words_stamp(one) for one in opened] == [True]

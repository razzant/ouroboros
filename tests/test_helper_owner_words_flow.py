"""The owner's words ride down the task tree by value, and keep arriving while the tree works.

``schedule_subagent`` computes them once from what the parent holds and carries them
in the existing tree-origin channel (``origin_metadata``) and the child's requested
record. A child passes on exactly what it inherited, so a grandchild sees the root's
words unchanged. A row that reaches the root later is carried by the host to every
live member at the root's drain, by identity, once (``owner_relay.carry_to_members``).
The child's own owner corpus stays its assignment: the root's words are a fact in its
view, never its owner requirements or an owner-door stamp. Every rule is checked in
both directions.
"""
from __future__ import annotations

import ast
import json
import pathlib
import queue
from types import SimpleNamespace

import pytest

from ouroboros import dialogue_store, owner_words as ow
from ouroboros.chat_chain import format_address, row_address
from ouroboros.dialogue_provenance import run_origin
from ouroboros.loop_delivery import _effective_delivery_criteria
from ouroboros.loop_messages import _initialize_owner_directives
from ouroboros.memory_view import _owner_words_block
from ouroboros.owner_mailbox import drain_owner_entries, write_owner_message
from ouroboros.owner_relay import held_owner_messages, owner_quote, write_relay
from ouroboros.subagent_work_order import DECLARED_WORDS_FACT
from tests._helper_owner_words_shared import (  # noqa: F401  (autouse: the helper's actor)
    ASKED, LATER, LATEST, ORIGIN_REF, _child, _drain, _one_api_actor, _root, _schedule)

REPO = pathlib.Path(__file__).resolve().parents[1]
CARRIED = "[Owner words quoted verbatim; {ts}; Main; carried to this work by the host ({fact}); handle {address}]"


def _late_row(tmp_path, text=LATEST, client_message_id="msg-2", ts="2026-10-04T06:00:00+00:00", chat_id=1):
    """A later message of my human: its chat row saved, its delivery in the root's mailbox; its address."""
    row = {"chat_id": chat_id, "direction": "in", "ts": ts, "text": text, "client_message_id": client_message_id}
    dialogue_store.append(tmp_path, "chat", row)
    write_owner_message(tmp_path, text, "root", msg_id=f"mail-{client_message_id}", client_message_id=client_message_id)
    return row, format_address(row_address(row))


def _mail(ctx):
    return drain_owner_entries(ctx.drive_root, ctx.task_id, include_acknowledged=True)


def _carried_line(row, address, fact="reached this work"):
    return CARRIED.format(ts=row["ts"], fact=fact, address=address)


def _texts(rows):
    return [row["text"] for row in rows]


def _holds(value, text):
    """Whether ``text`` appears in the JSON form of ``value`` (its own JSON escaping, newlines included)."""
    return json.dumps(text, ensure_ascii=False)[1:-1] in json.dumps(value, ensure_ascii=False, default=str)


def test_the_owner_words_ride_the_event_the_record_and_the_payload(tmp_path):
    event, stored, payload = _schedule(_root(tmp_path))
    assert _texts(event["origin_metadata"][ow.FIELD]) == [ASKED, LATER]
    assert ow.ABSENT_FIELD not in event["origin_metadata"]
    assert _texts(stored[ow.FIELD]) == [ASKED, LATER]  # the requested record any reader projects
    assert _texts(payload["metadata"][ow.FIELD]) == [ASKED, LATER]  # task.metadata of the child
    assert stored[ow.FIELD] == event["origin_metadata"][ow.FIELD] == payload["metadata"][ow.FIELD]
    first = stored[ow.FIELD][0]
    assert first["source"] == "initial_user" and first["task_id"] == "root" and first["ts"] == ORIGIN_REF["ts"]
    # The child's view renders exactly these rows; a child scheduled without the field shows nothing.
    from ouroboros.memory_view import _owner_words_block

    block = _owner_words_block(payload)
    assert block.startswith("## My human's words for this work (verbatim, dated, host-attested)\n") and "  " + LATER in block
    bare = {**payload, "metadata": {key: value for key, value in payload["metadata"].items() if key != ow.FIELD}}
    assert _owner_words_block(bare) == ""


def test_a_grandchild_receives_the_root_words_and_what_its_parent_received_since(tmp_path):
    root = _root(tmp_path)
    _event, _stored, payload = _schedule(root)
    child = _child(tmp_path, payload)
    grand_event, grand_stored, grand_payload = _schedule(child, objective="Check one region")
    assert grand_payload["metadata"][ow.FIELD] == payload["metadata"][ow.FIELD]
    assert grand_stored[ow.FIELD] == grand_event["origin_metadata"][ow.FIELD] == payload["metadata"][ow.FIELD]
    assert not _holds(grand_payload["metadata"][ow.FIELD], "Collect the Q3 figures")
    # The child's own corpus would give its assignment; what it passes on is what it inherited.
    assert _texts(ow.directive_owner_rows(child)) == []
    child.task_metadata.pop(ow.FIELD)
    child.task_metadata[ow.ABSENT_FIELD] = "not_recorded"
    _e, _s, orphan = _schedule(child, objective="Check another region")
    assert ow.FIELD not in orphan["metadata"] and orphan["metadata"][ow.ABSENT_FIELD] == "not_recorded"
    # A row the root drains later reaches the child at its own drain and rides on to a helper scheduled after it.
    child.task_metadata = dict(payload["metadata"])
    _row, address = _late_row(tmp_path)
    _drain(root)
    _drain(child)
    _e, _s, later = _schedule(child, objective="Check the latest numbers")
    assert _texts(later["metadata"][ow.FIELD]) == [ASKED, LATER, LATEST]
    assert later["metadata"][ow.FIELD][2]["ref"] == "chat 1 / msg-2" and later["metadata"][ow.FIELD][2]["carrier"] == "held"
    assert _texts(ow.directive_owner_rows(child)) == []  # still nothing of its own
    assert not _mail(_child(tmp_path, later))  # born with the row: the child's next drain writes it nothing
    _drain(child)
    assert not _mail(_child(tmp_path, later))


def test_a_late_row_reaches_a_running_child_and_grandchild_once_each_outside_their_corpus(tmp_path):
    """Both are written at the root's drain; each shows the row once at its own next drain, dated and labelled,
    with its corpus, its delivery criteria and every earlier message untouched."""
    root = _root(tmp_path)
    _e, _s, payload = _schedule(root)
    child = _child(tmp_path, payload)
    _e, _s, grand_payload = _schedule(child, objective="Check one region")
    grand = _child(tmp_path, grand_payload)
    row, address = _late_row(tmp_path)
    _drain(root)
    assert [entry["msg_id"] for entry in _mail(child)] == [f"relay:carry:{address}:{child.task_id}"]
    assert [entry["msg_id"] for entry in _mail(grand)] == [f"relay:carry:{address}:{grand.task_id}"]
    for member, request in ((child, payload), (grand, grand_payload)):
        corpus, criteria = json.dumps(member._owner_directives, default=str), _effective_delivery_criteria(member)
        messages = [{"role": "user", "content": request["text"]}, {"role": "assistant", "content": "Working."}]
        earlier = json.dumps(messages)
        _messages, controls = _drain(member, messages)
        assert controls["owner_carried_addressed"] == [address] and len(messages) == 3
        assert json.dumps(messages[:2]) == earlier
        assert str(messages[2]["content"]) == f"{_carried_line(row, address)}\n{LATEST}"
        assert "owner_quote_handles" not in str(messages) and "[Message from Ouroboros" not in str(messages)
        assert json.dumps(member._owner_directives, default=str) == corpus
        assert _effective_delivery_criteria(member) == criteria
        assert held_owner_messages(member)[address]["carried"]["from"] == "root"
        _messages, controls = _drain(member, messages)
        assert "owner_carried_addressed" not in controls and len(messages) == 3
    assert len(_mail(grand)) == 1  # the child's drain over its own children wrote the grandchild nothing more


def test_a_born_by_value_row_needs_no_parent_copy_and_an_unbound_view_keeps_the_quote(tmp_path):
    """The scheduled value coalesces at the producer, not as proof of earlier display. A legacy view with
    no bound projection keeps an arriving quote irrespective of its printed reference or age."""
    root = _root(tmp_path)
    row, address = _late_row(tmp_path)
    _drain(root)  # the root read the row: a helper scheduled now is born with it
    _e, _s, payload = _schedule(root)
    born_with = _child(tmp_path, payload)
    request = [{"role": "system", "content": _owner_words_block(payload, tmp_path)},
               {"role": "user", "content": payload["text"]}]
    assert LATEST in request[0]["content"] and "chat 1 / msg-2" in request[0]["content"]
    _drain(root)  # a root alive across the update: nothing written for a row the member was born with
    assert not _mail(born_with)
    write_relay(born_with.drive_root, born_with.task_id, relay_id=f"carry:{address}", note="", chat_id=1,
                quotes=[owner_quote(tmp_path, row, address=address)], teller_task_id="root", canonical_root=tmp_path,
                host_carried={"went_to": ""})
    messages, controls = _drain(born_with, list(request))
    assert len(messages) == 3 and controls["owner_carried_addressed"] == [address]
    assert str(messages[2]["content"]) == f"{_carried_line(row, address)}\n{LATEST}"
    assert held_owner_messages(born_with)[address]["carried"]["went_to"] == ""
    # A legacy room stamp by itself still cannot show what the accepted input carried.
    room_read = _child(tmp_path, payload)
    room_read.task_id = payload["id"] + "-room"
    write_relay(room_read.drive_root, room_read.task_id, relay_id=f"carry:{address}", note="", chat_id=1,
                quotes=[owner_quote(tmp_path, row, address=address)], teller_task_id="root", canonical_root=tmp_path,
                host_carried={"went_to": ""})
    stamped = ow.render_owner_words([ow._row(LATEST, source="room_message", carrier="room", ts=row["ts"],
                                             ref="chat 1 / msg-2")], audience="child", root_task_id="root")
    messages, controls = _drain(room_read, [{"role": "system", "content": stamped}, {"role": "user", "content": payload["text"]}])
    assert [m["content"] for m in messages[2:]] == [f"{_carried_line(row, address)}\n{LATEST}"]
    assert controls["owner_carried_addressed"] == [address]
    # An older absent row is shown once, with no time compared.
    older, older_address = _late_row(tmp_path, "Before anything else", "msg-0", "2026-10-04T04:00:00+00:00")
    _drain(root)
    assert [entry["msg_id"] for entry in _mail(born_with)][-1] == f"relay:carry:{older_address}:{born_with.task_id}"
    messages, controls = _drain(born_with, list(request))
    assert controls["owner_carried_addressed"] == [older_address] and len(messages) == 3
    assert str(messages[2]["content"]) == f"{_carried_line(older, older_address)}\nBefore anything else"


def test_a_parent_writes_one_entry_to_each_member_born_without_the_row_and_raises_nothing(tmp_path):
    """A grandchild that already has the entry from the root's drain and a sibling born since (before the child
    read the row) each hold exactly one entry after the child's drain; the sibling shows it under the root's name."""
    root = _root(tmp_path)
    _e, _s, payload = _schedule(root)
    child = _child(tmp_path, payload)
    _e, _s, grand_payload = _schedule(child, objective="Check one region")
    grand = _child(tmp_path, grand_payload)
    row, address = _late_row(tmp_path)
    _drain(root)
    _e, _s, sibling_payload = _schedule(child, objective="Check a second region")  # the child has not read the row
    sibling = _child(tmp_path, sibling_payload)
    assert not _holds(sibling_payload["metadata"][ow.FIELD], LATEST) and not _mail(sibling)
    messages, controls = _drain(child)
    assert controls["owner_carried_addressed"] == [address]
    assert [entry["msg_id"] for entry in _mail(grand)] == [f"relay:carry:{address}:{grand.task_id}"]
    assert [entry["msg_id"] for entry in _mail(sibling)] == [f"relay:carry:{address}:{sibling.task_id}"]
    assert _mail(sibling)[0]["source_task_id"] == "root"
    _drain(child)
    assert len(_mail(grand)) == 1 and len(_mail(sibling)) == 1
    messages, controls = _drain(sibling, [{"role": "user", "content": sibling_payload["text"]}])
    assert controls["owner_carried_addressed"] == [address] and len(messages) == 2
    assert str(messages[1]["content"]) == f"{_carried_line(row, address)}\n{LATEST}"


REPLIED = "Use the smaller set of regions."


def _replied(tmp_path, root, chat=1, *, expected_destination=None):
    """My human's Reply to the root, read by it: it quotes a passage of an answer of Ouroboros and names a file."""
    from ouroboros.chat_uploads import claim_refs, store_upload

    _path, ref = store_upload(b"regional figures", "regions.txt", data_dir=tmp_path)
    claim_refs([ref], tmp_path)
    quoted = {"chat_id": chat, "direction": "out", "ts": "2026-10-04T06:30:00+00:00", "text": "Which regions?"}
    dialogue_store.append(tmp_path, "chat", quoted)
    excerpt = {"text": "regions", "start_utf16": 6}
    reference = {"address": format_address(row_address(quoted)), "chat_id": chat, "role": "assistant",
                 "author_label": "Ouroboros", "excerpt": excerpt}
    row = {"chat_id": chat, "direction": "in", "ts": "2026-10-04T07:00:00+00:00", "text": REPLIED,
           "client_message_id": "reply-1", "attachments": [ref], "reply_to": reference}
    dialogue_store.append(tmp_path, "chat", row)
    address = format_address(row_address(row))
    captured = {"address": reference["address"], "author": "Ouroboros", "role": "assistant", "excerpt": excerpt,
                "text": quoted["text"]}  # what the door captured of the passage's source before it saved the row
    write_relay(tmp_path, root.task_id, relay_id=f"work-reply:{address}", note="", chat_id=chat, teller_task_id="",
                quotes=[owner_quote(tmp_path, {**row, "_owner_reply_target": captured}, address=address)],
                canonical_root=tmp_path, work_reply=True)
    _drain(root)
    expected = {"went_to": "", "work_reply": True}
    if expected_destination is not None:
        expected["schedule_reply_receipt"] = {"holder": root.task_id, "destination": expected_destination}
    assert held_owner_messages(root)[address]["carried"] == expected
    return row, address, ref


def test_a_direct_reply_reaches_a_helper_born_after_it_as_a_row_of_its_tree_as_one_running_hears_it(tmp_path):
    """The root has read my human's Reply and has not drained again: a helper it schedules now is born holding the Reply
    by value as a row of its tree, as the root's own words are (``ctx``), the standing a helper running when it arrived
    is mailed it under (``reached this work``): its words, source, time, reference, the message it replies to and its
    file, staged for it. No second copy is mailed to it, a helper of its own is born holding it the same way, and
    Safety lists it as their work's. Beside it, a row the source room answered while the root was paused stays context:
    a helper running is mailed it as such, and one born after it is handed nothing of it."""
    from ouroboros.owner_relay import ROUTED_BY_HEAD, owner_row_identity, task_words_text

    root = _root(tmp_path)
    _e, _s, early_payload = _schedule(root)
    early = _child(tmp_path, early_payload)
    row, address, ref = _replied(tmp_path, root)
    event, stored, late_payload = _schedule(root, objective="Check one region")
    late = _child(tmp_path, late_payload)
    assert not _holds(early_payload["metadata"][ow.FIELD], REPLIED), "born before it: the mail brings it"
    for handed in (event["origin_metadata"][ow.FIELD], stored[ow.FIELD], late_payload["metadata"][ow.FIELD]):
        assert [(item["text"], item["carrier"]) for item in handed if item["source"] != ow.REPLY_TARGET] == [
            (ASKED, "ctx"), (LATER, "ctx"), (REPLIED, "ctx")], "the Reply stands as the root's own words do"
    field = late_payload["metadata"][ow.FIELD]
    at = [item["text"] for item in field].index(REPLIED)
    assert (field[at + 1]["source"], field[at + 1]["text"]) == (ow.REPLY_TARGET, "Which regions?"), "its target stays beside it"
    assert field[at]["reply_citation"]["excerpt"] == {"text": "regions", "start_utf16": 6}
    birth = task_words_text(tmp_path, late_payload, stage=True)
    stamp = f"[{row['ts']} · owner · owner_mailbox of task root · chat 1 / reply-1]\n{REPLIED}\n"
    assert birth.count(stamp) == 1 and birth.count(REPLIED) == 1 and birth.count("Which regions?") == 1
    assert "[Ouroboros: the message my human replied to, not my human's words" in birth
    assert "Sender-selected passage of" in birth and '"regions"' in birth, "the passage it selected, with its source"
    assert "regions.txt (" in birth and "not given to this work" not in birth and "read_file(" in birth, "its file, staged"
    _drain(root)  # its next drain: the helper running when the Reply came holds it, the one born after it is not mailed
    assert not [item for item in _mail(late) if address in item["msg_id"]]
    [entry] = [item for item in _mail(early) if address in item["msg_id"]]
    assert (entry["msg_id"], entry["host_carried"]["went_to"]) == (f"relay:carry:{address}:{early.task_id}", "")
    assert not {"context_only", "handled_by_source_room"} & set(entry["host_carried"])
    assert not entry.get("work_reply"), "only the root owes the answer"
    messages, controls = _drain(early, [{"role": "user", "content": early_payload["text"]}])
    assert controls["owner_carried_addressed"] == [address]
    source, quote = (str(item["content"]) for item in messages[1:3])  # the passage's source in its row, then the quote
    assert source.startswith("[Full source from Ouroboros at ") and source.endswith("]\nWhich regions?")
    assert quote.startswith(f"{_carried_line(row, address)}\n{REPLIED}\n")
    seen = {helper.task_id: [(item["carrier"], item["ref"], item["row_sha256"]) for item in ow.work_words(helper)[0]
                             if item["text"] == REPLIED] for helper in (early, late)}
    digest = owner_row_identity(row)["row_sha256"]
    assert seen == {early.task_id: [("held", "chat 1 / reply-1", digest)], late.task_id: [("ctx", "chat 1 / reply-1", digest)]}, \
        "one row of the tree each: mailed to the one, inherited by the other"
    assert all(REPLIED in str(ow.safety_sources(helper)) for helper in (early, late)), "their work's own words"
    _e, _s, grand_payload = _schedule(late, objective="Check one village")
    grand = _child(tmp_path, grand_payload)
    assert [item["carrier"] for item in grand_payload["metadata"][ow.FIELD] if item["text"] == REPLIED] == ["ctx"]
    _drain(late)
    _drain(root)
    assert not [item for item in _mail(grand) if address in item["msg_id"]], "born holding it: mailed nothing"
    # Beside it: a row the source room answered while the root was paused stays context for the whole tree.
    answered = {"chat_id": 1, "direction": "in", "ts": "2026-10-04T06:45:00+00:00", "text": "Said while it was paused",
                "client_message_id": "answered-1"}
    dialogue_store.append(tmp_path, "chat", answered)
    handled = format_address(row_address(answered))
    write_relay(tmp_path, root.task_id, relay_id=f"handled:work-reply:{handled}", note="", chat_id=1, teller_task_id="",
                quotes=[owner_quote(tmp_path, answered, address=handled)], canonical_root=tmp_path,
                host_carried={"went_to": ROUTED_BY_HEAD, "handled_by_source_room": True})
    ordinary, ordinary_address = _late_row(tmp_path)  # control: an ordinary row stays an order
    _drain(root)
    _e, _s, third_payload = _schedule(root, objective="Check a third region")
    assert [(item["text"], item["carrier"]) for item in third_payload["metadata"][ow.FIELD]
            if item["source"] != ow.REPLY_TARGET] == [(ASKED, "ctx"), (LATER, "ctx"), (REPLIED, "ctx"), (LATEST, "ctx")]
    for helper in (early, late):
        [entry] = [item for item in _mail(helper) if ordinary_address in item["msg_id"]]
        assert entry["msg_id"] == f"relay:carry:{ordinary_address}:{helper.task_id}"
        assert entry["host_carried"]["went_to"] == "" and "context_only" not in entry["host_carried"], "addressed, not passive"
        [context] = [item for item in _mail(helper) if handled in item["msg_id"]]
        assert (context["msg_id"], context["host_carried"]) == (f"relay:carry-context:{handled}:{helper.task_id}",
                                                                {"went_to": ROUTED_BY_HEAD, "handled_by_source_room": True})


@pytest.mark.parametrize("room", [False, True], ids=["main", "project-room"])
def test_a_direct_reply_is_one_row_of_the_tree_in_each_first_input_of_a_helper_in_main_and_in_the_room_it_was_said_in(tmp_path, room):
    """The same Reply, said in Main or in the Project room the root works in, stands once in the first words of a helper
    born after it, native or an external session's work order, declared or not, as a row of the root's tree (``held``,
    the standing the ordinary row beside it has) with its words, file and the message it replies to; the room's own
    copy of it never stands beside it as an ordinary room message with no addressee."""
    from ouroboros.context_input_selection import owner_row_standing
    from ouroboros.owner_relay import task_words_text
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.subagent_work_order import compile_external_work_order

    chat = 1
    if room:
        chat = int(create_project(tmp_path, "quotas", name="Quotas")["chat_id"])
        bind_task_to_project(tmp_path, "root", "quotas", chat, origin={"absent": "system"})
    root = _root(tmp_path)
    destination = [str(chat), "quotas"] if room else None  # a Main row alone does not establish the work's place
    row, address, ref = _replied(tmp_path, root, chat, expected_destination=destination)
    _late_row(tmp_path, chat_id=chat)
    _drain(root)
    _e, _s, payload = _schedule(root, input_sources="declared", objective="Take a position")
    assert payload["metadata"][DECLARED_WORDS_FACT] is True
    sources = {}
    birth = task_words_text(tmp_path, payload, stage=True, source_metadata=sources)
    facts = ow.governing_words_for_schedule(root, session=True)
    order = compile_external_work_order({**payload, "metadata": {**payload["metadata"], ow.ROOM_FIELD: facts[ow.ROOM_FIELD]}})
    assert bool(facts[ow.ROOM_FIELD]) is room, "the room's rows are read where the root works in one"
    for text in (birth, order):
        assert text.count(f"· owner_mailbox of task root · chat {chat} / reply-1]\n{REPLIED}\n") == 1
        assert text.count(REPLIED) == 1 and "went to root" not in text
        assert text.count("Which regions?") == 1 and text.count("regions.txt (") == 1 and "room_message" not in text
        assert text.count("Sender-selected passage of") == 1 and '"regions"' in text
        assert text.count(LATEST) == 1 and f"· owner_mailbox of task root · chat {chat} / msg-2]\n{LATEST}" in text
    assert "not given to this work" not in birth and "read_file(" in birth, "its file is given to the helper at its birth"
    standing = {item["ref"]: owner_row_standing(item) for item in sources["rows"]}
    assert (standing[f"chat {chat} / reply-1"], standing[f"chat {chat} / msg-2"]) == ("tree", "tree")


def _old_passive_copies(tmp_path, monkeypatch, root, *members):
    """My human's Reply read by ``root`` while its tree heard it as the code before this change carried it: the root's
    drain carried nothing of it down at once, and each of ``members`` was mailed the passive copy that code wrote (a
    ``carry-context`` entry at the root's name, ``context_only``, the root as teller). Returns ``(row, address, ref)``."""
    from ouroboros import owner_relay

    with monkeypatch.context() as before:
        before.setattr(owner_relay, "carry_to_members", lambda *_a, **_k: None)
        row, address, ref = _replied(tmp_path, root)
    [quote] = [item[2] for item in owner_relay._rows_to_carry(root, tmp_path) if item[1] == address]
    for member in members:
        write_relay(member.drive_root, member.task_id, relay_id=f"carry-context:{address}", note="", quotes=[quote],
                    chat_id=1, teller_task_id="root", canonical_root=tmp_path,
                    host_carried={"went_to": "root", "context_only": True})
    return row, address, ref


def test_a_helper_holding_an_old_passive_copy_of_the_reply_hands_its_helper_that_copy_as_it_holds_it(tmp_path, monkeypatch):
    """A copy written before this change (``passive_carriage`` keeps it): a helper running when my human's Reply came
    holds the passive copy its root's tree mailed it then (the host's ``from`` and ``went_to`` name the root); the
    helper it schedules now is born holding that row by value as it holds it (``went to root``, its words, source,
    time, citation, the message it replies to, files named and never copied), at its first input as at its actual
    birth, and is mailed nothing for it by the root's next drain, its birth row counting as held. The ordinary words
    stay orders."""
    from ouroboros.owner_relay import task_words_text

    root = _root(tmp_path)
    _e, _s, early_payload = _schedule(root)
    early = _child(tmp_path, early_payload)
    row, address, ref = _old_passive_copies(tmp_path, monkeypatch, root, early)
    _drain(early, [{"role": "user", "content": early_payload["text"]}])
    carried = held_owner_messages(early)[address]["carried"]
    assert (carried["went_to"], carried["from"], carried["context_only"]) == ("root", "root", True), "the old passive copy"
    _e, _s, from_early = _schedule(early, objective="Check one village")
    handed = from_early["metadata"][ow.FIELD]
    assert [(item["text"], item["carrier"]) for item in handed if item["source"] != ow.REPLY_TARGET] == [
        (ASKED, "ctx"), (LATER, "ctx"), (REPLIED, "went to root")], "the ordinary words are untouched"
    [reply] = [item for item in handed if item["text"] == REPLIED]
    [target] = [item for item in handed if item["source"] == ow.REPLY_TARGET]
    assert (reply["source"], reply["ts"], reply["ref"], reply["task_id"]) == ("owner_mailbox", row["ts"], "chat 1 / reply-1", "root")
    assert reply["reply_citation"]["excerpt"] == {"text": "regions", "start_utf16": 6} and target["text"] == "Which regions?"
    assert reply["attachments"][0]["sha256"] == ref["sha256"] and reply["attachments"][0]["staged"].startswith("not given to this work")
    birth = task_words_text(tmp_path, from_early, stage=True)
    stamp = f"[{row['ts']} · owner · owner_mailbox of task root · went to root · chat 1 / reply-1]\n{REPLIED}\n"
    assert birth.count(stamp) == 1 and birth.count(REPLIED) == 1 and birth.count("Which regions?") == 1
    assert "Sender-selected passage of" in birth and "regions.txt (" in birth and "read_file(" not in birth
    kid = _child(tmp_path, from_early)
    assert not _mail(kid) and REPLIED not in str(ow.safety_sources(kid)), "no wake, no permission"
    _drain(root)  # the root's next drain mails the Reply to the helper again (see the next test), not to the kid
    assert not _mail(kid)
    messages, controls = _drain(kid, [{"role": "user", "content": from_early["text"]}])
    assert len(messages) == 1 and "owner_carried_addressed" not in controls


def test_a_helper_that_heard_the_reply_from_its_own_tree_hands_its_helper_the_row_as_a_late_born_one_gets_it(tmp_path):
    """The root has read my human's Reply and drained: a helper running when it came holds the copy its root's tree
    mailed it as a row that reached its work (``went_to`` empty, the root its teller); the helper it schedules now is born
    holding that row by value as a late-born helper's helper is, a row of the tree (``held`` as mailed to its parent,
    ``ctx`` as inherited from the root: never ``went to``), with the same words, source, time, citation, the message it
    replies to and its file, staged, at its first input as at its actual birth; Safety lists it as their work's, and the
    root's next drain mails it nothing more."""
    from ouroboros.owner_relay import task_words_text
    from ouroboros.safety_evidence import call_sources, locate_safety_quote

    root = _root(tmp_path)
    _e, _s, early_payload = _schedule(root)
    early = _child(tmp_path, early_payload)
    row, address, ref = _replied(tmp_path, root)
    _e, _s, late_payload = _schedule(root, objective="Check one region")
    late = _child(tmp_path, late_payload)
    _drain(early, [{"role": "user", "content": early_payload["text"]}])
    carried = held_owner_messages(early)[address]["carried"]
    assert (carried["went_to"], carried["from"], "context_only" in carried) == ("", "root", False), "a row of its tree"
    _e, _s, from_early = _schedule(early, objective="Check one village")
    _e, _s, from_late = _schedule(late, objective="Check one lake")
    handed = from_early["metadata"][ow.FIELD]

    def read(rows):  # which carrier supplied a row and through whose mail: no standing of it
        return [{key: value for key, value in item.items() if key not in ("carrier", "task_id")} for item in rows]

    assert read(handed) == read(from_late["metadata"][ow.FIELD]), "by value, the same row as a late-born helper's helper's"
    assert [item.get("mail_kind") for helper in (from_early, from_late) for item in helper["metadata"][ow.FIELD]
            if item["text"] == REPLIED] == ["owner_text", "owner_text"]
    assert [(item["text"], item["carrier"]) for helper in (from_early, from_late) for item in helper["metadata"][ow.FIELD]
            if item["text"] == REPLIED] == [(REPLIED, "held"), (REPLIED, "ctx")], "a row of the tree, never went to"
    [reply] = [item for item in handed if item["text"] == REPLIED]
    assert (reply["source"], reply["ts"], reply["ref"]) == ("owner_mailbox", row["ts"], "chat 1 / reply-1")
    assert reply["reply_citation"]["excerpt"] == {"text": "regions", "start_utf16": 6}
    assert reply["attachments"][0]["sha256"] == ref["sha256"] and "staged" not in reply["attachments"][0]
    birth = task_words_text(tmp_path, from_early, stage=True)
    stamp = f"[{row['ts']} · owner · owner_mailbox of task {early.task_id} · chat 1 / reply-1]\n{REPLIED}\n"
    assert birth.count(stamp) == 1 and birth.count(REPLIED) == 1 and birth.count("Which regions?") == 1
    assert "Sender-selected passage of" in birth and "regions.txt (" in birth and "read_file(" in birth
    late_birth = task_words_text(tmp_path, from_late, stage=True)
    assert late_birth.count(f"[{row['ts']} · owner · owner_mailbox of task root · chat 1 / reply-1]\n{REPLIED}\n") == 1
    assert "went to" not in birth and "went to" not in late_birth and "read_file(" in late_birth
    kid = _child(tmp_path, from_early)
    assert not _mail(kid) and REPLIED in str(ow.safety_sources(kid)), "born holding it, as its work's own words"
    for member, reference in ((early, address), (kid, reply["ref"])):
        shown = call_sources(ow.safety_sources(member), member.task_metadata, [])
        bundle = {"occasion": {"retained_host_sources": True, "sources": shown}}
        [view] = [item for item in shown if item.get("content") == REPLIED]
        assert view["carried"] is True and "row_sha256" not in view
        [(private, ids)] = [(item, ids) for item, ids in ow.safety_owner_ids(member, with_rows=True)
                           if item.get("content") == REPLIED]
        digest = row_address(row)["row_sha256"]
        assert "carried" not in private and private["row_sha256"] == digest and ids == {f"row-sha256:{digest}"}
        assert locate_safety_quote(REPLIED, bundle) == {"kind": "owner", "address": reference}
    _drain(root)
    assert not _mail(kid), "born holding the row: nothing more is mailed"


def test_a_tree_running_across_the_update_at_its_roots_first_drain_after_it(tmp_path, monkeypatch):
    """In-flight trees at the update, pinned as observed. The code before this change carried my human's Reply down the
    root's tree as passive context (``carry-context``, ``went to root``, ``context_only``) and handed it so to a helper
    born after it. At the root's first drain after the change: (i) a helper holding only that old mail is mailed the
    Reply once more as a row that reached its work (``carry``) and woken, whether it read the old copy or not; its next
    drain shows it the words again under ``reached this work`` (one that had not read the old copy reads that first,
    as context, in the same drain), and the row it holds now stands addressed; (ii) a helper born holding the old
    context row by value is mailed nothing and keeps it as context, its birth row's identity counting as held; (iii)
    a child that a helper still holding an old copy schedules after the change is born holding the row as that context
    (``passive_carriage``) and is mailed nothing either."""
    from ouroboros.model_sleep import wake_reason
    from ouroboros.owner_mailbox import in_context_row
    from ouroboros.owner_relay import owner_row_identity
    from ouroboros.tools import control_scheduling

    root = _root(tmp_path)
    _e, _s, read_payload = _schedule(root, objective="Read the old copy")
    _e, _s, unread_payload = _schedule(root, objective="Leave the old copy unread")
    read_one, unread_one = _child(tmp_path, read_payload), _child(tmp_path, unread_payload)
    row, address, _ref = _old_passive_copies(tmp_path, monkeypatch, root, read_one, unread_one)
    read_messages, _controls = _drain(read_one, [{"role": "user", "content": read_payload["text"]}])
    assert held_owner_messages(read_one)[address]["carried"]["context_only"] is True
    # (ii) born before the update from the root, holding the context row the schedule of that code handed
    digest = owner_row_identity(row)["row_sha256"]
    tree, data_root, _accounts = ow._tree_words(root, also={address})
    old_field = [in_context_row(item, "root", address, root._held_owner_messages, data_root)
                 if item.get("row_sha256") == digest else item for item in tree]
    with monkeypatch.context() as before:
        before.setattr(control_scheduling, "governing_words_for_schedule", lambda _ctx, session=False: {ow.FIELD: old_field})
        _e, _s, born_payload = _schedule(root, objective="Born holding the old context row")
    born = _child(tmp_path, born_payload)
    # (iii) after the update, scheduled by the helper still holding its old copy
    _e, _s, kid_payload = _schedule(read_one, objective="Scheduled after the update")
    kid = _child(tmp_path, kid_payload)
    for member in (read_one, unread_one, born, kid):
        member.task_attempt = 1
    assert not wake_reason(unread_one, {"senders": ["someone-else"]}), "the old passive copy woke no one"
    for payload in (born_payload, kid_payload):
        [handed] = [item for item in payload["metadata"][ow.FIELD] if item["text"] == REPLIED]
        assert (handed["carrier"], handed["task_id"]) == ("went to root", "root")
    _drain(root)  # the root's first drain after the update
    for helper in (read_one, unread_one):
        assert [entry["msg_id"] for entry in _mail(helper)] == [
            f"relay:carry-context:{address}:{helper.task_id}", f"relay:carry:{address}:{helper.task_id}"]
        assert wake_reason(helper, {"senders": ["someone-else"]}) == "control:relay_entry"
    for member in (born, kid):
        assert not _mail(member) and not wake_reason(member, {"senders": ["someone-else"]})
        [kept] = [item for item in ow.work_words(member)[0] if item["text"] == REPLIED]
        assert kept["carrier"] == "went to root" and REPLIED not in str(ow.safety_sources(member))
    _drain(root)
    assert not _mail(born) and not _mail(kid) and len(_mail(read_one)) == 2, "a later drain changes nothing"
    shown = len(read_messages)
    _messages, controls = _drain(read_one, read_messages)
    assert controls["owner_carried_addressed"] == [address]
    source, quote = (str(item["content"]) for item in read_messages[shown:shown + 2])
    assert source.endswith("]\nWhich regions?") and quote.startswith(f"{_carried_line(row, address)}\n{REPLIED}\n")
    unread_messages, controls = _drain(unread_one, [{"role": "user", "content": unread_payload["text"]}])
    assert controls["owner_carried_addressed"] == [address]
    said = "\n".join(str(item["content"]) for item in unread_messages[1:])
    assert said.count(REPLIED) == 2 and said.index(_carried_line(row, address, "went to root")) < said.index(
        _carried_line(row, address)), "the old copy first, as context, then the Reply as a row that reached its work"
    for helper in (read_one, unread_one):
        carried = held_owner_messages(helper)[address]["carried"]
        assert carried["went_to"] == "" and "context_only" not in carried
        assert REPLIED in str(ow.safety_sources(helper))


def test_another_roots_observer_of_the_reply_hands_its_helper_nothing_of_it(tmp_path):
    """A different root that was told of the Reply as context (``work_reply.carry_reply_context``) holds it with the
    answering work's name and no teller of its own tree: the helper it schedules is born without it, by value and at
    its birth."""
    from ouroboros.owner_relay import task_words_text

    root = _root(tmp_path)
    _row, address, _ref = _replied(tmp_path, root)
    [mailed] = [item for item in _mail(root) if address in item["msg_id"]]
    quote = owner_quote(tmp_path, mailed["owner_rows"][0], address=address)
    watcher = _root(tmp_path, metadata={"root_task_id": "other-root"}, owner_said=False)
    watcher.task_id = "other-root"
    write_relay(tmp_path, "other-root", relay_id=f"context:{address}", note="", quotes=[quote], chat_id=1, teller_task_id="",
                canonical_root=tmp_path, host_carried={"went_to": "root", "context_only": True})
    _drain(watcher)
    seen = held_owner_messages(watcher)[address]["carried"]
    assert (seen["went_to"], seen["from"], seen["context_only"]) == ("root", "", True), "it holds the row as context"
    _e, _s, payload = _schedule(watcher, objective="Watch")
    assert ow.FIELD not in payload["metadata"] and REPLIED not in str(payload["metadata"])
    assert REPLIED not in task_words_text(tmp_path, payload, stage=True)


def _carried_mail(tmp_path, task_id, row, address, *, went_to="", **passive):
    return write_relay(tmp_path, task_id, relay_id=f"{'carry-context' if went_to else 'carry'}:{address}", note="",
                       quotes=[owner_quote(tmp_path, row, address=address)], chat_id=1, teller_task_id="root",
                       canonical_root=tmp_path, host_carried={"went_to": went_to, **passive})


@pytest.mark.parametrize("standing", ["addressed", "one_read_failed", "no_read_works", "one_look_failed", "no_look_works",
                                      "reply", "context", "answered"])
def test_a_closing_helper_holds_its_final_once_for_an_addressed_row_and_not_for_a_context_row(tmp_path, monkeypatch, standing):
    """The delivery close reads a carried row: addressed, the final is held once and one round reads it, with the
    corpus, its hash and the seal untouched; so it is for my human's Reply to the helper's work, which the work's own
    drain mails to its tree as any row that reached it. Context (a row that went to another work, or one the source
    room answered), nothing holds. A sealed close leaves the row unread mail. A read of the mailbox that fails is tried
    again before the answer leaves, and so is a look at whose accounts are my human's in the place where they said it;
    where none works, the answer goes with that said and the row stays unread mail."""
    import threading
    from ouroboros import owner_mailbox, places
    from ouroboros.loop_messages import owner_source_sha256
    from ouroboros.owner_relay import ROUTED_BY_HEAD
    from ouroboros.task_results import write_task_result
    from tests.test_completion_hold_observation import holds, runner, sha
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    turn = runner(tmp_path, monkeypatch, task_id="helper")
    turn.registry._ctx.is_direct_chat = False
    turn.registry._ctx.task_metadata = {"delegation_role": "subagent", "root_task_id": "root", "parent_task_id": "root"}
    turn.registry._ctx.owner_message_admission_lock = threading.Lock()
    turn.registry._ctx.owner_message_admission_agent = SimpleNamespace(_busy=True, _current_task_id="helper",
                                                                        _accepting_owner_messages=True)
    if standing == "reply":  # my human's Reply on the root's card, delivered to the root, whose drain mails its tree
        row = {"chat_id": 1, "direction": "in", "source": "web", "ts": "2026-10-04T06:10:00+00:00", "text": REPLIED,
               "client_message_id": "reply-2", "reply_to": {"address": "task:root", "work_task_id": "root"}}
        dialogue_store.append(tmp_path, "chat", row)
        address = format_address(row_address(row))
        write_task_result(tmp_path, "helper", "running", chat_id=1, delegation_role="subagent", parent_task_id="root",
                          root_task_id="root")
        write_relay(tmp_path, "root", relay_id=f"work-reply:{address}", note="", chat_id=1, teller_task_id="",
                    quotes=[owner_quote(tmp_path, row, address=address)], canonical_root=tmp_path, work_reply=True)
    elif "look" in standing:
        row = {"chat_id": 2 ** 41 + 7, "direction": "in", "source": "presence:chat", "ts": "2026-10-04T06:00:00+00:00",
               "text": LATEST, "client_message_id": "event-1", "place_id": "team", "presence_provenance": {"place_id": "team"},
               "transport": {"provider": "chat", "account_id": "bot", "conversation_id": "team", "actor": {"platform_actor_id": "11"}}}
        address = format_address(row_address(row))
    else:
        row, address = _late_row(tmp_path)
    fact = {"context": {"went_to": "sibling"},
            "answered": {"went_to": ROUTED_BY_HEAD, "handled_by_source_room": True}}.get(standing, {})
    hashes, reads, read_mail = [], [], owner_mailbox._mail_text

    def unreadable(path):
        if path.name == "helper.jsonl" and (reads.append(path) or standing == "no_read_works" or len(reads) == 1):
            raise OSError("the disk is busy")
        return read_mail(path)

    def accounts(root):
        if reads.append(root) or standing == "no_look_works" or len(reads) == 1:
            raise places.PlaceError("places_unreadable")
        return places.OwnerAccounts({"team": (places.OwnerAccount("11", account_id="bot"),)})

    def first():
        hashes.append(owner_source_sha256(turn.registry._ctx))
        if standing == "reply":  # the real producer: the root reads its Reply and carries it (``member_carriage``)
            _drain(_root(tmp_path))
        else:
            _carried_mail(tmp_path, "helper", row, address, **fact)
        if "read" in standing:
            monkeypatch.setattr(owner_mailbox, "_mail_text", unreadable)
        if "look" in standing:
            monkeypatch.setattr(places, "place_owner_accounts", accounts)
        return {"role": "assistant", "content": "Initial draft"}

    text, usage, _trace = turn.run([first, {"role": "assistant", "content": "Draft after reading"}])
    monkeypatch.setattr(owner_mailbox, "_mail_text", read_mail)
    assert owner_source_sha256(turn.registry._ctx) == hashes[0]  # the acknowledgement hash never moved
    assert ("mailbox could not be read" in str(usage.get("terminal_host_notice"))) is standing.startswith("no_")
    if standing.startswith("no_"):
        assert text == "Initial draft" and len(turn.calls) == 1 and len(reads) > 1
        assert [entry["kind"] for entry in drain_owner_entries(tmp_path, "helper")] == ["relay_entry"]  # still unread mail
        return
    if standing in ("addressed", "one_read_failed", "one_look_failed", "reply"):
        assert text == "Draft after reading" and len(turn.calls) == 2
        [row_held] = holds(tmp_path)
        assert (row_held["reason"], row_held["subreason"], row_held["answer_sha256"]) == (
            "owner_followup", "owner_carried", sha("Initial draft"))
        line = _carried_line(row, address) if "look" not in standing else f"handle {address}]\n{LATEST}"
        assert any(line in str(m.get("content")) for m in turn.calls[1])
        assert "The answer was not sent." in str(turn.calls[1])
    else:
        assert text == "Initial draft" and len(turn.calls) == 1 and not holds(tmp_path)
    assert not drain_owner_entries(tmp_path, "helper")  # read: the entry is acknowledged either way
    # A sealed close leaves an addressed row as unread mail: not shown, not acknowledged, read by the next drain.
    sealed = _child(tmp_path, {"id": "sealed", "depth": 1, "drive_root": str(tmp_path), "text": "Assignment",
                               "metadata": {"delegation_role": "subagent", "root_task_id": "root"}, "task_contract": {}})
    _carried_mail(tmp_path, "sealed", row, address)
    sealed._task_acceptance_sealed_fence_token = "sealed"
    messages, controls = _drain(sealed)
    assert messages == [] and "owner_carried_addressed" not in controls
    assert [entry["msg_id"] for entry in drain_owner_entries(tmp_path, "sealed")] == [f"relay:carry:{address}:sealed"]
    sealed._task_acceptance_sealed_fence_token = None
    messages, controls = _drain(sealed)
    assert controls["owner_carried_addressed"] == [address] and len(messages) == 1
    assert not drain_owner_entries(tmp_path, "sealed")


@pytest.mark.parametrize("rail", ["one_turn", "one_turn_asking_for_a_tool", "two_turns", "provider_outcome_unknown"])
def test_the_forced_rail_never_replaces_a_helpers_final_with_the_fallback_for_a_carried_row(tmp_path, monkeypatch, rail):
    """A carried row read after the forced call is no directive: a one-turn rail keeps the forced final, a two-turn
    rail asks once more with the row in view, and a two-turn rail whose forced call left the provider outcome
    unknown keeps its draft, as one does whose call still asked for a tool; none buys the resume or the no-resend
    fallback, and the corpus does not grow. No program reads a number out of an answer that has not read the row."""
    from ouroboros.outcomes import selected_final_answer
    from tests.test_delivery_forced_finalization import _forced_test_context
    incoming = queue.Queue()
    loop, registry, ctx, _trace = _forced_test_context(tmp_path, incoming=incoming)
    registry._ctx.task_metadata["delegation_role"] = "subagent"
    row, address = _late_row(tmp_path)
    calls = 0

    def forced_model(_llm, messages, *_args, **_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            _carried_mail(tmp_path, "parent1", row, address)
            if rail == "provider_outcome_unknown":
                ctx.accumulated_usage["_last_llm_error_kind"] = "provider_outcome_unknown"
        else:
            assert any(_carried_line(row, address) in str(m.get("content")) for m in messages)
            assert "[FORCED_OWNER_REFRESH]" in str(messages[-1]["content"])
        asks = {"tool_calls": [{"id": "more", "type": "function", "function": {"name": "chat_history", "arguments": "{}"}}]}
        return {"role": "assistant", "content": f"forced draft {calls}\nFINAL ANSWER: 100",
                **(asks if rail == "one_turn_asking_for_a_tool" else {})}, 0.0

    monkeypatch.setattr(loop, "call_llm_with_retry", forced_model)
    from ouroboros.loop_messages import owner_source_sha256
    corpus = owner_source_sha256(registry._ctx)
    text, usage, returned_trace = loop._forced_final_answer(
        ctx, prompt="finalize", fallback_text="fallback", reason_code="round_limit",
        single_semantic_turn=rail.startswith("one_turn"))
    read = rail == "two_turns"  # a reply that is the last one goes without the row, and says so to whoever gets it
    assert ("it has not read them" in str(usage.get("terminal_host_notice"))) is not read
    assert returned_trace["delivery_candidate"]["owner_source_current"] is read
    assert calls == (2 if rail == "two_turns" else 1) and text == f"forced draft {calls}\nFINAL ANSWER: 100"
    assert selected_final_answer(text, returned_trace) == ("100" if read else "")
    assert "Resume the task" not in text and "blind resend" not in text
    assert returned_trace["forced_finalization"].get("source") not in {"late_owner_directive_requires_resume",
                                                                        "provider_outcome_unknown_no_resend"}
    assert owner_source_sha256(registry._ctx) == corpus and not getattr(registry._ctx, "_owner_directives", None)
    assert held_owner_messages(registry._ctx)[address]["carried"]["went_to"] == ""


def test_a_consciousness_root_carries_the_raw_marker_and_no_words(tmp_path):
    ctx = _root(tmp_path, metadata={"initiator": "consciousness", "usage_category": "consciousness_task"},
                owner_said=False)
    _initialize_owner_directives(ctx, [{"role": "user", "content": "A wake decided to look at the logs"}])
    event, stored, payload = _schedule(ctx)
    assert event["origin_metadata"][ow.ABSENT_FIELD] == "initiator=consciousness"
    assert ow.FIELD not in event["origin_metadata"] and ow.FIELD not in stored
    assert payload["metadata"][ow.ABSENT_FIELD] == "initiator=consciousness"
    assert payload["metadata"]["initiator"] == "consciousness"  # the consciousness origin still rides along
    assert ow.ABSENT_FIELD not in _schedule(_root(tmp_path))[2]["metadata"]


def test_a_swarm_roots_words_stay_exact_with_ignored_legacy_metadata(tmp_path, monkeypatch):
    """The root and child receive the door's exact text, without the retired host initiative."""
    from ouroboros.context import build_user_content
    from ouroboros.review_evidence_sections import _owner_content_projection

    door = {"origin_message_ref": dict(ORIGIN_REF), "origin_message_text": ASKED,
            "subagents_mode": "swarm", "force_plan": True, "force_plan_source": "swarm"}
    turn = build_user_content({"text": ASKED, "metadata": door})
    assert _owner_content_projection(turn) == ASKED
    swarm = _root(tmp_path, metadata=door, owner_said=False)
    _initialize_owner_directives(swarm, [{"role": "user", "content": turn}])
    _event, stored, payload = _schedule(swarm)
    assert _texts(payload["metadata"][ow.FIELD]) == [ASKED] and _texts(stored[ow.FIELD]) == [ASKED]
    assert payload["metadata"][ow.FIELD][0]["ref"] == "chat 1 / msg-1"  # still the door's stamp
    assert "[SWARM_INITIATIVE]" not in ow.owner_words_text(swarm)
    assert not _holds(swarm._owner_directives, "[SWARM_INITIATIVE]")
    # The other side: a door that kept no text leaves the corpus row's own projection.
    bare = _root(tmp_path, metadata={key: value for key, value in door.items() if key != "origin_message_text"},
                 owner_said=False)
    _initialize_owner_directives(bare, [{"role": "user", "content": turn}])
    assert _texts(ow.directive_owner_rows(bare)) == [_owner_content_projection(turn)]


def test_the_child_corpus_stays_its_assignment_and_no_owner_door(tmp_path):
    root = _root(tmp_path)
    _event, _stored, payload = _schedule(root)
    child = _child(tmp_path, payload)
    assert [row["source"] for row in child._owner_directives] == ["initial_text"]
    assert not _holds(child._owner_directives, ASKED) and _holds(child._owner_directives, "Collect the Q3 figures")
    assert run_origin({"metadata": child.task_metadata})["owner_ingress"] is False
    assert run_origin({"metadata": root.task_metadata})["owner_ingress"] is True
    assert not _holds(_effective_delivery_criteria(child), ASKED)
    assert not _holds(_effective_delivery_criteria(child), LATER)
    assert _holds(_effective_delivery_criteria(root), ASKED) and _holds(_effective_delivery_criteria(root), LATER)
    # The words a reviewer or a session of this run sees: the child's inherited, the root's own corpus.
    assert ASKED in ow.owner_words_text(child) and LATER in ow.owner_words_text(child)
    assert "Collect the Q3 figures" not in ow.owner_words_text(child)
    session = ow.owner_words_text(root, audience="session")
    assert ASKED in ow.owner_words_text(root) and session.startswith(ow._HEADINGS["session"] + "\n" + ow._FRAMES["session"])
    assert "of task root ·" in session and "from task root" not in session  # the stamp names the task, the frame no longer


def test_the_parent_reads_the_childs_words_from_the_childs_record(tmp_path):
    from ouroboros.subagent_work_order import _source_task_from_context
    from ouroboros.task_results import write_task_result

    root = _root(tmp_path)
    _event, stored, _payload = _schedule(root)
    seen = _source_task_from_context(root, stored["task_id"])
    assert seen[ow.FIELD] == stored[ow.FIELD]  # the parent's own metadata carries no field
    root.task_metadata[ow.FIELD] = [{"text": "The parent's own inherited words", "source": "initial_user"}]
    assert _source_task_from_context(root, stored["task_id"])[ow.FIELD] == stored[ow.FIELD]
    write_task_result(tmp_path, "nofield", "requested", description="a child scheduled before the field")
    assert ow.FIELD not in _source_task_from_context(_root(tmp_path), "nofield")


def test_schedule_task_stays_within_the_function_ceiling():
    tree = ast.parse((REPO / "ouroboros" / "tools" / "control_scheduling.py").read_text(encoding="utf-8"))
    node = next(item for item in ast.walk(tree) if isinstance(item, ast.FunctionDef) and item.name == "_schedule_task")
    assert node.end_lineno - node.lineno + 1 <= 300

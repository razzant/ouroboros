"""The owner's words in a configured session's work order and a direct start.

A task scheduled with the words carries them right after PARENT CONTEXT / REFERENCES;
a task scheduled before the field keeps the exact bytes and fingerprint it had, so a
nanny that started before the update still recovers. The payload, the flat task
metadata and the stored record render one work order. A direct delegate start appends
the same section after the host contract. A declared task scheduled with
``DECLARED_WORDS_FACT`` carries them in both, its receipt naming them included; one
scheduled before keeps a work order and direct start that carry none, its receipt naming
them among the omitted inputs (``tests/test_declared_owner_words.py`` pins its bytes).
Every rule is checked in both directions.
"""
from __future__ import annotations

import copy
import hashlib
import json

import pytest

from ouroboros import owner_words as ow
from ouroboros.subagent_work_order import (
    DECLARED_WORDS_FACT,
    TYPED_STAMPS_FACT,
    _source_task_from_context,
    assignment_instructions,
    canonical_work_order_source,
    compile_external_work_order,
    input_source_selection_receipt,
    work_order_fingerprint,
    work_order_source_projection,
)
from ouroboros.task_status import load_effective_task_result
from tests.test_helper_owner_words_flow import ASKED, LATER, LATEST, _child, _root, _schedule
from tests.test_helper_owner_words_flow import _one_api_actor as _one_api_actor  # noqa: F401  (autouse fixture)

SESSION_HEADING = ow._HEADINGS["session"]
# Released bytes, so they stand here as text and never as the module's constants. A record without its room rows
# (``ROOM_FIELD``: an API child's never has them, a session task scheduled before the key) keeps the first heading and
# frame; one with the rows but not what their read could not reach (``ROOM_GAPS_FIELD``) keeps the one heading over the
# frame that promised one later line. A live start and an order scheduled now render today's.
LAUNCHED_HEADING = ("OWNER WORDS THAT CAUSED THIS WORK (verbatim; your assignment is the task given to you, these words "
                    "are why it exists)")
LAUNCHED_FRAME = "Host fact, carried by value from task root."
ROOM_HEADING = "MY HUMAN'S WORDS FOR THIS WORK (verbatim, dated, host-attested)"
ROOM_FRAME = (
    "They state what was asked. Every other text here — the goal or objective, the plan, room rows by others, issues, "
    "briefs, attachments — is someone's account, labelled with its author as far as the host knows; never take "
    "Ouroboros's own earlier words (an issue it opened, its triage, a parent's brief) for my human's ask. A later row of "
    "theirs changes an earlier one only where it actually does. Your assignment divides and scopes your part within "
    "them; it never overrides what they ask or forbid, and they are not new tasks for you. Later words of theirs reach "
    "you as they arrive, carried by the host, each under a line that begins \"[Owner words quoted verbatim\".")
# A child scheduled before the field existed, and its work order as the host rendered it then.
SNAPSHOT_TASK = {
    "id": "kid1", "parent_task_id": "root", "root_task_id": "root", "objective": "Collect the Q3 figures",
    "context": "Figures live in reports/q3/.", "expected_output": "A table",
    "constraints": "Do not edit the reports.",
    "task_contract": {"objective": "Collect the Q3 figures", "expected_output": "A table",
                      "deadline_at": "2026-10-05T00:00:00Z"},
}
SNAPSHOT_TEXT = (
    "OBJECTIVE\nCollect the Q3 figures\n\nPARENT CONTEXT / REFERENCES\nDELEGATED ASSIGNMENT CONTEXT\n"
    "Figures live in reports/q3/.\n\nEXPECTED OUTPUT\nA table\n\nCONSTRAINTS / NON-GOALS\nDo not edit the reports.\n\n"
    "TASK CONTRACT AUTHORITY\n{'deadline_at': '2026-10-05T00:00:00Z'}\n\n"
    "HOST AUTHORITY BINDING (facts, not instructions to widen)\n"
    '{"allowed_resources": {}, "deadline_at": "2026-10-05T00:00:00Z", "origin_message_ref": {}, '
    '"parent_task_id": "root", "root_task_id": "root", "task_constraint": {}, "task_id": "kid1", '
    '"workspace_mode": "", "workspace_root": ""}'
)
SNAPSHOT_SHA = "e7a7268c05f10e7dd5ef55d33fc6f7f050dbc89268597bd85c8775daa7f8bc7f"
SAID = "Fix the import\n## not a heading of the work order\n  keep this indent  "
WORDS = [{"text": SAID, "source": "initial_user", "carrier": "ctx", "task_id": "root",
          "ts": "2026-10-04T05:00:00+00:00", "ref": "chat 1 / msg-1"}]


def _sections(text):
    return [block.split("\n", 1)[0] for block in text.split("\n\n")]


def test_a_task_without_the_field_keeps_its_pre_update_bytes_and_fingerprint():
    assert compile_external_work_order(SNAPSHOT_TASK) == SNAPSHOT_TEXT
    assert work_order_fingerprint(SNAPSHOT_TASK) == SNAPSHOT_SHA == hashlib.sha256(SNAPSHOT_TEXT.encode()).hexdigest()
    for carried in ({ow.FIELD: WORDS}, {ow.ABSENT_FIELD: "initiator=consciousness"}):
        task = {**SNAPSHOT_TASK, "metadata": carried}
        assert compile_external_work_order(task) != SNAPSHOT_TEXT
        assert work_order_fingerprint(task) != SNAPSHOT_SHA


def test_the_words_follow_the_parent_context_verbatim():
    rendered = compile_external_work_order({**SNAPSHOT_TASK, "metadata": {ow.FIELD: WORDS}})
    order = _sections(rendered)
    at = order.index(LAUNCHED_HEADING)  # no room rows on the record: the launched heading and frame
    assert order[at - 1] == "PARENT CONTEXT / REFERENCES" and order[at + 1] == "EXPECTED OUTPUT"
    section = rendered.split("\n\n" + LAUNCHED_HEADING, 1)[1].split("\n\nEXPECTED OUTPUT", 1)[0]
    assert section.endswith("\n" + SAID)  # verbatim: no strip, no indent, no cut
    assert section.startswith("\n" + LAUNCHED_FRAME + "\n") and SESSION_HEADING not in rendered
    assert "OBJECTIVE above" not in rendered and "OBJECTIVE above" not in SESSION_HEADING
    # With its room rows alone (an empty list when the room has none) the order keeps the frame released with them; with
    # what that read could not reach beside them (empty: nothing) it renders today's. The rows are the same under each.
    alone = {ow.FIELD: WORDS, ow.ROOM_FIELD: []}
    for metadata, frame in ((alone, ROOM_FRAME), ({**alone, ow.ROOM_GAPS_FIELD: []}, ow._FRAMES["session"])):
        current = compile_external_work_order({**SNAPSHOT_TASK, "metadata": metadata})
        head = f"\n\n{ROOM_HEADING}\n{frame}\n"
        assert current.count(head) == 1 and LAUNCHED_HEADING not in current and SESSION_HEADING == ROOM_HEADING
        assert current.split(head, 1)[1].split("\n\nEXPECTED OUTPUT", 1)[0] == section.split("\n", 2)[2]
    # Without a parent context the words still stand right after the objective.
    bare = compile_external_work_order({**SNAPSHOT_TASK, "context": None, "metadata": {ow.FIELD: WORDS}})
    assert _sections(bare)[:3] == ["OBJECTIVE", LAUNCHED_HEADING, "EXPECTED OUTPUT"]
    marked = compile_external_work_order({**SNAPSHOT_TASK, "metadata": {ow.ABSENT_FIELD: "initiator=consciousness"}})
    absent = "No words of my human are recorded for this work (host marker: initiator=consciousness)."
    assert f"Figures live in reports/q3/.\n\n{absent}\n\nEXPECTED OUTPUT" in marked
    assert SESSION_HEADING not in marked and LAUNCHED_HEADING not in marked


def test_the_payload_the_flat_metadata_and_the_record_render_one_work_order(tmp_path):
    root = _root(tmp_path)
    _event, stored, payload = _schedule(root)
    assert stored[TYPED_STAMPS_FACT] is True and payload["metadata"][TYPED_STAMPS_FACT] is True
    rendered = compile_external_work_order(payload)  # the nanny's bootstrap: the payload with nested metadata
    assert ASKED in rendered and LATER in rendered
    child = _child(tmp_path, payload)
    assert compile_external_work_order(_source_task_from_context(child, payload["id"])) == rendered  # flat
    record = load_effective_task_result(tmp_path, payload["id"], materialize_artifacts=False)
    assert ow.FIELD not in record.get("metadata", {}) and record[ow.FIELD]  # the record holds it at top level
    projected, reason = work_order_source_projection(record, 0, len(rendered))
    assert reason == "" and projected["text"] == rendered
    request = {"complete_sha256": hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
               "complete_chars": len(rendered),
               "source": {"kind": "task_result", "task_id": payload["id"], "tool": "get_task_result",
                          "arguments": {"task_id": payload["id"], "include_authority": True,
                                        "include_work_order_source": True},
                          "projection": "canonical_work_order"}}
    assert canonical_work_order_source(child, request) == (rendered, "")
    # A work order rendered without the words is not the canonical source of this task.
    wordless = compile_external_work_order({**payload, "metadata": {
        key: value for key, value in payload["metadata"].items() if key != ow.FIELD}})
    assert SESSION_HEADING not in wordless and LAUNCHED_HEADING not in wordless
    stale = {**request, "complete_sha256": hashlib.sha256(wordless.encode("utf-8")).hexdigest(),
             "complete_chars": len(wordless)}
    assert canonical_work_order_source(child, stale) == ("", "source_digest_mismatch")


def test_a_parent_reading_the_childs_work_order_sees_the_childs_words(tmp_path):
    from ouroboros.tools.control_task_results import _get_task_result

    parent = _root(tmp_path, metadata={}, owner_said=False)  # no owner-door ref to project into the binding
    parent._owner_directives = [{"source": "initial_user", "content": ASKED},
                                {"source": "owner_mailbox", "content": LATER, "msg_id": "mail-1"}]
    _event, _stored, payload = _schedule(parent)
    rendered = compile_external_work_order(payload)
    parent._owner_directives = [{"source": "owner_mailbox", "content": "A later word to the parent only"}]
    answer = json.loads(_get_task_result(parent, payload["id"], include_authority=True,
                                         include_work_order_source=True, source_start_char=0,
                                         source_end_char=len(rendered)))
    assert answer["work_order_source"]["text"] == rendered
    assert "A later word to the parent only" not in answer["work_order_source"]["text"]


def test_a_direct_start_appends_the_words_after_the_host_contract(tmp_path):
    marker = "HOST TASK CONTRACT AUTHORITY (normalized JSON; predecessor is a brief):\n"
    root = _root(tmp_path)
    text = assignment_instructions(root)
    contract_json, words = text[len(marker):].split("\n\n", 1)
    assert text.startswith(marker) and json.loads(contract_json)["objective"] == root.task_contract["objective"]
    assert words.startswith(f"{SESSION_HEADING}\n{ow._FRAMES['session']}\n")  # a live start: the one heading
    assert words.endswith(ASKED + "\n\n[owner · owner_mailbox of task root · msg mail-1]\n" + LATER)
    # A child appends what it inherited, not its own assignment.
    _event, _stored, payload = _schedule(root)
    child_words = assignment_instructions(_child(tmp_path, payload)).split("\n\n", 1)[1]
    assert child_words == words
    wake = _root(tmp_path, metadata={"initiator": "consciousness"}, owner_said=False)
    assert assignment_instructions(wake).endswith(
        "\n\nNo words of my human are recorded for this work (host marker: initiator=consciousness).")
    root.task_contract, root.task_metadata = {}, {"origin_message_ref": root.task_metadata["origin_message_ref"]}
    assert assignment_instructions(root) == ""  # no contract: no assignment block, words or not


def test_a_declared_work_order_carries_the_words_and_one_scheduled_before_holds_none(tmp_path, monkeypatch):
    """A declared child scheduled now carries the words in its work order and direct start, its receipt
    naming them included; the same child scheduled before the fact keeps its parent's selection. A work
    order's receipt names the marks and the outline only for a session record scheduled with its room rows;
    a record without them (an API child's never carries them) keeps the literals it was rendered with."""
    from ouroboros.tools import control
    from tests.test_available_subagents_runtime import _api_row, _session_row, _settings

    marker = "HOST TASK CONTRACT AUTHORITY (normalized JSON; predecessor is a brief):\n"
    words_item = "the owner's words that caused this work"  # the literal a record without its room rows keeps
    root = _root(tmp_path)
    _event, stored, declared = _schedule(root, input_sources="declared")
    assert declared["metadata"][ow.FIELD] and declared["metadata"][DECLARED_WORDS_FACT] is True
    assert stored[DECLARED_WORDS_FACT] is True and DECLARED_WORDS_FACT not in declared["task_contract"]
    rendered = compile_external_work_order(declared)
    receipt = input_source_selection_receipt(declared)
    assert [item for item in receipt["included"] if item.startswith(words_item)]
    assert not [item for item in receipt["omitted_automatic"] if item.startswith(words_item)]
    assert "the memory marks of that room and the global ones" in str(receipt["omitted_automatic"])  # no room rows
    monkeypatch.setattr(control, "load_settings", lambda: _settings(_api_row(), _session_row()))
    _e, _s, session = _schedule(root, subagent_id="session-builder", input_sources="declared")
    current = input_source_selection_receipt(session)
    assert ow.ROOM_FIELD in session["metadata"] and words_item not in str(current)
    assert [item for item in current["included"] if item.startswith("my human's words for this work, verbatim and dated")]
    assert "the memory marks in force (this room's and the global ones) and the knowledge outline" in str(current["included"])
    assert "the parent's room page and its open conversation" in str(current["omitted_automatic"])
    assert "the memory marks of that room" not in str(current) and "started its project" not in str(current)
    order = _sections(rendered)
    assert order[order.index(LAUNCHED_HEADING) - 1] == "OBJECTIVE"  # no parent context: right after the objective
    assert rendered.split("\n\n" + LAUNCHED_HEADING, 1)[1].split("\n\nEXPECTED OUTPUT", 1)[0].endswith(LATER)
    child = _child(tmp_path, declared)
    assert compile_external_work_order(_source_task_from_context(child, declared["id"])) == rendered  # flat
    direct = assignment_instructions(child)
    contract_json, words = direct[len(marker):].split("\n\n", 1)
    assert direct.startswith(marker) and json.loads(contract_json)["input_sources"] == "declared"
    assert words.startswith(f"{SESSION_HEADING}\n{ow._FRAMES['session']}\n") and ASKED in words
    # The other side: scheduled before the fact, the same child keeps its parent's selection; the words ride unread.
    older = {**declared, "metadata": {key: value for key, value in declared["metadata"].items()
                                      if key != DECLARED_WORDS_FACT}}
    older_text = compile_external_work_order(older)
    assert LAUNCHED_HEADING not in older_text and ASKED not in older_text and LATER not in older_text
    assert [item for item in input_source_selection_receipt(older)["omitted_automatic"] if item.startswith(words_item)]
    bare = {**older, "metadata": {key: value for key, value in older["metadata"].items() if key != ow.FIELD}}
    assert compile_external_work_order(bare) == older_text  # the carried field changes nothing there
    child.task_metadata.pop(DECLARED_WORDS_FACT)
    assert assignment_instructions(child) == marker + contract_json
    # A shared sibling's work order and direct start carry the words, and no fact rides with it.
    _e, shared_stored, shared = _schedule(root, objective="Collect the Q4 figures")
    assert DECLARED_WORDS_FACT not in shared["metadata"] and DECLARED_WORDS_FACT not in shared_stored
    assert LAUNCHED_HEADING in compile_external_work_order(shared) and ASKED in compile_external_work_order(shared)
    assert assignment_instructions(_child(tmp_path, shared)).split("\n\n", 1)[1].startswith(SESSION_HEADING)


def test_a_session_tasks_work_order_is_a_function_of_its_record_and_its_first_start_carries_the_rows_since(
        tmp_path, monkeypatch):
    """Both directions of the session rule. A session task's record holds the bound room's rows it was scheduled
    with, by value under their own key, and its work order renders them from the record alone: after a later
    room row and a carried row the fingerprint stands, recovery binds the holder, the projection and a source read
    return the launched bytes, and a re-render with the chat store unavailable returns them too. A sibling work's
    row of the room rides the work order under that key while the inherited field, the rows to carry and the
    Safety sources do not hold it. A task scheduled before the key keeps its bytes. The rows that arrived between
    the scheduling and the first start ride that start's session references (the start tail), a start that
    continues a run gets none, and a pre-existing row the body already holds never rides twice."""
    import ouroboros.chat_chain as chat_chain
    import ouroboros.dialogue_store as ds
    import ouroboros.project_dialogue as project_dialogue
    from ouroboros.delegate_recovery import _successor_binding_mismatch, authority_fingerprint_from_task
    from ouroboros.owner_relay import _rows_to_carry
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.subagent_work_order import START_TAIL_FACT, session_host_references, work_order_room_words
    from ouroboros.tools import control
    from tests.test_available_subagents_runtime import _api_row, _session_row, _settings
    from tests.test_helper_owner_words_flow import _drain, _late_row

    monkeypatch.setattr(control, "load_settings", lambda: _settings(_api_row(), _session_row()))
    room = create_project(tmp_path, "quotas", name="Quotas")["chat_id"]
    bind_task_to_project(tmp_path, "root", "quotas", room, origin={"absent": "system"})
    root = _root(tmp_path)
    sibling = "Sibling work: audit the quotas"
    ds.append(tmp_path, "chat", {"chat_id": room, "direction": "in", "ts": "2026-10-04T05:30:00+00:00",
                                 "text": sibling, "client_message_id": "msg-s"})
    _event, stored, session = _schedule(root, subagent_id="session-builder")
    assert [row["text"] for row in stored[ow.ROOM_FIELD]] == [sibling]  # the key, on the record at top level
    assert stored[ow.ROOM_GAPS_FIELD] == session["metadata"][ow.ROOM_GAPS_FIELD] == []  # every store answered
    assert session["metadata"][ow.ROOM_FIELD] == stored[ow.ROOM_FIELD] == work_order_room_words(session)
    assert [row["text"] for row in session["metadata"][ow.FIELD]] == [ASKED, LATER]  # the inherited field: not it
    launched, fingerprint = compile_external_work_order(session), work_order_fingerprint(session)
    assert f"chat {room} / msg-s]\n{sibling}\n" in launched and launched.count(SESSION_HEADING) == 1
    nanny = _child(tmp_path, session)
    assert sibling not in json.dumps(_rows_to_carry(nanny, tmp_path), default=str)  # its rows to carry: not it
    assert sibling not in json.dumps(nanny._owner_directives, default=str)  # the Safety sources: not it
    def recorded():  # the record as recovery reads it: a task named by its id
        return {**load_effective_task_result(tmp_path, session["id"], materialize_artifacts=False), "id": session["id"]}

    record = recorded()
    binding = {"authority_fingerprint": authority_fingerprint_from_task(record), "actor_binding_source": "task_snapshot",
               "config_fingerprint": record["configured_subagent"]["config_fingerprint"],
               "selected_subagent_id": record["configured_subagent"]["selected_subagent_id"],
               "work_order_fingerprint": fingerprint}
    assert work_order_fingerprint(record) == fingerprint and _successor_binding_mismatch(binding, record) == ""
    # A later room row and a carried row: the record, its work order and its fingerprint do not move.
    ds.append(tmp_path, "chat", {"chat_id": room, "direction": "in", "ts": "2026-10-04T05:45:00+00:00",
                                 "text": "A later room row", "client_message_id": "msg-r"})
    _row, _address = _late_row(tmp_path)
    _drain(root)
    record = recorded()
    assert record[ow.ROOM_FIELD] == stored[ow.ROOM_FIELD] and ow.ROOM_FIELD not in record.get("metadata", {})
    assert compile_external_work_order(record) == launched and work_order_fingerprint(record) == fingerprint
    assert _successor_binding_mismatch(binding, record) == ""
    projected, reason = work_order_source_projection(record, 0, len(launched))
    assert reason == "" and projected["text"] == launched
    request = {"complete_sha256": hashlib.sha256(launched.encode("utf-8")).hexdigest(), "complete_chars": len(launched),
               "source": {"kind": "task_result", "task_id": session["id"], "tool": "get_task_result",
                          "arguments": {"task_id": session["id"], "include_authority": True,
                                        "include_work_order_source": True}, "projection": "canonical_work_order"}}
    assert canonical_work_order_source(nanny, request) == (launched, "")
    with monkeypatch.context() as store_down:
        for module, name in ((ds, "iter_probes"), (chat_chain, "room_rows"), (project_dialogue, "project_origin_rows"),
                             (project_dialogue, "resolve_owner_message_source")):
            store_down.setattr(module, name, lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("store read")))
        assert compile_external_work_order(record) == launched and work_order_fingerprint(record) == fingerprint
    # The other side: a record without the key (scheduled before it) renders as before, the room's row unread.
    older = {**session, "metadata": {key: value for key, value in session["metadata"].items()
                                     if key not in (ow.ROOM_FIELD, ow.ROOM_GAPS_FIELD)}}
    assert work_order_room_words(older) is None and sibling not in compile_external_work_order(older)
    assert LAUNCHED_HEADING in compile_external_work_order(older) and ASKED in compile_external_work_order(older)
    assert SESSION_HEADING not in compile_external_work_order(older)  # the launched literals, as before the key
    assert compile_external_work_order(SNAPSHOT_TASK) == SNAPSHOT_TEXT
    # The first start's references carry the rows that arrived since the scheduling, under the host's fact, their
    # attachments named; a row the body holds does not ride again; a start that continues a run gets no tail.
    _drain(nanny)
    file = {"upload": "u1", "name": "quota.png", "mime": "image/png", "kind": "image", "size": 1234, "sha256": "ab" * 32}
    ds.append(tmp_path, "chat", {"chat_id": room, "direction": "in", "ts": "2026-10-04T05:50:00+00:00",
                                 "text": "See the file", "client_message_id": "msg-f", "attachments": [file]})
    from ouroboros.subagent_work_order import work_order_versions

    evidence = {}
    assert next(work_order_versions(record, start_rows=evidence))[1] == launched
    other_start = copy.deepcopy(evidence)  # a start's own copy: its tail adds what it prints
    plain = session_host_references(nanny, target_root=str(tmp_path), source_root=str(tmp_path))
    with_tail = session_host_references(nanny, target_root=str(tmp_path), source_root=str(tmp_path), start_owner_rows=evidence)
    tail = with_tail[len(plain):]
    assert with_tail.startswith(plain) and tail.startswith("\n\n" + SESSION_HEADING) and tail.endswith(START_TAIL_FACT)
    assert "A later room row" in tail and "See the file" in tail and "quota.png (image/png, 1234 bytes)" in tail
    assert f"\n{LATEST}\n" in tail  # the carried row the nanny holds since its scheduling rides too
    assert sibling not in tail and ASKED not in tail and LATER not in tail  # the body holds these: never twice
    with monkeypatch.context() as room_down:  # an unreadable room: the rows that could be read ride, the gap is named
        room_down.setattr(chat_chain, "room_rows", lambda *_a, **_k: (_ for _ in ()).throw(OSError("store down")))
        gapped = session_host_references(nanny, target_root=str(tmp_path), source_root=str(tmp_path), start_owner_rows=other_start)
    assert gapped.endswith(f"[Host fact: my human's rows of room {room} could not be read here (OSError); the host's memory_read("
                           f"room_id='{room}', rows=true) reads that room.]\n\n{START_TAIL_FACT}") and f"\n{LATEST}\n" in gapped
    assert "A later room row" not in gapped and "could not be read" not in with_tail
    assert session_host_references(nanny, target_root=str(tmp_path), source_root=str(tmp_path), start_owner_rows=None) == plain
    assert session_host_references(nanny, target_root=str(tmp_path), source_root=str(tmp_path),
                                   start_owner_rows=evidence) == plain  # every row held: no tail
    direct = {}
    assignment_instructions(nanny, start_rows=direct)  # a direct start's instructions render the live set
    assert session_host_references(nanny, target_root=str(tmp_path), source_root=str(tmp_path), start_owner_rows=direct) == plain


def _no_store(*_a, **_k):
    raise OSError("store down")


@pytest.mark.parametrize("scheduling, start, said_since", [
    ("failed", "read", True), ("failed", "read", False), ("failed", "failed", False), ("read", "failed", False)],
    ids=["recovered with a new row", "recovered with nothing new", "failed again", "failed only at the start"])
def test_a_room_unread_at_a_handoff_is_named_there_and_never_read_as_no_words(tmp_path, monkeypatch, scheduling, start, said_since):
    """What a session task's scheduling could not read is part of its frozen order: the typed line stands in its record
    and its text, in place of "no words are recorded", with the host's fact of how a start tells what became of it, and
    the digest is the record's own whatever the store does later. The first start reads again. A row it then finds rides
    under the start fact; a read that fails is one bare line, with no claim of new rows, in a full, an abbreviated and a
    direct start alike, said once in a request; a read that finds nothing adds nothing. A gap is no row of my human's:
    the START's record never keeps it."""
    import ouroboros.chat_chain as chat_chain
    import ouroboros.dialogue_store as ds
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.subagent_work_order import (SCHEDULING_GAPS_FACT, START_TAIL_FACT, session_host_references,
                                               start_owner_evidence, start_words_tail, work_order_versions)
    from ouroboros.tools import control
    from tests.test_available_subagents_runtime import _api_row, _session_row, _settings

    monkeypatch.setattr(control, "load_settings", lambda: _settings(_api_row(), _session_row()))
    room = create_project(tmp_path, "quotas", name="Quotas")["chat_id"]
    bind_task_to_project(tmp_path, "root", "quotas", room, origin={"absent": "system"})
    ds.ensure(tmp_path)  # the dialogue store as a boot leaves it: no row yet, its index complete, so the room reads as empty
    gap = (f"[Host fact: my human's rows of room {room} could not be read here (OSError); "
           f"the host's memory_read(room_id='{room}', rows=true) reads that room.]")
    none = "No words of my human are recorded for this work (host marker: initiator=consciousness)."
    with monkeypatch.context() as store:
        if scheduling == "failed":
            store.setattr(chat_chain, "room_rows", _no_store)
        _event, stored, session = _schedule(_root(tmp_path, metadata={"initiator": "consciousness"}, owner_said=False),
                                            subagent_id="session-builder")
    missed = [gap] if scheduling == "failed" else []
    assert stored[ow.ROOM_GAPS_FIELD] == session["metadata"][ow.ROOM_GAPS_FIELD] == missed and stored[ow.ROOM_FIELD] == []
    order, digest = compile_external_work_order(session), work_order_fingerprint(session)
    assert (f"\n\n{gap}\n{SCHEDULING_GAPS_FACT}\n\nEXPECTED OUTPUT" in order) == (none not in order) == bool(missed)
    if said_since:
        ds.append(tmp_path, "chat", {"chat_id": room, "direction": "in", "ts": "2026-10-04T05:45:00+00:00",
                                     "text": "A later room row", "client_message_id": "msg-r"})
    record = {**load_effective_task_result(tmp_path, session["id"], materialize_artifacts=False), "id": session["id"]}
    evidence = {}
    assert next(work_order_versions(record, start_rows=evidence)) == (digest, order), "recovery: the record alone"

    nanny, roots = _child(tmp_path, session), {"target_root": str(tmp_path), "source_root": str(tmp_path)}
    direct = {}
    with monkeypatch.context() as store:
        if start == "failed":
            store.setattr(chat_chain, "room_rows", _no_store)
        plain = session_host_references(nanny, **roots)
        tail = session_host_references(nanny, start_owner_rows=evidence, **roots)[len(plain):]
        abbreviated = start_words_tail(nanny, {})  # a request that prints no order: nothing above it named a row
        instructions = assignment_instructions(nanny, start_rows=direct)
        repeated = session_host_references(nanny, start_owner_rows=direct, **roots)[len(plain):]
    if start == "failed":
        assert tail == f"\n\n{gap}" and abbreviated == gap, "no heading, no start fact: nothing new was found"
    elif said_since:
        assert tail.startswith(f"\n\n{SESSION_HEADING}\n") and tail.endswith(f"\nA later room row\n\n{START_TAIL_FACT}")
        assert abbreviated == tail.strip()
    else:
        assert tail == abbreviated == ""
    assert (instructions.count(gap), repeated) == (int(start == "failed"), ""), "a direct start says it once"
    assert none in instructions or start == "failed" or said_since
    assert "could not be read" not in json.dumps([start_owner_evidence(evidence), start_owner_evidence(direct)])


def test_a_session_start_carries_the_marks_in_force_and_the_outline_outside_the_work_order(tmp_path, monkeypatch):
    """Both directions of the memory delivery. A session's start references carry, after the owner rules, the
    marks in force for the session task's room and the global ones (another room's not), the same bytes the
    memory view renders for a native helper, and the knowledge outline a native helper starts with (every note by
    address and title, a person's summary kept, a plain summary and every body one read away); the work order
    and its fingerprint do not move. A session task scheduled before the update (no room rows on its record)
    starts with the same references: they sit outside the digest pins."""
    import dataclasses

    from ouroboros import memory_view as mv
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.knowledge import resolve_knowledge_address, write_knowledge_note
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.subagent_work_order import session_host_references, work_order_room_words
    from ouroboros.tools import control
    from tests._memory_inventory_shared import MIND
    from tests._memory_view_context import section
    from tests.test_available_subagents_runtime import _api_row, _session_row, _settings

    monkeypatch.setattr(control, "load_settings", lambda: _settings(_api_row(), _session_row()))
    room = create_project(tmp_path, "quotas", name="Quotas")["chat_id"]
    other = create_project(tmp_path, "audits", name="Audits")["chat_id"]
    bind_task_to_project(tmp_path, "root", "quotas", room, origin={"absent": "system"})
    store = ChronicleStore(tmp_path)
    assert store.ensure_activated()["kind"] == "activation"
    store.mark({"kind": "task", "task_id": "x"}, "For everyone", MIND, room_id="1", scope="global")
    store.mark({"kind": "task", "task_id": "tq"}, "Watch the quotas", MIND, room_id=str(room))
    store.mark({"kind": "task", "task_id": "ta"}, "Watch the audits", MIND, room_id=str(other))
    for topic, scope, note in (
            ("people/owner", "global", "---\ntitle: My human\ntype: person\nsummary: PERSON_SUMMARY\n---\n# Owner\n"),
            ("shelf-plan", "global", "---\ntitle: Shelf plan\nsummary: PLAIN_SUMMARY\n---\n# Plan\nPLAN_BODY\n"),
            ("room-plan", "project:quotas", "---\ntitle: Quotas plan\nsummary: ROOM_SUMMARY\n---\n# Quotas\nROOM_BODY\n")):
        assert write_knowledge_note(resolve_knowledge_address(tmp_path, topic, scope), note).ok
    root = _root(tmp_path)
    _event, _stored, session = _schedule(root, subagent_id="session-builder")
    launched, fingerprint = compile_external_work_order(session), work_order_fingerprint(session)
    nanny = _child(tmp_path, session)
    nanny.project_id = "quotas"  # the worker's resolved Project scope rides ctx.project_id, as the native builder reads it
    head = "\n\nMEMORY DELIVERY (host instructions, separate from canonical work order)\n"
    references = session_host_references(nanny, target_root=str(tmp_path), source_root=str(tmp_path))
    assert references.count(head) == 1 and references.index("OWNER RULES DELIVERY") < references.index(head)
    memory = references.split(head, 1)[1]
    marks = section(memory, "## Marks I keep in view")
    assert "For everyone" in marks and "Watch the quotas" in marks and "Watch the audits" not in memory
    spec = dataclasses.replace(mv.view_spec_for_task(session, tmp_path), owner_words=False)  # the nanny's own marks
    native = mv.capture_memory_view(tmp_path, session, spec)
    assert native.spec.marks == "room_and_global" and native.spec.room_id == str(room)
    assert marks == section(mv.render_room(native), "## Marks I keep in view")  # the same bytes a native helper reads
    outline, project = section(memory, "## Knowledge outline"), section(memory, "## Project knowledge outline (quotas)")
    for address, title in (("people/owner", "My human"), ("shelf-plan", "Shelf plan")):
        assert address in outline and title in outline
    assert "PERSON_SUMMARY" in outline and "room-plan" in project and "Quotas plan" in project
    assert "PLAIN_SUMMARY" not in memory and "ROOM_SUMMARY" not in memory and "PLAN_BODY" not in memory
    assert memory.index("## Marks I keep in view") < memory.index("## Knowledge outline") < memory.index("## Project knowledge")
    # The work order is untouched: the delivery sits outside it and its fingerprint.
    assert head.strip() not in launched and "For everyone" not in launched and "## Knowledge outline" not in launched
    assert compile_external_work_order(session) == launched and work_order_fingerprint(session) == fingerprint
    # The other side: a session task scheduled before the update renders the same references from its start.
    older = {**session, "metadata": {key: value for key, value in session["metadata"].items()
                                     if key not in (ow.ROOM_FIELD, ow.ROOM_GAPS_FIELD)}}
    assert work_order_room_words(older) is None and work_order_room_words(session) is not None
    before = _child(tmp_path, older)
    before.project_id = "quotas"
    assert session_host_references(before, target_root=str(tmp_path), source_root=str(tmp_path)) == references
    assert compile_external_work_order(SNAPSHOT_TASK) == SNAPSHOT_TEXT and work_order_fingerprint(SNAPSHOT_TASK) == SNAPSHOT_SHA


def test_a_session_start_holds_the_heads_its_names_claim_whole_and_a_declared_one_names_their_omission(tmp_path, monkeypatch):
    """Both directions of the held heads in a session's memory delivery. With no recorded claim nothing is carried
    and the delivery is the one without heads. A note claiming the room: the session holds its head whole after the
    outline, its reader named unavailable to an external session, then the one host sentence, and the heads sent
    are kept by address and revision for the start's custody. The launcher's own capture (restored from a wait)
    never stands in for the head as it stands now. A declared session holds none and names the omission, the linked
    heads' too, only once a note claims the room. The work order and its fingerprint never move."""
    from ouroboros import held_notes
    from ouroboros.knowledge import resolve_knowledge_address, write_knowledge_note
    from ouroboros.memory_view_events import CARRIED_NAMES, carried_names
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.subagent_work_order import DECLARED_SESSION_NOTE, session_host_references
    from ouroboros.tools import control
    from tests.test_available_subagents_runtime import _api_row, _session_row, _settings

    monkeypatch.setattr(control, "load_settings", lambda: _settings(_api_row(), _session_row()))
    room = create_project(tmp_path, "quotas", name="Quotas")["chat_id"]
    bind_task_to_project(tmp_path, "root", "quotas", room, origin={"absent": "system"})
    head = "\n\nMEMORY DELIVERY (host instructions, separate from canonical work order)\n"

    def started(session):
        nanny = _child(tmp_path, session)
        nanny.project_id = "quotas"
        return nanny, session_host_references(nanny, target_root=str(tmp_path), source_root=str(tmp_path))

    _event, _stored, plain = _schedule(_root(tmp_path), subagent_id="session-builder")
    assert carried_names(plain) == (f"room:{room}",)  # the source room survives even before any claim exists
    plain_text, plain_fingerprint = compile_external_work_order(plain), work_order_fingerprint(plain)
    nanny, quiet = started(plain)
    assert "## Held knowledge notes" not in quiet and nanny._session_held_heads is None
    assert compile_external_work_order(plain) == plain_text and work_order_fingerprint(plain) == plain_fingerprint
    with monkeypatch.context() as patch:
        patch.setattr(held_notes, "turn_sections", lambda *_a, **_kw: [])
        assert started(plain)[1] == quiet and nanny._session_held_heads is None
    assert DECLARED_SESSION_NOTE not in quiet
    _event, _stored, early = _schedule(_root(tmp_path), subagent_id="session-builder", input_sources="declared",
                                       context="Judge the quotas.")
    early_refs = started(early)[1]
    assert "because its input is declared" not in early_refs  # no note claims the room: nothing to name
    assert DECLARED_SESSION_NOTE in early_refs and DECLARED_SESSION_NOTE not in compile_external_work_order(early)

    address = resolve_knowledge_address(tmp_path, "quotas-page", "global")
    written = write_knowledge_note(address, f"---\ntitle: Quotas page\nclaims: ['room:{room}']\n---\nQuota head.\n## Detail\nBelow.\n",
                                   writer="turn")
    _event, _stored, session = _schedule(_root(tmp_path), subagent_id="session-builder")
    assert session["metadata"][CARRIED_NAMES] == [f"room:{room}"]
    launched, fingerprint = compile_external_work_order(session), work_order_fingerprint(session)
    nanny, references = started(session)
    memory = references.split(head, 1)[1]
    held = memory.split("## Held knowledge notes\n\n", 1)[1]
    assert memory.index("## Knowledge outline") < memory.index("## Held knowledge notes")
    assert held.startswith("### Quotas page\n\nGlobal note: memory/knowledge/quotas-page.md\n")
    assert f"Revision: {written.current.revision}\nExact reader unavailable: {held_notes.EXTERNAL_READER}\n\nQuota head.\n" in held
    assert "Below." not in held and "Exact reader: knowledge_read" not in held
    assert DECLARED_SESSION_NOTE not in references
    assert held.split("Quota head.\n", 1)[1].startswith("\n\n" + held_notes.HELPER_NOTE)
    assert nanny._session_held_heads == [{"topic": "quotas-page", "revision": written.current.revision,
                                          "chars": len("Quota head.\n"), "text": "Quota head.\n"}]
    assert compile_external_work_order(session) == launched and work_order_fingerprint(session) == fingerprint

    # A launcher restored from a wait holds its old capture; its session reads the head as it stands now.
    nanny.task_metadata = dict(session["metadata"])
    nanny._held_note_capture = held_notes.restored_capture({held_notes.CAPTURE_KEY: {"entries": [{
        "section_id": "held_note:quotas-page", "full_text": "### Quotas page\n\nOLD CAPTURED HEAD",
        "topic": "quotas-page", "revision": written.current.revision}]}})
    edited = write_knowledge_note(address, f"---\ntitle: Quotas page\nclaims: ['room:{room}']\n---\nQuota head, edited.\n",
                                  expected_revision=written.current.revision, writer="turn")
    again = session_host_references(nanny, target_root=str(tmp_path), source_root=str(tmp_path))
    assert "Quota head, edited." in again and edited.current.revision in again and "OLD CAPTURED HEAD" not in again

    _event, _stored, declared = _schedule(_root(tmp_path), subagent_id="session-builder", input_sources="declared",
                                          context="Judge the quotas.")
    assert declared["metadata"][CARRIED_NAMES] == [f"room:{room}"]
    nanny, closed = started(declared)
    assert "## Held knowledge notes" not in closed and "Quota head" not in closed and nanny._session_held_heads is None
    assert "does not automatically add heads" in closed.split(head, 1)[1]
    assert "because its input is declared: quotas-page.]" in closed.split(head, 1)[1]
    assert DECLARED_SESSION_NOTE in closed.split(head, 1)[1]
    assert "because its input is declared" not in compile_external_work_order(declared)
    assert DECLARED_SESSION_NOTE not in compile_external_work_order(declared)


def test_a_presence_roots_direct_session_reads_the_room_its_heads_come_from_once_a_claim_is_recorded(tmp_path, monkeypatch):
    """Both directions of the marks room of a Presence root's own session start. With no recorded claim its delivery
    is byte for byte the one the same start without the Presence fact receives: Main's marks, as before. Once the
    install records a claim (on Main, none on the place) the marks are the place room's, the bytes a session child of
    that root holds; with a note claiming the place the session holds the place's head and marks, and neither Main's
    head nor Main's marks. The same start without the Presence fact, carrying the focus by value, keeps Main's
    marks beside Main's head."""
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.knowledge import resolve_knowledge_address, write_knowledge_note
    from ouroboros.memory_view_events import CARRIED_NAMES
    from ouroboros.subagent_work_order import session_host_references
    from ouroboros.tools import control
    from tests._memory_inventory_shared import MIND
    from tests._memory_view_context import section
    from tests.test_available_subagents_runtime import _api_row, _session_row, _settings

    monkeypatch.setattr(control, "load_settings", lambda: _settings(_api_row(), _session_row()))
    route = {"provider": "chat", "account_id": "team", "conversation_id": "nova", "thread_id": ""}
    focus = {"place_id": "team-place", "room_chat_id": 789, "transport": route}
    turn = _root(tmp_path, metadata={"presence": {"place_id": "team-place", "event": route}, "focus": focus})
    carried = _root(tmp_path, metadata={"focus": focus})  # the same start without the Presence fact
    store = ChronicleStore(tmp_path)
    assert store.ensure_activated()["kind"] == "activation"
    store.mark({"kind": "task", "task_id": "x"}, "Mark of the place room", MIND, room_id="789")
    store.mark({"kind": "task", "task_id": "y"}, "Mark of Main", MIND, room_id="1")
    head = "\n\nMEMORY DELIVERY (host instructions, separate from canonical work order)\n"

    def memory(ctx):
        return session_host_references(ctx, target_root=str(tmp_path), source_root=str(tmp_path)).split(head, 1)[1]

    def marks(text):
        return section(text, "## Marks I keep in view")

    def note(topic, title, room, fact):
        written = write_knowledge_note(resolve_knowledge_address(tmp_path, topic, "global"),
                                       f"---\ntitle: {title}\nclaims: ['room:{room}']\n---\n{fact}\n", writer="turn")
        assert written.ok, written.status

    quiet = memory(turn)
    assert "Mark of Main" in marks(quiet) and "Mark of the place room" not in quiet and "## Held knowledge" not in quiet
    assert quiet == memory(carried)  # no claim: the bytes a start without the Presence fact has always received

    note("main-page", "Main page", 1, "Main's working fact.")  # a claim elsewhere, none on the place
    elsewhere = memory(turn)
    assert "Mark of the place room" in marks(elsewhere) and "Mark of Main" not in elsewhere
    assert "## Held knowledge" not in elsewhere and "Main's working fact." not in elsewhere
    _event, _stored, session = _schedule(turn, subagent_id="session-builder")
    assert session["metadata"][CARRIED_NAMES][0] == "room:789"
    assert marks(memory(_child(tmp_path, session))) == marks(elsewhere)  # what a session child of that root holds

    note("place-page", "Place page", 789, "The place's working fact.")
    claimed = memory(turn)
    assert "Mark of the place room" in marks(claimed) and "The place's working fact." in claimed
    assert "Mark of Main" not in claimed and "Main's working fact." not in claimed
    other = memory(carried)  # its heads come from Main, and so do its marks
    assert "Mark of Main" in marks(other) and "Main's working fact." in other
    assert "Mark of the place room" not in other and "The place's working fact." not in other


def test_the_authority_fingerprint_does_not_move_with_the_words(tmp_path):
    from ouroboros.delegate_recovery import authority_fingerprint_from_context

    root = _root(tmp_path)
    before = authority_fingerprint_from_context(root)
    root._owner_directives.append({"source": "owner_mailbox", "content": "One more word", "msg_id": "mail-2"})
    root.task_metadata[ow.FIELD] = WORDS
    assert authority_fingerprint_from_context(root) == before
    root.task_contract = {**root.task_contract, "objective": "A different objective"}
    assert authority_fingerprint_from_context(root) != before  # the fingerprint is live on its own inputs


def test_the_parent_is_told_what_a_child_and_a_session_start_with():
    """The emitted contract says what the host supplies and what the parent writes."""
    from ouroboros.tools import delegate
    from ouroboros.tools.control import get_tools

    schedule = next(tool for tool in get_tools() if tool.name == "schedule_subagent").schema["parameters"]["properties"]
    start = next(tool for tool in delegate.get_tools() if tool.name == "delegate_start").schema["parameters"]["properties"]
    prompt = start["prompt"]["description"]
    context, selection = schedule["context"]["description"], schedule["input_sources"]["description"]
    for text in (selection, prompt):
        assert all(fact in text for fact in ("my human's words", "marks", "knowledge outline", "knowledge_notes"))
    assert ("unless my own input is declared, the opening texts of the notes held for this work and of those they link" in prompt
            and "does not see this conversation" in prompt)
    leads = [next(tool for tool in tools() if tool.name == name).schema["description"]
             for tools, name in ((get_tools, "schedule_subagent"), (delegate.get_tools, "delegate_start"))]
    # What leaves this machine stands before the fields: whole, other people's words too.
    assert all("send it, whole, what was said" in lead or "sent, whole, what was said" in lead for lead in leads)
    assert all("in conversations linked in this work's notes, other people's words included" in lead for lead in leads)
    assert all("input_sources='declared'" in lead for lead in leads)  # and what keeps it in
    notes = schedule["knowledge_notes"]["description"]
    assert "under declared input too" in notes and "under declared input too" in start["knowledge_notes"]["description"]

    assert "does not see this conversation: input_sources says what the host adds" in context
    for fact in ("Background, not instructions", "purpose", "earlier decisions", "paths", "a session reads it in its order"):
        assert fact in context
    assert "why the work exists" in prompt and "only advice beside the order that the host sends itself" in prompt
    assert "my human's words verbatim" in prompt and "tells the run not to commit, push" in prompt

    assert selection.startswith("Every helper gets this assignment, my human's words for the work, the marks in force and the "
                                "knowledge outline. ")
    modes = selection.split("shared (default) adds ", 1)[1]
    shared, declared = modes.split("declared adds nothing but ", 1)
    for fact in ("the opening texts of the notes held for this room and of those they link",
                 "what was said in a linked conversation since the link, again at each start",
                 "my identity, the page of the room and the files that came with the work", "my story too"):
        assert fact in shared, fact
    # Declared leaves out the automatic openings and the other shared inputs, not the notes and files I name.
    for fact in ("knowledge_notes and the files I name", "without my answer or a peer's", "can only pass declared on",
                 "can still open my memory"):
        assert fact in declared, fact
    assert "They go into the first start of a session" in notes
    assert "An API helper gets the addresses and opens them itself" in notes


def test_the_receipt_counts_exactly_the_rows_of_my_human_the_work_order_carries():
    """Owner item 50: the receipt counts the rows the session work order renders (one per identity, never a reply
    target: another author's words), with no date beside them, says when a session's scheduling could not read
    some, and for a native child says the room's, origin and marked rows are read at its own start instead of
    claiming none."""
    from ouroboros.helper_receipt import owner_words_text
    from ouroboros.owner_relay import _stamp_blocks
    from ouroboros.owner_words import (ABSENT_FIELD, FIELD, OWNER_CARD_INPUT, OWNER_PRESS, REPLY_TARGET, ROOM_FIELD,
                                       ROOM_GAPS_FIELD, _row)
    from ouroboros.subagent_work_order import _owner_words_section

    mine = _row("Do it", source="room_message", carrier="room", ts="2026-11-21T10:00:00Z", ref="chat 1 / a")
    target = _row("I said", source=REPLY_TARGET, carrier="room", ts="2026-11-21T09:00:00Z", ref="chat 1 / b")
    late = _row("Also", source="room_message", carrier="room", ts="received 2026-11-01T00:00:00Z", ref="chat 1 / c")
    task = {FIELD: [mine], ROOM_FIELD: [mine, target, late]}
    told = owner_words_text(task, session=True)
    assert told == "2 rows by value"
    assert len(_stamp_blocks(_owner_words_section(task))) == 2, "the same set the work order renders"
    assert owner_words_text({ABSENT_FIELD: "none_recorded"}, session=True) == "none by value"
    unread = {ROOM_FIELD: [], ROOM_GAPS_FIELD: ["[Host fact: the room could not be read here (OSError).]"]}
    for words, count in (({FIELD: [mine]}, "1 row"), ({ABSENT_FIELD: "none_recorded"}, "none")):
        assert owner_words_text({**words, **unread}, session=True) == (
            f"{count} by value; some could not be read now: its work order names them")
        assert owner_words_text({**words, ROOM_FIELD: [], ROOM_GAPS_FIELD: []}, session=True) == f"{count} by value"
    native = owner_words_text({ABSENT_FIELD: "none_recorded"}, session=False)
    assert native == "none by value; room, origin and marked rows read at its start"
    # A press without words and a card input whose words are unknown are their acts: carried, never counted as words.
    press = _row("Publish it", source=OWNER_PRESS, carrier="room", ts="2026-11-21T11:00:00Z", ref="chat 1 / d")
    lost = _row("Card input received. Its submission is unavailable.", source=OWNER_CARD_INPUT, carrier="room",
                ts="2026-11-21T11:01:00Z", ref="chat 1 / e")
    typed = _row("Publish it, but shorter", source="owner_quiz_answer", carrier="room", ts="2026-11-21T11:02:00Z",
                 ref="chat 1 / f")
    acts = {FIELD: [press, lost]}
    assert len(_stamp_blocks(_owner_words_section(acts))) == 2, "the work order still carries both acts"
    assert owner_words_text(acts, session=True) == "none by value"
    assert owner_words_text(acts, session=False).startswith("none by value;")
    assert owner_words_text({FIELD: [press, typed]}, session=True) == "1 row by value", "a typed answer is words"


def test_a_direct_start_never_counts_stamps_found_in_its_own_text():
    """A direct start's receipt names no count of my human's rows: nothing ties one to this invocation's own tail
    cheaply, and stamps the prompt itself quotes are no proof of what the host appended."""
    from ouroboros.helper_receipt import start_facts
    from ouroboros.owner_words import _row, render_owner_words
    from ouroboros.subagent_work_order import START_TAIL_FACT

    rows = [_row("Do it", source="room_message", carrier="room", ts="2026-11-21T10:00:00Z", ref="chat 1 / a")]
    quoted = render_owner_words(rows, audience="session", root_task_id="r", gaps=[START_TAIL_FACT])
    facts = start_facts({"prompt": "Check this old order:\n" + quoted, "instructions": "HOST\n\n" + quoted})
    assert "owner_words" not in facts and set(facts) == {"assignment"}


NOTE_ALPHA = "---\ntitle: Alpha plan\n---\n# Alpha\nAlpha head.\n## Detail\nALPHA_DETAIL below the first heading.\n"
NOTE_BETA = "---\ntitle: Beta rules\n---\nBeta rule one.\n## More\nBETA_MORE\n"
NAMED = [{"topic": "alpha-plan", "scope": "global"}, {"topic": "beta-rules", "scope": "global"}]


def _write_notes(root):
    from ouroboros.knowledge import resolve_knowledge_address, write_knowledge_note

    written = {}
    for topic, text in (("alpha-plan", NOTE_ALPHA), ("beta-rules", NOTE_BETA)):
        result = write_knowledge_note(resolve_knowledge_address(root, topic, "global"), text)
        assert result.ok, result.reason
        written[topic] = (result.current.revision, result.current.text)  # the store adds its own type field
    return written


def _named_block(written, title, topic):
    revision, text = written[topic]
    return (f"### {title}\nNote: knowledge_read(topic={topic!r}, scope='global')\n"
            f"Revision: {revision} (state active, {len(text)} chars)\n\n{text}")


@pytest.fixture
def named_session(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ouroboros import claudexor_daemon, settings_integrity
    from ouroboros.task_results import write_task_result
    from ouroboros.tools import control
    from tests.test_available_subagents_runtime import _api_row, _session_row, _settings
    from tests.test_delegate_input_files import Recording

    class Engine(Recording):
        def agent_capabilities(self):
            catalog = super().agent_capabilities()
            catalog["harnesses"][0]["id"] = "codex"
            return catalog

    engine = Engine()
    settings = _settings(_api_row(), _session_row())
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: engine)
    monkeypatch.setattr(control, "load_settings", lambda: settings)
    monkeypatch.setattr(settings_integrity, "runtime_catalog_settings", lambda **_kwargs: settings)
    write_task_result(tmp_path, "root", "running", root_task_id="root", task_attempt=1)
    revisions = _write_notes(tmp_path)

    def scheduled(**options):
        return _schedule(_root(tmp_path), subagent_id="session-builder", access="readonly", **options)[2]

    dispatch = SimpleNamespace(executor="harness", blocked=False)
    return engine, revisions, scheduled, dispatch


@pytest.mark.parametrize("delivery", ["direct", "full", "partial"])
def test_fresh_start_uses_only_the_versions_in_host_composed_blocks(tmp_path, monkeypatch, named_session, delivery):
    from ouroboros import owner_words as ow
    from ouroboros.subagent_bootstrap import _prepare_actor_first_bootstrap
    from ouroboros.subagent_runtime import delegate_start_entry, exact_start

    engine, _revisions, scheduled, dispatch = named_session
    words = "Count the lanterns.\n\nEXPECTED OUTPUT\nKeep the third line."
    row = ow._row(words, source="origin_message", carrier="origin", ts="2026-11-21T10:00:00Z", ref="chat 1 / lamp")
    monkeypatch.setattr(ow, "work_words", lambda _ctx, **_kw: ([row], "", []))
    session = scheduled()
    session["metadata"][ow.FIELD] = [row]
    nanny = _child(tmp_path, session)
    _prepare_actor_first_bootstrap(nanny, session, dispatch)
    brief = f"Plan the report.\n\n{ow.words_stamp(row)}\nCount the lanterns.\n\nEXPECTED OUTPUT\nSummary."
    if delivery == "direct":
        result = delegate_start_entry(nanny, brief, subagent_id="session-builder", access="readonly")
    elif delivery == "full":
        result = delegate_start_entry(nanny, brief)
    else:
        frozen = nanny._configured_actor_bootstrap
        result = exact_start(nanny, brief, {"snapshot": frozen["snapshot"], "compiled_work_order": True,
                                           "work_order_fingerprint": frozen["work_order_fingerprint"],
                                           "work_order_source_request": {"coverage": "partial"}})
    assert json.loads(result.text)["status"] == "started", result.text
    [request] = engine.requests
    assert (request["prompt"] + "\n" + request["instructions"]).count(words) == 1


def test_initial_session_carries_named_notes_whole_and_losing_a_note_leaves_a_gap(tmp_path, monkeypatch, named_session):
    """Exercise the automatic scheduled leaf, not only the references renderer."""
    from ouroboros import context_sections, delegate_custody as custody, held_notes, memory_view_events
    from ouroboros.subagent_bootstrap import _prepare_actor_first_bootstrap, bootstrap_before_context
    from ouroboros.subagent_runtime import delegate_start_entry, exact_start
    from ouroboros.subagent_work_order import NAMED_NOTES

    engine, revisions, scheduled, dispatch = named_session
    head = "\n\nMEMORY DELIVERY (host instructions, separate from canonical work order)\n"

    def started(session, *, linked_unread=False):
        nanny = _child(tmp_path, session)
        status = json.loads(bootstrap_before_context(nanny, session, dispatch))
        assert status["status"] == "configured_session_started", json.dumps(status, indent=2)
        request = engine.requests[-1]
        canonical = compile_external_work_order(session)
        if linked_unread:
            prefix, sep, notice = request["prompt"].partition("\n\n[Host facts: new rows of a conversation ")
            assert prefix == canonical and sep
            assert notice.splitlines()[1:] == ["- the sources my held notes link could not be read at this start "
                                               "(RuntimeError); none of their rows is shown here"]
        else:
            assert request["prompt"] == canonical
        return nanny, status["startup"], request["instructions"].split(head)[1]

    plain = scheduled()
    _, receipt, quiet = started(plain)
    assert "## Named knowledge notes" not in quiet and "named_notes" not in receipt
    assert "ALPHA_DETAIL" not in quiet and held_notes.HELPER_NOTE not in quiet and NAMED_NOTES not in plain["metadata"]
    for sources in ("shared", "declared"):
        session = scheduled(input_sources=sources, context="Judge.", knowledge_notes=[{"topic": "alpha-plan"}, NAMED[1]])
        assert session["metadata"][NAMED_NOTES] == NAMED
        nanny, receipt, memory = started(session)
        named = memory.split("## Named knowledge notes\nThe notes named for this work (knowledge_notes), each whole "
                             "as it stood when this start was prepared.\n\n", 1)[1]
        assert named.startswith(_named_block(revisions, "Alpha plan", "alpha-plan") + "\n\n"
                                + _named_block(revisions, "Beta rules", "beta-rules"))
        assert named.split("BETA_MORE\n", 1)[1].startswith("\n\n" + held_notes.HELPER_NOTE), sources
        assert receipt["named_notes"] == {"sent": [
            {**NAMED[0], "revision": revisions["alpha-plan"][0], "chars": len(revisions["alpha-plan"][1])},
            {**NAMED[1], "revision": revisions["beta-rules"][0], "chars": len(revisions["beta-rules"][1])}]}
        without = {**{k: v for k, v in session.items() if k != NAMED_NOTES},
                   "metadata": {k: v for k, v in session["metadata"].items() if k != NAMED_NOTES}}
        assert "ALPHA_DETAIL" not in compile_external_work_order(session)
        assert work_order_fingerprint(session) == work_order_fingerprint(without), "outside the fingerprint"
        assert compile_external_work_order(session) == compile_external_work_order(without)
    assert custody.emit(tmp_path, custody.SETTLED, {"run_id": receipt["run_id"], "task_id": nanny.task_id,
                                                   "route": "codex", "state": "failed"})
    replacement = json.loads(delegate_start_entry(nanny).text)
    assert replacement["status"] == "started" and "named_notes" not in replacement, replacement
    assert "## Named knowledge notes" not in engine.requests[-1]["instructions"]
    assert engine.requests[-1]["prompt"] == compile_external_work_order(session)

    # An explicit empty input wins over the scheduled default at the same host-only initial seam.
    overridden = scheduled(knowledge_notes=[NAMED[0]])
    initial = _child(tmp_path, overridden)
    _prepare_actor_first_bootstrap(initial, overridden, dispatch)
    record = initial._configured_actor_bootstrap
    empty = json.loads(exact_start(initial, record["canonical_work_order"], {
        "snapshot": record["snapshot"], "compiled_work_order": True, "_initial_bootstrap": True,
        "work_order_fingerprint": record["work_order_fingerprint"], "knowledge_notes": [],
    }).text)
    assert empty["status"] == "started" and empty["named_notes"] == {"sent": []}, empty
    assert "## Named knowledge notes" not in engine.requests[-1]["instructions"]

    gap_session, broken_session = [scheduled(knowledge_notes=NAMED) for _ in range(2)]
    (tmp_path / "memory" / "knowledge" / "alpha-plan.md").unlink()  # valid at scheduling, gone at the start
    _, receipt, gap = started(gap_session)
    assert ("### alpha-plan (global)\n[Host: this named note could not be read at this start (FileNotFoundError); "
            "its text is not here.]\n\n" + _named_block(revisions, "Beta rules", "beta-rules")
            in gap and "ALPHA_DETAIL" not in gap)
    assert receipt["named_notes"]["gaps"] == [{**NAMED[0], "reason": "FileNotFoundError"}]
    def unread(*_args, **_kwargs):
        raise RuntimeError("synthetic read failure")

    with monkeypatch.context() as patch:  # linked-source selection failed; named notes and ordinary memory survive
        patch.setattr(memory_view_events, "helper_names", unread)
        _, _, memory = started(broken_session, linked_unread=True)
        assert "some claimed or linked note heads could not be read (RuntimeError)" in memory
        assert _named_block(revisions, "Beta rules", "beta-rules") in memory
    with monkeypatch.context() as patch:  # failure reading the outline is independent of source selection
        patch.setattr(context_sections, "helper_navigation_sections", unread)
        broken_session = scheduled(knowledge_notes=[NAMED[1]])
        _, _receipt, broken = started(broken_session)
    assert ("not yours.\n\nMy memory could not be read here (RuntimeError); this start carries no marks and no "
            "outline.\n\n## Named knowledge notes\n") in broken and "BETA_MORE\n\n\n" + held_notes.HELPER_NOTE in broken


def _bootstrap_with_unrun_document_refusal(nanny, session, dispatch, monkeypatch):
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.subagent_bootstrap import bootstrap_before_context
    from ouroboros.tools import delegate

    def busy(*_args, **_kwargs):
        raise ClaudexorUnavailable("document_import_busy", "Synthetic refusal before claiming a start.")

    with monkeypatch.context() as fault:
        fault.setattr(delegate, "attach_selected_documents", busy)
        startup = json.loads(bootstrap_before_context(nanny, session, dispatch))
    assert startup["status"] == "configured_session_startup_fault", startup
    assert startup["startup"]["definitely_unrun"] is True


@pytest.mark.parametrize("restored, selection, expected", [
    pytest.param(False, {}, [0], id="omitted"),
    pytest.param(True, {}, [0], id="nanny-restored-unrun"),
    pytest.param(False, {"knowledge_notes": []}, [], id="explicit-none"),
    pytest.param(False, {"knowledge_notes": [NAMED[1]]}, [1], id="explicit-reselection"),
    pytest.param(False, {"subagent_id": "session-builder", "access": "readonly", "prompt": "Independent request."},
                 None, id="explicit-actor-is-new-work"),
])
def test_scheduled_notes_reach_the_first_physical_start_after_unrun_refusal(
        tmp_path, monkeypatch, named_session, restored, selection, expected):
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_bootstrap_identity import read_identity
    from ouroboros.subagent_bootstrap import bootstrap_before_context
    from ouroboros.subagent_runtime import delegate_start_entry

    engine, revisions, scheduled, dispatch = named_session
    session = scheduled(knowledge_notes=[NAMED[0]])
    nanny = _child(tmp_path, session)
    _bootstrap_with_unrun_document_refusal(nanny, session, dispatch, monkeypatch)
    assert not engine.requests and not read_identity(tmp_path, nanny.task_id)
    if restored:
        nanny = _child(tmp_path, session)
        wake = json.loads(bootstrap_before_context(nanny, {**session, "_working_recovery": {}}, dispatch))
        assert wake["continuation"]["delegated_runs_started"] == 0 and not engine.requests, wake

    first = json.loads(delegate_start_entry(nanny, **selection).text)
    assert first["status"] == "started", first
    [request] = engine.requests
    invocation = custody.invocation_record(tmp_path, first["invocation_id"])
    if expected is None:
        assert request["prompt"] == selection["prompt"]
        assert "named_notes" not in first and "named_notes" not in invocation
        assert "## Named knowledge notes" not in request["instructions"]
        return
    assert request["prompt"] == compile_external_work_order(session)
    assert not read_identity(tmp_path, nanny.task_id), "a model-issued start does not claim the automatic slot"
    sent = []
    for index, title in enumerate(("Alpha plan", "Beta rules")):
        topic = NAMED[index]["topic"]
        block = _named_block(revisions, title, topic)
        assert (block in request["instructions"]) == (index in expected)
        if index in expected:
            revision, text = revisions[topic]
            sent.append({**NAMED[index], "revision": revision, "chars": len(text)})
    assert first.get("named_notes") == {"sent": sent}
    assert invocation["named_notes"] == first["named_notes"]


@pytest.mark.parametrize("state, expected_reason", [
    ("manual", ""), ("unissued", ""), ("identical", ""), ("mismatch", "source_digest_mismatch"),
    ("unreadable", "source_identity_unverifiable"), ("ambiguous", "source_identity_unverifiable"),
    ("incomplete", "source_identity_unverifiable"),
])
def test_a_manual_start_serves_the_brief_its_saved_fingerprint_proves(tmp_path, monkeypatch, state, expected_reason):
    """Read an archived tea form and custody facts; no submission or session is executed."""
    from ouroboros.delegate_custody import RunCustody

    actor = {"selected_subagent_id": "tea-reader", "config_fingerprint": "tea-config"}
    record = {**SNAPSHOT_TASK, "configured_subagent": {**actor, "route": {"kind": "agent_session"}},
              ow.FIELD: [{"source": "owner_mailbox", "text": "Green tea",
                          "answer_input": {"submitted_values": {"tea": "Green tea"}}}]}
    old_section = (f"{LAUNCHED_HEADING}\n{LAUNCHED_FRAME}\n"
                   "[owner · owner_mailbox]\nGreen tea\n"
                   '[Host record: submitted fields (JSON): {"tea": "Green tea"}]')
    historical = SNAPSHOT_TEXT.replace("\n\nEXPECTED OUTPUT", f"\n\n{old_section}\n\nEXPECTED OUTPUT", 1)
    if state == "identical":
        # Keep this a pre-change scheduling record; without form rows both renderers produce the same bytes.
        del record[ow.FIELD]
        historical = SNAPSHOT_TEXT
    current = compile_external_work_order(record)
    if state == "identical":
        from ouroboros.subagent_work_order import work_order_versions

        assert list(work_order_versions(record)) == [(SNAPSHOT_SHA, SNAPSHOT_TEXT)] * 2
        assert current == historical
    else:
        assert current != historical and "independently entered fields: not recorded" in current
    saved, newer = (hashlib.sha256(text.encode("utf-8")).hexdigest() for text in (historical, current))
    independent = hashlib.sha256(b"List the herbal teas on the menu.").hexdigest()

    def snapshot(_root, task_id):
        assert task_id == record["id"]
        if state == "unreadable":
            raise OSError("custody unavailable")
        candidates = {"manual": (independent, saved, saved), "unissued": (), "identical": (independent,),
                      "mismatch": (independent,), "ambiguous": (saved, newer), "incomplete": ("",)}[state]
        runs = {str(index): RunCustody(run_id=str(index), task_id=task_id,
                                      work_order_fingerprint=digest, **actor)
                for index, digest in enumerate(candidates)}
        pending = [{**actor, "continuation_of": "earlier-tea-run", "work_order_fingerprint": newer}]
        return {"runs": runs, "pending": pending}

    monkeypatch.setattr("ouroboros.delegate_custody_current.task_snapshot", snapshot)
    projected, reason = work_order_source_projection(record, 0, max(len(historical), len(current)),
                                                    identity_drive=tmp_path)
    assert reason == expected_reason
    if state in ("manual", "unissued", "identical"):
        assert projected["text"] == (historical if state == "manual" else current)
        assert projected["complete_sha256"] == (saved if state == "manual" else newer)
    else:
        assert projected is None


def test_markerless_initial_receipt_accepts_the_distinct_legacy_form_fingerprint(tmp_path, monkeypatch):
    """Observe historical invocation metadata without starting or replaying a session."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    from ouroboros import delegate_bootstrap_identity as identity
    from ouroboros import delegate_custody_current, delegate_invocation
    from ouroboros.subagent_work_order import work_order_versions

    actor = {"selected_subagent_id": "tea-reader", "config_fingerprint": "tea-config"}
    record = {**SNAPSHOT_TASK, "configured_subagent": {**actor, "route": {"kind": "agent_session"}},
              ow.FIELD: [{"source": "owner_mailbox", "text": "Green tea",
                          "answer_input": {"submitted_values": {"tea": "Green tea"}}}]}
    (current, _), (historical, _) = work_order_versions(record)
    assert current != historical
    bootstrap = {**actor, "work_order_fingerprint": current, "legacy_work_order_fingerprint": historical,
                 "exact_start_pending": True}
    task_id = record["id"]
    ctx = SimpleNamespace(task_id=task_id, drive_root=tmp_path, budget_drive_root=str(tmp_path))
    invocation_id = "archived-tea-invocation"
    pending = {**actor, "invocation_id": invocation_id, "work_order_fingerprint": historical}
    assert identity.read_identity(tmp_path, task_id) == {}
    monkeypatch.setattr(identity.custody, "actor_decision_lock", lambda *_a: nullcontext())
    monkeypatch.setattr(identity.custody, "custody_log_unreadable", lambda _drive: False)

    def task_snapshot(drive, selected_task):
        assert (drive, selected_task) == (tmp_path, task_id)
        return {"runs": {}, "pending": [pending]}

    def invocation_snapshot(drive, ids):
        assert (drive, ids) == (tmp_path, [invocation_id])
        return {invocation_id: ({"state": "pending"}, {})}

    monkeypatch.setattr(delegate_custody_current, "task_snapshot", task_snapshot)
    monkeypatch.setattr(delegate_invocation, "snapshot", invocation_snapshot)
    assert identity.initial_receipt(ctx, bootstrap) == {
        "status": "initial_invocation_recorded", "invocation_id": invocation_id,
        "invocation_state": "pending", "run_id": "", "physical_start": "not_repeated",
        "retry_of": invocation_id,
    }
    assert bootstrap["initial_invocation_id"] == invocation_id and not bootstrap["exact_start_pending"]
    assert identity.read_identity(tmp_path, task_id) == {}

@pytest.mark.parametrize("restored", [False, True], ids=["live", "restored"])
@pytest.mark.parametrize("continuation", ["no-continuation", "continued", "pending-continuation"])
def test_independent_run_does_not_consume_scheduled_notes(tmp_path, monkeypatch, named_session, restored, continuation):
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_bootstrap_identity import read_identity
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.subagent_bootstrap import bootstrap_before_context
    from ouroboros.subagent_runtime import delegate_start_entry

    engine, revisions, scheduled, dispatch = named_session
    session = scheduled(knowledge_notes=[NAMED[0]])
    nanny = _child(tmp_path, session)
    _bootstrap_with_unrun_document_refusal(nanny, session, dispatch, monkeypatch)
    separate = json.loads(delegate_start_entry(
        nanny, subagent_id="session-builder", access="readonly", prompt="Independent request.").text)
    assert separate["status"] == "started" and "named_notes" not in separate, separate
    [independent] = engine.requests
    assert "## Named knowledge notes" not in independent["instructions"]
    assert custody.emit(tmp_path, custody.SETTLED, {"run_id": separate["run_id"], "task_id": nanny.task_id,
                                                   "route": "codex", "state": "succeeded"})
    physical_runs = 1
    if continuation != "no-continuation":
        start_run = engine.start_run

        def lose_reply(*args, **kwargs):
            start_run(*args, **kwargs)
            raise ClaudexorUnavailable("daemon_unreachable", "Synthetic lost continuation reply.")

        with monkeypatch.context() as fault:
            if continuation == "pending-continuation":
                fault.setattr(engine, "start_run", lose_reply)
            followup = json.loads(delegate_start_entry(nanny, "Summarize its result.", continue_from=separate["run_id"]).text)
        if continuation == "continued":
            assert followup["status"] == "started", followup
            physical_runs += 1
            assert custody.emit(tmp_path, custody.SETTLED, {"run_id": followup["run_id"], "task_id": nanny.task_id,
                                                           "route": "codex", "state": "succeeded"})
        invocation = followup.get("invocation_id") or followup["pending_invocation_id"]
        assert custody.invocation_record(tmp_path, invocation)["continuation_of"] == separate["run_id"]
        assert "## Named knowledge notes" not in engine.requests[-1]["prompt"] + engine.requests[-1]["instructions"]
    assert not read_identity(tmp_path, nanny.task_id)
    before = list(engine.requests)
    if restored:
        nanny = _child(tmp_path, session)
        wake = json.loads(bootstrap_before_context(nanny, {**session, "_working_recovery": {}}, dispatch))
        assert wake["continuation"]["delegated_runs_started"] == physical_runs and engine.requests == before, wake
    assert nanny._configured_actor_bootstrap["physical_started"] is True

    # An unrelated pending run does not prohibit a new prompt; it does fence an empty replacement.
    prompt = "Proceed with the scheduled task." if continuation == "pending-continuation" else ""
    assigned = json.loads(delegate_start_entry(nanny, prompt).text)
    assert assigned["status"] == "started", assigned
    assert engine.requests[:-1] == before
    request = engine.requests[-1]
    assert request["prompt"] == compile_external_work_order(session)
    assert _named_block(revisions, "Alpha plan", "alpha-plan") in request["instructions"]
    assert custody.invocation_record(tmp_path, assigned["invocation_id"])["named_notes"] == assigned["named_notes"]
    assert custody.emit(tmp_path, custody.SETTLED, {"run_id": assigned["run_id"], "task_id": nanny.task_id,
                                                   "route": "codex", "state": "failed"})
    replacement = json.loads(delegate_start_entry(nanny, prompt).text)
    assert replacement["status"] == "started" and "named_notes" not in replacement, replacement
    assert len(engine.requests) == len(before) + 2 and "## Named knowledge notes" not in engine.requests[-1]["instructions"]


@pytest.mark.parametrize("saved, explicit", [
    pytest.param([NAMED[0]], {}, id="initial-selection-unknown"),
    pytest.param(None, {}, id="ordinary-start-no-selection"),
    pytest.param([], {}, id="empty-saved-selection"),
    pytest.param([NAMED[0]], {"knowledge_notes": []}, id="explicit-empty"),
    pytest.param([NAMED[0]], {"knowledge_notes": [NAMED[1]]}, id="fresh-selection"),
])
def test_only_a_start_that_depends_on_saved_notes_needs_readable_initial_custody(
        tmp_path, monkeypatch, named_session, saved, explicit):
    from ouroboros import delegate_bootstrap_identity
    from ouroboros.subagent_runtime import delegate_start_entry

    engine, revisions, scheduled, dispatch = named_session
    session = scheduled(knowledge_notes=saved)
    nanny = _child(tmp_path, session)
    _bootstrap_with_unrun_document_refusal(nanny, session, dispatch, monkeypatch)
    reads = []

    def unreadable(_ctx, _bootstrap):
        reads.append("initial custody")
        raise OSError("Synthetic temporary read failure.")

    with monkeypatch.context() as fault:
        fault.setattr(delegate_bootstrap_identity, "initial_receipt", unreadable)
        result = json.loads(delegate_start_entry(nanny, **explicit).text)
    assert reads == ["initial custody"]
    if saved and not explicit:
        assert result["status"] == "refused" and result["reason"] == "initial_invocation_unknown"
        assert not result.get("definitely_unrun") and not engine.requests, result
        result = json.loads(delegate_start_entry(nanny).text)
    assert result["status"] == "started", result
    [request] = engine.requests
    selected = explicit.get("knowledge_notes", saved)
    if selected:
        entry, = selected
        revision, text = revisions[entry["topic"]]
        assert text in request["instructions"]
        assert result["named_notes"] == {"sent": [{**entry, "revision": revision, "chars": len(text)}]}
    else:
        assert "## Named knowledge notes" not in request["instructions"]
        assert result.get("named_notes") == ({"sent": []} if explicit else None)


@pytest.mark.parametrize("start_by", ["host", "nanny"])
def test_pending_initial_request_does_not_hand_notes_to_a_new_request(tmp_path, monkeypatch, named_session, start_by):
    from ouroboros.delegate_bootstrap_identity import read_identity
    from ouroboros.subagent_bootstrap import bootstrap_before_context
    from ouroboros.subagent_runtime import delegate_start_entry

    engine, revisions, scheduled, dispatch = named_session
    session = scheduled(knowledge_notes=[NAMED[0]])
    nanny = _child(tmp_path, session)
    engine.fail_first = True
    if start_by == "host":
        startup = json.loads(bootstrap_before_context(nanny, session, dispatch))
        pending = startup["startup"]["pending_invocation_id"]
        assert read_identity(tmp_path, nanny.task_id)["invocation_id"] == pending
    else:
        _bootstrap_with_unrun_document_refusal(nanny, session, dispatch, monkeypatch)
        pending = json.loads(delegate_start_entry(nanny).text)["pending_invocation_id"]
        assert not read_identity(tmp_path, nanny.task_id), "only ordinary custody records this model-issued start"
    [request] = engine.requests
    assert _named_block(revisions, "Alpha plan", "alpha-plan") in request["instructions"]

    refused = json.loads(delegate_start_entry(nanny).text)
    assert refused["reason"] == "replacement_requires_settlement" and engine.requests == [request]
    # A new ordinary request is not a replay of the pending one and does not inherit its selection.
    new = json.loads(delegate_start_entry(nanny, prompt="Check a different aspect.").text)
    assert new["status"] == "started" and new["invocation_id"] != pending
    assert "named_notes" not in new and "ALPHA_DETAIL" not in engine.requests[1]["instructions"]


def test_schedule_names_the_notes_in_its_receipt_and_refuses_one_it_cannot_resolve_before_queueing(tmp_path, monkeypatch):
    """Both directions at scheduling. An address that does not resolve is refused before anything is queued, with
    the call that works and the global note where one exists; spellings that mean the same are taken and said. A
    session child's receipt lists the initial default; an API child's names them as its own
    knowledge_read calls and sends no text, and its first input carries one block of addresses, byte for byte
    the input it gets without them plus that block."""
    from ouroboros.knowledge import resolve_knowledge_address, write_knowledge_note
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.subagent_work_order import named_notes_block
    from ouroboros.tools import control
    from supervisor.events_subagent_admission import _compose_subagent_text
    from tests.test_available_subagents_runtime import _api_row, _session_row, _settings

    monkeypatch.setattr(control, "load_settings", lambda: _settings(_api_row(), _session_row()))
    _write_notes(tmp_path)
    root = _root(tmp_path)
    from ouroboros import knowledge

    def no_read(*_args, **_kwargs):
        pytest.fail("bad argument shapes must be refused before reading a note")

    with monkeypatch.context() as check:
        check.setattr(knowledge, "read_knowledge_note", no_read)
        bad = control._schedule_task(root, subagent_id="session-builder", objective="Judge", expected_output="Verdict",
                                     mode="not-a-mode", knowledge_notes=[NAMED[0], {"topic": 7},
                                                                        {"topic": "alpha-plan", "scope": 0}])
    assert "mode must be ask, plan or agent" in bad and "knowledge_notes 2={'topic': 7}: an object {topic, scope?}" in bad
    assert "knowledge_notes 3={'topic': 'alpha-plan', 'scope': 0}: an object" in bad and root.event_queue.empty()
    assert "knowledge_notes_invalid" in bad
    missing = control._schedule_task(root, subagent_id="session-builder", objective="Judge", expected_output="Verdict",
                                     knowledge_notes=[NAMED[0], {"topic": "no-such"}])
    assert missing.startswith("⚠️ TOOL_ARG_ERROR (schedule_subagent): knowledge_note_unresolved: "), missing
    assert ("knowledge_notes 2: no note 'no-such' on the global shelf; knowledge_list(scope='global') lists that "
            "shelf") in missing
    assert missing.endswith("The child was not queued.") and root.event_queue.empty()
    room = create_project(tmp_path, "quotas", name="Quotas")["chat_id"]
    bind_task_to_project(tmp_path, "root", "quotas", room, origin={"absent": "system"})
    assert write_knowledge_note(resolve_knowledge_address(tmp_path, "room-rules", "project:quotas"), "Rules.\n").ok
    elsewhere = control._schedule_task(root, subagent_id="session-builder", objective="Judge", expected_output="Verdict",
                                       knowledge_notes=[{"topic": "alpha-plan", "scope": "project:quotas"}])
    assert ("no note 'alpha-plan' on the project:quotas shelf; knowledge_list(scope='project:quotas') lists that "
            "shelf; a global note exists: {'topic': 'alpha-plan', 'scope': 'global'}") in elsewhere, elsewhere
    session = control._schedule_task(root, subagent_id="session-builder", objective="Judge", expected_output="Verdict",
                                     knowledge_notes=["room-rules", NAMED[0], {"topic": "room-rules", "scope": ""},
                                                      NAMED[1]])
    assert not session.startswith("⚠️"), session
    assert ("knowledge notes: room-rules (project:quotas), alpha-plan (global), beta-rules (global) "
            "(default for the initial session start only)") in session
    assert "knowledge_notes 1='room-rules' read as {'topic': 'room-rules'}" in session
    assert "knowledge_notes 3.scope='' ignored: this task's project shelf, else global" in session
    assert "knowledge_notes 3 names room-rules (project:quotas) again; it is carried once" in session
    assert root.event_queue.get_nowait()["knowledge_notes"][0] == {"topic": "room-rules", "scope": "project:quotas"}
    event, _stored, api = _schedule(root, objective="Judge", knowledge_notes=[NAMED[0]])
    assert event["knowledge_notes"] == api["metadata"]["knowledge_notes"] == [NAMED[0]]
    block = named_notes_block(event["knowledge_notes"], session=False)
    assert block == ("[NAMED KNOWLEDGE NOTES]\nThe parent named these knowledge notes for this work (knowledge_notes). "
                     "Their text is not in this input.\n- knowledge_read(topic='alpha-plan', scope='global')")
    fields = dict(role="", expected_output="figures", constraints="", context="Read the plan.")
    plain = _compose_subagent_text("Judge", **fields, selected_inputs=None)
    named = _compose_subagent_text("Judge", **fields, named_notes=event["knowledge_notes"])
    assert block in named and named.replace("\n\n" + block, "") == plain and "Alpha head." not in named
    assert plain == _compose_subagent_text("Judge", **fields, named_notes=None, session=True), "byte for byte"
    told = control._schedule_task(root, subagent_id="api-builder", objective="Judge", expected_output="Verdict",
                                  knowledge_notes=[NAMED[0]])
    assert ("knowledge notes: alpha-plan (global) named; this child reads them itself: "
            "knowledge_read(topic='alpha-plan', scope='global'); no text sent") in told, told
    assert named_notes_block(None, session=False) == "" == named_notes_block([], session=True)


@pytest.mark.parametrize("binding, measures_length", [({"end_char": 3}, True), ({"view": "outline"}, False)])
def test_schedule_checks_both_readers_before_handing_on_an_address(tmp_path, monkeypatch, binding, measures_length):
    from ouroboros import delegate_readonly_inputs, knowledge
    from ouroboros.tools import control

    root = _root(tmp_path)
    _write_notes(tmp_path)
    actual_read, reads = knowledge.read_knowledge_note, []
    monkeypatch.setattr(knowledge, "read_knowledge_note", lambda address: reads.append(address.topic) or actual_read(address))
    tried = []

    def checked(reader, tool, args):
        tried.append(reader.task_id)
        return args if reader is root else {**args, **binding}

    with monkeypatch.context() as restricted:
        restricted.setattr(delegate_readonly_inputs, "require_selected_tool", checked)
        reply = control._schedule_task(root, subagent_id="api-builder", objective="Judge", expected_output="Verdict",
                                       knowledge_notes=[NAMED[0]])
        assert "does not select the whole current note" in reply and "Alpha plan" not in reply
        assert root.event_queue.empty() and len(tried) == 2 and tried[0] == root.task_id
        assert reads == (["alpha-plan"] if measures_length else [])
    reads.clear()
    event, _stored, _payload = _schedule(root, knowledge_notes=[NAMED[0]])
    assert event["knowledge_notes"] == [NAMED[0]] and reads == ["alpha-plan"]


def test_a_presence_bound_caller_hands_on_only_the_notes_its_own_knowledge_read_may_read(tmp_path, monkeypatch):
    """The Presence floor, both directions: a caller without a ceiling is never refused by it; under a ceiling
    without knowledge_read the address is refused with that guard's own text; a ceiling that grants it passes."""
    from ouroboros.presence_authority import (PresenceCapabilityCeiling, PresenceResourceGrant, PresenceToolGrant,
                                              presence_ceiling_payload)
    from ouroboros.subagent_work_order import NamedNoteError, named_note_arguments, resolve_named_notes

    _write_notes(tmp_path)
    root = _root(tmp_path)
    selection = named_note_arguments([NAMED[0]])
    assert resolve_named_notes(root, selection) == ([NAMED[0]], [])

    def ceiling(*tools):
        return {**root.task_contract, "capability_ceiling": presence_ceiling_payload(PresenceCapabilityCeiling(
            skill_name="reader", skill_content_hash="a" * 64, profile_fingerprint="b" * 64, state_fingerprint="c" * 64,
            selection_fingerprint="d" * 64, model_slot="main", inline_max_rounds=5,
            tool_grants=tuple(PresenceToolGrant(name, ()) for name in tools),
            resource_grants=(PresenceResourceGrant("runtime_data", ("read",), "."),), digest="0" * 64))}

    root.task_contract = ceiling("delegate_start", "read_file")
    with pytest.raises(NamedNoteError) as refused:
        resolve_named_notes(root, selection)
    assert "PRESENCE_CAPABILITY_BLOCKED: 'knowledge_read' is outside" in refused.value.detail
    root.task_contract = ceiling("delegate_start", "knowledge_read")
    assert resolve_named_notes(root, selection) == ([NAMED[0]], [])


def test_a_direct_start_carries_the_named_notes_records_them_and_a_retry_replays_its_bytes(tmp_path, monkeypatch):
    """The direct ``delegate_start`` path, both directions. An address that does not resolve is refused before
    the engine is touched (definitely unrun); the start's instructions hold each named note whole, its row keeps
    them by address and revision (no text), its receipt says what was sent; retry_of with knowledge_notes is a
    selector conflict, and a retry replays the recorded bytes (a note deleted since does not change them) and
    states the recorded fact. The terminal line names a note a start could not read, and is silent without one."""
    from types import SimpleNamespace

    from ouroboros import claudexor_daemon, delegate_custody as custody, knowledge
    from ouroboros.helper_receipt import run_result_line
    from ouroboros.tool_access_paths import canonical_data_root
    from tests.test_delegate_input_files import Recording, _ctx, _start

    ctx, _engine = _ctx(tmp_path, monkeypatch)
    data = canonical_data_root(ctx)
    revisions = _write_notes(data)
    engine = Recording(fail_first=True)
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: engine)
    invalid = _start(ctx, knowledge_notes={"topic": "alpha-plan"})
    assert invalid["reason"] == "knowledge_notes_invalid" and invalid["host_code"] == "TOOL_ARG_ERROR", invalid
    assert invalid["knowledge_notes"] == "invalid" and invalid["definitely_unrun"] is True
    refused = _start(ctx, knowledge_notes=[NAMED[0], {"topic": "no-such"}])
    assert refused["reason"] == "knowledge_note_unresolved" and refused["definitely_unrun"] is True, refused
    assert refused["host_code"] == "TOOL_REPORTED_FAILURE" and refused["knowledge_notes"] == "unresolved"
    assert ("knowledge_notes 2: no note 'no-such' on the global shelf; knowledge_list(scope='global') lists that "
            "shelf") in refused["detail"] and engine.requests == []
    reads, read_note = [], knowledge.read_knowledge_note

    def read_once(address, **kwargs):
        reads.append(address.topic)
        note = read_note(address, **kwargs)
        if address.topic == "alpha-plan":
            address.path.write_text("# An edit after capture\n", encoding="utf-8")
        return note

    monkeypatch.setattr(knowledge, "read_knowledge_note", read_once)
    lost = _start(ctx, knowledge_notes=[*NAMED, NAMED[0]])
    assert reads == ["alpha-plan", "beta-rules"], reads
    invocation = lost["pending_invocation_id"]
    [request] = engine.requests
    sent = [{**entry, "revision": revisions[entry["topic"]][0], "chars": len(revisions[entry["topic"]][1])}
            for entry in NAMED]
    assert (_named_block(revisions, "Alpha plan", "alpha-plan") + "\n\n" + _named_block(revisions, "Beta rules",
                                                                                         "beta-rules")) in request["instructions"]
    assert custody.invocation_record(ctx.drive_root, invocation)["named_notes"] == {"sent": sent}
    conflict = _start(ctx, retry_of=invocation, prompt="", subagent_id=None, access=None, knowledge_notes=NAMED)
    assert conflict["reason"] == "retry_selector_conflict", conflict
    (data / "memory" / "knowledge" / "alpha-plan.md").unlink()
    retried = _start(ctx, retry_of=invocation, prompt="", subagent_id=None, access=None)
    assert retried["status"] == "started" and engine.requests[1] == engine.requests[0], retried
    line = "knowledge notes sent: " + ", ".join(
        f"{row['topic']} (global)@{row['revision'][:12]} {row['chars']} chars" for row in sent)
    assert line in retried["note"], retried["note"]
    assert retried["named_notes"] == {"sent": sent}
    bound = _start(ctx, retry_of=invocation, prompt="", subagent_id=None, access=None)
    assert bound["reason"] == "invocation_already_started" and bound["run_id"] == retried["run_id"], bound
    assert bound["named_notes"] == retried["named_notes"] and len(engine.requests) == 2
    assert reads == ["alpha-plan", "beta-rules"], "neither kind of retry reopens the notes"
    ctx.task_metadata["knowledge_notes"] = [NAMED[0]]  # unrelated to every direct start, even in the same task
    fresh = _start(ctx, knowledge_notes=[NAMED[1]])
    assert fresh["status"] == "started" and "ALPHA_DETAIL" not in engine.requests[2]["instructions"]
    assert (f"\nprepared: sent: prompt 28 + host instructions {len(engine.requests[2]['instructions'])} chars; knowledge "
            f"notes sent: beta-rules (global)@{sent[1]['revision'][:12]} {sent[1]['chars']} chars") in fresh["note"]
    assert "knowledge notes" not in _start(ctx)["note"], "a start that names none says nothing of them"
    empty = _start(ctx, knowledge_notes=[])
    assert empty["named_notes"] == {"sent": []} and "knowledge notes sent: none" in empty["note"]
    assert "## Named knowledge notes" not in engine.requests[-1]["instructions"]
    gap = {"gaps": [{**NAMED[0], "reason": "FileNotFoundError"}], "sent": sent[1:]}
    terminal = run_result_line(ctx, SimpleNamespace(run_id="r1", access="readonly", request_event={"named_notes": gap}),
                               {"effective": "readonly"})
    assert ("knowledge note alpha-plan (global) named, not readable at this start (FileNotFoundError); not sent "
            "[prepared]") in terminal
    quiet = run_result_line(ctx, SimpleNamespace(run_id="r1", access="readonly",
                                                 request_event={"named_notes": {"sent": sent}}), {"effective": "readonly"})
    assert "knowledge note" not in quiet


@pytest.mark.parametrize("denied", [True, False], ids=["receiver-denied", "source-unreadable"])
def test_named_note_handoff_rechecks_read_authority_and_distinguishes_a_source_gap(
        tmp_path, monkeypatch, named_session, denied):
    from ouroboros import delegate_readonly_inputs, knowledge
    from ouroboros.subagent_bootstrap import bootstrap_before_context

    engine, _revisions, scheduled, dispatch = named_session
    session = scheduled(knowledge_notes=NAMED)
    nanny = _child(tmp_path, session)
    original_read, guard = knowledge.read_knowledge_note, delegate_readonly_inputs.require_selected_tool
    alpha_reads = []

    def read(address, **kwargs):
        if address.topic == "alpha-plan":
            alpha_reads.append(address)
            if not denied:
                raise OSError("synthetic read failure at handoff")
        return original_read(address, **kwargs)

    def permitted(reader, tool, args):
        if denied and reader is nanny and args["topic"] == "alpha-plan":
            raise PermissionError("synthetic recipient refusal at handoff")
        return guard(reader, tool, args)

    monkeypatch.setattr(knowledge, "read_knowledge_note", read)
    monkeypatch.setattr(delegate_readonly_inputs, "require_selected_tool", permitted)
    started = bootstrap_before_context(nanny, session, dispatch)
    if denied:
        assert started == "", "a definite automatic refusal ends before a model turn"
        result = nanny._configured_startup_refusal
        assert result["reason"] == "knowledge_note_unresolved", result
        assert "synthetic recipient refusal" in result["detail"] and "Alpha plan" not in result["detail"]
        assert not alpha_reads and not engine.requests
    else:
        result = json.loads(started)["startup"]
        assert result["status"] == "started" and len(alpha_reads) == 1, result
        assert result["named_notes"]["gaps"] == [{**NAMED[0], "reason": "OSError"}]
        [body] = engine.requests
        assert "BETA_MORE" in body["instructions"] and "ALPHA_DETAIL" not in body["instructions"]


def test_scheduling_does_not_claim_archived_or_malformed_notes_were_delivered(tmp_path, named_session):
    from ouroboros.subagent_bootstrap import bootstrap_before_context
    from ouroboros.tools import control

    engine, _revisions, scheduled, dispatch = named_session
    shelf = tmp_path / "memory" / "knowledge"
    archived = "---\narchive: {at: '2026-11-22', reason: superseded}\n---\n# Archived example\nWhole archived text.\n"
    malformed = "---\ntitle: [\n---\nWhole malformed example.\n"
    (shelf / "alpha-plan.md").write_bytes(archived.encode("utf-8"))
    (shelf / "beta-rules.md").write_bytes(malformed.encode("utf-8"))
    root = _root(tmp_path)
    receipt = control._schedule_task(root, subagent_id="api-builder", objective="Judge", expected_output="Verdict",
                                     knowledge_notes=NAMED)
    assert "no text sent" in receipt and "carried whole" not in receipt
    assert "metadata unavailable" not in receipt and "archived" not in receipt
    event = root.event_queue.get_nowait()
    assert event["knowledge_notes"] == NAMED
    session = scheduled(knowledge_notes=NAMED)
    archived = archived.replace("Whole archived text.", "Edited but still archived.")
    (shelf / "alpha-plan.md").write_bytes(archived.encode("utf-8"))
    result = json.loads(bootstrap_before_context(_child(tmp_path, session), session, dispatch))["startup"]
    assert result["status"] == "started"
    [request] = engine.requests
    for entry, text, state in zip(NAMED, (archived, malformed), ("state archived", "metadata unavailable")):
        revision = hashlib.sha256(text.encode()).hexdigest()
        assert f"Revision: {revision} ({state}, {len(text)} chars)\n\n{text}" in request["instructions"]
        assert {**entry, "revision": revision, "chars": len(text)} in result["named_notes"]["sent"]


@pytest.mark.parametrize("binding, accepted", [
    pytest.param({"end_char": 1024, "version": "current"}, True, id="clamped-eof-and-current-pin"),
    pytest.param({"topic": "alpha-plan", "version": "current"}, True, id="shelf-casing-and-current-pin"),
    pytest.param({"topic": "alpha-plan", "version": "b" * 64}, False, id="shelf-casing-keeps-revision-limit"),
    pytest.param({"start_char": 0, "end_char": 0, "version": "   "}, True, id="semantic-whole-defaults"),
    pytest.param({"end_char": 3}, False, id="partial-range"),
    pytest.param({"version": "b" * 64}, False, id="revision-does-not-match"),
    pytest.param({"end_char": "0"}, False, id="invalid-range"),
])
def test_named_note_capture_uses_the_semantic_whole_current_read(tmp_path, monkeypatch, binding, accepted):
    from dataclasses import replace

    from ouroboros import delegate_readonly_inputs, knowledge
    from ouroboros.tool_access_paths import canonical_data_root
    from ouroboros.tools.knowledge import _knowledge_read
    from tests.test_delegate_input_files import _ctx, _start

    ctx, engine = _ctx(tmp_path, monkeypatch)
    rev, text = _write_notes(canonical_data_root(ctx))["alpha-plan"]
    bound = {**binding, "version": rev} if binding.get("version") == "current" else binding
    selected = NAMED[0]
    if "topic" in bound:
        selected = {**selected, "topic": "Alpha-Plan"}
        shelf_spelling = knowledge.shelf_spelling
        monkeypatch.setattr(knowledge, "shelf_spelling", lambda address: replace(address, topic="alpha-plan")
                            if address.topic == "Alpha-Plan" else shelf_spelling(address))

    def reader_binding(_ctx, _tool, args):
        # The caller's first read can be pinned even when its canonical-address recheck is not.
        return {**args, **bound} if args["topic"] == selected["topic"] else args

    monkeypatch.setattr(delegate_readonly_inputs, "require_selected_tool", reader_binding)
    if accepted:
        assert _knowledge_read(ctx, **{**NAMED[0], **bound}).endswith(text)
    result = _start(ctx, knowledge_notes=[selected])
    if accepted:
        [body] = engine.requests
        assert text in body["instructions"]
        assert result["named_notes"] == {"sent": [{**NAMED[0], "revision": rev, "chars": len(text)}]}
    else:
        assert result["reason"] == "knowledge_note_unresolved" and result["definitely_unrun"] is True
        assert not engine.requests and rev not in result["detail"] and "Alpha plan" not in result["detail"]


@pytest.mark.parametrize("folderless", [False, True], ids=["selected-folder", "folderless-project"])
def test_address_only_schedule_uses_resolved_reader_and_does_not_require_transfer(tmp_path, monkeypatch, folderless):
    from ouroboros import knowledge, protected_artifacts
    from ouroboros.tool_access import active_tool_profile
    from ouroboros.tools import control
    from tests.test_available_subagents_runtime import _api_row, _session_row, _settings

    monkeypatch.setattr(control, "load_settings", lambda: _settings(_api_row(), _session_row()))
    root = _root(tmp_path)
    selected, ignored = tmp_path / "selected", tmp_path / "ignored"
    selected.mkdir()
    _write_notes(tmp_path)
    observations = []

    def policy(reader, target, operation, binding, **_kwargs):
        if reader is not root:
            assert target.name == "alpha-plan.md"
            observations.append((reader, operation, binding.base_path))
            if operation != "read_bytes":
                return "Synthetic transfer refusal."
        return ""

    monkeypatch.setattr(protected_artifacts, "block_reason_for_path", policy)
    options = dict(write_root=str(ignored), knowledge_notes=[NAMED[0]], access="workspace_write")
    if folderless:
        root.project_id = "room"
        root.task_metadata["resource_intent"] = {"kind": "explicit_none"}
    else:
        options["workspace_root"] = str(selected)
    event, _stored, _payload = _schedule(root, **options)
    assert event["knowledge_notes"] == [NAMED[0]]
    assert {operation for _, operation, _ in observations} == {"read_bytes"}
    reader = observations[0][0]
    active = (reader.drive_root / "task_drives" / event["task_id"]) if folderless else selected
    assert {base for _, _, base in observations} == {tmp_path, active}
    assert reader.task_id == event["task_id"] and str(reader.drive_root) == event["drive_root"]
    assert reader.workspace_root == (None if folderless else selected)
    assert reader.task_metadata["resource_intent"] == event["resource_intent"]
    assert active_tool_profile(reader) == "local_readonly_subagent", "the API access argument is not its reader profile"
    observations.clear()

    def no_read(*_args, **_kwargs):
        pytest.fail("the policy must answer before reading this synthetic note")

    monkeypatch.setattr(knowledge, "read_knowledge_note", no_read)
    reply = control._schedule_task(root, subagent_id="session-builder", objective="Judge", expected_output="Verdict",
                                   **options)
    assert "Synthetic transfer refusal" in reply and root.event_queue.empty()
    assert any(operation == "copy" for _, operation, _ in observations)
    assert not observations[0][0].drive_root.exists(), "a refused selection does not provision an execution drive"


def test_a_work_order_frozen_before_typed_stamps_keeps_its_hash_and_new_ones_keep_honest_stamps(tmp_path):
    """A pre-update record without ``TYPED_STAMPS_FACT`` re-renders its exact launched stamp bytes for recovery,
    projection and ``canonical_work_order_source``; the scheduling fact alone switches on typed/receipt stamps."""
    from types import SimpleNamespace

    from ouroboros.delegate_recovery import _successor_binding_mismatch, authority_fingerprint_from_task
    from ouroboros.loop_messages import _record_owner_directive
    from ouroboros.owner_mailbox import KIND_QUIZ_CLOSED
    from ouroboros.safety_evidence import CLOSED_STAMP, UNKINDED_STAMP
    from ouroboros.task_results import write_task_result

    legacy_rows = [
        {"text": "Keep the quarterly totals in EUR.", "source": "owner_mailbox", "carrier": "ctx",
         "task_id": "root", "ts": "received 2026-10-04T09:00:00+00:00", "ref": "msg mail-old"},
        {"text": "Add the appendix table.", "source": "owner_mailbox", "carrier": "mailbox",
         "task_id": "root", "ts": "2026-10-04T09:05:00+00:00", "ref": "msg mail-raw"},
    ]
    blocks = (
        "[received 2026-10-04T09:00:00+00:00 · owner · owner_mailbox of task root · msg mail-old]\nKeep the quarterly totals in EUR.\n\n"
        "[2026-10-04T09:05:00+00:00 · owner · owner_mailbox of task root · msg mail-raw]\nAdd the appendix table."
    )
    expected_room, old_sha = "", ""
    for extra in ({}, {ow.ROOM_FIELD: []}):
        heading, frame = (ROOM_HEADING, ROOM_FRAME) if ow.ROOM_FIELD in extra else (LAUNCHED_HEADING, LAUNCHED_FRAME)
        expected_room = SNAPSHOT_TEXT.replace("\n\nEXPECTED OUTPUT", f"\n\n{heading}\n{frame}\n{blocks}\n\nEXPECTED OUTPUT")
        old_sha = hashlib.sha256(expected_room.encode("utf-8")).hexdigest()
        frozen = {**SNAPSHOT_TASK, "configured_subagent": {"route": {"kind": "agent_session"},
                  "selected_subagent_id": "codex-row", "config_fingerprint": "cfg-1"},
                  "metadata": {ow.FIELD: legacy_rows, **extra}}
        assert compile_external_work_order(frozen) == expected_room
        assert work_order_fingerprint(frozen) == old_sha
        binding = {"authority_fingerprint": authority_fingerprint_from_task(frozen), "actor_binding_source": "task_snapshot",
                   "config_fingerprint": "cfg-1", "selected_subagent_id": "codex-row", "work_order_fingerprint": old_sha}
        assert _successor_binding_mismatch(binding, frozen) == ""

    write_task_result(
        tmp_path, "kid1", "running", parent_task_id="root", root_task_id="root",
        objective=SNAPSHOT_TASK["objective"], context=SNAPSHOT_TASK["context"],
        expected_output=SNAPSHOT_TASK["expected_output"], constraints=SNAPSHOT_TASK["constraints"],
        task_contract=dict(SNAPSHOT_TASK["task_contract"]), **{ow.FIELD: legacy_rows, ow.ROOM_FIELD: []},
    )
    record = load_effective_task_result(tmp_path, "kid1", materialize_artifacts=False)
    projected, reason = work_order_source_projection(record, 0, len(expected_room))
    assert reason == "" and projected["text"] == expected_room and projected["complete_sha256"] == old_sha
    old_request = {
        "complete_sha256": old_sha, "complete_chars": len(expected_room),
        "source": {"kind": "task_result", "task_id": "kid1", "tool": "get_task_result",
                   "arguments": {"task_id": "kid1", "include_authority": True, "include_work_order_source": True},
                   "projection": "canonical_work_order"},
    }
    old_ctx = SimpleNamespace(task_id="kid1", task_metadata={ow.FIELD: legacy_rows, ow.ROOM_FIELD: []},
                              task_contract=dict(SNAPSHOT_TASK["task_contract"]), drive_root=tmp_path, budget_drive_root=tmp_path)
    newer_caller = SimpleNamespace(task_id="parent-new", task_metadata={TYPED_STAMPS_FACT: True},
                                   task_contract={}, drive_root=tmp_path, budget_drive_root=tmp_path)
    assert canonical_work_order_source(old_ctx, old_request) == (expected_room, "")
    assert canonical_work_order_source(newer_caller, old_request) == (expected_room, "")

    typed_task = {**SNAPSHOT_TASK, "metadata": {ow.FIELD: legacy_rows, ow.ROOM_FIELD: [], TYPED_STAMPS_FACT: True}}
    typed_rendered = compile_external_work_order(typed_task)
    assert f"[received 2026-10-04T09:00:00+00:00 · {UNKINDED_STAMP} · owner_mailbox of task root · msg mail-old]" in typed_rendered
    assert f"[received 2026-10-04T09:05:00+00:00 · {UNKINDED_STAMP} · owner_mailbox of task root · msg mail-raw]" in typed_rendered
    assert work_order_fingerprint(typed_task) != old_sha

    root = _root(tmp_path)
    _record_owner_directive(root, source="owner_mailbox", content="Unkinded follow-up", msg_id="mail-unk")
    _record_owner_directive(root, source="owner_mailbox", content="Question closed by the owner without an answer.",
                            msg_id="mail-closed", origin={"mail_kind": KIND_QUIZ_CLOSED})
    _event, _stored, payload = _schedule(root)
    rendered = compile_external_work_order(payload)
    assert f"[{UNKINDED_STAMP} · owner_mailbox of task root · msg mail-unk]\nUnkinded follow-up" in rendered
    assert f"[{CLOSED_STAMP} · owner_mailbox of task root · msg mail-closed]\nQuestion closed by the owner without an answer." in rendered
    assert f"[owner · owner_mailbox of task root · msg mail-1]\n{LATER}" in rendered


@pytest.mark.parametrize("nested", [False, True], ids=["flat-reader", "nested-reader"])
@pytest.mark.parametrize("sent", ["whole-copies", "no-words", "nested-no-words", "before-the-words", "older-declared"])
def test_another_tasks_frozen_order_is_its_own_row_and_nothing_of_the_readers(tmp_path, monkeypatch, sent, nested):
    """A reader scheduled with today's facts, its own words, room read, inputs, contract and folder reads another task's
    order back in the bytes it was sent with, and its digest still names them: one recorded before copies shared a body
    holds each whole, the message my human replied to included, under its frame; one says that no words were recorded;
    one is older than the words; a declared one is older than the fact that carries them. A row that is missing or
    cannot be read leaves no order, never one compiled from the reader's own work, which stays that reader's fallback."""
    from types import SimpleNamespace

    from ouroboros.subagent_work_order import FORM_AUTHORSHIP_FACT, WORK_ORDER_PROJECTION
    from ouroboros.task_results import write_task_result
    from tests.test_declared_owner_words import OLDER, OLDER_SHA
    from tests.test_owner_words import _raising

    said = {"text": ASKED, "source": "initial_user", "carrier": "origin", "task_id": "root", "ts": "2026-10-04T05:00:00+00:00",
            "ref": "chat 1 / opening", "row_sha256": "a" * 64}
    copies = {ow.FIELD: [said, {"text": ASKED, "source": ow.REPLY_TARGET, "carrier": "origin", "task_id": "root", "ts": "",
                                "ref": f"row:1@{said['ts']}#{'a' * 12}", "author": "User"}], ow.ROOM_FIELD: []}
    silent = {ow.ABSENT_FIELD: "initiator=consciousness", ow.ROOM_FIELD: [], ow.ROOM_GAPS_FIELD: []}
    record = {"whole-copies": {**SNAPSHOT_TASK, **copies}, "no-words": {**SNAPSHOT_TASK, **silent},
              "nested-no-words": {**SNAPSHOT_TASK, "metadata": silent}, "before-the-words": SNAPSHOT_TASK,
              "older-declared": OLDER}[sent]
    today = {TYPED_STAMPS_FACT: True, FORM_AUTHORSHIP_FACT: True, WORK_ORDER_PROJECTION: True, ow.ROOM_GAPS_FIELD: []}
    frozen = compile_external_work_order(record)
    digest = hashlib.sha256(frozen.encode("utf-8")).hexdigest()
    if sent == "whole-copies":
        assert ROOM_FRAME in frozen and frozen.count(ASKED) == 2
        assert compile_external_work_order({**record, **today}).count(ASKED) == 1
    elif sent.endswith("no-words"):
        assert "No words of my human are recorded for this work (host marker: initiator=consciousness)." in frozen
    else:
        assert digest == {"before-the-words": SNAPSHOT_SHA, "older-declared": OLDER_SHA}[sent]
    write_task_result(tmp_path, record["id"], "running", **{key: value for key, value in record.items() if key != "id"})

    own = {**today, DECLARED_WORDS_FACT: True, ow.FIELD: WORDS, ow.ROOM_FIELD: WORDS, ow.ROOM_GAPS_FIELD: ["[Host fact: a gap.]"],
           ow.SCHEDULE_FIELD: [{"source": ow.SCHEDULE_TEXT, "content": "The reader's schedule"}], "context": "The reader's brief"}
    reader = SimpleNamespace(task_id="parent-new", task_metadata={"metadata": own} if nested else own, workspace_mode="external_workspace",
                             workspace_root=tmp_path, task_contract={"objective": "The reader's work", "input_sources": "declared"},
                             task_constraint={"paths": ["reader"]}, drive_root=tmp_path, budget_drive_root=tmp_path)

    def read(task_id):
        source = {"kind": "task_result", "task_id": task_id, "tool": "get_task_result", "projection": "canonical_work_order",
                  "arguments": {"task_id": task_id, "include_authority": True, "include_work_order_source": True}}
        shown, reason = work_order_source_projection(_source_task_from_context(reader, task_id), 0, len(frozen))
        return canonical_work_order_source(reader, {"complete_sha256": digest, "complete_chars": len(frozen), "source": source}), (
            (shown or {}).get("text", ""), reason)

    assert read(record["id"]) == ((frozen, ""), (frozen, ""))
    unread = (("", "source_unavailable"), ("", "source_unavailable"))
    assert read("unwritten") == unread
    monkeypatch.setattr("ouroboros.task_status.load_effective_task_result", _raising(OSError("locked")))
    assert read(record["id"]) == unread
    assert _source_task_from_context(reader, reader.task_id)["task_contract"] == reader.task_contract

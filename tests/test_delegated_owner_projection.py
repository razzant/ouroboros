"""Source identity, not matching prose or transport keys, permits a one-input pointer."""
import json
import pathlib
import queue
from types import SimpleNamespace

import pytest

from ouroboros import dialogue_store
from ouroboros.chat_chain import format_address, row_address
from ouroboros.contracts.task_contract import build_task_contract
from ouroboros.delegated_owner_projection import (CONTINUE_SPANS, COPY_EVENT, COPY_WORDS, REPLY_ADDRESS, WORK_ORDER_PROJECTION,
                                                 _printed, copy_fields,
                                                 capture_rows, finish_spans, project_authority, project_objective,
                                                 project_rows, remember_span, row_version, span_fact, unseen_start_rows,
                                                 with_cited_events)
from ouroboros.loop_messages import _initialize_owner_directives, owner_source_sha256
from ouroboros.memory_view import _owner_words_block
from ouroboros.owner_mailbox import write_owner_message
from ouroboros.owner_relay import _member_identity, owner_row_source
from ouroboros.owner_words import (FIELD, OWNER_CARD_INPUT, REPLY_TARGET, cited_owner_basis, merged_corpus, safety_sources,
                                   words_block, words_stamp, work_words)
from ouroboros.project_dialogue import build_owner_message_ref
from ouroboros.subagent_work_order import (DECLARED_WORDS_FACT, _owner_words_section, assignment_instructions,
                                          compile_external_work_order, compiled_start_request, start_words_tail,
                                          work_order_versions)
from ouroboros.tools.registry import ToolContext
from tests._helper_owner_words_shared import ASKED, _copies, _drain, _one_api_actor, _root, _schedule  # noqa: F401

LATER = "Use the regional split\nfor every chart"
DIGEST = "a" * 64


def _ingress(tmp_path, text, client, ts):
    row = {"chat_id": 1, "direction": "in", "ts": ts, "text": text, "client_message_id": client}
    dialogue_store.append(tmp_path, "chat", row)
    return {**build_owner_message_ref(chat_id=1, client_message_id=client, ts=ts, text=text),
            "row_sha256": row_address(row)["row_sha256"]}


def _opened(tmp_path):
    opening = _ingress(tmp_path, ASKED, "opening", "2026-10-04T05:00:00+00:00")
    return opening, _root(tmp_path, metadata={"origin_message_ref": opening, "origin_message_text": ASKED})


def _cited_root(tmp_path, corpus):
    """A root a run started with cited words (start_task, schedule_followup): its corpus seeded as its loop seeds it."""
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, current_task_type="task")
    ctx.task_id, ctx.event_queue = "cited", queue.Queue()
    ctx.task_metadata = {"root_task_id": "cited", "objective_author": {"kind": "task", "task_id": "root"},
                         "owner_corpus": corpus}
    ctx.task_contract = build_task_contract({"id": "cited", "type": "task", "text": "Prepare the report"})
    _initialize_owner_directives(ctx, [{"role": "user", "content": "Prepare the report"}])
    return ctx


@pytest.mark.parametrize("source, text, count", [
    ("opening", ASKED, 1), ("legacy", ASKED, 2), ("other", ASKED, 2), ("opening", ASKED + " ", 2),
])
def test_mail_writer_then_direct_helper_and_native_child(tmp_path, source, text, count):
    opening = _ingress(tmp_path, ASKED, "opening", "2026-10-04T05:00:00+00:00")
    origin = (opening if source == "opening" else _ingress(
        tmp_path, ASKED, "other", "2026-10-04T06:00:00+00:00") if source == "other" else None)
    ctx = _root(tmp_path, metadata={"origin_message_ref": opening, "origin_message_text": ASKED})
    write_owner_message(tmp_path, text, "root", msg_id="chat 1 / opening", origin_message_ref=origin)
    _drain(ctx)
    evidence = {}
    direct = assignment_instructions(ctx, start_rows=evidence)
    assert _copies(direct) == count, direct  # the door's objective points at its recorded row in every case
    assert "(Host: full text in this input under [" in direct
    assert not start_words_tail(ctx, evidence)
    _event, _stored, payload = _schedule(ctx)
    native = _owner_words_block(payload, tmp_path)
    assert native.count(ASKED.splitlines()[0]) == count, native


def test_old_mail_key_is_not_a_source_identity(tmp_path):
    _opening, ctx = _opened(tmp_path)
    write_owner_message(tmp_path, ASKED, "root", msg_id="chat 1 / opening")
    _drain(ctx)
    assert _copies(assignment_instructions(ctx)) == 2


def test_an_objective_another_author_wrote_stays_whole(tmp_path):
    opening = _ingress(tmp_path, ASKED, "opening", "2026-10-04T05:00:00+00:00")
    ctx = _root(tmp_path, metadata={"origin_message_ref": opening, "origin_message_text": ASKED,
                                    "objective_author": {"kind": "ui_control", "control": "Retry"}})
    assert '"objective":' + json.dumps(ASKED) in assignment_instructions(ctx)


def test_a_cite_keeps_its_authority_and_shares_its_body_only_in_presentation(tmp_path):
    _opening, main = _opened(tmp_path)
    basis, error = cited_owner_basis(main, "quarterly report")
    assert not error and basis["basis"] == "cited" and basis["cited"] == "quarterly report" and basis["content"] == ASKED
    physical = dict(main._owner_directives[0])
    ctx = _cited_root(tmp_path, merged_corpus([physical], [basis]))
    assert len(ctx._owner_directives) == 2  # the corpus and its authority are unchanged
    assert _copies(assignment_instructions(ctx)) == 1
    sources = safety_sources(ctx)
    assert [row.get("basis") for row in sources] == [None, "cited"] and sources[1]["cited"] == "quarterly report"
    assert not any(COPY_EVENT in row for row in sources)  # Safety reads the rows it read before


@pytest.mark.parametrize("cite_address, physical_address, copies", [
    ("chat 1 / c2", {"chat_id": "1", "client_message_id": "c2"}, 1),  # the one row of this corpus at that address
    ("mail-7", {"chat_id": "1", "client_message_id": "c2"}, 2),  # a cite of a mailbox delivery id: no physical proof
    ("chat 1 / c2", {}, 2),  # the corpus copy names no address (an opening recorded by its digest alone)
])
def test_an_older_cite_names_its_event_only_through_an_addressed_row_of_its_own_corpus(
        tmp_path, cite_address, physical_address, copies):
    physical = {"source": "owner_mailbox", "content": LATER, "row_sha256": DIGEST, "ts": "2026-10-04T06:00:00+00:00",
                "mail_kind": "owner_text", **physical_address}
    cite = {"source": "owner_mailbox", "content": LATER, "cited": "regional split", "basis": "cited", "carried": True,
            "msg_id": cite_address}
    ctx = _cited_root(tmp_path, merged_corpus([physical], [cite]))
    assert _copies(assignment_instructions(ctx), LATER) == copies
    assert [row.get("basis") for row in safety_sources(ctx)] == [None, "cited"]


PHYSICAL = {"source": "owner_mailbox", "content": LATER, "row_sha256": DIGEST, "ts": "2026-10-04T06:00:00+00:00",
            "mail_kind": "owner_text", "chat_id": "1", "client_message_id": "c2"}
STRIPPED = {"source": "owner_mailbox", "content": LATER, "msg_id": "chat 1 / c2", "carried": True}


CITE = {**STRIPPED, "cited": "regional split", "basis": "cited"}


@pytest.mark.parametrize("first, middle, link, copies", [
    (CITE, "stripped", "continued", 1),  # a Continue: its predecessor_task_id edges back to the cite with its basis
    (CITE, "stripped", "started", 1),  # a task the continuer started: its host-recorded starter, then that line
    (CITE, "stripped", "unlinked", 2),  # no recorded starter: nothing to read back
    (CITE, "other_row", "started", 2),  # the starter holds another reply: not the same row
    (STRIPPED, "stripped", "started", 2),  # four fields from the start: a mail key, never a proven cite
    (CITE, "unreadable", "continued", 2),  # a broken line proves nothing
])
def test_a_cite_an_older_continue_stripped_names_its_event_only_through_its_own_line(
        tmp_path, first, middle, link, copies):
    """A cite each older Continue kept as four fields: read back over the line's recorded edges to the record holding
    it with its basis beside the same physical row; a task an episode of the line started begins at that episode."""
    from ouroboros.task_results import write_task_result

    write_task_result(tmp_path, "first", "completed", metadata={"owner_corpus": [dict(PHYSICAL), first]})
    if middle != "unreadable":
        held = {**STRIPPED, "content": LATER + "."} if middle == "other_row" else STRIPPED
        write_task_result(tmp_path, "middle", "completed", metadata={
            "continuation": {"predecessor_task_id": "first"}, "owner_corpus": [dict(PHYSICAL), dict(held)]})
    ctx = _cited_root(tmp_path, [dict(PHYSICAL), dict(STRIPPED)])
    ctx.task_metadata["objective_author"] = {
        "continued": {"kind": "continuation", "predecessor_task_id": "middle"},
        "started": {"kind": "task", "task_id": "middle"}, "unlinked": {"kind": "task"}}[link]
    if link == "continued":
        ctx.task_metadata["continuation"] = {"predecessor_task_id": "middle"}
    ctx._owner_directives = []
    _initialize_owner_directives(ctx, [{"role": "user", "content": "Prepare the report"}])
    assert _copies(assignment_instructions(ctx), LATER) == copies
    assert [row.get("basis") for row in safety_sources(ctx)] == [None, None]  # authority stays as the record left it


REPLY = "This one: before lunch"


def _replied(tmp_path, target, excerpt=False):
    """The owner's Reply to ``target`` as ingress keeps it: its row, its typed ref and the mail the writer records."""
    reference = {"address": format_address(row_address(target)), "chat_id": 1, "role": "user"}
    if excerpt:
        reference["excerpt"] = {"text": "regional split", "start_utf16": ASKED.index("regional split")}
    row = {"chat_id": 1, "direction": "in", "ts": "2026-10-04T07:00:00+00:00", "text": REPLY,
           "client_message_id": "reply", "reply_to": reference}
    dialogue_store.append(tmp_path, "chat", row)
    write_owner_message(tmp_path, REPLY, "root", msg_id="mail-reply", origin_message_ref=owner_row_source(row)[0],
                        client_message_id="reply", reply_reference=reference)


@pytest.mark.parametrize("target, excerpt, copies", [
    ("opening", False, 1), ("opening", True, 1),  # the whole row this input already shows
    ("resent", False, 2),  # the same words spoken again later: another row, absent from this input
    ("echo", False, 2),  # Ouroboros's own row holding the same words: another author
])
def test_a_reply_to_a_row_shown_whole_points_there_and_keeps_its_action(tmp_path, target, excerpt, copies):
    opening, ctx = _opened(tmp_path)
    rows = {"opening": {"chat_id": 1, "direction": "in", "ts": opening["ts"], "text": ASKED,
                        "client_message_id": "opening"},
            "resent": {"chat_id": 1, "direction": "in", "ts": "2026-10-04T06:00:00+00:00", "text": ASKED,
                       "client_message_id": "resent"},
            "echo": {"chat_id": 1, "direction": "out", "ts": "2026-10-04T06:00:00+00:00", "text": ASKED}}
    if target != "opening":
        dialogue_store.append(tmp_path, "chat", rows[target])
    _replied(tmp_path, rows[target], excerpt)
    _drain(ctx)
    text = assignment_instructions(ctx)
    assert _copies(text) == copies, text
    assert REPLY in text and "the message my human replied to" in text  # the action and the target's own stamp
    assert ('"regional split"' in text) is excerpt  # a selected passage stays its citation
    assert [row.get("source") for row in safety_sources(ctx)].count(REPLY_TARGET) == 0


def test_a_reply_target_points_only_at_identical_bytes_of_a_row_shown_whole():
    row = {"text": ASKED, "source": "initial_user", "task_id": "root", "ts": "2026-10-04T05:00:00+00:00",
           "ref": "chat 1 / opening", "row_sha256": DIGEST}
    target = {"text": ASKED, "source": REPLY_TARGET, "ref": f"row:1@{row['ts']}#{DIGEST[:12]}", "author": "User"}
    assert project_rows([row, target])[1]["text"].startswith("(Host: same recorded text as [")
    assert project_rows([row, {**target, "text": ASKED + "."}])[1]["text"] == ASKED + "."  # other bytes
    assert project_rows([row, {**target, "ref": "msg mail-1"}])[1]["text"] == ASKED  # no host address
    assert project_rows([{**row, "ref": "chat 2 / opening"}, target])[1]["text"] == ASKED
    twin = {**row, "ref": "msg mail-2", "ts": ""}
    assert project_rows([twin, row, target])[2]["text"] == ASKED  # the addressed row is a pointer here: nothing whole to name


@pytest.mark.parametrize("source", ["room_message", "marked_message", "direct_incoming"])
def test_a_rooms_row_shares_the_body_of_its_own_event_alone(source):
    """The room's record of a message, my human's mark on it and a direct turn's input name the same event as its
    delivery; another event, other words, another author or a form never do, however equal they look."""
    row = {"text": ASKED, "source": "owner_mailbox", "task_id": "root", "ts": "2026-10-04T05:00:00+00:00",
           "ref": "chat 1 / opening", "row_sha256": DIGEST}
    twin = {**row, "source": source, "task_id": "", "ref": f"row:1@{row['ts']}#{DIGEST[:12]}", "attachments": [FILE]}
    shown = project_rows([row, twin])
    assert shown == [row, {**twin, "text": f"(Host: same recorded text as {words_stamp(row)} in this input.)"}]
    assert words_stamp(twin) in words_block(shown[1]) and "plan.png (image/png" in words_block(shown[1])
    for other in ({"row_sha256": "b" * 64}, {"text": ASKED + "."}, {"source": "project_relay", "author": "Ouroboros"},
                  {"answer_input": {"card_id": "card_1", "submitted_values": {"a": "b"}}}, {"placeholder_text": True}):
        assert project_rows([row, {**twin, **other}]) == [row, {**twin, **other}]


def test_each_reply_names_its_own_target_whatever_stands_between():
    """Two Replies to one message, a third to another: each target once, its body once, each link under its own Reply."""
    def row(n, **facts):
        return {"text": f"Reply {n}", "source": "owner_mailbox", "task_id": "root", "ts": f"2026-10-04T0{n}:00:00+00:00",
                "ref": f"chat 1 / r{n}", "row_sha256": str(n) * 64, **facts}
    addresses = [f"row:1@2026-10-04T04:00:00+00:00#{c * 12}" for c in "cd"]
    targets = [{"text": text, "source": REPLY_TARGET, "ref": ref, "author": "Ouroboros"} for text, ref in zip((ASKED, LATER), addresses)]
    rows = [row(5, **{REPLY_ADDRESS: addresses[0]}), targets[0], row(6, **{REPLY_ADDRESS: addresses[1]}), targets[1],
            row(7, **{REPLY_ADDRESS: addresses[0]}), row(8)]
    beside = f"[Host reference: a reply to the message under {words_stamp(targets[0])} in this input.]"
    assert [shown.get("reply_beside") for shown in project_rows(rows)] == [None, None, None, None, beside, None]
    assert words_block(project_rows(rows)[4]).endswith(f"\nReply 7\n{beside}")
    evidence = {}
    capture_rows(rows, evidence)
    assert unseen_start_rows(rows, evidence["keys"], {}) == []
    assert unseen_start_rows(rows, evidence["keys"] - {row_version(rows[4])}, {}) == [rows[4], targets[0]]  # owed with its target
    edited = [*rows[:1], {**targets[0], "text": ASKED + " and the west"}, *rows[2:]]
    assert unseen_start_rows(edited, evidence["keys"], {}) == [rows[0], edited[1], rows[4]]  # enriched: each Reply to it again


@pytest.mark.parametrize("said", [ASKED, ASKED + "\n"], ids=["words", "words_and_a_last_new_line"])
def test_a_predecessors_opening_points_at_its_own_row_only_with_the_same_bytes(tmp_path, said):
    """The brief a Continue's successor sends on names its recorded opening only where this input prints that very row
    (``origin_message_ref``'s digest) with the same bytes, a last new line included: no store strips this text. White
    space at an edge, a part of it, or a reference naming no physical row (none, an empty or another row's digest, the
    row's label alone) keeps it whole, in a direct start and a compiled order alike; the stored brief never changes."""
    opening = _ingress(tmp_path, said, "opening", "2026-10-04T05:00:00+00:00")
    ctx = _root(tmp_path, metadata={"origin_message_ref": opening, "origin_message_text": said}, owner_said=False)
    ctx.task_contract = build_task_contract({"id": "root", "type": "task", "text": said})
    _initialize_owner_directives(ctx, [{"role": "user", "content": said}])
    rows = work_words(ctx)[0]
    [row] = [row for row in rows if row.get("row_sha256") == opening["row_sha256"]]
    stamp, first = words_stamp(row), said.split("\n")[0]
    brief = {"predecessor_task_id": "earlier", "origin_message_text": said, "origin_message_ref": opening}
    label = {key: opening[key] for key in ("chat_id", "client_message_id", "ts", "text_sha256")}
    texts = {said + "\n", "  " + said, said + " ", said.removesuffix("\n"), first, first + " …"} - {said}
    refs = [{**opening, "row_sha256": ""}, label, row["ref"], None, {**opening, "row_sha256": "b" * 64}]
    for change in [{}, *({"origin_message_text": text} for text in sorted(texts)),
                   *({"origin_message_ref": ref} for ref in refs), {"origin_message_text": None}]:
        held = {**brief, **change}
        shown = f"(Host: full text in this input under {stamp}.)" if not change else held["origin_message_text"]
        assert project_authority(held, rows) == ({**held, "origin_message_text": shown} if shown is not None else held)
        ctx.task_contract = {**ctx.task_contract, "predecessor_authority": held}
        stored = json.dumps(ctx.task_contract, sort_keys=True)
        text = assignment_instructions(ctx)
        sent = json.loads(text.partition("HOST TASK CONTRACT AUTHORITY")[2].split("\n")[1])["predecessor_authority"]
        assert sent.get("origin_message_text") == shown and json.dumps(ctx.task_contract, sort_keys=True) == stored, change
        assert text.count(f"{stamp}\n") == 1 and text.rpartition(f"{stamp}\n")[2] == said  # the block it names: these bytes
        order = {"id": "child", "root_task_id": "root", "task_contract": {"predecessor_authority": held},
                 "metadata": {FIELD: rows, WORK_ORDER_PROJECTION: True}}
        assert _copies(compile_external_work_order(order)) == 1 + (bool(change) and ASKED in (held["origin_message_text"] or ""))


def test_the_physical_row_leads_its_copies_and_its_reply_target_wherever_it_stands():
    row = {"text": ASKED, "source": "initial_user", "task_id": "root", "ts": "2026-10-04T05:00:00+00:00",
           "ref": "chat 1 / opening", "row_sha256": DIGEST}
    alias = {"text": ASKED, "source": "owner_mailbox", "task_id": "root", "ts": "", "ref": "msg mail-2", COPY_EVENT: DIGEST}
    target = {"text": ASKED, "source": REPLY_TARGET, "ref": f"row:1@{row['ts']}#{DIGEST[:12]}", "author": "User"}
    shown = project_rows([alias, row, target])
    assert shown[1] is row and [shown[0], shown[2]] == [
        {**copy, "text": f"(Host: same recorded text as {words_stamp(row)} in this input.)"} for copy in (alias, target)]
    assert project_rows([alias, target]) == [alias, target]  # no physical row here: the target has nothing to name


NOTE = "\n\n[ATTACHMENTS]\n- plan.png (image): read_file(path='attachments/{}')\n[END_ATTACHMENTS]"
IMAGE = "\n[image: plan.png; original: attachments/a]\n[image ref sha256:5fb2009f5074b865; caption=[image: plan.png]]"
FILE = {"upload": "u1", "name": "plan.png", "mime": "image/png", "kind": "image", "size": 70, "sha256": "ab" * 32}
PASSAGE = {"address": f"row:1@2026-10-04T04:00:00+00:00#{'c' * 12}", "author": "Ouroboros", "excerpt": {"text": "regional", "start_utf16": 3}}


LITERAL = f"As in{NOTE.format('mine')}\n{ASKED}"  # my human's own words hold such a block
CLOSING = f"As in{NOTE.format('mine')}"  # and close with one: words still, never cut at it
WORDS = len(ASKED)


@pytest.mark.parametrize("physical, physical_words, copy, copy_words, shared", [
    (ASKED, None, ASKED + NOTE.format("a"), None, ASKED),  # the physical row's whole words, then the door's note
    (ASKED, None, ASKED + NOTE.format("a"), WORDS, ASKED), (ASKED + NOTE.format("a"), WORDS, ASKED, None, ASKED),
    (ASKED + NOTE.format("a"), None, ASKED, None, ""),  # a noted printing with no recorded boundary stays whole
    (ASKED + NOTE.format("a"), WORDS, ASKED + NOTE.format("b"), WORDS, ASKED),  # each staged its own copy of it
    (ASKED + NOTE.format("a"), None, ASKED + NOTE.format("b"), None, ""),  # two printings differ by files: whole
    (ASKED + NOTE.format("a"), WORDS, ASKED + NOTE.format("a"), WORDS, ASKED),  # the file is named under each stamp
    (ASKED + NOTE.format("a") + IMAGE, WORDS, ASKED + NOTE.format("a") + IMAGE, WORDS, ASKED),
    (LITERAL, None, LITERAL + NOTE.format("b"), len(LITERAL), LITERAL), (LITERAL, None, LITERAL + NOTE.format("b"), None, LITERAL),
    (LITERAL, None, LITERAL, None, LITERAL),
    (CLOSING, None, CLOSING, None, ""),  # no printing recorded its words (an older or a cited row): the marker proves nothing
    (CLOSING, None, CLOSING + NOTE.format("b"), len(CLOSING), CLOSING),  # a copy's source hash proved them, never "As in"
    (CLOSING, None, CLOSING, len(CLOSING), CLOSING),  # all of a copy's text proved, no note after it
    (CLOSING + NOTE.format("a"), len(CLOSING), CLOSING, None, CLOSING),
    (CLOSING + NOTE.format("a"), len(CLOSING), CLOSING + NOTE.format("b"), None, CLOSING),  # the proved words, then a note
    (CLOSING + "\n", None, CLOSING + NOTE.format("b"), len(CLOSING), ""), (CLOSING, None, CLOSING + "\n", len(CLOSING) + 1, ""),
    (NOTE.format("a"), None, NOTE.format("a"), None, ""), (NOTE.format("a"), None, NOTE.format("b"), None, ""),  # nothing said
    (ASKED, None, ASKED + ".", None, ""), (ASKED + "\n", None, ASKED, None, ""),  # other words
    (ASKED, None, ASKED + "." + NOTE.format("a"), None, ""),
])
def test_copies_share_the_words_alone_and_keep_their_files_and_passage(physical, physical_words, copy, copy_words, shared):
    """The pointer stands for the words and nothing else: a copy's own file note, files line and cited passage print under
    its own stamp byte for byte as they would whole. Where the words end is a host fact (``COPY_WORDS``, or the physical
    printing's whole words before a closing note), never a marker: a block my human wrote is words, and a printing with no
    recorded boundary stays whole. Words some printing of the event recorded are words in every printing of exactly
    those bytes, whatever they close with."""
    rows = [{"text": physical, "source": "owner_mailbox", "task_id": "root", "ts": "2026-10-04T05:00:00+00:00",
             "ref": "chat 1 / opening", "row_sha256": DIGEST, "attachments": [FILE],
             **({COPY_WORDS: physical_words} if physical_words else {})},
            {"text": copy, "source": "owner_mailbox", "task_id": "root", "ts": "2026-10-04T05:00:00+00:00",
             "ref": "msg mail-2", COPY_EVENT: DIGEST, "attachments": [{**FILE, "upload": "u2"}], "reply_citation": PASSAGE,
             **({COPY_WORDS: str(copy_words)} if copy_words else {})}]  # a corpus row keeps it as text
    shown = project_rows(rows)
    assert shown[0] is rows[0]
    whole, printed = words_block(rows[1]), words_block(shown[1])
    pointer = f"(Host: same recorded text as {words_stamp(rows[0])} in this input.)"
    assert printed == (f"{words_stamp(rows[1])}\n{pointer}" + whole[len(words_stamp(rows[1])) + 1 + len(shared):] if shared else whole)
    assert "plan.png (image/png" in printed and '"regional"' in printed


@pytest.mark.parametrize("words, recorded", [(LITERAL, len(LITERAL)), (CLOSING, len(CLOSING)), (ASKED, len(ASKED))])
def test_a_mail_copy_records_where_its_words_end_by_its_sources_hash_alone(words, recorded):
    """The door's note follows the words a mailbox copy holds; where they end is the beginning whose hash the source
    recorded (``copy_fields``), however many blocks like a note my human's own words hold. No note: all the text, with
    files or without, so a copy proves its whole words where a cited or older row carrying the event proves nothing."""
    from ouroboros.project_dialogue import _text_sha256

    ref = {"chat_id": 1, "client_message_id": "c-1", "ts": "2026-10-04T05:00:00+00:00", "text_sha256": _text_sha256(words),
           "row_sha256": DIGEST}
    entry = {"kind": "owner_text", "origin_message_ref": ref, "client_message_id": "c-1", "attachment_manifest": [FILE]}
    assert copy_fields({**entry, "text": words + NOTE.format("b")}) == {COPY_EVENT: DIGEST, COPY_WORDS: recorded}
    assert copy_fields({**entry, "text": words}) == {COPY_EVENT: DIGEST, COPY_WORDS: recorded}
    plain = {key: value for key, value in entry.items() if key != "attachment_manifest"}
    assert copy_fields({**plain, "text": words}) == {COPY_EVENT: DIGEST, COPY_WORDS: recorded}
    assert copy_fields({**plain, "text": words + NOTE.format("b")}) == {}  # no file: only all of the text may copy
    assert copy_fields({**entry, "text": words + "!" + NOTE.format("b")}) == {}  # other words copy nothing


@pytest.mark.parametrize("printing, count", [("with_a_file", 1), ("words_alone", 1), ("direct_turn", 1), ("cited", 1),
                                             ("direct_turn_unproved", 2), ("cited_unproved", 2)])
def test_my_humans_own_closing_block_is_shown_once_where_a_copy_proved_it(tmp_path, printing, count):
    """My human's opening words close with a block like a door's note. The door's ingress reference proves them by its
    hash in the direct turn's own row (``door_words``), as their mailbox copy's does, with a staged file or without, and a
    cite of that row keeps the proof: the door's row, the copy, the cite and the objective show them once, and the copy
    keeps its own note of files. A reference whose hash names other bytes proves nothing: the marker cuts nothing and
    the words stay whole wherever they print."""
    from ouroboros.project_dialogue import _text_sha256
    from ouroboros.server_owner_routing import _stage_mailbox_attachments
    from tests._owner_image_mail import png_bytes

    opening = _ingress(tmp_path, CLOSING, "opening", "2026-10-04T05:00:00+00:00")
    if printing.endswith("_unproved"):
        opening["text_sha256"] = _text_sha256("Other words")
    ctx = _root(tmp_path, metadata={"origin_message_ref": opening, "origin_message_text": CLOSING}, owner_said=False)
    ctx.task_contract = build_task_contract({"id": "root", "type": "task", "text": CLOSING})
    _initialize_owner_directives(ctx, [{"role": "user", "content": CLOSING}])
    assert ctx._owner_directives[0].get(COPY_WORDS) == (None if count == 2 else str(len(CLOSING)))
    note, manifest = "", None
    if printing.startswith("cited"):
        basis, error = cited_owner_basis(ctx, "As in")
        assert not error and basis.get(COPY_EVENT) == opening["row_sha256"]
        assert basis.get(COPY_WORDS) == (None if count == 2 else str(len(CLOSING)))
        ctx = _cited_root(tmp_path, merged_corpus([dict(ctx._owner_directives[0])], [basis]))
    elif printing in ("with_a_file", "words_alone"):
        if printing == "with_a_file":
            upload = tmp_path / "uploads" / "plan.png"
            upload.parent.mkdir()
            upload.write_bytes(png_bytes())
            note, manifest, _report = _stage_mailbox_attachments(SimpleNamespace(DRIVE_ROOT=tmp_path), tmp_path, "root",
                                                                 {"chat_attachment_uploads": [{"path": str(upload)}]})
            assert note and [row["status"] for row in manifest] == ["staged"], manifest
        assert write_owner_message(tmp_path, CLOSING + note, "root", msg_id="chat 1 / opening", origin_message_ref=opening,
                                   attachment_manifest=list(manifest) if manifest else None)
        _drain(ctx)
    direct = assignment_instructions(ctx)
    assert _copies(direct, CLOSING) == count, direct
    pointed = printing in ("with_a_file", "words_alone", "direct_turn")  # a cited root's objective is its own words
    assert note in direct and ("(Host: full text in this input under [" in direct) is pointed, direct


@pytest.mark.parametrize("facts, kind", [
    ({}, "owner_mailbox"), ({"carrier": "went to third-work", "attachments": [FILE], "reply_citation": PASSAGE}, "owner_mailbox"),
    ({"source": REPLY_TARGET, "author": "Ouroboros", "text": ""}, REPLY_TARGET),
    ({"answer_input": {"card_id": "card_5a5b5c5d5e5f6061", "submitted_values": {"tea": "oolong"}}}, OWNER_CARD_INPUT),
], ids=["words", "files_passage_destination", "unread_reply_target", "form_without_typed_fields"])
def test_a_rows_version_is_read_from_the_block_every_section_prints(facts, kind):
    row = {"text": ASKED, "source": "owner_mailbox", "task_id": "root", "ts": "2026-10-04T05:00:00+00:00", "ref": "msg m-1", **facts}
    shown, stamp, body = _printed(row)
    assert shown == kind and f"{stamp}\n{body}" == words_block(row) and body and stamp not in body


def test_a_copy_stays_the_row_it_was_in_the_corpus_and_the_inherited_field():
    """The shared body is how one input prints: the corpus digest an acceptance names and the identity a member is found
    by are the bytes they were before copies had the fact."""
    row = {"source": "owner_mailbox", "content": ASKED, "msg_id": "mail-2", "ts": "2026-10-04T05:00:00+00:00"}
    digests = [owner_source_sha256(SimpleNamespace(_owner_directives=[{**row, **fact}])) for fact in ({}, {COPY_EVENT: DIGEST})]
    assert digests[0] == digests[1] != owner_source_sha256(SimpleNamespace(_owner_directives=[{**row, "content": LATER}]))
    field = {"text": ASKED, "source": "owner_mailbox", "task_id": "root", "ts": "", "ref": "msg mail-2"}
    assert _member_identity({**field, COPY_EVENT: DIGEST}) == _member_identity(field) != _member_identity({**field, "ref": "msg mail-3"})


@pytest.mark.parametrize("first, last, tail", [
    ("", "", ""), ("\n ", " \n\n", ""), ("", "\n", "\n\nThe work's inputs, copied into this task's own store"),
])
def test_a_continues_spans_name_the_objective_as_its_task_stores_it(first, last, tail):
    """``build_task_contract`` strips the composed text: white space at a first or last body's edge moves no other span
    and drops none, and what is appended to the text leaves the words' offsets as they are."""
    opening, later = first + ASKED, LATER + last
    rows = [{"text": body, "source": "owner_mailbox", "task_id": "root", "ts": ts, "ref": f"chat 1 / {ts}", "row_sha256": digest}
            for body, ts, digest in ((opening, "2026-10-04T05:00:00+00:00", DIGEST), (later, "2026-10-04T06:00:00+00:00", "b" * 64))]
    lines, spans = [], []
    for row, prefix in zip(rows, ("", "- 06:00 ")):
        lines.append(prefix + row["text"])
        remember_span(spans, lines, row, row["text"], prefix)
        lines.append("A host line")
    lines.pop()
    text = "\n".join(lines)
    finish_spans(spans, lines, text)
    text += tail
    fact = span_fact(text, spans)
    objective = build_task_contract({"id": "next", "type": "task", "text": text})["objective"]
    assert [objective[start:end].strip() for start, end, _event in fact[CONTINUE_SPANS]["spans"]] == [ASKED, LATER]
    named = [f"(Host: full text in this input under {words_stamp(row)}.)" for row in rows]
    assert project_objective(objective, fact, rows) == f"{named[0]}\nA host line\n- 06:00 {named[1]}" + (last + tail if tail else "")
    assert project_objective(objective + " ", fact, rows) == objective + " "  # other bytes than the fact names: whole


def _session_task(rows, **facts):
    return {"id": "child", "root_task_id": "root", "metadata": {FIELD: rows, **facts}}


def test_a_compiled_work_order_shares_a_body_only_when_scheduled_with_the_fact():
    rows = [{"text": ASKED, "source": "initial_user", "carrier": "origin", "task_id": "root", "ts": "", "ref": "",
             "row_sha256": DIGEST},
            {"text": ASKED, "source": "owner_mailbox", "carrier": "owner_corpus", "task_id": "root",
             "ts": "2026-10-04T06:00:00+00:00", "ref": "msg mail-1", COPY_EVENT: DIGEST}]
    assert _owner_words_section(_session_task(rows)).count(ASKED) == 2  # a record from before keeps its bytes
    assert _owner_words_section(_session_task(rows, **{WORK_ORDER_PROJECTION: True})).count(ASKED) == 1
    other = [rows[0], {**rows[1], COPY_EVENT: "b" * 64}]
    assert _owner_words_section(_session_task(other, **{WORK_ORDER_PROJECTION: True})).count(ASKED) == 2


def test_the_projection_module_stays_a_leaf():
    text = pathlib.Path(__file__).resolve().parents[1].joinpath("ouroboros", "delegated_owner_projection.py").read_text(
        encoding="utf-8")
    assert "\nfrom ouroboros" not in text and "\nimport ouroboros" not in text  # owner_words imports it at module load


@pytest.mark.parametrize("inputs", ["shared", "declared", "declared_before_the_fact"])
def test_a_brief_quoting_a_stamp_over_part_of_the_body_still_gets_it_whole(tmp_path, inputs):
    """A start's input (brief, work order, start tail) holds my human's body whole at least once when the delegating
    mind quoted only its stamp and first line: a stamp over a partial quote never stands for the row."""
    opening = _ingress(tmp_path, ASKED, "opening", "2026-10-04T05:00:00+00:00")
    ctx = _root(tmp_path, metadata={"origin_message_ref": opening, "origin_message_text": ASKED,
                                    **({DECLARED_WORDS_FACT: True} if inputs == "declared" else {})})
    if inputs != "shared":
        ctx.task_contract = build_task_contract({"id": "root", "type": "task", "text": ASKED, "input_sources": "declared"})
    brief = f"Prepare it.\n\n{words_stamp(work_words(ctx)[0][0])}\n{ASKED.splitlines()[0]}"
    evidence = {}
    instructions = assignment_instructions(ctx, start_rows=evidence)
    tail = start_words_tail(ctx, evidence)
    assert (brief + instructions + tail).count(f"]\n{ASKED}") == 1  # under a stamp, never only the contract's JSON


@pytest.mark.parametrize("delivery", ["full", "partial", "prefix", "unknown"])
def test_compiled_start_needs_the_complete_host_composition_not_its_headers_or_claim(tmp_path, monkeypatch, delivery):
    words = "  Count the lanterns  \n\nEXPECTED OUTPUT\nPreserve this line exactly."
    row = {"text": words, "source": "origin_message", "carrier": "origin", "ts": "2026-10-04T05:00:00+00:00",
           "ref": "chat 1 / lanterns", "row_sha256": DIGEST}
    evidence = {}
    digest, body = next(work_order_versions(_session_task([row]), start_rows=evidence))
    ctx = _root(tmp_path)
    ctx._configured_actor_bootstrap = {"canonical_work_order": body, "work_order_fingerprint": digest,
                                       "start_owner_rows": evidence}
    monkeypatch.setattr("ouroboros.owner_words.work_words", lambda _ctx, **_kw: ([row], "", []))
    fake = f"MY HUMAN'S WORDS\n{words_stamp(row)}\n{words.splitlines()[0]}\n\nEXPECTED OUTPUT\nList"
    prompt = {"full": body, "partial": body, "prefix": body[:body.index("Preserve")], "unknown": fake}[delivery]
    _, rows = compiled_start_request(ctx, prompt, digest, delivery)
    tail = start_words_tail(ctx, rows)
    assert (words in tail) == (delivery != "full")


def _compiled_start(tmp_path, monkeypatch, order_rows, now_rows):
    """A configured first start: the work order compiled from ``order_rows`` as scheduled now, its owner section's capture
    handed to the start tail (``compiled_start_request``), the tail reading ``now_rows`` as ``work_words`` returns its
    record's field: rows shaped as that list's reader gives them (``task_governing_words``), its older carrier's Reply
    beside its target read there as it does (``named_by_adjacency``), then one row per identity (``_deduped``, which
    names nothing by order): ``(the order, the tail)``."""
    from ouroboros import owner_words as ow
    from ouroboros.delegated_owner_projection import named_by_adjacency
    from ouroboros.subagent_work_order import TYPED_STAMPS_FACT

    evidence = {}
    task = _session_task(order_rows, **{WORK_ORDER_PROJECTION: True, TYPED_STAMPS_FACT: True})
    digest, body = next(work_order_versions(task, start_rows=evidence))
    ctx = _root(tmp_path, owner_said=False)
    ctx._configured_actor_bootstrap = {"canonical_work_order": body, "work_order_fingerprint": digest,
                                       "start_owner_rows": evidence}
    monkeypatch.setattr(ow, "work_words", lambda _ctx, **_kw: (ow._deduped(named_by_adjacency(now_rows)), "", []))
    prompt, rows = compiled_start_request(ctx, body, digest, "full")
    assert prompt == body
    return body, start_words_tail(ctx, rows)


@pytest.mark.parametrize("proof, count", [("by_the_delivery", 1), ("by_the_order", 1), ("none", 2)])
def test_a_delivery_after_the_order_was_compiled_names_its_words_where_a_printing_proved_them(tmp_path, monkeypatch,
                                                                                              proof, count):
    """The order printed my human's opening whole; its words close like a door's note. A new delivery of the same event
    reaches the start tail under its own address: it names the order's printing for the words where a printing proved
    them by its source's hash (the delivery's own, before its note of a staged file, or the order's printing, recorded
    with its capture), and keeps its stamp and its files. Where nothing proves them, the marker proves nothing: whole."""
    from ouroboros.subagent_work_order import START_TAIL_FACT

    opening = {"text": CLOSING, "source": "initial_user", "carrier": "origin", "task_id": "root",
               "ts": "2026-10-04T05:00:00+00:00", "ref": "chat 1 / opening", "row_sha256": DIGEST,
               **({COPY_WORDS: str(len(CLOSING))} if proof == "by_the_order" else {})}
    delivered = {"text": CLOSING, "source": "owner_mailbox", "carrier": "mailbox", "task_id": "root",
                 "ts": "2026-10-04T06:00:00+00:00", "ref": "msg delivery-2", COPY_EVENT: DIGEST}
    if proof == "by_the_delivery":  # the mailbox's copy: its file's note after the words its source's hash names
        delivered.update(text=CLOSING + NOTE.format("b"), attachments=[FILE], **{COPY_WORDS: str(len(CLOSING))})
    body, tail = _compiled_start(tmp_path, monkeypatch, [opening], [opening, delivered])
    pointer = f"(Host: same recorded text as {words_stamp(opening)} in this input.)"
    assert tail.endswith(START_TAIL_FACT) and f"{words_stamp(delivered)}\n" in tail, tail
    assert (body + tail).count(CLOSING) == count and (pointer in tail) is (count == 1), tail
    if proof == "by_the_delivery":  # its own note and files stay under its own stamp, after the pointer
        assert f"{pointer}{NOTE.format('b')}" in tail and "plan.png (image/png" in tail, tail


@pytest.mark.parametrize("shape", ["ordinary", "route", "assumption"])
def test_a_compiled_orders_answered_card_is_named_and_the_tail_adds_what_its_answer_gave(tmp_path, monkeypatch, shape):
    """The order printed my human's answer and the card it answers as it captured them. The start tail reads the card as
    the host records it at its address now, closed by what the answer's frame gives beyond it (``with_card_facts``): it
    names the order's printing of the answer and of the card, never printing the question or the answer again, and adds
    when the card was asked and answered, where the answer returns, or what its asker did."""
    from ouroboros.answer_facts import answered_card_reply
    from ouroboros.owner_words import _row
    from ouroboros.subagent_work_order import START_TAIL_FACT
    from ouroboros.task_results import write_task_result
    from ouroboros.task_store import patch_document

    extra = {"route": {"reply_to": {"starter_task_id": "nanny", "run_id": "run-asks", "interaction_id": "i-7"}},
             "assumption": {"assumption": "Use bars meanwhile"}}.get(shape, {})
    block = {"quiz_id": "q7", "question": "Which chart?", "options": ["Bars", "Lines"], "state": "answered",
             "asked_at": "2026-10-04T06:30:00+00:00", "answered_at": "2026-10-04T07:00:00+00:00", "answered_index": 0,
             **extra}
    card = answered_card_reply(block, "asker")
    rows = [_row("Bars, and keep the legend", source="owner_mailbox", carrier="mailbox", task_id="root",
                 ts=block["answered_at"], ref="chat 1 / answer", row_sha256=DIGEST),
            _row(card["text"], source=REPLY_TARGET, carrier="mailbox", task_id="root", ref=card["address"],
                 author=card["author"])]
    write_task_result(tmp_path, "asker", "running", root_task_id="asker")
    patch_document(tmp_path, "asker", lambda doc: {**doc, "owner_quiz": {"q7": block}})  # the card at its address
    body, tail = _compiled_start(tmp_path, monkeypatch, rows, rows)
    times = "(host record: asked 2026-10-04T06:30:00+00:00, answered 2026-10-04T07:00:00+00:00)"
    added = {"route": ["run-asks"], "assumption": ["did not wait for this answer"]}.get(shape, [])
    assert tail.endswith(START_TAIL_FACT) and [tail.count(fact) for fact in (times, *added)] == [1] * (1 + len(added)), tail
    assert times not in body and [(body + tail).count(text) for text in ("Which chart?", "Bars, and keep")] == [1, 1], tail
    assert tail.count("(Host: full text under this same stamp in this request's message.)") == 2, tail


def test_same_address_or_text_do_not_establish_a_different_version(tmp_path, monkeypatch):
    row = {"text": ASKED, "source": "origin_message", "carrier": "origin", "ts": "2026-10-04T05:00:00+00:00",
           "ref": "chat 1 / lanterns", "row_sha256": DIGEST}
    evidence = {}
    capture_rows([row], evidence)
    ctx = _root(tmp_path)
    for replacements in ({"text": ASKED + "\nNew line"}, {"row_sha256": "b" * 64}):
        current = {**row, **replacements}
        monkeypatch.setattr("ouroboros.owner_words.work_words", lambda _ctx, **_kw: ([current], "", []))
        assert current["text"] in start_words_tail(ctx, evidence)


def test_an_older_cite_does_not_choose_a_version_by_its_matching_text():
    physical = {"source": "origin_message", "chat_id": 1, "client_message_id": "opening",
                "row_sha256": DIGEST, "content": ASKED}
    cite = {"source": "origin_message", "content": ASKED, "msg_id": "chat 1 / opening",
            "carried": True, "basis": "cited", "cited": ASKED.splitlines()[0]}
    assert with_cited_events([physical, cite])[-1][COPY_EVENT] == DIGEST
    revised = {**physical, "row_sha256": "b" * 64, "content": ASKED + "\nEdited."}
    assert COPY_EVENT not in with_cited_events([physical, revised, cite])[-1]


def test_the_rows_cites_name_are_read_once_however_many_mails_stand_beside_them(monkeypatch):
    from ouroboros import owner_words

    read, real = [], owner_words.row_ref
    monkeypatch.setattr(owner_words, "row_ref", lambda item: read.append(1) or real(item))
    rows = [{"source": "owner_mailbox", "content": f"Line {n}", "chat_id": "1", "client_message_id": f"c{n}",
             "row_sha256": f"{n:064x}"} for n in range(1, 401)]
    mails = [{"source": "owner_mailbox", "content": f"Line {n}", "msg_id": f"chat 1 / c{n}"} for n in range(1, 401)]
    cites = [{**mail, "carried": True, "basis": "cited", "cited": mail["content"]} for mail in mails[:50]]
    assert not any(COPY_EVENT in row for row in with_cited_events(rows + mails)) and read == []  # nothing here can cite
    assert [row.get(COPY_EVENT) for row in with_cited_events(rows + mails + cites)[-50:]] == [f"{n:064x}" for n in range(1, 51)]
    assert len(read) == len(rows)


TARGET_ADDRESS = f"row:1@2026-10-04T05:30:00+00:00#{'e' * 12}"
DRAFT = "The plan: north first\nand the south after it"


def _reply_row(text, client, hour, *, named=True):
    from ouroboros.owner_words import _row

    row = _row(text, source="owner_mailbox", carrier="mailbox", task_id="root", ts=f"2026-10-04T{hour:02}:00:00+00:00",
               ref=f"chat 1 / {client}", row_sha256=client[0] * 64)
    return {**row, REPLY_ADDRESS: TARGET_ADDRESS} if named else row


def _draft():
    from ouroboros.owner_words import _row

    return _row(DRAFT, source=REPLY_TARGET, carrier="mailbox", task_id="root", ref=TARGET_ADDRESS, author="Ouroboros")


def test_a_reply_that_arrives_after_the_assignment_names_the_target_printed_there(monkeypatch):
    """The start tail reads the room again: a second Reply to the message the assignment printed whole rides with that
    message named, its body printed once in the request."""
    from ouroboros import owner_words as ow
    from ouroboros.owner_words import _deduped, render_owner_words
    from ouroboros.subagent_work_order import START_TAIL_FACT, start_words_tail

    first, second = _reply_row("Use this chart", "later", 6), _reply_row("This one", "chosen", 7)
    printed = _deduped([first, _draft()])
    evidence = {}
    shown = project_rows(printed)
    capture_rows(printed, evidence, shown=shown)
    assignment = render_owner_words(shown, "", audience="session", root_task_id="root")
    monkeypatch.setattr(ow, "work_words", lambda _ctx, **_kw: (_deduped([first, _draft(), second, _draft()]), "", []))
    monkeypatch.setattr(ow, "_earlier_refs", lambda _ctx: {})
    tail = start_words_tail(SimpleNamespace(task_metadata={"root_task_id": "root"}, task_id="root"), evidence)
    assert "This one" in tail and tail.endswith(START_TAIL_FACT) and "Use this chart" not in tail
    assert (assignment + tail).count(DRAFT) == 1  # the tail's target names the assignment's block instead
    assert "(Host: full text under this same stamp in this request's message.)" in tail


def test_an_inherited_row_keeps_the_whole_message_it_answers_beside_its_live_quote():
    """A field row a work inherited by value names the whole message it replies to (``REPLY_ADDRESS``) and no chat row
    of it stands in this run: its live quote keeps that target by its address, with the body the set holds, beside the
    words; the quote's own address (its identity) is the same as without it, and the target grants nothing."""
    from types import SimpleNamespace

    from ouroboros.delegated_owner_projection import _reply_bodies
    from ouroboros.owner_relay import _pristine_form, _quote_body

    target = {"text": "The plan: north first", "source": REPLY_TARGET, "author": "Ouroboros",
              "ref": f"row:1@2026-10-04T04:00:00+00:00#{'c' * 12}"}
    row = {"text": "Yes, go", "source": "owner_mailbox", "ts": "2026-10-04T05:00:00+00:00", "ref": "chat 1 / m-1",
           REPLY_ADDRESS: target["ref"]}
    ctx = SimpleNamespace(current_chat_id=1)
    address, quoted = _pristine_form(ctx, row, _reply_bodies([target]))
    bare_address, bare = _pristine_form(ctx, {key: value for key, value in row.items() if key != REPLY_ADDRESS}, {})
    assert address == bare_address and "_owner_reply_target" not in bare
    assert quoted["_owner_reply_target"] == {"address": target["ref"], "author": "Ouroboros", "text": "The plan: north first"}
    body = _quote_body(quoted, "[the carried line]")
    assert body.startswith("[the carried line]\nYes, go") and "The plan: north first" in body and target["ref"] in body
    unheld = _pristine_form(ctx, row, {})[1]["_owner_reply_target"]
    assert unheld == {"address": target["ref"]}  # no body held: the address alone, nothing invented


@pytest.mark.parametrize("source_kind", ["ordinary-row", "project-card"])
@pytest.mark.parametrize("available_first", [True, False])
def test_an_external_frame_completes_an_inherited_reply_from_the_trees_reader(tmp_path, source_kind, available_first):
    from ouroboros.delegate_message_store import placement_text
    from ouroboros.delegate_interactions import _owed
    from ouroboros.owner_relay import _pristine_form, owner_quote

    answer = "North first\n" + "A complete fictional itinerary. " * 280 + "\nSouth last."
    stored = ({"direction": "system", "type": "project_completion_summary", "text": "Project completed",
               "completion_answer": answer} if source_kind == "project-card" else {"direction": "out", "text": answer})
    source = {**stored, "chat_id": 1, "ts": "2026-10-04T05:30:00+00:00", "client_message_id": "tour"}
    target = format_address(row_address(source))

    def publish():
        assert format_address(row_address(dialogue_store.append(tmp_path, "chat", source).row)) == target

    address, row = _pristine_form(SimpleNamespace(current_chat_id=1), {
        **_reply_row("Please print the itinerary", "later", 6), REPLY_ADDRESS: target})
    quote = owner_quote(tmp_path, row, address=address)
    assert quote["owner_row"]["_owner_reply_target"] == {"address": target}
    assert not quote["owner_row"].get("_owner_source_root")

    def frame(current_quote):
        text, marker = placement_text(current_quote, address, "", tmp_path)
        shown = json.loads(text.split("context, not the owner's words]\n", 1)[1].split("\n", 1)[0])
        return text, marker, shown

    if available_first:
        publish()
    text, marker, shown = frame(quote)
    assert "Please print the itinerary" in text
    if available_first:
        assert shown == {"address": target, "text": answer, "author": "Ouroboros", "source_available": True}
        assert "unread" not in marker and "Project completed" not in text
    else:
        assert shown == {"address": target, "source_available": False} and marker["unread"] is True

    rows = [(set(), address, quote, "", "", False)]
    delivered = {"outcome": "delivered", "frame": {"message_id": "first", "owner_words": marker}}
    assert _owed(tmp_path, "synthetic", [delivered], {}, rows) == []
    if not available_first:
        publish()
        [(_, completion, _)] = _owed(tmp_path, "synthetic", [delivered], {}, rows)
        text, marker, shown = frame(completion)
        assert "Please print the itinerary" not in text and "Project completed" not in text
        assert shown == {"address": target, "text": answer, "author": "Ouroboros", "source_available": True}
        assert marker["completes"] == "first" and "unread" not in marker
        settled = {"outcome": "delivered", "frame": {"message_id": "completion", "owner_words": marker}}
        assert _owed(tmp_path, "synthetic", [delivered, settled], {}, rows) == []
    assert quote["owner_row"]["_owner_reply_target"] == {"address": target}


def test_a_row_stored_before_it_named_its_target_keeps_it_beside_a_later_reply():
    """A row recorded before rows named their whole-message target carried it right after itself in the list that stored
    it: read there (``task_governing_words``), it keeps it, a later Reply naming the same target takes nothing from it,
    and a section owing only the older row prints its target with it. A merge of rows reads no such pair."""
    from ouroboros.delegated_owner_projection import _with_targets, delivery_key
    from ouroboros.owner_words import _deduped, task_governing_words

    def stored(*rows):  # one carrier's stored list, read as a work reads its field, then one row per identity
        return _deduped(task_governing_words({FIELD: list(rows)})[0])

    older, later = _reply_row("Older reply", "dated", 4, named=False), _reply_row("This one", "chosen", 7)
    rows = stored(older, _draft(), later, _draft())
    assert [(row["text"], target and target["text"]) for _i, row, target in _with_targets(rows)] == [
        ("Older reply", DRAFT), ("This one", DRAFT)]
    held = {delivery_key(row, *_printed(row)[::2]) for row in rows[1:]}
    assert [row["text"] for row in unseen_start_rows(rows, held, {}, ())] == ["Older reply", DRAFT]
    cited = stored(older, {**_draft(), "reply_view": "authored"})
    assert cited[0]["text"] == "Older reply" and REPLY_ADDRESS not in cited[0]  # a cited passage: not whole
    assert REPLY_ADDRESS not in _deduped([older, _draft()])[0]  # rows met in a merge: their order names nothing

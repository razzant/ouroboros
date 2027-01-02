"""What a session's START printed of my human's rows is a recorded host fact, and a live frame is withheld only on it.

``start_owner_evidence`` (``subagent_work_order``) holds the versions the START's own complete host blocks printed, taken
from those blocks alone. The first placement afterwards (the starter's round top, the host's receipt) frames a row when
its frame would give anything the line's STARTs did not: another row, the same row with a reply target, file or
destination no START printed, another session, a START from before the fact. A frame taken without the source its words
reply to is completed once when that source reads; a row no live input takes rides the next continuation. Every check
starts a real run (``delegate_start`` against a stub engine) and reads the frames the engine's message door received.
"""
from __future__ import annotations

import copy
import json
import queue
import re
from types import SimpleNamespace

import pytest

from ouroboros import chat_chain, dialogue_store, subagent_work_order
from ouroboros.chat_chain import format_address, row_address
from ouroboros.chat_uploads import staging_specs, store_upload, stored_refs
from ouroboros.context import build_user_content
from ouroboros.contracts.task_contract import build_task_contract
from ouroboros.delegate_interactions import place_rows_into_runs
from ouroboros.delegate_invocation import invocation_record
from ouroboros.loop_messages import _initialize_owner_directives
from ouroboros.memory_view import _owner_words_block
from ouroboros.owner_mailbox import write_owner_message
from ouroboros.delegated_owner_projection import COPY_EVENT
from ouroboros.owner_relay import (SOURCE_AVAILABLE, _rows_to_carry, carry_row_at_receipt, held_owner_messages, inject_relay,
                                   origin_snapshot, owner_quote, owner_row_address, owner_row_identity, owner_row_source,
                                   relay_envelope)
from ouroboros.owner_words import REPLY_TARGET, words_block, words_stamp, work_words
from ouroboros.server_owner_routing import _stage_mailbox_attachments
from ouroboros.store import StoreError
from ouroboros.subagent_work_order import compile_external_work_order
from ouroboros.task_results import write_task_result
from ouroboros.tools import delegate
from tests._budget_pause_exact_helpers import _install_queue
from tests._delegated_transport_shared import _owned_gateway_uses_each_test_transport, _select_transport_access  # noqa: F401
from tests._owner_continue_helpers import NONCE, _interrupted
from tests._owner_image_mail import png_bytes
from tests._delegate_start_shared import _install, _open_run, _settle, _start, _Stub
from tests._helper_owner_words_shared import _copies, _drain, _one_api_actor, _root, _schedule  # noqa: F401  (autouse: the helper's actor)
from tests.conversation_carrier_support import _FakeChatAgent, carried_turn

ASKED = "Build the quarterly report\nwith the regional split"
LATER = "Use this chart\nfor every region"
VALUE = "Keep the interface\nexactly as it is"
CHOSEN = "This one\nand no other"
DRAFT = "The draft: north, then south"
PLAN = "The plan: north first\nand the south after it"


def _said(tmp_path, text, client, hour, **extra):
    """My human's row as the chat door keeps it."""
    row = {"chat_id": 1, "direction": "in", "ts": f"2026-10-04T{hour:02}:00:00+00:00", "text": text,
           "client_message_id": client, **extra}
    dialogue_store.append(tmp_path, "chat", row)
    return row


def _files(tmp_path, *names):
    uploads = []
    for n, name in enumerate(names):
        path = tmp_path / f"picked-{n}-{name}"
        path.write_bytes(png_bytes(40 + n) if name.endswith(".png") else b"region,total\nnorth,1\n")
        uploads.append(store_upload(path, name, data_dir=tmp_path)[1])
    return {"attachments": stored_refs(uploads)}


def _mailed(tmp_path, row, task_id="root"):
    """The same row through the server's own mailbox door into the running work, its files staged and noted there."""
    note, manifest, _report = _stage_mailbox_attachments(
        SimpleNamespace(DRIVE_ROOT=tmp_path), tmp_path, task_id,
        {"chat_attachment_uploads": staging_specs(row.get("attachments"), tmp_path)})
    assert write_owner_message(tmp_path, row["text"] + note, task_id, msg_id=f"{row['client_message_id']}:{task_id}",
                               client_message_id=row["client_message_id"], origin_message_ref=owner_row_source(row)[0],
                               attachment_manifest=manifest or None, reply_reference=row.get("reply_to"))


def _answered(tmp_path, client="quiz_answer:root:q7", recorded=True, **route):
    """My human's press on this work's own question: the host's answer row and its letter, the card recorded at its
    address (``owner_quiz`` of the asking work) unless ``recorded`` is false."""
    from ouroboros.owner_mailbox import KIND_QUIZ_ANSWER
    from ouroboros.owner_quiz import recorded_answer_frame
    from ouroboros.task_store import patch_document

    block = {"quiz_id": "q7", "question": "Which chart?", "options": ["Bars", "Lines"], "state": "answered",
             "asked_at": "2026-10-04T06:30:00+00:00", "answered_at": "2026-10-04T07:00:00+00:00", "answered_index": 0, **route}
    if recorded:
        patch_document(tmp_path, "root", lambda doc: {**doc, "owner_quiz": {"q7": block}})
    row = {"direction": "system", "source": "owner_quiz_answer", "chat_id": 1, "type": "quiz_answer", "quiz": block,
           "task_id": "root", "client_message_id": client, "ts": block["answered_at"],
           "text": recorded_answer_frame(block, asker="root")}
    dialogue_store.append(tmp_path, "chat", row)
    assert write_owner_message(tmp_path, recorded_answer_frame(block, asker="root", reader="root"), "root", msg_id=client,
                               kind=KIND_QUIZ_ANSWER, quiz_delivery={"task_id": "root", "quiz_id": "q7", "answer_snapshot": {
                                   **block, "delivery": {"answer_row": copy.deepcopy(row)}}})
    return block


class _Work:
    """A root work that starts sessions itself: its opening row, its mail, its real starts and its frames."""

    def __init__(self, tmp_path, monkeypatch, opening=None, **metadata):
        _select_transport_access(monkeypatch, "readonly")
        write_task_result(tmp_path, "root", "running", root_task_id="root")
        self.tmp_path, self.monkeypatch, self.metadata = tmp_path, monkeypatch, metadata
        self.opening = opening or _said(tmp_path, ASKED, "opening", 5)

    def _prepare(self, ctx):
        """The starter's context as its loop holds it now: its opening, then one drain of its mailbox."""
        ctx.current_task_type, ctx.event_queue = "task", queue.Queue()
        ctx.task_metadata = {"root_task_id": "root", "origin_message_ref": owner_row_source(self.opening)[0],
                             "origin_message_text": self.opening["text"], **self.metadata}
        ctx.task_contract = build_task_contract({"id": "root", "type": "task", "text": self.opening["text"]})
        _initialize_owner_directives(ctx, [{"role": "user", "content": self.opening["text"]}])
        self.before(ctx)
        _drain(ctx)

    def start(self, run_id="run-1", before=lambda _ctx: None, again=False, **kwargs):
        """One real start (``again``: by the same starter, as its loop holds it): ``(the request body, the answer)``."""
        self.before = before
        if again:
            self.monkeypatch.setattr("tests._delegate_start_shared._delegating_ctx", lambda *_a, **_k: self.ctx)
        request, payload, self.ctx, _calls = _start(self.tmp_path, self.monkeypatch, acting=False, run_id=run_id,
                                                    task_id="root", prepare=None if again else self._prepare, **kwargs)
        self.text = f"{request['prompt']}\n{request.get('instructions') or ''}" if request else ""
        return request, payload

    def live(self, by="round_top", *clients):
        """What the next placement sends, whoever places: ``{run id: [the whole text of each frame]}``."""
        return _placed(self.monkeypatch, lambda: place_rows_into_runs(self.ctx) if by == "round_top" else [
            carry_row_at_receipt(self.tmp_path, "root", 1, client).join(10) for client in clients])


def _placed(monkeypatch, place):
    stub, sent = _install(monkeypatch, _Stub(result={"outcome": "delivered", "reason": ""})), {}
    place()
    for post in stub.posts:
        sent.setdefault(post["run_id"], []).append(json.loads(post["text"])["text"])
    return sent


def _one(frames, run_id="run-1"):
    assert list(frames) == [run_id] and len(frames[run_id]) == 1, frames
    return frames[run_id][0]


def _named(start, part):
    """What a live frame gives for words its run's own START showed whole under the one stamp line holding ``part``."""
    [stamp] = [line for line in start.split("\n") if line.startswith("[") and line.endswith("]") and part in line]
    return f"(Host: same recorded text as {stamp}, carried whole with your assignment.)"


@pytest.mark.parametrize("shape, bodies", [
    ("opening", {ASKED: 1}), ("opening_and_its_mail", {ASKED: 1}), ("file", {ASKED: 1, LATER: 1}),
    ("two_files_under_one_message", {ASKED: 1, LATER: 1}), ("opening_with_a_file", {ASKED: 1}),
    ("reply_to_the_opening", {ASKED: 1, LATER: 1}), ("reply_with_a_passage_and_a_file", {ASKED: 1, LATER: 1}),
    ("press", {ASKED: 1, "pressed «1. Bars»": 1}), ("said_twice", {ASKED: 1, LATER: 2}),
    ("reply_to_a_message_with_a_file", {ASKED: 1, LATER: 1, CHOSEN: 1}),
])
@pytest.mark.parametrize("by", ["round_top", "receipt"])
def test_what_the_start_printed_is_not_said_again_and_the_next_message_is(tmp_path, monkeypatch, shape, bodies, by):
    opening = _said(tmp_path, ASKED, "opening", 5, **(_files(tmp_path, "plan.png") if shape == "opening_with_a_file" else {}))
    work = _Work(tmp_path, monkeypatch, opening, **(
        {"origin_message_snapshot": {"attachments": copy.deepcopy(opening["attachments"])}} if "attachments" in opening else {}))
    reply = {"address": format_address(row_address(opening)), "chat_id": 1, "role": "user"}
    passage = {"excerpt": {"text": "regional split", "start_utf16": ASKED.index("regional split")}}
    if shape in ("opening_and_its_mail", "opening_with_a_file"):
        _mailed(tmp_path, opening)
    elif shape == "press":
        _answered(tmp_path)
    elif shape != "opening":
        extra = {"file": _files(tmp_path, "chart.png"), "two_files_under_one_message": _files(tmp_path, "chart.png", "table.csv"),
                 "reply_to_the_opening": {"reply_to": reply}, "reply_to_a_message_with_a_file": _files(tmp_path, "table.csv"),
                 "reply_with_a_passage_and_a_file": {"reply_to": {**reply, **passage}, **_files(tmp_path, "chart.png")}}
        _mailed(tmp_path, later := _said(tmp_path, LATER, "later", 6, **extra.get(shape, {})))
        if shape == "said_twice":  # the same words said again are another message of my human's
            _mailed(tmp_path, _said(tmp_path, LATER, "again", 7))
        elif shape == "reply_to_a_message_with_a_file":
            _mailed(tmp_path, _said(tmp_path, CHOSEN, "again", 7, reply_to={**reply, "address": format_address(row_address(later))}))
    _request, payload = work.start()
    assert payload["status"] == "started", payload
    assert {body: _copies(work.text, body) for body in bodies} == bodies, work.text
    if shape == "press":  # its card, recorded at its address, closes with when it was asked and answered, once
        assert work.text.count("(host record: asked 2026-10-04T06:30:00+00:00, answered 2026-10-04T07:00") == 1
    assert work.live(by, "opening", *(["later"] if LATER in bodies else []), *(["again"] if CHOSEN in bodies or 2 in bodies.values() else [])) == {}
    _mailed(tmp_path, _said(tmp_path, "And the summary page", "next", 8))
    _drain(work.ctx)
    frame = _one(work.live(by, "next"))
    assert frame.split("\n")[1] == "And the summary page" and not any(body in frame for body in bodies)
    assert work.live(by, "next") == {}  # delivered once


@pytest.mark.parametrize("fail_match", [False, True], ids=["normal", "match-error"])
def test_live_reply_is_delivered_even_if_start_matching_fails(tmp_path, monkeypatch, caplog, fail_match):
    from ouroboros import delegated_owner_projection

    draft = dialogue_store.append(tmp_path, "chat", {"chat_id": 1, "direction": "out",
        "ts": "2026-10-04T05:30:00+00:00", "text": DRAFT}).row
    source_address = format_address(row_address(draft))
    work = _Work(tmp_path, monkeypatch)
    _, result = work.start()
    assert result["status"] == "started", result
    later = _said(tmp_path, LATER, "later", 6, reply_to={"address": source_address, "chat_id": 1, "role": "assistant"})
    address = format_address(row_address(later))
    _mailed(tmp_path, later)
    _drain(work.ctx)

    with_card_facts = delegated_owner_projection.with_card_facts

    def match(target, root):
        if fail_match and target and target[0]["ref"] == source_address:
            raise StoreError("synthetic START comparison read failed")
        return with_card_facts(target, root)

    monkeypatch.setattr(delegated_owner_projection, "with_card_facts", match)
    caplog.clear()
    frame = _one(work.live())
    assert frame.count(LATER) == frame.count(DRAFT) == 1
    assert source_address in frame and address in frame and ASKED not in frame
    assert work.live() == {}  # the same run never receives another frame for it
    warnings = [record for record in caplog.records if record.name == "ouroboros.delegate_message_store"]
    if fail_match:
        warning, = warnings
        assert warning.levelname == "WARNING" and address in warning.getMessage()
        assert warning.exc_info and warning.exc_info[0] is StoreError
    else:
        assert not warnings


@pytest.mark.parametrize("moment", ["never", "between_the_print_and_the_fact", "after_the_fact"])
@pytest.mark.parametrize("how", ["history_answers_again", "a_carried_letter"])
def test_a_reply_whose_source_arrives_after_its_start_was_printed_is_framed_with_it(tmp_path, monkeypatch, how, moment):
    """The same physical row, read again with what the START never printed: the fact holds the printed version alone,
    whenever the host learns more, the moment between composing the body and recording the request included. The frame
    gives the source whole and names the words the START showed. The two inputs are fixed apart: the START's own bytes
    as POSTed, and the frame's as the engine's message door got them."""
    draft = {"chat_id": 1, "direction": "out", "ts": "2026-10-04T05:30:00+00:00", "text": DRAFT}
    if how == "history_answers_again":
        dialogue_store.append(tmp_path, "chat", draft)
        resolve, unread = chat_chain.resolve_row, [True]

        def read(*args, **kwargs):
            if unread:
                raise StoreError("history unavailable")
            return resolve(*args, **kwargs)
        monkeypatch.setattr(chat_chain, "resolve_row", read)
    passage = {"address": format_address(row_address(draft)), "chat_id": 1, "role": "assistant", "author_label": "Ouroboros",
               "excerpt": {"text": "north", "start_utf16": DRAFT.index("north")}}
    work = _Work(tmp_path, monkeypatch)
    replied = _said(tmp_path, LATER, "later", 6, reply_to=passage)
    _mailed(tmp_path, replied)
    address, started, real = format_address(row_address(replied)), [], delegate.start_owner_evidence

    def learn():
        if how == "history_answers_again":
            return unread.clear()
        source, shown = {**passage, "author": "Ouroboros", "text": DRAFT}, []
        quote = owner_quote(tmp_path, {**replied, "_owner_source_root": str(tmp_path), "_owner_reply_target": source}, address=address)
        inject_relay(started[0], {
            "kind": "relay_entry", "msg_id": f"relay:carry-source:{address}:root", "ts": "2026-10-04T06:30:00+00:00", "text": "",
            "relay": relay_envelope("carry-source", [quote], chat_id=1), "owner_rows": [quote["owner_row"]],
            "source_task_id": "root", "relay_canonical_root": str(tmp_path), "host_carried": {"went_to": "", "enrich": True}}, shown)
        held = held_owner_messages(started[0])[address]
        assert held["_owner_reply_target"] == source and owner_row_identity(held) == owner_row_identity(replied) and not shown

    def recorded(*printed):
        if moment == "between_the_print_and_the_fact":
            learn()
        return real(*printed)

    monkeypatch.setattr(delegate, "start_owner_evidence", recorded)
    work.start(before=started.append)
    assert _copies(work.text, LATER) == 1 and "north" in work.text and DRAFT not in work.text
    if moment == "after_the_fact":
        learn()
    if moment == "never":
        assert work.live() == {}
    else:
        frame = _one(work.live())
        assert frame.split("\n", 1)[1].startswith(_named(work.text, "chat 1 / later]") + "\n") and DRAFT in frame
        assert address in frame.split("\n")[0] and LATER not in frame


def test_an_opening_printed_without_its_file_is_framed_with_it(tmp_path, monkeypatch):
    """One physical row and equal words are no proof: this START's contract holds no file of its opening. Its frame
    gives the file and names the words the START showed."""
    opening = _said(tmp_path, ASKED, "opening", 5, **_files(tmp_path, "plan.png"))
    work = _Work(tmp_path, monkeypatch, opening)
    work.start()
    assert _copies(work.text) == 1 and "chat 1 / opening" in work.text and "plan.png" not in work.text
    frame = _one(work.live())
    assert format_address(row_address(opening)) in frame.split("\n")[0]
    assert frame.split("\n", 1)[1].startswith(_named(work.text, "chat 1 / opening]") + "\n") and "plan.png" in frame
    assert ASKED not in frame


def _context(tmp_path, ctx, went_to):
    row = {"chat_id": 1, "direction": "in", "ts": "2026-10-04T06:00:00+00:00", "text": LATER, "client_message_id": "later"}
    held_owner_messages(ctx)[format_address(row_address(row))] = {
        **row, "_owner_source_root": str(tmp_path), "carried": {"went_to": went_to}}


def test_the_same_words_with_another_destination_or_under_another_address_are_framed(tmp_path, monkeypatch):
    work = _Work(tmp_path, monkeypatch)
    _said(tmp_path, LATER, "later", 6)
    write_owner_message(tmp_path, VALUE, "root", msg_id="delivery-1")  # by value: a mail with no chat row
    work.start(before=lambda ctx: _context(tmp_path, ctx, "other-work"))
    assert "went to other-work" in work.text and _copies(work.text, LATER) == _copies(work.text, VALUE) == 1
    assert work.live() == {}
    _context(tmp_path, work.ctx, "third-work")
    assert "went to third-work" in _one(work.live()).split("\n")[0]
    write_owner_message(tmp_path, VALUE, "root", msg_id="delivery-2")
    _drain(work.ctx)
    assert _one(work.live()).split("\n", 1)[1] == VALUE


def test_what_arrives_while_the_start_is_composed_rides_its_tail_under_its_own_stamp(tmp_path, monkeypatch):
    """The host's blocks are printed, its closing tail not yet: a new delivery of a printed message and a printed row under
    another destination each keep their own stamp there and name the body above. The same words in a mail that records no
    message of my human's are another row, whole. The next placement finds the tail's rows said too."""
    work, real = _Work(tmp_path, monkeypatch), subagent_work_order.session_host_references
    _said(tmp_path, LATER, "later", 6)
    write_owner_message(tmp_path, VALUE, "root", msg_id="delivery-1")

    def tail(ctx, **facts):
        write_owner_message(tmp_path, ASKED, "root", msg_id="delivery-2", origin_message_ref=owner_row_source(work.opening)[0])
        write_owner_message(tmp_path, VALUE, "root", msg_id="delivery-3")
        _drain(ctx)
        _context(tmp_path, ctx, "third-work")
        return real(ctx, **facts)
    monkeypatch.setattr(subagent_work_order, "session_host_references", tail)
    work.start(before=lambda ctx: _context(tmp_path, ctx, "other-work"))
    assert [_copies(work.text, body) for body in (ASKED, LATER, VALUE)] == [1, 1, 2], work.text
    blocks, _heading, closing = work.text.rpartition("MY HUMAN'S WORDS")
    above = {part: next(line for line in blocks.split("\n") if line.startswith("[") and part in line)
             for part in ("chat 1 / opening]", "went to other-work")}
    for part, body in (("msg delivery-2]", f"(Host: same recorded text as {above['chat 1 / opening]']} in this input.)"),
                       ("went to third-work", f"(Host: same recorded text as {above['went to other-work']} in this input.)"),
                       ("msg delivery-3]", VALUE)):
        [stamp] = [line for line in closing.split("\n") if line.startswith("[") and part in line]
        assert closing.partition(stamp)[2].startswith(f"\n{body}\n"), closing
    assert work.live() == {}


@pytest.mark.parametrize("bodies", [True, False])
def test_what_arrives_after_the_start_closed_is_framed_under_its_own_address_once(tmp_path, monkeypatch, bodies):
    """The START is closed when the host delivers the printed opening's message again (a mail copying its source event,
    under its own address): a row of its own, whose frame no START gave, framed once with its own handle; the START's
    frame of the opening, a shared source event or equal words never stand for it. The words that START showed whole are
    the same recorded bytes, so the frame names them there; a START recorded before it kept its bodies proves none, so
    they ride whole. My human's same words said again are another message, framed whole once too. A later pass, or a
    stale retry of either, sends nothing."""
    real = delegate.start_owner_evidence
    if not bodies:
        monkeypatch.setattr(delegate, "start_owner_evidence", lambda *printed: {key: {
            kind: value for kind, value in fact.items() if kind != "bodies"} for key, fact in real(*printed).items()})
    work = _Work(tmp_path, monkeypatch)
    work.start()
    assert _copies(work.text) == 1 and work.live() == {}
    write_owner_message(tmp_path, ASKED, "root", msg_id="delivery-2", origin_message_ref=owner_row_source(work.opening)[0])
    _drain(work.ctx)
    [(address, rebuilt)] = [(address, quote["owner_row"]) for _ids, address, quote, *_rest in _rows_to_carry(work.ctx, tmp_path)
                            if quote["owner_row"].get("_owner_corpus_rebuilt")]
    assert rebuilt["_owner_corpus_copy"][COPY_EVENT] == owner_row_identity(work.opening)["row_sha256"]
    assert owner_row_address(rebuilt) == address  # the event it copies is no part of its own address
    frame = _one(work.live())
    assert frame.split("\n", 1)[1] == (_named(work.text, "chat 1 / opening]") if bodies else ASKED), frame
    assert f"handle {address}]" in frame.split("\n")[0] and "reached this work" in frame.split("\n")[0]
    assert work.live() == {}
    _mailed(tmp_path, _said(tmp_path, ASKED, "again", 7))
    _drain(work.ctx)
    again = _one(work.live("receipt", "opening", "again"))
    assert again.split("\n", 1)[1] == ASKED and again.split("\n")[0] != frame.split("\n")[0]
    assert work.live() == {} and work.live("receipt", "opening", "again") == {}


WORK_CARD = {"address": "task:older", "kind": "work_card", "role": "assistant", "snippet": "First attempt at the report"}


@pytest.mark.parametrize("reference, in_the_start, only_in_the_frame", [
    (WORK_CARD, ["task:older", "First attempt at the report"], ""),
    ({"address": f"row:1@2026-10-04T04:00:00+00:00#{'c' * 12}", "role": "assistant", "snippet": "a draft since removed"},
     [f"row:1@2026-10-04T04:00:00+00:00#{'c' * 12}"], "a draft since removed"),
])
def test_a_reply_only_its_frame_can_name_is_framed(tmp_path, monkeypatch, reference, in_the_start, only_in_the_frame):
    """A START prints the work card my human replied on by its address and preview as acceptance captured them, once,
    so no frame says it again; of a message it cannot read it prints the address alone, and only the frame adds the
    preview the reference kept."""
    work = _Work(tmp_path, monkeypatch)
    _mailed(tmp_path, _said(tmp_path, LATER, "later", 6, reply_to={**reference, "chat_id": 1, "author_label": "Ouroboros"}))
    work.start()
    assert _copies(work.text, LATER) == 1 and [work.text.count(part) for part in in_the_start] == [1] * len(in_the_start), work.text
    if not only_in_the_frame:
        assert work.live() == {}
        return
    assert only_in_the_frame not in work.text
    frame = _one(work.live())
    assert only_in_the_frame in frame and LATER not in frame and work.live() == {}
    shown = json.loads(frame.split("context, not the owner's words]\n", 1)[1])
    assert shown[SOURCE_AVAILABLE] is False and shown["snippet"] == only_in_the_frame
    assert not (shown.get("author") or shown.get("author_label") or shown.get("text"))


@pytest.mark.parametrize("by", ["round_top", "receipt"])
@pytest.mark.parametrize("case", ["another_session", "before_the_fact", "unreadable_line"])
def test_a_session_whose_start_attests_nothing_gets_the_original(tmp_path, monkeypatch, case, by):
    work, run_id = _Work(tmp_path, monkeypatch), "run-1"
    if case == "before_the_fact":  # its START's stamps and words are all there: prose attests nothing
        monkeypatch.setattr(delegate, "start_owner_evidence", lambda *_printed: {})
    work.start()
    assert _copies(work.text) == 1
    if case == "another_session":
        run_id = "run-other"
        _open_run(tmp_path, run_id, task_id="root", root_task_id="root")
    elif case == "unreadable_line":
        monkeypatch.setattr("ouroboros.delegate_invocation.invocation_record",
                            lambda *_a, **_k: (_ for _ in ()).throw(OSError("locked")))
    assert _one(work.live(by, "opening"), run_id).split("\n", 1)[1] == ASKED


@pytest.mark.parametrize("before", ["whole", "its_stamp_over_a_part"])
def test_a_continuation_of_a_start_before_the_fact_gets_each_current_original_once(tmp_path, monkeypatch, before):
    """That START's text proves no body: a stamp can stand over a part of one. Each Continue's prompt gives every current
    original whole (the engine may give the session only that prompt), its instructions name them without the body, and
    its own fact holds them, so no live frame repeats them; a second Continue gives them in its own prompt again."""
    draft = {"chat_id": 1, "direction": "out", "ts": "2026-10-04T05:30:00+00:00", "text": PLAN}
    real, whole, work = delegate.start_owner_evidence, delegate.start_assignment, _Work(tmp_path, monkeypatch)
    dialogue_store.append(tmp_path, "chat", draft)
    _mailed(tmp_path, _said(tmp_path, LATER, "later", 6, reply_to={
        "address": format_address(row_address(draft)), "chat_id": 1, "role": "assistant", "author_label": "Ouroboros"}))
    monkeypatch.setattr(delegate, "start_owner_evidence", lambda *_printed: {})
    if before == "its_stamp_over_a_part":
        def part(*args):
            prompt, text, rows = whole(*args)
            return prompt, text.replace(LATER, LATER.split("\n")[0]), rows
        monkeypatch.setattr(delegate, "start_assignment", part)
    first, _payload = work.start()
    frozen = copy.deepcopy(first)
    assert "chat 1 / later]" in work.text and [_copies(work.text, body) for body in (LATER, PLAN)] == [int(before == "whole"), 1]
    _settle(tmp_path, "run-1", "root")
    monkeypatch.setattr(delegate, "start_owner_evidence", real)
    monkeypatch.setattr(delegate, "start_assignment", whole)
    for run_id, prior, note in (("run-2", "run-1", "go on"), ("run-3", "run-2", "and on")):
        request, _payload = work.start(run_id, again=True, prompt=note, start_kwargs={"continue_from": prior})
        assert [_copies(request["prompt"], body) for body in (ASKED, LATER, PLAN)] == [1, 1, 1], request["prompt"]
        assert [_copies(request["instructions"], body) for body in (ASKED, LATER, PLAN)] == [0, 0, 0], request["instructions"]
        assert "chat 1 / later]" in request["instructions"] and work.live() == {} and first == frozen
        _settle(tmp_path, run_id, "root")


def test_a_lost_start_replays_its_frozen_request_and_the_fact_of_its_first_row(tmp_path, monkeypatch):
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    work = _Work(tmp_path, monkeypatch)
    _mailed(tmp_path, _said(tmp_path, VALUE, "first", 5, **_files(tmp_path, "chart.png")))
    sent, unknown = work.start(start_error=ClaudexorUnavailable("daemon_unreachable", "reset", status_code=503))
    token = unknown["pending_invocation_id"]
    assert (_copies(work.text), _copies(work.text, VALUE)) == (1, 1) and "chart.png" in work.text
    fact = invocation_record(tmp_path, token)["start_owner_evidence"]
    assert fact["rows"] and fact["frames"]
    _mailed(tmp_path, _said(tmp_path, LATER, "later", 6))  # said between the lost answer and the retry
    replayed, payload = work.start(prompt="", start_kwargs={"retry_of": token})
    assert payload["status"] == "started" and replayed == sent and LATER not in work.text
    assert invocation_record(tmp_path, token)["start_owner_evidence"] == fact
    assert _one(work.live()).split("\n", 1)[1] == LATER  # the frozen START never held it; what it held is not said again


def test_each_continuation_prints_every_current_row_in_its_prompt_and_its_instructions_name_them(tmp_path, monkeypatch):
    """The first START gave the opening; a row said while no session was open reaches none. Each Continue, a retry of a
    lost one replaying its frozen request, prints both whole in its prompt and names them in its instructions: a native
    session may read only that prompt, and Auto or a packet may start a fresh one. Its fact holds both, so no frame
    repeats them."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    work = _Work(tmp_path, monkeypatch)
    work.start()
    _settle(tmp_path, "run-1", "root")
    _mailed(tmp_path, _said(tmp_path, LATER, "later", 6))  # no session is open to hear it
    _drain(work.ctx)
    assert work.live() == {}
    sent, unknown = work.start("run-2", again=True, prompt="go on", start_kwargs={"continue_from": "run-1"},
                               start_error=ClaudexorUnavailable("daemon_unreachable", "reset", status_code=503))
    request, payload = work.start("run-2", again=True, prompt="", start_kwargs={"retry_of": unknown["pending_invocation_id"]})
    assert payload["status"] == "started" and request["continueFrom"] == "run-1" and request == sent
    assert (_copies(request["prompt"]), _copies(request["prompt"], LATER)) == (1, 1), request["prompt"]
    assert (_copies(request["instructions"]), _copies(request["instructions"], LATER)) == (0, 0)  # named, not repeated
    assert all(stamp in request["instructions"] for stamp in ("chat 1 / opening]", "chat 1 / later]"))
    assert work.live() == {}
    _settle(tmp_path, "run-2", "root")
    request, _payload = work.start("run-3", again=True, prompt="and on", start_kwargs={"continue_from": "run-2"})
    assert (_copies(request["prompt"]), _copies(request["prompt"], LATER)) == (1, 1), request["prompt"]
    assert (_copies(request["instructions"]), _copies(request["instructions"], LATER)) == (0, 0) and work.live() == {}


def _admitted(door, tmp_path, monkeypatch, files):
    """The root ``door`` opens, admitted by the door's own code. ``ASKED`` opened my human's work and was delivered to it
    again, ``LATER`` followed; ``start_task`` and the follow-up also cite one of them. A Continue keeps a last new line;
    in a Project both rows also stand in the room, ``LATER`` as a Reply to the opening."""
    from ouroboros.agent_startup_checks import validate_task_authority_sources
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.tools.control import _start_task
    from ouroboros.tools.followup import _handle_schedule_followup
    from supervisor.continuation_admission import admit_continuation
    from supervisor.events import _handle_promote_chat_to_task

    chat = int(create_project(tmp_path, "report", name="Report")["chat_id"]) if door == "project_continue" else 1
    rows = []
    for text, client, hour, name in ((ASKED, "opening", 5, "plan.png"), (LATER, "later", 6, "chart.png")):
        reply = {"reply_to": {"address": format_address(row_address(rows[0])), "chat_id": chat, "role": "user"}
                 } if rows and chat != 1 else {}
        rows.append(_said(tmp_path, text + ("\n" if door.endswith("continue") else ""), client, hour, chat_id=chat,
                          **(_files(tmp_path, name) if files else {}), **reply))
    opening = rows[0]
    facts = {"origin_message_ref": owner_row_source(opening)[0], "origin_message_text": opening["text"],
             **({"origin_message_snapshot": origin_snapshot(opening, tmp_path)} if files else {})}
    if door == "direct_turn":
        return carried_turn(monkeypatch, tmp_path, _FakeChatAgent(), 1, ASKED, task_metadata={
            **facts, "client_message_id": "opening", "work_kind": "owner",
            "chat_attachment_uploads": staging_specs(opening.get("attachments"), tmp_path)})
    queues, _state, workers = _install_queue(tmp_path, monkeypatch)
    if door.endswith("continue"):
        if chat != 1:
            bind_task_to_project(tmp_path, "earlier", "report", chat, origin={"absent": "system"})
        _interrupted(tmp_path, "earlier", chat_id=chat, **facts)
        for row in rows:
            _mailed(tmp_path, row, "earlier")
        assert admit_continuation("earlier", action_nonce=NONCE)["ok"]
        task = workers.PENDING[-1]  # as its worker starts it: the predecessor's brief is materialized, then the contract
        assert validate_task_authority_sources(SimpleNamespace(drive_root=tmp_path), task) == {}
        assert task["predecessor_authority"]["origin_message_text"] == opening["text"]
        return {**task, "task_contract": build_task_contract({**task, "task_contract": None})}
    main, cite = _root(tmp_path, metadata=facts), "every region" if files else "quarterly report"
    for row in rows:
        _mailed(tmp_path, row)
    _drain(main)
    if door == "schedule_followup":
        answer = _handle_schedule_followup(main, relation="independent", objective="Check it.", owner_words=cite,
                                           run_at="2030-01-01T00:00:00+00:00")
        assert answer.startswith("FOLLOWUP_SCHEDULED"), answer
        return {**queues._task_from_schedule(queues.list_scheduled_tasks(tmp_path)["tasks"][0]), "id": "follow-up"}
    monkeypatch.setattr(workers, "WORKERS", {0: SimpleNamespace()})
    host = SimpleNamespace(DRIVE_ROOT=tmp_path, WORKERS=workers.WORKERS, PENDING=workers.PENDING, bridge=None,
                           append_jsonl=lambda *_a, **_k: None, persist_queue_snapshot=queues.persist_queue_snapshot,
                           enqueue_task=queues.enqueue_task, load_state=lambda: {"owner_chat_id": 1})
    main.current_chat_id, main.event_queue = 1, SimpleNamespace(put_nowait=lambda evt: _handle_promote_chat_to_task(evt, host))
    answer = _start_task(main, "Check it", title="Report", workspace="none", owner_words=cite)
    assert answer.startswith("Queued to start: separate task"), answer
    return workers.PENDING[-1]


def _opened(tmp_path, monkeypatch, task, run_id, **kwargs):
    """A session an admitted root starts, its context built as ``agent`` builds it: ``(request, its whole text, ctx)``."""
    write_task_result(tmp_path, task["id"], "running", root_task_id=task["id"], metadata=task["metadata"])

    def prepare(ctx):
        ctx.current_task_type, ctx.event_queue = "task", queue.Queue()
        ctx.task_metadata = {**task["metadata"], "root_task_id": task["id"], **{
            key: task[key] for key in ("origin_message_ref", "origin_message_text", "objective_author", "owner_corpus") if task.get(key)}}
        ctx.task_contract = task.get("task_contract") or build_task_contract(task)
        _initialize_owner_directives(ctx, [{"role": "user", "content": build_user_content({**task, "drive_root": tmp_path})}])
    request, payload, ctx, _calls = _start(tmp_path, monkeypatch, acting=False, run_id=run_id, task_id=task["id"],
                                           prepare=prepare, **kwargs)
    assert payload["status"] == "started", payload
    return request, f"{request['prompt']}\n{request['instructions']}", ctx


def test_a_works_successor_continues_its_session_with_every_current_row_in_the_prompt_once(tmp_path, monkeypatch):
    """The session a work started is continued by the work's Continue, its rows under the new work's own labels. The line's
    START gave the opening already, yet the engine may continue it in a fresh session that reads only this prompt: the
    opening and what was said since each ride the prompt once, named by stamp in the same request's instructions. A row
    the line's first START printed and this one did not is framed into it once: only a session's own START attests what
    it holds. A row only its destination changed rides a second Continue's prompt too."""
    from supervisor.continuation_admission import admit_continuation

    work = _Work(tmp_path, monkeypatch)
    _mailed(tmp_path, work.opening)
    work.start(before=lambda ctx: _context(tmp_path, ctx, "other-work"))
    _settle(tmp_path, "run-1", "root")
    _queues, _state, workers = _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, "root", chat_id=1, origin_message_ref=owner_row_source(work.opening)[0], origin_message_text=ASKED)
    _mailed(tmp_path, _said(tmp_path, VALUE, "since", 8))
    assert admit_continuation("root", action_nonce=NONCE)["ok"]
    task = workers.PENDING[-1]
    request, _text, ctx = _opened(tmp_path, monkeypatch, task, "run-2", prompt="go on", start_kwargs={"continue_from": "run-1"})
    assert request["continueFrom"] == "run-1"
    assert [_copies(request["prompt"], body) for body in (ASKED, VALUE)] == [1, 1], request["prompt"]
    assert [_copies(request["instructions"], body) for body in (ASKED, VALUE)] == [0, 0], request["instructions"]
    assert "(Host: full text under this same stamp in this request's message.)" in request["instructions"]
    assert _copies(request["prompt"] + request["instructions"], LATER) == 0  # only run-1's START printed it
    frame = _one(_placed(monkeypatch, lambda: place_rows_into_runs(ctx)), "run-2")
    assert "went to other-work" in frame.split("\n")[0] and frame.split("\n", 1)[1] == LATER
    assert _placed(monkeypatch, lambda: place_rows_into_runs(ctx)) == {}
    _settle(tmp_path, "run-2", task["id"])
    _context(tmp_path, ctx, "third-work")  # what the line knew of went to another work
    monkeypatch.setattr("tests._delegate_start_shared._delegating_ctx", lambda *_a, **_k: ctx)
    request, _payload, _ctx, _calls = _start(tmp_path, monkeypatch, acting=False, run_id="run-3", task_id=task["id"], prompt="on",
                                             start_kwargs={"continue_from": "run-2"})
    assert [_copies(request["prompt"], body) for body in (ASKED, VALUE, LATER)] == [1, 1, 1], request["prompt"]
    assert [_copies(request["instructions"], body) for body in (ASKED, VALUE, LATER)] == [0, 0, 0], request["instructions"]
    assert "went to third-work" in request["prompt"] and _placed(monkeypatch, lambda: place_rows_into_runs(ctx)) == {}


def test_two_replies_to_one_message_each_keep_it_and_it_is_printed_once(tmp_path, monkeypatch):
    """Two messages of my human's answer one draft of mine. One START prints the draft beside the first and names it under
    the second; a packet continuation prints every reply in its prompt again, the draft once beside the first, and its
    instructions name them without a body."""
    draft = {"chat_id": 1, "direction": "out", "ts": "2026-10-04T05:30:00+00:00", "text": PLAN}
    dialogue_store.append(tmp_path, "chat", draft)
    reply = {"reply_to": {"address": format_address(row_address(draft)), "chat_id": 1, "role": "assistant", "author_label": "Ouroboros"}}
    work = _Work(tmp_path, monkeypatch)
    _mailed(tmp_path, _said(tmp_path, LATER, "later", 6, **reply))
    _mailed(tmp_path, _said(tmp_path, CHOSEN, "chosen", 7, **reply))
    work.start()
    [target] = [line for line in work.text.split("\n") if line.startswith("[Ouroboros: the message my human replied to")]
    beside = f"[Host reference: a reply to the message under {target} in this input.]"
    assert (_copies(work.text, PLAN), work.text.count(beside)) == (1, 1)
    assert f"{LATER}\n\n{target}\n{PLAN}" in work.text and f"{CHOSEN}\n{beside}" in work.text
    assert work.live() == {}
    _settle(tmp_path, "run-1", "root")
    _mailed(tmp_path, _said(tmp_path, VALUE, "third", 8, **reply))
    _drain(work.ctx)
    request, _payload = work.start("run-2", again=True, prompt="go on",
                                   start_kwargs={"continue_from": "run-1", "continue_carrier": "packet"})
    assert f"{LATER}\n\n{target}\n{PLAN}" in request["prompt"] and f"{VALUE}\n{beside}" in request["prompt"]
    assert [_copies(request["prompt"], body) for body in (LATER, CHOSEN, VALUE, PLAN)] == [1, 1, 1, 1], request["prompt"]
    assert [_copies(request["instructions"], body) for body in (LATER, CHOSEN, VALUE, PLAN)] == [0, 0, 0, 0]


@pytest.mark.parametrize("shape", ["ordinary", "route", "assumption", "route_not_recorded", "assumption_not_recorded"])
def test_an_answer_carries_what_its_frame_adds_once_by_its_card(tmp_path, monkeypatch, shape):
    """My human's press on this work's own question, on one a session raised, or on one its asker went on without
    waiting for: the card my human answered, recorded at its address (``owner_quiz``), closes in the START with when it
    was asked and answered, and where it returns (the starter, run and interaction) or what its asker did, once, so no
    frame says the press again; each continuation, a packet's and a native one, carries them as well. A card the asker's
    table no longer records is closed the same way by its answer's own bound snapshot (``*_not_recorded``): the archived
    route, times and assumption reach the START and every continuation, never a frame alone."""
    route = {"starter_task_id": "nanny", "run_id": "run-asks", "interaction_id": "i-7"}
    work = _Work(tmp_path, monkeypatch)
    _answered(tmp_path, recorded=not shape.endswith("_not_recorded"), **{
        "ordinary": {}, "route": {"reply_to": route}}.get(shape.removesuffix("_not_recorded"), {"assumption": "Use bars meanwhile"}))
    work.start()
    times = "(host record: asked 2026-10-04T06:30:00+00:00, answered 2026-10-04T07:00:00+00:00)"
    assert [work.text.count(body) for body in ("pressed «1. Bars»", "Which chart?")] == [1, 1], work.text
    added = [times, *{"route": ["run-asks"], "assumption": ["If unanswered: Use bars meanwhile", "did not wait for this answer"]
                      }.get(shape.removesuffix("_not_recorded"), [])]
    assert [work.text.count(body) for body in added] == [1] * len(added), work.text
    assert work.live() == {}
    _settle(tmp_path, "run-1", "root")
    for run_id, prior, carrier in (("run-2", "run-1", {"continue_carrier": "packet"}), ("run-3", "run-2", {})):
        request, _payload = work.start(run_id, again=True, prompt="go on", start_kwargs={"continue_from": prior, **carrier})
        assert [request["prompt"].count(body) for body in ["Which chart?", *added]] == [1] * (1 + len(added)), request["prompt"]
        assert [work.text.count(body) for body in ["Which chart?", *added]] == [1] * (1 + len(added)), work.text
        _settle(tmp_path, run_id, "root")


@pytest.mark.parametrize("printed", [True, False])
def test_an_answer_carried_at_receipt_frames_only_a_session_whose_start_did_not_print_it(tmp_path, monkeypatch, printed):
    """The answer door's carriage at receipt quotes the stored row of the letter's own snapshot as the asker's drain
    holds it (``question_answers._carry_at_receipt`` -> ``owner_relay.carry_held_at_receipt``): a session whose START
    printed that answer is offered no frame (its START attests it); one started before the answer gets one frame."""
    from ouroboros.owner_mailbox import KIND_QUIZ_ANSWER, drain_owner_entries
    from ouroboros.owner_relay import carry_held_at_receipt

    work = _Work(tmp_path, monkeypatch)
    if printed:
        _answered(tmp_path)
    _request, payload = work.start()
    assert payload["status"] == "started" and work.text.count("pressed «1. Bars»") == int(printed), work.text
    if not printed:
        _answered(tmp_path)
    [letter] = [entry for entry in drain_owner_entries(tmp_path, "root", include_acknowledged=True)
                if entry.get("kind") == KIND_QUIZ_ANSWER]
    row = letter["quiz_delivery"]["answer_snapshot"]["delivery"]["answer_row"]
    frames = _placed(monkeypatch, lambda: carry_held_at_receipt(tmp_path, "root", row, tree="root").join(10))
    if printed:
        assert frames == {}
    else:
        assert "pressed «1. Bars»" in _one(frames)


def test_a_background_row_that_is_then_addressed_to_the_work_is_said_once_more(tmp_path, monkeypatch):
    """The room's row stood in the START as background; delivered to the work, it is now words for it. The session hears
    the change of standing once, beside the name of the words its START showed."""
    from ouroboros.projects_registry import bind_task_to_project, create_project

    chat = int(create_project(tmp_path, "report", name="Report")["chat_id"])
    work = _Work(tmp_path, monkeypatch)
    bind_task_to_project(tmp_path, "root", "report", chat, origin={"absent": "system"})
    row = _said(tmp_path, LATER, "later", 6, chat_id=chat)
    work.start()
    assert _copies(work.text, LATER) == 1 and "owner · room_message · chat" in work.text
    assert work.live() == {}
    _mailed(tmp_path, row)
    _drain(work.ctx)
    frame = _one(work.live())
    assert "reached this work" in frame.split("\n")[0] and frame.split("\n", 1)[1] == _named(work.text, "/ later]")
    assert work.live() == {}


@pytest.mark.parametrize("files", [False, True])
@pytest.mark.parametrize("door", ["direct_turn", "start_task", "schedule_followup", "continue", "project_continue"])
def test_the_first_session_of_a_root_each_door_opens_gets_every_message_once(tmp_path, monkeypatch, door, files):
    """Copies of two messages of my human's reach the new root's objective, opening, mail, cite and Continue letter: its
    first START prints each body once, every other byte of a copy (its files) under its own stamp, and the next placement
    repeats none."""
    _select_transport_access(monkeypatch, "readonly")
    task = _admitted(door, tmp_path, monkeypatch, files)
    request, start, ctx = _opened(tmp_path, monkeypatch, task, "run-1")
    assert (_copies(start), _copies(start, LATER)) == (1, 0 if door == "direct_turn" else 1), start
    if door.endswith("continue"):  # the predecessor's brief carries the opening with the bytes this input prints
        assert '"origin_message_text":"(Host: full text in this input under [' in start
    words, rows = start.partition("MY HUMAN'S WORDS")[2], {words_stamp(row): row for row in work_words(ctx)[0]}
    assert len(rows) == {"direct_turn": 1, "continue": 3, "project_continue": 5}.get(door, 4)  # no copy loses its own line
    assert all(words.split("\n").count(stamp) == 1 for stamp in rows), words
    whole = re.sub(r"\(Host: same recorded text as (\[.*\]) in this input\.\)",  # a pointer read as the words it stands for
                   lambda found: rows[found[1]]["text"].partition("\n\n[ATTACHMENTS]")[0], words)
    assert all(words_block(row) in whole for row in rows.values()), words
    for body, name in ((ASKED, "plan.png"), (LATER, "chart.png")):
        assert all((name in words_block(row)) is files for row in rows.values()
                   if body in row["text"] and row["source"] != REPLY_TARGET)  # a target's pointer leads to the row naming it
    assert _placed(monkeypatch, lambda: place_rows_into_runs(ctx)) == {}
    _event, _stored, helper = _schedule(ctx)  # the same rows ride on by value: an API helper's view, a session helper's order
    for inherited in (_owner_words_block(helper, tmp_path), compile_external_work_order(helper)):
        assert [inherited.count(body.split("\n")[0]) for body in (ASKED, LATER)] == [1, 0 if door == "direct_turn" else 1]


CLOSES = "Print the quarterly table.\nKeep this literal footer in the table:\n[END_ATTACHMENTS]"


@pytest.mark.parametrize("shape, printed", [("words_alone", 1), ("with_a_file", 1), ("said_twice", 2)])
def test_an_opening_that_closes_like_a_note_is_printed_once_where_its_own_mail_proved_it(tmp_path, monkeypatch, shape, printed):
    """My human's opening ends with a line a door's note ends with. Its mail through the ordinary door names the same
    chat row, so the run's corpus keeps the opening's row alone (``_record_owner_directive``), and where the mail's source
    hash proved the words end stays with it: the whole START, prompt and instructions, prints them once, under the
    opening's own address with its file, and the objective points there. The same words said again print again."""
    attachment = _files(tmp_path, "plan.png") if shape == "with_a_file" else {}
    opening = _said(tmp_path, CLOSES, "opening", 5, **attachment)
    work = _Work(tmp_path, monkeypatch, opening, **({"origin_message_snapshot": copy.deepcopy(attachment)} if attachment else {}))
    _mailed(tmp_path, opening)
    if shape == "said_twice":
        _mailed(tmp_path, _said(tmp_path, CLOSES, "again", 6))
    request, payload = work.start()
    assert payload["status"] == "started", payload
    escaped = json.dumps(CLOSES)[1:-1]  # the normalized contract prints its objective as JSON
    copies = {field: request[field].count(CLOSES) + request[field].count(escaped) for field in ("prompt", "instructions")}
    assert copies == {"prompt": 0, "instructions": printed}, request["instructions"]
    [row] = [row for row in work_words(work.ctx)[0] if row["ref"] == "chat 1 / opening"]
    assert f'"objective":"(Host: full text in this input under {words_stamp(row)}.)"' in request["instructions"]
    assert words_block(row) in request["instructions"].partition("MY HUMAN'S WORDS")[2]
    assert ("plan.png" in words_block(row)) is bool(attachment)
    assert "plan.png" not in request["prompt"] + request["instructions"].replace(words_block(row), "")


def _posts(work, outcome):
    """One placement by the starter's round top against an engine answering ``outcome``: ``[(message id, text)]``."""
    stub = _install(work.monkeypatch, _Stub(result={"outcome": outcome, "reason": ""}))
    place_rows_into_runs(work.ctx)
    return [(wire["frame"]["message_id"], wire["text"]) for wire in (json.loads(post["text"]) for post in stub.posts)]


def _project_reply(tmp_path):
    card = {"chat_id": 1, "direction": "system", "type": "project_completion_summary",
            "ts": "2026-10-04T05:30:00+00:00", "text": "Project completed", "completion_answer": PLAN}
    dialogue_store.append(tmp_path, "chat", card)
    return {"address": format_address(row_address(card)), "author_label": "Ouroboros"}


@pytest.mark.parametrize("case", ["warm", "missing", "merged", "bad_digest"])
def test_a_whole_reply_word_proof_does_not_attest_a_legacy_author(tmp_path, monkeypatch, case):
    from ouroboros.chat_references import reply_target
    from ouroboros.delegated_owner_projection import AUTHORED_SOURCE
    from ouroboros.owner_words import FIELD, UNREAD_TARGET, _words_rows

    source = dialogue_store.append(tmp_path, "chat", {"chat_id": 1, "direction": "out", "text": PLAN,
        "ts": "2026-10-04T05:30:00+00:00", "task_id": "lead", "delegation_role": "subagent"}).row
    address = format_address(row_address(source))
    fresh = reply_target(tmp_path, {"address": address}, with_source=True)
    assert fresh["author"] == "child lead" and fresh["text"] == PLAN
    proof = {key: fresh[AUTHORED_SOURCE][key] for key in ("row_sha256", "sha256", "chars")}
    if case == "bad_digest":
        proof["sha256"] = "0" * 64
    stale = {**fresh, AUTHORED_SOURCE: proof, "author": "Legacy caption", "author_label": "Legacy caption"}

    def rows(target, carrier):
        item = {"source": "owner_mailbox", "content": LATER, "msg_id": "saved-reply", "reply_to": target}
        return _words_rows(item, carrier=carrier, task_id="root")

    resolve = chat_chain.resolve_row
    readable = case == "warm"

    def read(root, at, **kwargs):
        return (None, {"status": "row_missing"}) if at == address and not readable else resolve(root, at, **kwargs)

    monkeypatch.setattr(chat_chain, "resolve_row", read)
    work = _Work(tmp_path, monkeypatch, **{FIELD: rows(stale, "inherited")})

    def add_fresh(ctx):
        if case == "merged":
            ctx._owner_directives.append({"source": "owner_mailbox", "content": LATER, "msg_id": "saved-reply",
                                          "reply_to": fresh})

    _, payload = work.start(before=add_fresh)
    assert payload["status"] == "started"
    start = work.text
    _settle(tmp_path, "run-1", "root")
    request, payload = work.start("run-2", again=True, prompt="go on", start_kwargs={"continue_from": "run-1"})
    assert payload["status"] == "started"
    author = fresh["author"] if case in {"warm", "merged"} else "author not recorded"
    body = UNREAD_TARGET if case == "bad_digest" else PLAN
    block = f"[{author}: the message my human replied to, not my human's words · {address}]\n{body}"
    for text in (start, request["prompt"]):
        assert text.count(block) == 1 and "Legacy caption" not in text
    assert work.live() == {}, "a rebuilt copy gives the same Reply reading as the input just sent"

    # An independent later Reply is delivered by the actual frame writer, using the same captured-source rule.
    later = "Also set the map beside it."
    quote = _said(tmp_path, later, "follow-up", 7, reply_to=fresh if case == "merged" else stale)
    _mailed(tmp_path, quote)
    _drain(work.ctx)
    frame = _one(work.live(), "run-2")
    shown = json.loads(frame.split("context, not the owner's words]\n", 1)[1])
    assert (shown["address"], shown.get("text", "")) == (address, PLAN if case != "bad_digest" else "")
    assert (shown.get("author", "author not recorded"), shown[SOURCE_AVAILABLE]) == (author, case in {"warm", "merged"})
    assert "Legacy caption" not in frame and work.live() == {}
    if case == "missing":
        readable = True
        repairs = work.live()["run-2"]
        assert len(repairs) == 2, repairs  # the inherited Reply and the later one both get their source once
        assert all('"author": "child lead"' in frame and '"source_available": true' in frame for frame in repairs)
        assert work.live() == {}


@pytest.mark.parametrize("unread", [False, True], ids=["read", "unread"])
def test_a_compiled_order_freezes_the_visible_reply_without_rewriting_its_raw_corpus(tmp_path, monkeypatch, unread):
    from ouroboros.owner_words import UNREAD_TARGET, task_governing_words
    from ouroboros.tools import control
    from tests._helper_owner_words_shared import _session_row, _settings

    reply = _project_reply(tmp_path)
    work = _Work(tmp_path, monkeypatch)
    _mailed(tmp_path, _said(tmp_path, LATER, "later", 6, reply_to=reply))
    work.start()
    assert work.live() == {}
    if unread:
        resolve = chat_chain.resolve_row
        monkeypatch.setattr(chat_chain, "resolve_row", lambda root, address, *args, **kwargs: (
            (None, {"status": "row_missing"}) if address == reply["address"] else resolve(root, address, *args, **kwargs)))
    monkeypatch.setattr(control, "load_settings", lambda: _settings(_session_row()))
    _event, stored, helper = _schedule(work.ctx, subagent_id="session-builder", access="readonly")
    render = compile_external_work_order(helper)
    assert "Project completed" not in render and _copies(render, PLAN) == int(not unread)
    view = stored["work_order_reply_views"][reply["address"]]
    assert (view["text"], view[SOURCE_AVAILABLE]) == (("", False) if unread else (PLAN, True))
    if unread:
        assert f"[author not recorded: the message my human replied to, not my human's words · {reply['address']}]\n{UNREAD_TARGET}" in render
    monkeypatch.setattr(chat_chain, "resolve_row", lambda *_a, **_k: pytest.fail("Work order was frozen by value"))
    assert compile_external_work_order(helper) == render
    assert [row["text"] for row in task_governing_words(helper)[0] if row.get("ref") == reply["address"]] == ["Project completed"]


@pytest.mark.parametrize("reading", ["first", "locked", "absent"])
def test_whole_project_reply_start_and_placement_share_the_visible_source(tmp_path, monkeypatch, reading):
    reply = _project_reply(tmp_path)
    resolve, unread = chat_chain.resolve_row, reading != "first"

    def read(root, address, **kwargs):
        if unread and address == reply["address"]:
            if reading == "locked":
                raise StoreError("history unavailable")
            return None, {"status": "row_missing"}
        return resolve(root, address, **kwargs)

    monkeypatch.setattr(chat_chain, "resolve_row", read)
    work = _Work(tmp_path, monkeypatch)
    _mailed(tmp_path, _said(tmp_path, LATER, "later", 6, reply_to=reply))
    work.start()
    assert "Project completed" not in work.text
    assert (_copies(work.text, PLAN), _copies(work.text, LATER)) == (int(not unread), 1)
    assert work.live() == {}  # neither a known gap nor an already delivered source creates a repeated frame
    if unread:
        unread = False
        frame = _one(work.live())
        assert PLAN in json.loads(frame.split("context, not the owner's words]\n", 1)[1])["text"]
        assert f'"address": "{reply["address"]}"' in frame and '"author": "Ouroboros"' in frame
        assert LATER not in frame and "Project completed" not in frame
        assert work.live() == {}
    else:
        unread = True
        assert work.live() == {}  # a failed reread cannot un-deliver the exact source the START gave
        unread = False
        _settle(tmp_path, "run-1", "root")
        request, _ = work.start("run-2", again=True, prompt="go on", start_kwargs={"continue_from": "run-1"})
        assert _copies(request["prompt"], PLAN) == 1 and "Project completed" not in work.text
        assert PLAN not in request["instructions"] and work.live() == {}


def test_live_project_reply_uses_the_read_that_supplied_its_body_and_author(tmp_path, monkeypatch):
    reply = _project_reply(tmp_path)
    work = _Work(tmp_path, monkeypatch)
    work.start()
    _mailed(tmp_path, _said(tmp_path, LATER, "later", 6, reply_to=reply))
    _drain(work.ctx)
    resolve, attempts = chat_chain.resolve_row, []

    def read(root, address, *, stream="chat"):
        if address == reply["address"]:
            attempts.append(stream)
            if stream == "chat" and attempts.count("chat") > 1:
                raise StoreError("history unavailable after the first read")
        return resolve(root, address, stream=stream)

    monkeypatch.setattr(chat_chain, "resolve_row", read)
    frame = _one(work.live())
    shown = json.loads(frame.split("context, not the owner's words]\n", 1)[1])
    assert (shown["text"], shown["author"], shown[SOURCE_AVAILABLE]) == (PLAN, "Ouroboros", True)
    assert "author not recorded" not in frame
    # This legacy Reply holds only the short address. Check both streams, without rereading the chat body.
    assert attempts == ["chat", "progress"] and LATER in frame and work.live() == {}


def _told(tmp_path, reply):
    """My human's Reply to ``reply`` held by another work on its own data root and relayed here by quote: the message
    it answers is in that teller's store alone."""
    from ouroboros.owner_relay import quote_rows, write_relay
    from tests._owner_relay_shared import context

    owner = {"chat_id": 1, "direction": "in", "source": "web", "user_id": 1, "ts": "2026-10-04T06:00:00+00:00",
             "client_message_id": "told", "text": LATER, "reply_to": reply}
    teller = context(tmp_path / "teller")
    teller._held_owner_messages = {owner_row_address(owner): owner}
    quotes, error = quote_rows(teller, [owner_row_address(owner)])
    assert not error, error
    write_relay(tmp_path, "root", relay_id="told", note="My human answered there.", quotes=quotes, chat_id=1,
                teller_task_id="teller", canonical_root=tmp_path / "teller")


@pytest.mark.parametrize("case", ["read_there", "read_here", "gone"])
def test_a_relayed_reply_shows_its_visible_source_read_where_the_host_held_its_row(tmp_path, monkeypatch, case):
    """A Reply relayed from a work on another data root: the message it answers is read where the host read the row
    (``reply_source.held_reply_roots``), so the START and its continuation show the visible answer once and never the
    stored notice; the raw read and Safety keep that notice under its own author. ``read_here`` is the read at the
    receiver's root (a gap where the answer was visible); ``gone``, a source no store reads. Neither gap credits the
    legacy reference's author label."""
    from ouroboros.chat_references import reply_target
    from ouroboros.owner_words import UNREAD_TARGET, safety_sources

    (tmp_path / "teller").mkdir()
    reply = _project_reply(tmp_path / "teller")
    if case == "gone":
        resolve = chat_chain.resolve_row
        monkeypatch.setattr(chat_chain, "resolve_row", lambda root, address, *args, **kwargs: (
            (None, {"status": "row_missing"}) if address == reply["address"] else resolve(root, address, *args, **kwargs)))
    if case == "read_here":
        monkeypatch.setattr("ouroboros.reply_source.held_reply_roots", lambda _ctx: {})
    _told(tmp_path, reply)
    work = _Work(tmp_path, monkeypatch)
    work.start()
    start = work.text
    _settle(tmp_path, "run-1", "root")
    request, _ = work.start("run-2", again=True, prompt="go on", start_kwargs={"continue_from": "run-1"})
    stamp = f": the message my human replied to, not my human's words · {reply['address']}]"
    for text in (start, request["prompt"]):
        assert _copies(text, LATER) and "Project completed" not in text
        if case == "read_there":
            assert _copies(text, PLAN) == 1 and f"[Ouroboros{stamp}" in text and UNREAD_TARGET not in text
        else:
            assert PLAN not in text and f"[author not recorded{stamp}\n{UNREAD_TARGET}" in text
            assert f"[Ouroboros{stamp}" not in text
    sources = safety_sources(work.ctx)
    assert PLAN not in json.dumps(sources), "Safety reads the stored notice, never the visible answer"
    if case != "gone":
        raw = reply_target(tmp_path / "teller", reply)
        replied = [s["reply_to"] for s in sources if LATER in str(s.get("content")) and isinstance(s.get("reply_to"), dict)]
        assert raw["text"] == "Project completed" and replied
        assert all((got.get("text"), got.get("author")) == (raw["text"], raw["author"]) for got in replied)


def _history(tmp_path, monkeypatch, text, selected=True):
    """A message of Ouroboros my human replies to, by a passage or (``selected`` false) as a whole, and a switch that
    makes history unreadable."""
    draft = {"chat_id": 1, "direction": "out", "ts": "2026-10-04T05:30:00+00:00", "text": text}
    dialogue_store.append(tmp_path, "chat", draft)
    resolve, unread = chat_chain.resolve_row, []

    def read(*args, **kwargs):
        if unread:
            raise StoreError("history unavailable")
        return resolve(*args, **kwargs)
    monkeypatch.setattr(chat_chain, "resolve_row", read)
    reply = {"address": format_address(row_address(draft)), "chat_id": 1, "role": "assistant", "author_label": "Ouroboros"}
    return {**reply, **({"excerpt": {"text": text[1:7], "start_utf16": 1}} if selected else {})}, unread


# R5-5: a frame taken while the source its words reply to could not be read is completed once when it reads.

@pytest.mark.parametrize("selected", [True, False], ids=["passage", "whole_message"])
@pytest.mark.parametrize("taken", ["delivered", "accepted"])
def test_a_frame_taken_without_its_source_is_completed_once_when_it_reads(tmp_path, monkeypatch, taken, selected):
    reply, unread = _history(tmp_path, monkeypatch, DRAFT, selected)
    work = _Work(tmp_path, monkeypatch)
    work.start()
    unread.append(True)
    _mailed(tmp_path, _said(tmp_path, LATER, "later", 6, reply_to=reply))
    _drain(work.ctx)
    [(first, words)] = _posts(work, taken)
    assert LATER in words and DRAFT not in words and f'"{SOURCE_AVAILABLE}": false' in words
    assert _posts(work, "delivered") == []  # still unavailable: nothing newly read
    unread.clear()
    [(completion, source)] = _posts(work, "delivered")
    assert completion != first and DRAFT in source and LATER not in source
    assert _posts(work, "delivered") == []  # the update once


def test_a_completion_whose_delivery_is_unknown_replays_its_own_id_and_bytes(tmp_path, monkeypatch):
    reply, unread = _history(tmp_path, monkeypatch, DRAFT)
    work = _Work(tmp_path, monkeypatch)
    work.start()
    unread.append(True)
    _mailed(tmp_path, _said(tmp_path, LATER, "later", 6, reply_to=reply))
    _drain(work.ctx)
    [(first, _words)] = _posts(work, "delivered")
    unread.clear()
    [(completion, source)] = _posts(work, "delivery_unknown")
    unread.append(True)  # unreadable again: the pending completion is no new send, and no other bytes under its id
    assert _posts(work, "delivered") == [(completion, source)] and completion != first
    assert _posts(work, "delivered") == []


def test_a_source_whose_words_are_the_placeholder_text_is_read_and_follows_nothing(tmp_path, monkeypatch):
    reply, _unread = _history(tmp_path, monkeypatch, "(source unavailable)")
    work = _Work(tmp_path, monkeypatch)
    work.start()
    _mailed(tmp_path, _said(tmp_path, LATER, "later", 6, reply_to=reply))
    _drain(work.ctx)
    [(_first, words)] = _posts(work, "delivered")
    assert '"text": "(source unavailable)"' in words and f'"{SOURCE_AVAILABLE}": true' in words
    assert _posts(work, "delivered") == []


# R5-4: a work card my human replied on reaches the START and a packet continuation, whatever live input there is.

def test_a_work_card_reply_rides_the_continuation_when_its_frame_finds_no_live_input(tmp_path, monkeypatch):
    """A START from before the fact attests nothing, so each row it carries owes its own frame, the opening included:
    each is framed once under its own handle, the work card beside the words that replied on it. No live input takes
    either (``unsupported``), so the packet continuation carries every current row, each once."""
    real = delegate.start_owner_evidence
    monkeypatch.setattr(delegate, "start_owner_evidence", lambda *_printed: {})  # an older START: it attests nothing
    work = _Work(tmp_path, monkeypatch)
    later = _said(tmp_path, LATER, "later", 6, reply_to={**WORK_CARD, "chat_id": 1, "author_label": "Ouroboros"})
    _mailed(tmp_path, later)
    work.start()
    assert [work.text.count(part) for part in ("task:older", "First attempt at the report")] == [1, 1], work.text
    posts = _posts(work, "unsupported")
    framed = [[(message_id, text) for message_id, text in posts if text.split("\n", 1)[0].endswith(f"handle {address}]")]
              for address in (format_address(row_address(work.opening)), format_address(row_address(later)))]
    assert [len(frames) for frames in framed] == [1, 1] and len(posts) == 2, posts  # each addressed row once, no other
    [(opening_id, opening)], [(card_id, card)] = framed
    assert opening_id != card_id and opening.split("\n", 1)[1] == ASKED  # the original opening, whole
    assert LATER in card and "task:older" in card and "First attempt at the report" in card and ASKED not in card
    assert _posts(work, "delivered") == []  # unsupported ends each row for this run: they ride the next continuation
    _settle(tmp_path, "run-1", "root")
    monkeypatch.setattr(delegate, "start_owner_evidence", real)
    request, _payload = work.start("run-2", again=True, prompt="go on",
                                   start_kwargs={"continue_from": "run-1", "continue_carrier": "packet"})
    assert [_copies(request["prompt"], body) for body in (ASKED, LATER)] == [1, 1], request["prompt"]
    assert [request["prompt"].count(part) for part in ("task:older", "First attempt at the report")] == [1, 1]
    assert _copies(request["instructions"], LATER) == 0 and _posts(work, "delivered") == []


# Three losses of context where a helper's record of a row cannot be read back: each kept fact reaches its readers.

def test_a_work_card_reply_whose_chat_row_cannot_be_read_keeps_its_card_in_the_start_and_each_continuation(tmp_path, monkeypatch):
    """My human's Reply on a work card reaches the work by mail while its chat row cannot be read (it never reached
    history): the corpus row keeps the card as acceptance captured it, by its address and preview
    (``chat_references.accepted_work_card``), no task read. The START, a packet Continue and a native one print it once
    beside the words."""
    work = _Work(tmp_path, monkeypatch)
    _mailed(tmp_path, {"chat_id": 1, "direction": "in", "ts": "2026-10-04T06:00:00+00:00", "text": LATER,
                       "client_message_id": "later", "reply_to": {**WORK_CARD, "chat_id": 1, "author_label": "Ouroboros"}})
    work.start()
    card = ("task:older", "First attempt at the report")
    assert _copies(work.text, LATER) == 1 and [work.text.count(part) for part in card] == [1, 1], work.text
    _settle(tmp_path, "run-1", "root")
    for run_id, prior, carrier in (("run-2", "run-1", {"continue_carrier": "packet"}), ("run-3", "run-2", {})):
        request, _payload = work.start(run_id, again=True, prompt="go on", start_kwargs={"continue_from": prior, **carrier})
        assert _copies(request["prompt"], LATER) == 1 and [request["prompt"].count(part) for part in card] == [1, 1], request["prompt"]
        _settle(tmp_path, run_id, "root")


def test_an_unresolved_reply_at_an_exact_address_is_completed_once_when_its_row_reads(tmp_path, monkeypatch):
    """Acceptance could not read the message my human replied to and recorded its exact address ``unresolved``. The
    frame taken without it is completed once when the row reads (``owner_relay.with_reply_source(again=True)``), under
    that read's author and no longer unresolved; a completion whose delivery is unknown replays its own id and bytes."""
    reply, unread = _history(tmp_path, monkeypatch, DRAFT, selected=False)
    work = _Work(tmp_path, monkeypatch)
    work.start()
    unread.append(True)
    _mailed(tmp_path, _said(tmp_path, LATER, "later", 6, reply_to={"address": reply["address"], "unresolved": True}))
    _drain(work.ctx)
    [(first, words)] = _posts(work, "delivered")
    assert LATER in words and DRAFT not in words and f'"{SOURCE_AVAILABLE}": false' in words
    assert _posts(work, "delivered") == []  # still unreadable: nothing newly read
    unread.clear()
    [(completion, source)] = _posts(work, "delivery_unknown")
    assert completion != first and DRAFT in source and LATER not in source and '"unresolved"' not in source
    unread.append(True)  # unreadable again: the pending completion is no new send, and no other bytes under its id
    assert _posts(work, "delivered") == [(completion, source)]
    assert _posts(work, "delivered") == []


@pytest.mark.parametrize("shape", ["ordinary", "route", "assumption"])
def test_an_answer_without_its_row_or_its_card_in_the_table_tells_an_api_helper_what_its_frame_adds(tmp_path, monkeypatch, shape):
    """My human's answer arrives as its letter alone: no ``delivery.answer_row``, no chat row, and the asker's table no
    longer records the card. The corpus row keeps what the answer's bound snapshot gives beyond the card
    (``answer_facts.bound_card_facts``), so an API helper's first full request tells when the card was asked and
    answered, where it returns, and that its asker went on, once."""
    from ouroboros.owner_mailbox import KIND_QUIZ_ANSWER
    from ouroboros.owner_quiz import recorded_answer_frame

    route = {"starter_task_id": "nanny", "run_id": "run-asks", "interaction_id": "i-7"}
    block = {"quiz_id": "q7", "question": "Which chart?", "options": ["Bars", "Lines"], "state": "answered",
             "asked_at": "2026-10-04T06:30:00+00:00", "answered_at": "2026-10-04T07:00:00+00:00", "answered_index": 0,
             **{"ordinary": {}, "route": {"reply_to": route}}.get(shape, {"assumption": "Use bars meanwhile"})}
    ctx = _root(tmp_path)
    assert write_owner_message(tmp_path, recorded_answer_frame(block, asker="root", reader="root"), "root",
                               msg_id="quiz_answer:root:q7", kind=KIND_QUIZ_ANSWER,
                               quiz_delivery={"task_id": "root", "quiz_id": "q7", "answer_snapshot": copy.deepcopy(block)})
    _drain(ctx)
    _event, _stored, helper = _schedule(ctx)
    view = _owner_words_block(helper, tmp_path)
    added = ["(host record: asked 2026-10-04T06:30:00+00:00, answered 2026-10-04T07:00:00+00:00)",
             *{"route": ["run-asks"], "assumption": ["did not wait for this answer"]}.get(shape, [])]
    assert "Which chart?" in view and [view.count(fact) for fact in added] == [1] * len(added), view

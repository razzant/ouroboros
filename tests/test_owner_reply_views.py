"""A message my human replied to whole and by a selected passage, through the producers a helper's input is built
with: each view's reader (``chat_references.reply_target(..., with_source=True)``) proves the authored bytes its text
opens with, the row builder and the stored field keep that proof, and the compiled order prints those bytes once, each
view keeping its stamp, its host lines and its link, across one first request's compiled order and start tail too. A
source the host read empty is told from one it could not read; an older list's Reply keeps its target through a merge,
which itself names none. Invented rows in a temporary store; the first request is composed by ``delegate_start``
against the shared stub engine."""
from __future__ import annotations

from hashlib import sha256
from types import SimpleNamespace

import pytest

from ouroboros import dialogue_store
from ouroboros.chat_chain import format_address, row_address
from ouroboros.chat_references import ingress_reply, reply_target, stored_reply
from ouroboros.delegated_owner_projection import AUTHORED_SOURCE, REPLY_ADDRESS, WORK_ORDER_PROJECTION, project_rows
from ouroboros.owner_words import (FIELD, REPLY_TARGET, ROOM_FIELD, _chat_words, _deduped, _row, _words_rows,
                                   render_owner_words, words_stamp)
from ouroboros.subagent_work_order import (START_TAIL_FACT, TYPED_STAMPS_FACT, _owner_words_section, start_words_tail,
                                          work_order_owner_rows, work_order_versions)
from tests._delegate_start_shared import _start
from tests._dialogue import healthy_main_fixture as healthy_main_fixture  # noqa: F401
from tests._delegated_transport_shared import (  # noqa: F401 -- autouse transport fixture
    _owned_gateway_uses_each_test_transport, _select_transport_access)

ASKED = "row:1@2026-11-04T08:59:00+00:00#aaaaaaaaaaaa"  # the question the replied message itself answers
WORDS = "Map: the north trail first.\n[Draft: the ridge is not checked yet]\nReturn at dawn."  # its own [ line is words
PASSAGE = {"text": "north trail", "start_utf16": 9}
SAME = "(Host: this message's authored words, printed above under this same stamp in this input.)"


def _sha(text):
    return sha256(text.encode("utf-8")).hexdigest()


def _message(root, words, ts="2026-11-04T09:00:00+00:00", **more):
    """An answer of Ouroboros, itself a Reply to my human's question, so its whole view closes with the host's line
    naming that question: ``(its stored row, its address)``."""
    saved = dialogue_store.append(root, "chat", {
        "chat_id": 1, "ts": ts, "direction": "out", "text": words,
        "reply_to": {"address": ASKED, "author_label": "You", "kind": "message", "snippet": "Which way?"}, **more}).row
    return saved, format_address(row_address(saved))


def _targets(root, whole_at, passage_at):
    """The targets of my human's two Replies as their readers give them: the whole message, and the passage the
    owner row stores (``stored_reply``: its source is read again, not carried)."""
    selected = stored_reply(ingress_reply(root, {"reply_to": passage_at, "reply_excerpt": PASSAGE}))
    return reply_target(root, {"address": whole_at}, with_source=True), reply_target(root, selected, with_source=True)


def _section(*replies):
    """A compiled order's owner section over my human's Replies ``(words, target)``: one set (``_deduped``), stored as
    a helper's field and read back."""
    rows = []
    for n, (said, target) in enumerate(replies):
        rows += _words_rows({"source": "owner_mailbox", "content": said, "msg_id": f"reply-{n}", "reply_to": target},
                            carrier="mailbox", task_id="root")
    return _owner_words_section({"id": "child", "root_task_id": "root",
                                 "metadata": {FIELD: _deduped(rows), WORK_ORDER_PROJECTION: True}})


def test_a_source_read_empty_is_told_from_one_that_could_not_be_read(tmp_path):
    """``source_available``: the addressed row was read (even one with no words) or the selected passage's captured
    source rides by value; False where neither; absent for a late result's locator and where nothing is addressed. The
    proof covers the author's words, its own ``[`` line too, and the default reading keeps its shape."""
    saved, address = _message(tmp_path, WORDS)
    _blank, blank = _message(tmp_path, "[file]", ts="2026-11-04T09:01:00+00:00", text_placeholder=True)
    proof = {"row_sha256": row_address(saved)["row_sha256"], "chars": len(WORDS), "sha256": _sha(WORDS)}
    whole = reply_target(tmp_path, {"address": address}, with_source=True)
    assert (whole["source_available"], whole[AUTHORED_SOURCE]) == (True, {**proof, "author": whole["author"]})
    assert whole["text"] != WORDS
    assert reply_target(tmp_path, {"address": address}) == {
        key: value for key, value in whole.items() if key not in ("source_available", AUTHORED_SOURCE)}
    read = reply_target(tmp_path, {"address": blank, "excerpt": PASSAGE}, with_source=True)
    assert (read["text"], read["source_available"]) == ("", True) and AUTHORED_SOURCE not in read  # read: no words
    gone = blank[:-1] + ("1" if blank.endswith("0") else "0")  # that time, another digest: no such row
    for unread in (reply_target(tmp_path, {"address": gone, "excerpt": PASSAGE}, with_source=True),
                   reply_target(tmp_path, {"address": address, "unresolved": True}, with_source=True),
                   reply_target(None, {"address": address, "excerpt": PASSAGE}, with_source=True)):
        assert (unread["text"], unread["source_available"]) == ("", False) and AUTHORED_SOURCE not in unread
    captured = ingress_reply(tmp_path, {"reply_to": address, "reply_excerpt": PASSAGE})  # the delivery's: by value
    by_value = reply_target(None, captured, with_source=True)
    assert (by_value["text"], by_value["source_available"], by_value[AUTHORED_SOURCE]) == (WORDS, True, proof)
    late = reply_target(None, {"address": address, "program_source": "late_result"}, with_source=True)
    assert late["program_source"] == "late_result" and "source_available" not in late
    assert reply_target(tmp_path, {"address": "task:asker"}, with_source=True) == {}


def test_a_room_reply_reads_its_target_with_the_proof_of_its_words(tmp_path):
    """The reader of a held or room row asks its target's producer for the proof: the row it builds keeps it beside the
    message's address, author and text; the reading fact itself is no field of the row."""
    saved, address = _message(tmp_path, WORDS)
    owner = dialogue_store.append(tmp_path, "chat", {"chat_id": 1, "ts": "2026-11-04T09:10:00+00:00", "direction": "in",
                                                     "text": "Go with it.", "client_message_id": "go",
                                                     "reply_to": {"address": address}}).row
    said, target = _chat_words(owner, key=format_address(row_address(owner)), carrier="room", source="owner_mailbox",
                               root=tmp_path)
    assert (said["text"], said[REPLY_ADDRESS], target["source"], target["ref"]) == ("Go with it.", address, REPLY_TARGET, address)
    assert target[AUTHORED_SOURCE] == {"row_sha256": row_address(saved)["row_sha256"], "chars": len(WORDS),
                                       "sha256": _sha(WORDS), "author": target["author"]}
    assert target["text"].startswith(WORDS) and "source_available" not in target


def test_a_legacy_frozen_source_supplies_its_words_but_not_its_unproved_author_on_continue(tmp_path):
    from ouroboros.reply_source import WORK_ORDER_REPLY_VIEWS
    from ouroboros.subagent_work_order import with_bound_replies

    _saved, address = _message(tmp_path, WORDS)
    whole = reply_target(tmp_path, {"address": address}, with_source=True)
    old = {**whole, "author": "Legacy label", AUTHORED_SOURCE: {
        k: v for k, v in whole[AUTHORED_SOURCE].items() if k != "author"}}
    _row, target = _words_rows({"source": "owner_mailbox", "content": "Use this route.", "reply_to": {"address": address}},
                               carrier="held", task_id="root")
    frozen = {address: old}
    [shown] = with_bound_replies(SimpleNamespace(task_metadata={WORK_ORDER_REPLY_VIEWS: frozen}), [target], None)
    assert (shown["text"], shown["author"], shown["source_available"]) == (WORDS, "author not recorded", False)
    assert target["text"] == "" and frozen[address]["author"] == "Legacy label"


@pytest.mark.parametrize("passage_first", [False, True], ids=["whole_first", "passage_first"])
def test_one_message_replied_to_whole_and_by_a_passage_prints_its_words_once(tmp_path, passage_first):
    """Both targets view one physical row, each with its producer's proof of the same authored bytes: the later one
    names them and keeps the rest of its own view (the host's line naming what the message answers) and its stamp;
    the first Reply keeps its target, the second its cited passage. The author's own ``[`` line is words, never cut."""
    _saved, address = _message(tmp_path, WORDS)
    whole, passage = _targets(tmp_path, address, address)
    host = whole["text"][len(WORDS):]
    assert whole["text"].startswith(WORDS) and host.startswith("\n[Reply to You ") and passage["text"] == WORDS
    replies = [("About the whole answer.", whole), ("Only this part.", passage)]
    section = _section(*(replies[::-1] if passage_first else replies))
    stamp = f"[{whole['author']}: the message my human replied to, not my human's words · {address}]"
    assert passage["author"] == whole["author"] and section.count(stamp) == 2, section
    assert [section.count(text) for text in (WORDS, host, SAME, '"north trail"')] == [1, 1, 1, 1], section
    assert f"{stamp}\n{WORDS}" in section and (f"{stamp}\n{SAME}{host}" if passage_first else f"{stamp}\n{SAME}") in section
    assert "About the whole answer." in section and "Only this part." in section and "[Host reference:" not in section


def test_equal_words_without_each_views_proof_or_of_another_message_print_whole(tmp_path):
    """A target held without the proof (an older field, a selection captured before it) shares nothing, however equal its
    words; nor does another message whose words open the same way: each prints whole under its own stamp."""
    _saved, address = _message(tmp_path, WORDS)
    whole, passage = _targets(tmp_path, address, address)
    older = {key: value for key, value in passage.items() if key != AUTHORED_SOURCE}
    section = _section(("About the whole answer.", whole), ("Only this part.", older))
    assert section.count(WORDS) == 2 and SAME not in section, section
    said = WORDS.partition("\n")[0]
    _other, other = _message(tmp_path, said, ts="2026-11-04T09:05:00+00:00")
    whole, passage = _targets(tmp_path, address, other)
    section = _section(("About the whole answer.", whole), ("Only this part.", passage))
    assert section.count(said) == 2 and section.count("[Draft: the ridge is not checked yet]") == 1, section
    assert SAME not in section


SKETCH = {"upload": "u-sketch", "name": "trail-sketch.png", "mime": "image/png", "kind": "image", "size": 1234,
          "sha256": "ab" * 32}  # a file the later view's message carries
NOTES = {"upload": "u-notes", "name": "ridge-notes.png", "mime": "image/png", "kind": "image", "size": 2345,
         "sha256": "cd" * 32}  # a file my human sent with the later Reply


def _replied(n, said, target, files=()):
    """My human's Reply ``n`` with ``said`` to ``target`` as a stored field holds it: the words row, then the target."""
    return _words_rows({"source": "owner_mailbox", "content": said, "msg_id": f"reply-{n}", "reply_to": target,
                        **({"attachments": list(files)} if files else {})}, carrier="mailbox", task_id="root")


def _order_then_tail(monkeypatch, first, then):
    """The two blocks alone, the capture handed over by hand: a compiled order's owner section over my human's Reply
    ``first`` and the start tail over the set after ``then`` arrived, read as the order's field reader reads it
    (``task_governing_words``, one row per identity): ``(the order's section, the tail)``. The composed request is
    ``_first_request``'s."""
    from ouroboros import owner_words as ow

    evidence, order = {}, _replied(0, *first)
    task = {"id": "child", "root_task_id": "root",
            "metadata": {FIELD: _deduped(order), WORK_ORDER_PROJECTION: True, TYPED_STAMPS_FACT: True}}
    section = _owner_words_section(task, start_rows=evidence)
    assert section == _owner_words_section(task)  # the compiled order's bytes are as before: only its capture grew
    monkeypatch.setattr(ow, "work_words", lambda _ctx, **_kw: (
        _deduped(ow.task_governing_words({FIELD: [*order, *_replied(1, *then)]})[0]), "", []))
    monkeypatch.setattr(ow, "_earlier_refs", lambda _ctx: {})
    return section, start_words_tail(SimpleNamespace(task_metadata={"root_task_id": "root"}, task_id="root"), evidence)


@pytest.mark.parametrize("whole_in_order", [True, False], ids=["whole_in_order", "passage_in_order"])
def test_a_view_in_the_start_tail_names_the_words_the_order_printed_by_the_other_view(tmp_path, monkeypatch,
                                                                                      whole_in_order):
    """The order printed the message by one view; a Reply by the other view arrives after it was compiled and rides in
    the start tail. By each view's own proof the tail names the authored words printed above and keeps its own stamp,
    its host lines and the passage cited beside the Reply."""
    _saved, address = _message(tmp_path, WORDS)
    whole, passage = _targets(tmp_path, address, address)
    host = whole["text"][len(WORDS):]
    replies = [("About the whole answer.", whole), ("Only this part.", passage)]
    first, then = replies if whole_in_order else replies[::-1]
    section, tail = _order_then_tail(monkeypatch, first, then)
    stamp = f"[{whole['author']}: the message my human replied to, not my human's words · {address}]"
    assert tail.endswith(START_TAIL_FACT) and then[0] in tail and first[0] not in tail, tail
    assert f"{stamp}\n{WORDS}" in section and f"{stamp}\n{SAME}" + ("" if whole_in_order else host) in tail, tail
    both = section + tail
    assert [both.count(text) for text in (WORDS, host, SAME, stamp, '"north trail"')] == [1, 1, 1, 2, 1], both


TAIL = "[Attached file: trail-sketch.png]"  # the line the web composer generates for SKETCH (``attachmentCaption``)
CAPTION = f"{WORDS}\n\n{TAIL}"  # my human typed that same line as the caption's own last words


@pytest.mark.parametrize("whole_in_order", [True, False], ids=["whole_in_order", "passage_in_order"])
def test_a_web_message_with_its_file_replied_to_by_two_views_prints_its_caption_once(tmp_path, monkeypatch,
                                                                                      whole_in_order):
    """My human's web message, itself a Reply, stored as the composer sent it: the caption, then the exact tail its file
    generates, with that file on the row before either view is read. The whole view prints the composer text and the
    host's line, the passage view the caption and its file; each proves the caption, whose own typed copy of the tail
    stays words. Across the order and the start tail the caption rides once, the other view keeping its host lines."""
    saved = dialogue_store.append(tmp_path, "chat", {
        "chat_id": 1, "ts": "2026-11-04T09:00:00+00:00", "direction": "in", "source": "web", "client_message_id": "map",
        "text": f"{CAPTION}\n\n{TAIL}", "attachments": [SKETCH],
        "reply_to": {"address": ASKED, "author_label": "Ouroboros", "kind": "message", "snippet": "Which way?"}}).row
    address = format_address(row_address(saved))
    whole, passage = _targets(tmp_path, address, address)
    proof = {"row_sha256": row_address(saved)["row_sha256"], "chars": len(CAPTION), "sha256": _sha(CAPTION)}
    host = whole["text"][len(CAPTION):]
    assert whole[AUTHORED_SOURCE] == {**proof, "author": whole["author"]}
    assert passage[AUTHORED_SOURCE] == proof and passage["text"] == CAPTION, (whole, passage)
    assert host.startswith(f"\n\n{TAIL}\n[") and [f["name"] for f in passage["attachments"]] == [SKETCH["name"]], host
    replies = [("About the whole message.", whole), ("Only this part.", passage)]
    first, then = replies if whole_in_order else replies[::-1]
    section, tail = _order_then_tail(monkeypatch, first, then)
    stamp = f"[{whole['author']}: the message my human replied to, not my human's words · {address}]"
    assert f"{stamp}\n{CAPTION}" in section and f"{stamp}\n{SAME}" + ("" if whole_in_order else host) in tail, tail
    both = section + tail
    assert [both.count(text) for text in (CAPTION, host, SAME, stamp, '"north trail"')] == [1, 1, 1, 2, 1], both
    assert both.count(TAIL) == 2 and both.count(f"{SKETCH['name']} (image/png, 1234 bytes") == 1, both


def _first_request(tmp_path, monkeypatch, first, then, *, coverage="full", prompt=None):
    """One configured helper's first request, composed by ``delegate_start`` against the shared stub engine: the
    actor's bootstrap (``_prepare_actor_first_bootstrap``) compiled its order over my human's Reply ``first`` and keeps
    that order's capture, the request's prompt is that order (or ``prompt``), and the start tail in its instructions
    reads the work's field after ``then`` arrived. Only what the stub engine's starter does not hold is supplied: the
    actor selection is the real one, marked as compiled with the bootstrap's fingerprint (as a configured actor's is),
    the bootstrap composed once that selection returns, and the source binding's own ``coverage`` set.
    ``(the request the engine received, the compiled order)``."""
    import ouroboros.tools.delegate as delegate
    from ouroboros.subagent_bootstrap import _prepare_actor_first_bootstrap

    order = _replied(0, *first)
    task = {"id": "child", "root_task_id": "root", "objective": "Compare the two trails.",
            "metadata": {FIELD: _deduped(order), WORK_ORDER_PROJECTION: True, TYPED_STAMPS_FACT: True}}
    _digest, body = next(work_order_versions(task))
    selected, bound = delegate.prepare_delegate_start_actor, delegate.prepare_work_order_start_binding

    def compiled(ctx, drive, **kwargs):
        actor, refusal = selected(ctx, drive, **kwargs)
        if not actor:
            return actor, refusal
        _prepare_actor_first_bootstrap(ctx, task, SimpleNamespace(availability={}, blocked=False))
        assert ctx._configured_actor_bootstrap["canonical_work_order"] == body
        return {**actor, "compiled_work_order": True,
                "work_order_fingerprint": ctx._configured_actor_bootstrap["work_order_fingerprint"]}, refusal

    monkeypatch.setattr(delegate, "prepare_delegate_start_actor", compiled)
    monkeypatch.setattr(delegate, "prepare_work_order_start_binding",
                        lambda *args, **kwargs: {**bound(*args, **kwargs), "coverage": coverage})
    _select_transport_access(monkeypatch, "readonly")
    request, payload, _ctx, _calls = _start(
        tmp_path, monkeypatch, acting=False, run_id="run-1", prompt=body if prompt is None else prompt,
        prepare=lambda ctx: ctx.task_metadata.update({FIELD: [*order, *_replied(1, *then)]}))
    assert payload["status"] == "started" and request is not None, payload
    return request, body


@pytest.mark.parametrize("whole_in_order", [True, False], ids=["whole_in_order", "passage_in_order"])
def test_a_first_request_prints_a_message_replied_to_by_two_views_once_across_its_order_and_tail(
        tmp_path, monkeypatch, whole_in_order):
    """The engine receives one first request: its prompt is the compiled order, holding my human's first Reply and the
    message it answers by one view; its instructions close with the start tail, holding a later Reply by the other view.
    The message's authored words ride once, in the order; the tail's view names them under its own stamp and keeps its
    host lines and its file, the later Reply keeps its passage or its target beside it, and its own file."""
    _saved, address = _message(tmp_path, WORDS)
    whole, passage = _targets(tmp_path, address, address)
    host = whole["text"][len(WORDS):]
    replies = [("About the whole answer.", whole), ("Only this part.", passage)]
    first, (said, target) = replies if whole_in_order else replies[::-1]
    request, _body = _first_request(tmp_path, monkeypatch, first, (said, {**target, "attachments": [SKETCH]}, [NOTES]))
    prompt, instructions = request["prompt"], request["instructions"]
    stamp = f"[{whole['author']}: the message my human replied to, not my human's words · {address}]"
    assert START_TAIL_FACT in instructions and START_TAIL_FACT not in prompt, instructions
    assert [prompt.count(WORDS), instructions.count(WORDS)] == [1, 0], (prompt, instructions)
    assert [prompt.count(stamp), instructions.count(stamp)] == [1, 1], (prompt, instructions)
    assert f"{stamp}\n{WORDS}" in prompt and f"{stamp}\n{SAME}" + ("" if whole_in_order else host) in instructions, instructions
    whole_at, passage_at = (prompt, instructions) if whole_in_order else (instructions, prompt)
    assert [whole_at.count(host), passage_at.count('"north trail"')] == [1, 1], (prompt, instructions)
    assert [(prompt + instructions).count(text) for text in (host, '"north trail"', SAME)] == [1, 1, 1]
    assert whole_at.index("About the whole answer.") < whole_at.index(stamp) and "[Host reference:" not in prompt + instructions
    assert first[0] in prompt and first[0] not in instructions and said in instructions and said not in prompt
    assert all(file["name"] in instructions and file["name"] not in prompt for file in (SKETCH, NOTES)), instructions


@pytest.mark.parametrize("control", ["no_proof", "another_message", "partial_coverage", "order_not_in_this_request"])
def test_a_first_request_without_each_views_proof_or_its_whole_order_prints_the_words_in_full(tmp_path, monkeypatch,
                                                                                               control):
    """Negative controls on the same composed request. A later view held without its producer's proof, or the passage
    of another message whose words open the same way, shares nothing: the tail prints its words whole. Where this
    request does not carry the bootstrap's whole order (a coverage the source binding records as partial, or a prompt
    other than that order), the order's capture proves nothing here: the tail carries every row, the message's words
    once there."""
    _saved, address = _message(tmp_path, WORDS)
    whole, passage = _targets(tmp_path, address, address)
    if control == "no_proof":
        passage = {key: value for key, value in passage.items() if key != AUTHORED_SOURCE}
    elif control == "another_message":
        passage = _targets(tmp_path, address, _message(tmp_path, WORDS.partition("\n")[0], ts="2026-11-04T09:05:00+00:00")[1])[1]
    request, _body = _first_request(
        tmp_path, monkeypatch, ("About the whole answer.", whole), ("Only this part.", passage),
        coverage="partial" if control == "partial_coverage" else "full",
        prompt="Compare the two trails." if control == "order_not_in_this_request" else None)
    prompt, instructions = request["prompt"], request["instructions"]
    if control in ("no_proof", "another_message"):  # the order holds the whole message; the tail's view prints its own
        assert [prompt.count(WORDS), instructions.count(WORDS.partition("\n")[0])] == [1, 1], instructions
        assert SAME not in prompt + instructions and "About the whole answer." not in instructions
    else:  # nothing proves the order in this request: the tail holds both Replies, the words once by its two views
        assert [prompt.count(WORDS), instructions.count(WORDS)] == [int(control == "partial_coverage"), 1], instructions
        assert "About the whole answer." in instructions and "Only this part." in instructions


@pytest.mark.parametrize("other_part", [False, True], ids=["same-source", "equal-words-different-part"])
def test_first_request_shares_only_the_exact_peer_letter_source(tmp_path, monkeypatch, healthy_main, other_part):
    from ouroboros.peer_letter_reply import source_header
    from tests._peer_letter_reply import _row as letter_row, _selection

    words = "An exact letter part.\nThis middle belongs to this part."
    quoted = "> An exact letter part.\n> This middle belongs to this part."
    card = letter_row(tmp_path, state="done", reply="given", text=words, answer=words)
    original = reply_target(tmp_path, ingress_reply(tmp_path, _selection(card, "answer"), web_chat_id=1))
    next_part = reply_target(tmp_path, ingress_reply(
        tmp_path, _selection(card, "letter" if other_part else "answer"), web_chat_id=1))
    request, _ = _first_request(tmp_path, monkeypatch, ("First follow-up.", original), ("Later follow-up.", next_part))
    prompt, tail = request["prompt"], request["instructions"]
    assert f"{source_header(original)}\n{quoted}" in prompt and "Later follow-up." in tail
    if other_part:
        assert f"{source_header(next_part)}\n{quoted}" in tail
    else:
        assert quoted not in tail
        assert f"{source_header(next_part)}\n(Host: full text under this same stamp in this request's message.)" in tail


def test_unavailable_peer_reply_source_can_neither_supply_words_nor_earn_a_pointer(tmp_path, monkeypatch, healthy_main):
    from tests._peer_letter_reply import _row as letter_row, _selection

    card = letter_row(tmp_path)
    public = stored_reply(ingress_reply(tmp_path, _selection(card, "letter"), web_chat_id=1))
    unavailable = {**public, "text": "Unproved preview.", "source_available": True}
    section, tail = _order_then_tail(monkeypatch, ("First follow-up.", unavailable), ("Later follow-up.", unavailable))
    assert "Unproved preview." not in section + tail
    # The earlier owner input in the tail has a legitimate pointer. The unavailable target must have none.
    for rendered in (section, tail):
        sources = [block for block in rendered.split("\n\n") if block.startswith("[Reply source from ")]
        assert sources, rendered
        for source in sources:
            assert "MultiBrain original letter" in source and "source unavailable" in source, rendered
            assert "full text under this same stamp" not in source, rendered


def _said(text, client, carrier, minute):
    return _row(text, source="owner_mailbox", carrier=carrier, task_id="root", ts=f"2026-11-04T09:{minute:02}:00+00:00",
                ref=f"chat 1 / {client}", row_sha256=client[0] * 64)


def _room_target():
    """The whole message a room row's Reply answered, as a room list stored before rows named their target held it."""
    return _row(WORDS, source=REPLY_TARGET, carrier="room", task_id="root", ref=ASKED.replace("a" * 12, "c" * 12),
                author="Ouroboros")


def test_an_older_lists_reply_keeps_its_target_beside_it_after_a_merge():
    """A room list stored before rows named their whole-message target holds the Reply right before it: read in that
    list, the Reply keeps it when merged after the field's list, its link printed beside it; the row printed between
    gains none. Rows met in a merge read no such order: the target stays a row of its own, linked to none."""
    target = _room_target()
    field = [_said("Take the north trail.", "agree", "mailbox", 10), _said("And pack light.", "bags", "mailbox", 12)]
    room = [_said("Take the north trail.", "agree", "room", 10), target]
    section = _owner_words_section({"id": "child", "root_task_id": "root",
                                    "metadata": {FIELD: field, ROOM_FIELD: room, WORK_ORDER_PROJECTION: True}})
    beside = f"[Host reference: a reply to the message under {words_stamp(target)} in this input.]"
    assert section.count(beside) == 1 and section.count(WORDS) == 1, section
    assert section.index("Take the north trail.") < section.index(beside) < section.index("And pack light."), section
    merged = _deduped([*field, *room])  # rows met in a merge: no list's pair is read there
    assert not any(row.get(REPLY_ADDRESS) for row in merged) and merged[-1]["text"] == WORDS
    printed = render_owner_words(project_rows(merged), audience="child")
    assert "[Host reference:" not in printed and printed.count(WORDS) == 1


@pytest.mark.parametrize("target_in_room", [True, False], ids=["field_row_room_target", "field_target_room_row"])
def test_a_target_alone_in_its_list_is_answered_by_no_row_of_the_other(target_in_room):
    """A target its own stored list holds with no Reply right before it stays a row of its own where the work order
    merges the field's list with the room's (``work_order_owner_rows``), whichever list holds it, though both rows name
    one carrier and task: the order the two lists meet in names no answer."""
    target, said = _room_target(), _said("And pack light.", "bags", "room", 12)
    field, room = ([said], [target]) if target_in_room else ([target], [said])
    task = {"id": "child", "root_task_id": "root",
            "metadata": {FIELD: field, ROOM_FIELD: room, WORK_ORDER_PROJECTION: True}}
    rows = work_order_owner_rows(task)[0]
    assert [row["text"] for row in rows] == [row["text"] for row in (*field, *room)], rows
    assert not any(row.get(REPLY_ADDRESS) for row in rows), rows
    section = _owner_words_section(task)
    assert "[Host reference:" not in section and section.count(WORDS) == 1, section
    assert f"{words_stamp(target)}\n{WORDS}" in section and "And pack light." in section, section

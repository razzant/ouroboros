"""What ties a Reply of my human's to the message it answers in a helper's input: synthetic rows, no store, no engine."""

from hashlib import sha256

import pytest

from ouroboros import chat_references, delegate_message_store, dialogue_provenance, owner_quiz, owner_words
from ouroboros.delegated_owner_projection import (AUTHORED_SOURCE, REPLY_ADDRESS, named_by_adjacency, project_rows,
                                                 reply_context, with_card_facts)

ADDRESS = "row:7@2026-10-04T06:30:00+00:00#0123456789ab"
DIGEST = "0123456789ab" + "5" * 52  # the replied message's physical row: its address names the first 12 digits
SAME = "(Host: this message's authored words, printed above under this same stamp in this input.)"


def _row(ref, **more):
    return {"source": "owner_message", "ref": ref, "text": ref, "carrier": "message 1", "task_id": "asked", **more}


def _target(**more):
    return _row(ADDRESS, **{"source": owner_words.REPLY_TARGET, **more})


@pytest.mark.parametrize("stored, named", [
    ([_row("a"), _target()], ["a"]),  # one older carrier brought a Reply and its target
    ([_row("a"), _row("b"), _target()], []),  # either may be the Reply
    ([_row("a"), _target(carrier="message 2")], []),  # another carrier's target
    ([_row("a"), _target(reply_view="authored")], []),  # the source of a cited passage
    ([_row("b", **{REPLY_ADDRESS: ADDRESS}), _row("a"), _target()], ["b"]),  # the row's own record says which
    ([_row("a"), _target(), _row("b", **{REPLY_ADDRESS: ADDRESS})], ["a", "b"]),  # a later Reply to it takes nothing
    ([_row("a"), _row("a", carrier="message 2"), _target(carrier="message 2")], ["a"]),  # one message, two carriers
    # A merge keeps a message's first copy alone: b's own copy may have stood before this target, so nothing is read.
    ([_row("a"), _row("b"), _row("a", carrier="message 2"), _target(carrier="message 2")], []),
])
def test_a_stored_list_names_only_the_row_its_target_must_answer(stored, named):
    given = [dict(row) for row in stored]
    assert [row["ref"] for row in named_by_adjacency(stored) if row.get(REPLY_ADDRESS)] == named
    assert stored == given  # a named row is a copy: the rows given stay as they are


def _view(text, chars, **more):
    """A Reply target as its producer gives it (``chat_references.reply_target(..., with_source=True)``): its text and
    the proof that its first ``chars`` characters are its message's authored words."""
    proof = {"row_sha256": DIGEST, "chars": chars, "sha256": sha256(text[:chars].encode("utf-8")).hexdigest()}
    return _target(text=text, author="Ouroboros", **{AUTHORED_SOURCE: proof, **more})


def test_one_message_viewed_whole_and_by_passage_prints_its_words_once():
    """Each view's own proof of the same physical row and bytes: the later view names them and keeps what follows them
    (the host's line), its files and its stamp. Equal words alone, or a proof of anything else, print both whole."""
    body = "Draft of the northern report"
    whole = _view(f"{body}\n[Reply to You {ADDRESS} (message): The outline]", len(body))
    passage = _view(body, len(body), reply_view="authored", attachments=[{"name": "map.png", "mime": "image/png"}])
    for views in ([whole, passage], [passage, whole]):
        first, second = project_rows(views)
        assert first is views[0] and second == {**views[1], "text": SAME + views[1]["text"][len(body):]}
    proof = passage[AUTHORED_SOURCE]
    for other in ({key: value for key, value in passage.items() if key != AUTHORED_SOURCE},  # the same bytes, unproven
                  _view(f"{body}.", len(body) + 1, reply_view="authored"),  # other words
                  {**passage, "author": "System"},  # another author
                  {**passage, AUTHORED_SOURCE: {**proof, "row_sha256": "f" * 64}},  # another row than its address names
                  {**passage, AUTHORED_SOURCE: {**proof, "chars": len(body) + 1}},  # more than its text holds
                  {**passage, AUTHORED_SOURCE: {**proof, "sha256": "0" * 64}}):  # other bytes
        assert project_rows([whole, other]) == [whole, other]


def test_words_that_read_like_the_hosts_line_are_never_cut():
    """An author's own line may open with ``[``: only each view's proof says where its message's words end. A shorter
    text at the same address, unproven or proven as other words, is another reading and shares nothing."""
    said = "Draft of the northern report"
    words = f"{said}\n[bracket words of the author]"
    whole = _view(words, len(words))
    for other in (_target(text=said, author="Ouroboros", reply_view="authored"), _view(said, len(said), reply_view="authored")):
        for views in ([whole, other], [other, whole]):
            assert project_rows(views) == views
    assert project_rows([_view(words, len(words), reply_view="authored"), whole])[1]["text"] == SAME  # the line is words


def test_a_reply_keeps_what_its_own_record_says_it_answers(monkeypatch, tmp_path):
    monkeypatch.setattr(owner_quiz, "answer_card_facts", lambda block, asker: f"Returned to {asker}.")
    monkeypatch.setattr(dialogue_provenance, "relation_text", lambda row, model: f"\n{row['reply_to']['snippet']}")
    card = {**_target(text="Which chart?"), "ref": "quiz q-1 of task gone"}
    answer, card = reply_context([_row("a"), card], {}, {"quiz_id": "q-1"}, "nanny")
    assert with_card_facts([card], tmp_path)[0]["text"] == "Which chart?\nReturned to nanny."  # no card is recorded there
    reply, = reply_context([_row("b")], {"address": "task:older", "snippet": "First attempt"}, {}, "")
    assert reply["reply_beside"] == "First attempt" and "reply_beside" not in answer


def _sent(outcome, message_id, **marker):
    return {"outcome": outcome, "frame": {"message_id": message_id, "owner_words": {"address": ADDRESS, **marker}}}


def test_a_source_a_session_could_not_be_shown_follows_once(monkeypatch, tmp_path):
    available = "source_available"  # the typed fact of the read (owner_words.reply_target(..., with_source=True))
    source, completing = {"text": "", available: False}, delegate_message_store.completing
    monkeypatch.setattr(dialogue_provenance, "excerpt_citation", lambda reply: "> north")
    monkeypatch.setattr(chat_references, "reply_target", lambda root, reply, with_source=False, visible=False: dict(source))
    quote = {"attachments": ["plan.png"], "owner_row": {"text": "Change that line", "reply_to": {"address": ADDRESS}}}
    taken = _sent("delivered", "m-1", unread=True)
    assert completing(taken, quote, tmp_path) is None  # still unavailable
    assert completing(_sent("not_active", "m-2", completes="m-1"), quote, tmp_path) is None  # nothing to give it yet
    for pending in sorted(delegate_message_store.PLACEMENT_REPLAYS):  # may be delivered: replayed, whatever a read finds
        assert completing(_sent(pending, "m-2", completes="m-1"), quote, tmp_path)["completes"] == "m-1"
    source.pop(available)
    source["text"] = "The north leads."  # words with no typed fact of their read (an older structure) prove nothing
    assert completing(taken, quote, tmp_path) is None
    for text in ("The north leads.", "(source unavailable)"):  # read: the source's own words, whatever they say
        source.update({"text": text, available: True})
        for frame in (taken, _sent("accepted", "m-1", unread=True), _sent("not_active", "m-2", completes="m-1")):
            follow = completing(frame, quote, tmp_path)
            assert (follow["completes"], follow["attachments"]) == ("m-1", [])
            assert follow["projected_reply"] == {"address": ADDRESS, "text": text, available: True}
            assert "Change that line" not in follow["owner_row"]["text"]
    for ended in (_sent("delivered", "m-2", completes="m-1"), _sent("rejected", "m-1", unread=True),
                  _sent("unsupported", "m-1", unread=True), _sent("delivered", "m-1")):
        assert completing(ended, quote, tmp_path) is None

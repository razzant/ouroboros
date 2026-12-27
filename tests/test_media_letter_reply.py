from contextlib import nullcontext

import pytest

from ouroboros import composer_cognition, peer_letter_reply, route_choice, work_reply
from ouroboros.tools.vision_media_recipient import media_recipient_witness


@pytest.mark.parametrize("foreground", [True, False])
@pytest.mark.parametrize("work_key", ["same-endpoint-and-account", "different-account"])
def test_fresh_original_in_a_letter_reply_requires_the_shown_recipient_at_acceptance(
    monkeypatch, tmp_path, foreground, work_key,
):
    # The host captured the peer's words; the newly attached file belongs to the owner's Send.
    digest = "1" * 64
    physical = f"row:1@2026-12-24T00:00:00Z#{digest}"
    key = f"letter:answer:{physical}"
    reply = {
        "address": key, "kind": "peer_letter", "row_address": physical.rsplit("#", 1)[0] + "#" + digest[:12],
        "row_sha256": digest,
        "letter_part": "answer", "task_id": "letter-author", "letter_id": "letter",
        peer_letter_reply.CAPTURE: {"key": key, "author": "Peer", "words": "A peer's reply"},
        **({"ordinary": True} if foreground else {"work_task_id": "letter-author"}),
    }
    assert peer_letter_reply.captured(reply)
    room = {"model": "fixture-model", "key": "same-endpoint-and-account"}
    work = {"model": room["model"], "key": work_key, "task_id": "letter-author"}
    refs = [{"upload": "fresh-upload", "kind": "audio"}]
    shown = {"model": room["model"], "witness": media_recipient_witness(room)}
    reads = []

    def bind(root, quoted, attachments, *, reply):
        reads.append((root, quoted, attachments, reply))
        return work

    monkeypatch.setattr(work_reply, "letter_author_reads", lambda *_: foreground)
    monkeypatch.setattr(work_reply, "accepted_reply_attachment_route", bind)
    monkeypatch.setattr(composer_cognition, "accepted_room_attachment_route", lambda *_, **__: room)
    monkeypatch.setattr(route_choice, "live_route_scope", nullcontext)

    choice, pin = composer_cognition.accepted_web_choices(
        tmp_path, 1, "/tmp/voice.ogg what is said here?", reply, "room-pick", refs, shown,
    )
    assert choice is None and reads == [(tmp_path, "letter-author", refs, reply)]
    assert pin["task_id"] == "letter-author"
    if work_key == room["key"]:
        assert pin == work
    else:
        assert set(pin) == {"task_id", "none"}

    row = {"attachments": refs, "_attachment_route": pin}
    assert work_reply.reply_media_route(tmp_path, {}, "letter-author", refs, reply, row) == pin
    assert work_reply.reply_media_route(tmp_path, {}, "retry", refs, reply, row) is None
    assert work_reply.reply_media_route(tmp_path, {}, "letter-author", refs, reply, {"_attachment_route": room}) is None
    for command in ("/status", "/panic now"):
        assert composer_cognition.accepted_web_choices(
            tmp_path, 1, command, reply, "room-pick", refs, shown) == (None, None)
    assert len(reads) == 1  # Neither delivery, a retry nor a host command gets to resolve a new recipient.
    # The original stays home, with its reason, whether the window showed no recipient, another model, or the author's
    # recipient while the room's own could not be confirmed.
    monkeypatch.setattr(composer_cognition, "accepted_room_attachment_route", lambda *_, **__: None)
    author = {"model": work["model"], "witness": media_recipient_witness(work)}
    for window in (None, {"model": work["model"]}, {"model": "another-model"}, {**author, "witness": "0" * 24}, author):
        _choice, said = composer_cognition.accepted_web_choices(tmp_path, 1, "Listen", reply, "room-pick", refs, window)
        assert set(said) == {"task_id", "none"} and said["task_id"] == "letter-author", window
        assert "shown at Send" in said["none"], window

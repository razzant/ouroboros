"""Mailbox wakeups and unread owner authority are separate facts at the root admission seal.

Context-only task mail wakes the mind but never reopens a seal; unread owner or
control input keeps finalization open.
"""
from __future__ import annotations

import pytest

from ouroboros.delivery_seal import _end_task_acceptance_fence
from ouroboros.loop_messages import _pending_owner_input_kinds, owner_source_sha256
from ouroboros.loop_transport import _owner_signal_pending
from ouroboros.owner_mailbox import (
    OwnerMailboxPeek,
    drain_owner_entries,
    write_owner_message,
    write_task_message,
)
from tests.test_words_an_answer_has_read import case as _owner_source_case

case = _owner_source_case  # noqa: F811 - pytest fixture re-export


def _fence(tool_ctx):
    tool_ctx._task_acceptance_fence_token = "final-fence"
    tool_ctx._task_acceptance_owner_generation = tool_ctx.owner_message_admission_agent._owner_message_generation
    calls = []

    def end(**kwargs):
        calls.append(kwargs)
        return {"ok": True, "status": "released" if kwargs["outcome"] == "revision" else "sealed"}

    tool_ctx.end_acceptance_fence = end
    return calls


@pytest.mark.parametrize(("cached", "provenance"), [
    (False, "system"),
    (False, "independent_task"),
    (True, "descendant_task"),
])
def test_context_mail_wakes_without_reopening_acceptance(case, provenance, cached):
    tool_ctx, _tools, ctx, _trace, _candidate = case
    before = owner_source_sha256(tool_ctx)
    calls = _fence(tool_ctx)
    assert write_task_message(tool_ctx.drive_root, "Review slot answered PASS.", "root",
                              source_task_id="source", provenance=provenance, msg_id="context")
    peek = OwnerMailboxPeek() if cached else None
    assert _owner_signal_pending(ctx.incoming_messages, tool_ctx.drive_root, "root", set(), 1, peek)
    assert _end_task_acceptance_fence(tool_ctx, outcome="terminal")
    assert calls[-1]["outcome"] == "terminal"
    assert not tool_ctx._task_acceptance_fence_generation_mismatch
    assert owner_source_sha256(tool_ctx) == before
    assert tool_ctx._loop_mailbox_seen_ids == set()
    assert drain_owner_entries(tool_ctx.drive_root, "root", set(), 1)[0]["msg_id"] == "context"


@pytest.mark.parametrize("kind", ["owner_text", "finalize_now",
                                 "legacy"])
def test_unread_owner_or_control_keeps_finalization_open(case, kind):
    tool_ctx, _tools, _ctx, _trace, _candidate = case
    calls = _fence(tool_ctx)
    if kind == "legacy":
        from ouroboros.owner_mailbox import _mailbox_path
        from ouroboros.utils import append_jsonl

        assert append_jsonl(_mailbox_path(tool_ctx.drive_root, "root"),
                            {"msg_id": "authority", "text": "Legacy owner text."})
    else:
        assert write_owner_message(tool_ctx.drive_root, "Owner input.", "root",
                                   msg_id="authority", kind=kind)
    assert _pending_owner_input_kinds(tool_ctx) == ["owner_text" if kind == "legacy" else kind]
    assert _end_task_acceptance_fence(tool_ctx, outcome="terminal")
    assert calls[-1]["outcome"] == "revision"
    assert tool_ctx._task_acceptance_fence_generation_mismatch
    assert tool_ctx._loop_mailbox_seen_ids == set()


@pytest.mark.parametrize("prefix,interrupts", [("owner_processing", False), ("bulk_model", False), ("owner_model", True)])
def test_unread_route_mail_at_retry_and_author_stop(case, prefix, interrupts):
    tool_ctx, *_ = case
    calls = _fence(tool_ctx)
    msg_id = f"{prefix}:press"
    carried = {"host_carried": {"context_only": True}} if prefix == "bulk_model" else {}  # the fact, never its id
    assert write_owner_message(tool_ctx.drive_root, "owner_model", "root", msg_id=msg_id, kind="owner_model", **carried)
    # Retry uses ids. A voluntary stop checks kinds when the supervisor is silent and seals when it answers.
    assert _pending_owner_input_kinds(tool_ctx, ids=True) == ([msg_id] if interrupts else [])
    assert _pending_owner_input_kinds(tool_ctx) == (["owner_model"] if interrupts else [])
    assert _end_task_acceptance_fence(tool_ctx, outcome="author_stop")
    assert calls[-1]["outcome"] == ("revision" if interrupts else "author_stop")
    assert not tool_ctx._loop_mailbox_seen_ids
    assert [row["msg_id"] for row in drain_owner_entries(tool_ctx.drive_root, "root", set(), 1)] == [msg_id]


def test_direct_incoming_owner_input_still_prevents_final_seal(case):
    tool_ctx, _tools, ctx, _trace, _candidate = case
    calls = _fence(tool_ctx)
    ctx.incoming_messages.put("One more owner message.")
    assert _end_task_acceptance_fence(tool_ctx, outcome="terminal")
    assert calls[-1]["outcome"] == "revision"
    assert not ctx.incoming_messages.empty()


def test_note_only_relay_wakes_without_holding_acceptance_while_quoted_relay_holds(case):
    from ouroboros.loop_messages import owner_authority_kinds
    from ouroboros.owner_mailbox import passive_mail
    from ouroboros.owner_relay import owner_quote, write_relay

    tool_ctx, _tools, ctx, _trace, _candidate = case
    calls = _fence(tool_ctx)
    plain, written = write_relay(tool_ctx.drive_root, "root", relay_id="r-note", note="Hold merge until review",
                                 quotes=[], chat_id=1, teller_task_id="peer-wake", canonical_root=tool_ctx.drive_root)
    assert written and not passive_mail(plain) and owner_authority_kinds([plain]) == []
    assert _owner_signal_pending(ctx.incoming_messages, tool_ctx.drive_root, "root", set(), 1)
    assert _pending_owner_input_kinds(tool_ctx) == []
    assert _end_task_acceptance_fence(tool_ctx, outcome="terminal") and calls[-1]["outcome"] == "terminal"

    # Positive counter-direction: a relay carrying an owner quote still holds acceptance open.
    calls = _fence(tool_ctx)
    row = {"chat_id": 1, "direction": "in", "ts": "2026-12-17T20:06:50+00:00", "text": "Merge it now.",
           "client_message_id": "m-owner-1"}
    quoted, _ = write_relay(tool_ctx.drive_root, "root", relay_id="r-quoted", note="Passing owner word",
                            quotes=[owner_quote(tool_ctx.drive_root, row, address="row:1@2026-12-17T20:06:50+00:00#abc")],
                            chat_id=1, teller_task_id="peer-wake", canonical_root=tool_ctx.drive_root)
    assert owner_authority_kinds([quoted]) == ["relay_entry"] == _pending_owner_input_kinds(tool_ctx)
    assert _end_task_acceptance_fence(tool_ctx, outcome="terminal") and calls[-1]["outcome"] == "revision"


@pytest.mark.parametrize("carriage, passive", [({"went_to": "other-root", "context_only": True}, True),
                                               ({"went_to": "routed:head", "handled_by_source_room": True}, True),
                                               (None, False), ({"went_to": ""}, False)],
                         ids=["context_only", "handled_by_source_room", "direct_work_reply", "addressed_member_copy"])
def test_passive_carriage_never_holds_acceptance_but_a_direct_reply_does(case, carriage, passive):
    """A row another work (or the source room) answers is passive: it is no unread input of this work's and never
    reopens the seal. My human's direct Reply to this work is its input and keeps finalization open, and so does the
    copy of a row that reached this work's tree (a member's copy of a Reply to its root among them): it is no passive
    carriage."""
    from ouroboros.owner_relay import write_relay

    tool_ctx, _tools, ctx, _trace, _candidate = case
    calls = _fence(tool_ctx)
    write_relay(tool_ctx.drive_root, "root", relay_id="mail", note="", quotes=[], chat_id=1, teller_task_id="",
                host_carried=carriage, work_reply=carriage is None)
    assert (_pending_owner_input_kinds(tool_ctx) == []) is passive
    assert _end_task_acceptance_fence(tool_ctx, outcome="terminal")
    assert calls[-1]["outcome"] == ("terminal" if passive else "revision")
    assert tool_ctx._loop_mailbox_seen_ids == set()

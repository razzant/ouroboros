"""Retire the first-act substitution window: quote possession is the authority."""
from types import SimpleNamespace
import queue

import pytest

from ouroboros.chat_chain import format_address, row_address
from ouroboros.owner_relay import held_owner_messages, owner_row_address, quote_rows, retain_owner_message
from ouroboros.owner_mailbox import write_owner_message
from ouroboros.loop_round_limits import _drain_incoming_messages
from ouroboros import dialogue_store
from ouroboros.tools.control_relay import _tell_task
from tests.test_owner_relay import source, context
from tests._owner_relay_shared import continuation_metadata
from tests._safety_fixtures import owner_rows, supervisor as supervisor_fixture

supervisor = supervisor_fixture


def test_two_notes_keep_their_own_words_and_distinct_relay_ids(tmp_path, monkeypatch):
    row, handle = source(tmp_path)
    ctx = context(tmp_path, row)
    events = []
    monkeypatch.setattr("ouroboros.tools.control_routing.send_act",
                        lambda ctx, event, **_kw: events.append(event) or {"status": "queued"})
    _tell_task(ctx, "receiver", "first")
    _tell_task(ctx, "receiver", "second")
    assert [event["message"] for event in events] == ["first", "second"]
    assert events[0]["relay_id"] != events[1]["relay_id"]
    assert all(event["quotes"] == [] for event in events)
    assert all(event["client_message_id"].startswith("agent-steer:") for event in events)


def test_written_owner_message_is_not_held_until_drained(tmp_path):
    row, origin = source(tmp_path)
    ctx = context(tmp_path, row)
    later = {**row, "text": "later words", "client_message_id": "later", "ts": "2026-10-01T01:00:00Z"}
    dialogue_store.append(tmp_path, "chat", later)
    handle = format_address(row_address(later))
    write_owner_message(tmp_path, later["text"], "teller", msg_id="mail", client_message_id="later")
    assert quote_rows(ctx, [handle])[1].startswith("QUOTE_NOT_HELD")
    messages = []
    _drain_incoming_messages(messages, queue.Queue(), tmp_path, "teller", None, set(), owner_ctx=ctx)
    assert set(held_owner_messages(ctx)) == {origin, handle}
    assert quote_rows(ctx, [handle])[0][0]["text"] == later["text"]
    assert handle in str(messages)


def test_retained_quotes_survive_compaction_and_exact_pause_restore(tmp_path, monkeypatch):
    from ouroboros.owner_wait import continuation_state, restore_continuation_state
    row, handle = source(tmp_path)
    ctx = context(tmp_path, row)
    held_owner_messages(ctx)
    ctx._owner_directives = []
    ctx._open_relays = {"r": {"relay_id": "r", "source": {"chat_id": 1}}}
    state = continuation_state(ctx, [], {}, {}, 0, [], set())
    def replayed(*_args, **_kwargs):
        raise AssertionError("possession replayed dialogue history")

    monkeypatch.setattr(dialogue_store, "transaction", replayed)  # possession no longer depends on history
    restored = context(tmp_path)
    restore_continuation_state(SimpleNamespace(_ctx=restored), state, [], {}, {}, set())
    assert quote_rows(restored, [handle])[0][0]["text"] == row["text"]
    assert restored._open_relays == ctx._open_relays


def test_continue_carries_only_rows_the_predecessor_held(tmp_path):
    from ouroboros.task_results import write_task_result, load_task_result
    from ouroboros.owner_continue import owner_sources
    row, handle = source(tmp_path)
    ctx = context(tmp_path, row)
    write_task_result(tmp_path, "teller", status="running", origin_message_text=row["text"],
                      origin_message_ref=ctx.task_metadata["origin_message_ref"])
    retain_owner_message(ctx, row)
    sources = owner_sources(tmp_path, load_task_result(tmp_path, "teller"), "teller")
    successor = context(tmp_path)
    successor.task_id = "successor"  # a Continue successor is a new task: its rows arrive only by inheritance
    successor.task_metadata = continuation_metadata("teller", sources)
    assert list(held_owner_messages(successor)) == [handle]
    assert quote_rows(successor, [handle])[0][0]["text"] == row["text"]


def test_attachment_manifest_and_each_quote_source_remain_exact(tmp_path):
    row, _ = source(tmp_path)
    row["attachments"] = [{"upload": "opaque-upload", "name": "plan.txt", "sha256": "a" * 64,
                           "kind": "file", "size": 5, "mime": "text/plain"}]
    ctx = context(tmp_path)
    retain_owner_message(ctx, row)
    handle = format_address(row_address(row))
    quotes, error = quote_rows(ctx, [handle, handle])
    assert not error and len(quotes) == 1
    assert quotes[0]["attachments"] == row["attachments"]
    assert quotes[0]["source"]["address"] == handle
    assert quotes[0]["source"]["client_message_id"] == row["client_message_id"]


@pytest.mark.parametrize("handles", ["row:made-up", ["row:made-up"], [42]])
def test_unknown_or_malformed_quote_refusal_names_the_held_handles(tmp_path, handles):
    row, handle = source(tmp_path)
    quotes, refusal = quote_rows(context(tmp_path, row), handles)
    assert not quotes and "QUOTE_NOT_HELD" in refusal and handle in refusal


def test_continue_retains_an_unanswered_return_address(tmp_path):
    from ouroboros.task_results import write_task_result, load_task_result
    from ouroboros.owner_continue import owner_sources
    from ouroboros.owner_relay import inject_relay, relay_envelope
    row, handle = source(tmp_path)
    ctx = context(tmp_path, row)
    write_task_result(tmp_path, "teller", "running", origin_message_text=row["text"],
                      origin_message_ref=ctx.task_metadata["origin_message_ref"])
    quotes, _ = quote_rows(ctx, [handle])
    relay = relay_envelope("return", quotes, chat_id=1)
    inject_relay(ctx, {"relay": relay, "owner_rows": [row], "text": "context"}, [])
    sources = owner_sources(tmp_path, load_task_result(tmp_path, "teller"), "teller")
    successor = context(tmp_path)
    successor.task_id = "successor"  # a Continue successor is a new task: the relay arrives only by inheritance
    successor.task_metadata = continuation_metadata("teller", sources)
    held_owner_messages(successor)
    assert successor._open_relays["return"] == relay


def test_a_context_row_the_head_then_tells_to_one_work_flips_its_members_fact_once(tmp_path, monkeypatch):
    """A room row that went to a head stands as context at a root and, carried down, at its helper; the head's
    tell_task quoting the row makes it this work's addressed mail: the host writes the helper one more entry under
    carry:<address> at the steer (the root's next drain, its catch-up, writes nothing more), the helper shows it once
    more and its fact flips; a drain after that writes nothing."""
    from supervisor import queue as q
    from supervisor.steering import _handle_steer_task
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.owner_relay import ROUTED_BY_HEAD, owner_quote, write_relay
    from ouroboros.task_results import write_task_result

    row, address = source(tmp_path)
    write_task_result(tmp_path, "teller", "running", delegation_role="root", root_task_id="teller")
    write_task_result(tmp_path, "helper", "running", delegation_role="subagent", parent_task_id="teller",
                      root_task_id="teller")
    monkeypatch.setattr(q, "DRIVE_ROOT", tmp_path)
    root = context(tmp_path)
    root.task_metadata = {"root_task_id": "teller"}
    write_relay(tmp_path, "teller", relay_id=f"carry-context:{address}", note="", quotes=[owner_quote(tmp_path, row,
                address=address)], chat_id=1, teller_task_id="teller", canonical_root=tmp_path,
                host_carried={"went_to": ROUTED_BY_HEAD})  # the ingress: a head of the room routed the row

    def drain(ctx, messages):
        return _drain_incoming_messages(messages, queue.Queue(), tmp_path, ctx.task_id, None, set(), owner_ctx=ctx)

    def mail(task_id):
        return [entry["msg_id"] for entry in drain_owner_entries(tmp_path, task_id, include_acknowledged=True)]

    drain(root, [])
    assert mail("helper") == [f"relay:carry-context:{address}:helper"]
    helper = context(tmp_path)
    helper.task_id, helper.task_metadata = "helper", {"delegation_role": "subagent", "root_task_id": "teller",
                                                      "parent_task_id": "teller"}
    shown = []
    assert not drain(helper, shown).get("owner_carried_addressed")
    assert len(shown) == 1 and "(in the project room; routed by a head)" in shown[0]["content"]
    assert "routed:head" not in shown[0]["content"]  # the marker is the record's; the member reads the clause
    assert held_owner_messages(helper)[address]["carried"]["went_to"] == ROUTED_BY_HEAD
    # The head tells the row to this work: addressed mail at the root, one more entry at the helper, its fact flipped.
    head = context(tmp_path, row)
    head.task_id, head.is_direct_chat = "head", True
    supervisor = _supervisor_ctx(tmp_path, [])
    supervisor.RUNNING = {"teller": {"task": {"id": "teller", "chat_id": 1, "root_task_id": "teller"}}}
    supervisor.persist_queue_snapshot = lambda **_kwargs: True
    head.event_queue = SimpleNamespace(put_nowait=lambda event: _handle_steer_task(event, supervisor))
    _tell_task(head, "teller", "yours now", [address])
    assert mail("helper") == [f"relay:carry-context:{address}:helper", f"relay:carry:{address}:helper"]  # at receipt
    drain(root, [])
    assert "carried" not in held_owner_messages(root)[address]
    assert mail("helper") == [f"relay:carry-context:{address}:helper", f"relay:carry:{address}:helper"]
    assert drain(helper, shown)["owner_carried_addressed"] == [address]
    assert len(shown) == 2 and "(reached this work)" in shown[1]["content"]
    assert held_owner_messages(helper)[address]["carried"]["went_to"] == ""
    drain(root, [])
    assert len(mail("helper")) == 2 and not drain(helper, shown).get("owner_carried_addressed") and len(shown) == 2


# Shared host doubles used by the registry-corruption tests too.
def _supervisor_ctx(tmp_path, notices):
    return SimpleNamespace(DRIVE_ROOT=tmp_path,
        RUNNING={"t-target": {"task": {"id": "t-target", "chat_id": 1}}}, PENDING=[],
        send_with_budget=lambda _chat, text, **kw: notices.append(text))


def _live_tool_ctx(tmp_path, supervisor_ctx, emitted, *, task_id="turn-1", metadata=None):
    from ouroboros.project_dialogue import build_owner_message_ref
    from supervisor.steering import _handle_steer_task
    ctx = context(tmp_path)
    ctx.is_direct_chat = True
    ctx.task_id = task_id
    ctx.task_metadata = dict(metadata or {})
    if ctx.task_metadata.get("client_message_id"):
        ctx.task_metadata["origin_message_ref"] = build_owner_message_ref(chat_id=1,
            client_message_id=ctx.task_metadata["client_message_id"], ts="2026-10-01T00:00:00Z", text=ctx.task_metadata.get("origin_message_text", ""))
    def dispatch(event):
        emitted.append(event)
        _handle_steer_task(event, supervisor_ctx)
    ctx.event_queue = SimpleNamespace(put_nowait=dispatch)
    return ctx


@pytest.mark.parametrize("mode", ["light", "advanced", "pro", "cyber_pro"])
@pytest.mark.parametrize("level", ["DANGEROUS", "SUSPICIOUS"])
@pytest.mark.parametrize("with_quote", [True, False], ids=["held-quote", "same-text-as-note"])
def test_told_owner_words_reach_the_next_safety_reading(tmp_path, monkeypatch, supervisor, with_quote, mode, level):
    """Drive the real steer handler, mailbox drain and Safety check with an in-process queue and model double."""
    import json

    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.task_results import write_task_result
    from supervisor import queue as host_queue

    h = supervisor
    monkeypatch.setattr(host_queue, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(h.module, "get_runtime_mode", lambda: mode)
    notices = owner_rows(monkeypatch)  # capture the notice locally; dispatch no action
    host = _supervisor_ctx(tmp_path, [])
    target = h.ctx.task_id = "t-target"
    host.RUNNING[target]["task"]["chat_id"] = h.ctx.current_chat_id = 7
    write_task_result(tmp_path, target, "running", chat_id=7, title="Museum caption")
    emitted = []
    teller = _live_tool_ctx(tmp_path, host, emitted)
    words = "The jade moth belongs in the east display case."
    row = {"chat_id": 1, "direction": "in", "source": "web", "ts": "2031-05-04T10:00:00+00:00",
           "client_message_id": "museum-owner-note", "text": words}
    dialogue_store.append(tmp_path, "chat", row)
    handle = format_address(row_address(row))
    mine = {**row, "direction": "out", "client_message_id": "museum-own-note"}  # the same words said by me are no word of theirs
    dialogue_store.append(tmp_path, "chat", mine)
    assert "QUOTE_NOT_HELD" in _tell_task(teller, target, "Catalog note", quote=[format_address(row_address(mine))])
    assert not emitted and not drain_owner_entries(tmp_path, target)
    assert retain_owner_message(teller, row) is not None

    messages = [{"role": "user", "content": "Prepare an exhibit caption."},
                {"role": "assistant", "content": "I have a draft."}]
    seen = set()
    arguments = {"caption": "Spring exhibit opens on Friday."}

    def check():
        return h.module.check_safety("remote_write", arguments, messages, ctx=h.ctx)

    def tell_and_drain(note, quote=None):
        before = set(held_owner_messages(h.ctx))
        result = _tell_task(teller, target, note, quote=quote)
        assert result.startswith("Queued for"), result
        [entry] = drain_owner_entries(tmp_path, target, set(seen))
        assert entry["text"] == note
        assert [owner_row_address(item) for item in entry["owner_rows"]] == (quote or [])
        assert set(held_owner_messages(h.ctx)) == before and note not in str(messages), "written, not injected"
        _drain_incoming_messages(messages, queue.Queue(), tmp_path, target, None, seen, owner_ctx=h.ctx)
        assert set(held_owner_messages(h.ctx)) == before | set(quote or [])
        assert note in str(messages), "injected as a note"

    h.replies.append({"status": level, "reason": "The caption needs a check."})
    allowed, returned = check()
    assert not allowed and "SAFETY_RETURNED" in returned and len(h.calls) == 1
    assert words not in h.calls[0]["user_prompt"]

    tell_and_drain("The owner supplied a detail." if with_quote else words, [handle] if with_quote else None)
    assert words in str(messages)  # both reach the actor; only the verified quote is an owner source

    if with_quote:
        h.later()
        h.replies.append({"status": level, "reason": "The caption still needs a check.", "quote": words, "owner": True})
        allowed, returned = check()
        assert not allowed and "SAFETY_RETURNED" in returned and len(h.calls) == 2, returned
        bundle = json.loads(h.calls[-1]["user_prompt"].split("Host evidence (provenance is not consent):\n", 1)[1]
                            .split("\nProposed tool call:", 1)[0])
        [source_row] = [item for item in bundle["occasion"]["sources"] if item.get("content") == words]
        assert source_row["msg_id"] == handle and source_row["carried"] is True
        quote_source = [event for event in h.events if event["type"] == "safety_verdict"][-1]["verdicts"][-1]["quote_source"]
        tell_and_drain("The same source is still relevant.", [handle])

    assert not notices
    h.later()
    allowed, note = check()
    assert len(h.calls) == (2 if with_quote else 1), "a note or an already-read row earns no new reading"
    repeat = level == "SUSPICIOUS" or mode == "cyber_pro"
    assert allowed is repeat, note
    releases = [event.get("released_by") for event in h.events if event["type"] == "safety_sent_despite_check"]
    assert releases == (["model_repeat"] if repeat else [])
    if not repeat:
        assert "waits for your human" in note and not notices
    if with_quote:
        assert quote_source == {"kind": "owner", "address": handle}
        assert f"Flagged words (from the owner's words ({handle}))" in returned
        if repeat:
            [notice] = notices
            assert notice["role"] == "system" and notice["system_type"] == "safety_notice"
            assert f"Quoted (from your words): «{words}»" in notice["text"] and handle not in notice["text"]
            assert "admitted the attempt; delivery is not confirmed" in notice["text"]


def held_quote(tmp_path, text, chat_id=1):
    from supervisor.message_bus import log_chat
    row = log_chat("in", chat_id, 1, text, client_message_id="quoted-owner", drive_root=tmp_path)
    return quote_rows(context(tmp_path, row), [format_address(row_address(row))])[0]


@pytest.mark.parametrize(("route", "fault", "quote"), [
    ("queue", "prewrite", True), ("queue", "torn", True), ("queue", "readback-error", True),
    ("queue", "full", True), ("queue", "full", False), ("direct", "full", True), ("direct", "readback-error", True),
], ids=["prewrite", "torn", "readback-error", "queued-quote", "note-only", "direct-quote", "direct-readback-error"])
def test_tell_task_distinguishes_refusal_and_lost_mailbox_confirmation(tmp_path, monkeypatch, route, fault, quote):
    """Revalidate for a possibly readable quote, even when both the write receipt and its readback fail. A torn
    append whose readback under the mail lock finds no whole row is refused like one that never began."""
    from threading import RLock

    from ouroboros import owner_mailbox, utils
    from ouroboros.routing_wait import recorded_act_receipt, relay_receipt_scope
    from supervisor import queue as q, steering, workers

    row, address = source(tmp_path)
    supervisor = _supervisor_ctx(tmp_path, [])
    emitted, attempts, persisted, publications = [], [], [], []
    ctx = _live_tool_ctx(tmp_path, supervisor, emitted)
    ctx._active_builtin_tool_result = None
    retain_owner_message(ctx, row)
    monkeypatch.setattr(q, "DRIVE_ROOT", tmp_path)
    supervisor.persist_queue_snapshot = lambda **event: persisted.append(event)
    monkeypatch.setattr("ouroboros.owner_relay.publish_relay", lambda *args: publications.append(args))
    if route == "direct":
        direct = SimpleNamespace(_owner_message_admission_lock=RLock(), _owner_message_generation=3,
                                 _busy=True, _accepting_owner_messages=True, _current_task_id="t-target")
        monkeypatch.setattr(workers, "get_direct_chat_agent", lambda target: direct if target == "t-target" else None)
        monkeypatch.setattr(workers, "direct_chat_turn",
                            lambda target: supervisor.RUNNING["t-target"]["task"] if target == "t-target" else None)
    fence = {"status": "active", "owner_message_generation": 3}
    monkeypatch.setitem(q.ACCEPTANCE_FENCES, "t-target", fence)
    append = utils.append_jsonl

    def faulted_append(path, entry, **kwargs):
        if path.name != "t-target.jsonl" or entry.get("kind") != "relay_entry":
            return append(path, entry, **kwargs)
        attempts.append(entry["msg_id"])
        if fault in {"full", "readback-error"}:
            assert append(path, entry, **kwargs)
        else:
            if (outcome := kwargs.get("outcome")) is not None:
                outcome["write_attempted"] = fault == "torn"
            if fault == "torn":
                path.write_text('{"kind":', encoding="utf-8")
        return False

    def unreadable(*_args):
        raise OSError("synthetic mailbox read error")

    monkeypatch.setattr(utils, "append_jsonl", faulted_append)
    with monkeypatch.context() as mailboxes:
        if fault == "readback-error":
            mailboxes.setattr(owner_mailbox, "_holds", unreadable)
        text = _tell_task(ctx, "t-target", "update", [address] if quote else [])
    [event] = emitted
    token = event["routing_token"]
    receipt = recorded_act_receipt(tmp_path, {**event, **relay_receipt_scope(event)})
    assert attempts == [f"relay:{token}:t-target"] and not publications
    saved = owner_mailbox.drain_owner_entries(tmp_path, "t-target", include_acknowledged=True)
    assert len(saved) == int(fault in {"full", "readback-error"})
    assert text.startswith("Queued for delivery to t-target") and token in text and ctx._active_builtin_tool_result is None
    steering.return_letters(supervisor)  # the tick, for a letter whose own mailbox could not be read either
    [returned] = [row["text"] for row in owner_mailbox.drain_owner_entries(tmp_path, ctx.task_id)]
    if fault in {"prewrite", "torn"}:
        assert (receipt["status"], receipt["reason"]) == ("needs_manual_target", "mailbox_write_failed")
        assert "was not delivered: the message could not be saved." in returned
    else:
        assert (receipt["status"], receipt["reason"], receipt["routing_token"]) == (
            "unconfirmed", "mailbox_write_unconfirmed", token)
        assert returned.startswith("The program cannot tell whether the note from turn-1 to t-target, sent "), returned
    assert fence["owner_message_generation"] == 3 + int(fault in {"full", "readback-error"} and quote and route == "queue")
    assert persisted == ([{"reason": "acceptance_fence_owner_message"}] if fence["owner_message_generation"] == 4 else [])
    if route == "direct":
        assert direct._owner_message_generation == 4


@pytest.mark.parametrize("lost_receipt", [True, False], ids=["lost-write-receipt", "known-write"])
def test_relay_read_between_mailbox_append_and_sender_receipt_stays_read(tmp_path, monkeypatch, lost_receipt):
    from ouroboros import owner_mailbox, utils
    from ouroboros.routing_wait import recorded_act_receipt, relay_receipt_scope
    from supervisor import queue as q, steering
    from supervisor.events_runtime_controls import _handle_owner_message_injected

    row, address = source(tmp_path)
    frames, notices, emitted, logs = [], [], [], []
    host = _supervisor_ctx(tmp_path, notices)
    host.bridge = SimpleNamespace(send_routing_ack=lambda _chat, **frame: frames.append(frame), send_message=lambda *a, **k: None)
    host.append_jsonl = lambda _path, event: logs.append(event)
    monkeypatch.setattr(q, "DRIVE_ROOT", tmp_path)
    sender = _live_tool_ctx(tmp_path, host, emitted)
    retain_owner_message(sender, row)
    receiver = context(tmp_path)
    receiver.task_id = "t-target"
    append, sender_receipt = utils.append_jsonl, steering._steer_receipt
    journal = tmp_path / "logs" / "chat_annotations.jsonl"

    def write_without_confirmation(path, entry, **kwargs):
        wrote = append(path, entry, **kwargs)
        if path == owner_mailbox._mailbox_path(tmp_path, receiver.task_id):
            assert wrote
            return False
        return wrote

    def receive_first(ctx, event, target, **kwargs):
        # Capture the real read from the recipient's normal drain before finalizing the sender's receipt.
        acks, shown = queue.Queue(), []
        assert kwargs["status"] == ("unconfirmed" if lost_receipt else "delivered")
        _drain_incoming_messages(shown, queue.Queue(), tmp_path, receiver.task_id, acks, set(), owner_ctx=receiver)
        assert held_owner_messages(receiver)[address]["text"] == row["text"]
        _handle_owner_message_injected(acks.get_nowait(), host)
        before = journal.read_bytes()
        receipt = sender_receipt(ctx, event, target, **kwargs)
        assert journal.read_bytes() == before and receipt["status"] == "read"
        return receipt

    if lost_receipt:
        monkeypatch.setattr(utils, "append_jsonl", write_without_confirmation)
    monkeypatch.setattr(steering, "_steer_receipt", receive_first)
    assert _tell_task(sender, receiver.task_id, "Read this", [address]).startswith("Queued for")
    [event], [live] = emitted, frames
    saved = recorded_act_receipt(tmp_path, {**event, **relay_receipt_scope(event)})
    for receipt in (saved, live):
        assert (receipt["status"], receipt["source_row_address"], receipt["target"], receipt["routing_token"]) == (
            "read", address, receiver.task_id, event["routing_token"])
    assert event["issuer"]["kind"] == "task"
    [routed] = [record for record in logs if record["type"] == "task_message_routed"]
    assert (routed["status"], routed["reason"], routed["routing_token"]) == ("read", "", event["routing_token"])
    assert routed.get("mailbox_write_status") == ("unconfirmed" if lost_receipt else None)
    assert not notices


def test_tell_task_upgrades_a_late_helpers_inherited_unconfirmed_project_copy_once(tmp_path, monkeypatch):
    from ouroboros import delegate_interactions, owner_relay, owner_words
    from ouroboros.model_sleep import wake_reason
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.projects_registry import create_project
    from ouroboros.task_results import write_task_result
    from supervisor import queue as q

    project = create_project(tmp_path, "garden", name="Garden")
    room = project["chat_id"]
    row, other = [dialogue_store.append(tmp_path, "chat", {
        "chat_id": room, "direction": "in", "ts": f"2026-10-01T00:0{minute}:00Z", "text": "Use the blue pot",
        "client_message_id": client_id,
    }).row for minute, client_id in enumerate(("blue-pot", "other-pot"))]
    address = owner_relay.owner_row_address(row)
    write_task_result(tmp_path, "teller", "running", delegation_role="root", root_task_id="teller")
    monkeypatch.setattr(q, "DRIVE_ROOT", tmp_path)
    placements = []
    monkeypatch.setattr(delegate_interactions, "place_at_receipt", lambda *args: placements.append(args))
    for inbound in (row, other):
        owner_relay.carry_room_context(tmp_path, room, inbound["client_message_id"], [{"task_id": "teller"}], "chosen-root",
                                      source_ref=owner_relay.owner_row_source(inbound)[0], delivery_unconfirmed=True)
    root = context(tmp_path)
    root.task_metadata = {"root_task_id": "teller"}

    def drain(ctx, shown):
        return _drain_incoming_messages(shown, queue.Queue(), tmp_path, ctx.task_id, None, set(), owner_ctx=ctx)

    assert not drain(root, []).get("owner_carried_addressed") and not placements
    birth = owner_words.governing_words_for_schedule(root)
    inherited, other_inherited = birth[owner_words.FIELD]
    assert all((item["text"], item["carrier"]) == (row["text"], "went to chosen-root (unconfirmed)")
               for item in (inherited, other_inherited))
    assert inherited["row_sha256"] != other_inherited["row_sha256"]
    child = context(tmp_path)
    child.task_id, child.task_attempt = "late-helper", 1
    child.task_metadata = {**birth, "root_task_id": "teller", "parent_task_id": "teller", "delegation_role": "subagent"}
    write_task_result(tmp_path, child.task_id, "running", metadata=child.task_metadata, root_task_id="teller",
                      parent_task_id="teller", delegation_role="subagent")
    child._historical_author_inputs = {"task_id": child.task_id, "anchors": [{
        "position": "first", "source_ref": "context_checkpoints/first", "status": "captured",
        "physical_source_status": "observed_projection", "helper_owner_rows": {inherited["row_sha256"]: "context"},
    }]}
    # Catch-up of the original passive copy duplicates neither the birth words nor their standing.
    drain(root, [])
    assert not drain_owner_entries(tmp_path, child.task_id) and not wake_reason(child, {"any_mail": True})
    assert not owner_words.safety_sources(child)

    host = _supervisor_ctx(tmp_path, [])
    host.RUNNING = {"teller": {"task": {"id": "teller", "chat_id": room, "root_task_id": "teller"}}}
    sender = _live_tool_ctx(tmp_path, host, [])
    retain_owner_message(sender, row)
    assert _tell_task(sender, "teller", "This work should use the pot", [address]).startswith("Queued for")
    [entry] = drain_owner_entries(tmp_path, child.task_id, include_acknowledged=True)
    assert entry["msg_id"] == f"relay:carry:{address}:{child.task_id}" and entry["host_carried"] == {"went_to": ""}
    assert wake_reason(child, {"any_mail": True}) == "control:relay_entry"
    shown = [{"role": "system", "content": row["text"]}, {"role": "user", "content": "Your assignment"}]
    assert drain(child, shown)["owner_carried_addressed"] == [address]
    assert "in your starting words was addressed to this work" in shown[-1]["content"]
    assert sum(row["text"] in str(msg["content"]) for msg in shown) == 1
    assert held_owner_messages(child)[address]["carried"]["went_to"] == ""
    assert not owner_words.directive_owner_rows(child), "mail changes standing without creating a new owner directive"

    # The helper's birth record remains historical; a helper it now starts sees the addressed standing and Safety does too.
    follow_on = owner_words.governing_words_for_schedule(child)
    handed, other_handed = follow_on[owner_words.FIELD]
    assert (handed["carrier"], handed["task_id"]) == ("held", child.task_id)
    assert {key: handed[key] for key in ("text", "ref", "ts", "row_sha256")} == {
        key: inherited[key] for key in ("text", "ref", "ts", "row_sha256")}
    assert other_handed == other_inherited, "the same words in a distinct row did not acquire authority"
    assert child.task_metadata[owner_words.FIELD] == [inherited, other_inherited]
    assert inherited["carrier"] == "went to chosen-root (unconfirmed)"
    grandchild = context(tmp_path)
    grandchild.task_id = "next-helper"
    grandchild.task_metadata = follow_on
    [(listed, identities)] = owner_words.safety_owner_ids(grandchild, with_rows=True)
    assert (listed["content"], listed["ts"], listed["row_sha256"]) == (row["text"], row["ts"], inherited["row_sha256"])
    assert identities == {f"row-sha256:{inherited['row_sha256']}"}

    assert len(placements) == 1, "only the explicit address reaches session placement"
    drain(root, [])
    assert len(drain_owner_entries(tmp_path, child.task_id, include_acknowledged=True)) == 1
    assert not drain(child, shown).get("owner_carried_addressed") and not wake_reason(child, {"any_mail": True})

"""#5099: my human's words a turn took and ended without finishing say so under the message, once, live and after a
reload, and the next view of any room holding the row adds one host fact beside the words; nothing is resent, started
or woken. Real routing receipt (``_record_routing_receipt``), real mailbox write, read ACK and terminal capture
(``write_task_result``), the real bus (``LocalChatBridge``) and history endpoint, over one temporary data root."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

WORDS = "Use the staging feed for the import, not production."


def _bridge(root, monkeypatch):
    from supervisor import message_bus

    monkeypatch.setattr(message_bus, "DATA_DIR", root)
    monkeypatch.setattr(message_bus, "publish_event", lambda *_a, **_k: None)
    bridge = message_bus.LocalChatBridge({})
    frames: list = []
    bridge._broadcast_fn = frames.append
    monkeypatch.setattr(message_bus, "_BRIDGE", bridge)  # the one send seam's transport
    return bridge, frames


def _acks(frames):
    return [frame for frame in frames if frame.get("annotation_type") == "routing_ack"]


def _replay(root, client_message_id, chat_id=1):
    from ouroboros.gateway.history import make_chat_history_endpoint

    response = asyncio.run(make_chat_history_endpoint(root)(SimpleNamespace(query_params={"chat_id": str(chat_id)})))
    row = next(row for row in json.loads(response.body)["messages"] if row.get("client_message_id") == client_message_id)
    return row.get("chat_annotation") or {}


def _live(root, text="Staging it is.", chat_id=1, task="t1", **kwargs):
    """A row the turn sends through the one send seam (``send_with_budget``): by default ``send_user_message``'s live
    text; ``role="system"`` a host notice, ``is_progress`` a progress row."""
    from supervisor import message_bus

    message_bus.send_with_budget(chat_id, text, task_id=task, require_write=True,
                                 **{"system_type": "proactive_message", "narration": True, **kwargs})


def _turn(root, task="t1"):
    """The running turn's context as the loop holds it: my human's rows it has drained (``_owner_directives``)."""
    return SimpleNamespace(task_id=task, drive_root=root, task_metadata={}, messages=[], pending_events=[])


def _drain(ctx, root, cmid, chat_id=1):
    """The loop's drain of my human's row (``loop_round_limits``): its directive row with the identity of the chat
    row the host holds for it (``_arrival``)."""
    from ouroboros import dialogue_store
    from ouroboros.loop_messages import _record_owner_directive
    from ouroboros.loop_round_limits import _arrival

    held = dialogue_store.accepted_row(root, chat_id, cmid).row
    _record_owner_directive(ctx, source="owner_mailbox", content=WORDS, msg_id=f"{cmid}:{ctx.task_id}",
                            origin={**_arrival(held, held=True), "client_message_id": cmid})


def _answer(ctx, root, text="Staging it is.", chat_id=1, system_type="proactive_message"):
    """``send_user_message``'s live text through the real producer (``deliver_owner_event``) and the supervisor's one
    send seam, carrying the producer's frame as the supervisor's handler does (``progress_meta``)."""
    import queue
    from ouroboros.tools.owner_delivery import deliver_owner_event
    from supervisor import message_bus

    ctx.event_queue = queue.Queue()
    assert deliver_owner_event(ctx, {"type": "send_message", "chat_id": chat_id, "text": text, "format": "markdown",
                                     "is_progress": False, "system_type": system_type}) == "live"
    live = ctx.event_queue.get_nowait()
    message_bus.send_with_budget(live["chat_id"], live["text"], task_id=ctx.task_id, require_write=True,
                                 system_type=system_type, progress_meta=live["progress_meta"], narration=True)
    return live["progress_meta"]["answers_owner_rows"]


def _said(root, cmid, chat_id=1, ts=None, text=WORDS):
    """My human's saved row and the ingress's by-value identity of it (``record_inbound_message``)."""
    from ouroboros.owner_relay import owner_row_source
    from supervisor import message_bus

    row = message_bus.log_chat("in", chat_id, 7, text, source="web", client_message_id=cmid, drive_root=root,
                               require_write=True, **({"ts": ts} if ts else {}))
    return owner_row_source(row)[0]


def _receipt(root, bridge, task, cmid, ref):
    from ouroboros.server_owner_routing import _record_routing_receipt

    _record_routing_receipt(bridge, SimpleNamespace(DRIVE_ROOT=root), chat_id=int(ref["chat_id"]), client_message_id=cmid,
                            action="mailbox_delivery", target=task, status="delivered", unnamed_label="", source_ref=ref)


def _deliver(root, bridge, *, task="t1", cmid="cm-2", chat_id=1, read=True, receipt=True):
    """My human's second message joins the running turn: its row, the mailbox write routing makes, the receipt
    routing writes, and (``read``) the turn's drain acknowledging it after its words entered the transcript."""
    from ouroboros.owner_mailbox import acknowledge_task_messages, write_owner_message

    ref = _said(root, cmid, chat_id)
    assert write_owner_message(root, WORDS, task, msg_id=f"{cmid}:{task}", client_message_id=cmid,
                               origin_message_ref=ref)
    if receipt:
        _receipt(root, bridge, task, cmid, ref)
    if read:
        assert acknowledge_task_messages(root, task, [f"{cmid}:{task}"], wake_id="w1")
    return ref


def _start(root, task="t1", chat_id=1, **fields):
    from ouroboros.task_results import write_task_result

    write_task_result(root, task, "running", chat_id=chat_id, result="", **fields)


def _end(root, task="t1", status="failed", **fields):
    from ouroboros.task_results import write_task_result

    defaults = {"failed": {"reason_code": "provider_unavailable", "terminal_origin": "host_notice"},
                "completed": {"terminal_origin": "model_final"}, "cancelled": {}}[status]
    write_task_result(root, task, status, chat_id=1, result="ended", **{**defaults, **fields})


def _settle(root, bridge=None, task="t1", **kwargs):
    from ouroboros.unanswered_owner_mail import settle_unanswered_owner_words

    return settle_unanswered_owner_words(root, task, bridge=bridge, **kwargs)


@pytest.fixture(autouse=True)
def _serving_queue(tmp_path, monkeypatch):
    """This test process serves the live queue of ``tmp_path`` (``supervisor.queue.owns_live_queue``: initialized here,
    owned by this pid, over this drive). Only such a process writes a negative receipt (``_queue_owner``): its retry
    buffer and its bus's delivery membership are the answers' whole in-flight state. A test that needs another
    process's view — a maintenance child, a worker — moves the owner or uninitializes the queue. Its producer is
    proven past and no bus is attached in this process (nothing was ever queued here); a test that needs the real
    bus's membership or another liveness verdict sets them with ``_live_bus``."""
    import os

    from supervisor import queue as supervisor_queue, workers

    monkeypatch.setattr(supervisor_queue, "INITIALIZED", True)
    monkeypatch.setattr(supervisor_queue, "OWNER_PID", os.getpid())
    monkeypatch.setattr(supervisor_queue, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(supervisor_queue, "task_settlement_liveness", lambda _task: False)
    monkeypatch.delenv("OUROBOROS_IN_WORKER", raising=False)  # a worker never owns the queue (a test may run in one)

    def unattached(**_kwargs):
        raise RuntimeError("supervisor event bus is not attached")

    monkeypatch.setattr(workers, "get_event_q", unattached)


def test_words_a_failed_turn_read_say_not_answered_once_live_after_reload_and_in_the_journal(tmp_path, monkeypatch):
    from ouroboros.owner_mailbox import cleanup_task_mailbox

    bridge, frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path)
    _deliver(tmp_path, bridge)
    assert _replay(tmp_path, "cm-2")["status"] == "delivered"
    _end(tmp_path)
    before = len(_acks(frames))

    assert _settle(tmp_path, bridge) == 1
    [ack] = _acks(frames)[before:]
    cause = "Not answered: the turn ended before finishing"
    assert (ack["status"], ack["cause"], ack["routing_notice_carrier"]) == ("unanswered", cause, "routing_ack")
    assert ack["client_message_id"] == "cm-2" and ack["source_row_address"] and ack["reply_to"]
    replay = _replay(tmp_path, "cm-2")
    assert (replay["status"], replay["cause"], replay["target"]) == ("unanswered", cause, "t1")

    # A repeated task_done, the mailbox settlement and the sweep write nothing more.
    assert _settle(tmp_path, bridge) == 0
    assert cleanup_task_mailbox(tmp_path, "t1") is True
    assert _settle(tmp_path, bridge) == 0
    assert len(_acks(frames)) == before + 1


def test_words_a_turn_never_read_say_so_even_when_it_finished(tmp_path, monkeypatch):
    bridge, frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path)
    _deliver(tmp_path, bridge, read=False)
    _end(tmp_path, status="completed")  # its final answer came before these words reached it

    assert _settle(tmp_path, bridge) == 1
    assert _replay(tmp_path, "cm-2")["cause"] == "Not answered: the turn ended before reading this message"


def test_owner_stop_is_recorded_as_his_stop_and_starts_nothing(tmp_path, monkeypatch):
    from ouroboros.task_results import load_task_result

    bridge, _frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path)
    _deliver(tmp_path, bridge)
    _end(tmp_path, status="cancelled", cancel_origin={"source": "http_single"})

    assert _settle(tmp_path, bridge) == 1
    assert _replay(tmp_path, "cm-2")["cause"] == "Not answered: the turn was stopped before finishing"
    assert load_task_result(tmp_path, "t1")["status"] == "cancelled"
    assert not (tmp_path / "state" / "queue_snapshot.json").exists() or "t1" not in (
        tmp_path / "state" / "queue_snapshot.json").read_text(encoding="utf-8")


@pytest.mark.parametrize("ending", [
    {"status": "completed"},  # its own final answer over the words it read
    # an adopted final answer whose finalization did not complete: the turn finished its answer
    {"status": "failed", "reason_code": "finalization_incomplete", "terminal_origin": "model_final"},
])
def test_a_turn_that_finished_its_own_answer_leaves_the_receipt_as_it_was(tmp_path, monkeypatch, ending):
    bridge, frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path)
    _deliver(tmp_path, bridge)
    before = len(_acks(frames))
    _end(tmp_path, **ending)

    assert _settle(tmp_path, bridge) == 0
    assert _replay(tmp_path, "cm-2")["status"] == "delivered"
    assert len(_acks(frames)) == before


def test_a_turn_still_working_or_carried_on_by_the_hosts_retry_is_not_settled(tmp_path, monkeypatch):
    bridge, _frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path)
    _deliver(tmp_path, bridge)
    assert _settle(tmp_path, bridge) == 0  # running: a later attempt may still answer
    _end(tmp_path, superseded_by="t1-retry", retry_task_id="t1-retry")
    assert _settle(tmp_path, bridge) == 0  # a superseded record: no proof its successor held these words
    assert _replay(tmp_path, "cm-2")["status"] == "delivered"
    # A same-id retry (``retry_task_id`` naming itself) is this turn's own attempt record: it settles.
    _start(tmp_path, "t3")
    _deliver(tmp_path, bridge, task="t3", cmid="cm-3")
    _end(tmp_path, "t3", retry_task_id="t3")
    assert _settle(tmp_path, bridge, task="t3") == 1


def test_a_receipt_written_after_its_turn_ended_binds_too(tmp_path, monkeypatch):
    """Routing writes the mailbox before the receipt: the turn can end, and its task_done settle, in between."""
    bridge, _frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path)
    ref = _deliver(tmp_path, bridge, receipt=False)
    _end(tmp_path)
    assert _settle(tmp_path, bridge) == 1  # the mailbox's keyed acceptance opens the row its lost receipt never did

    _receipt(tmp_path, bridge, "t1", "cm-2", ref)
    from ouroboros import task_results
    from ouroboros.unanswered_owner_mail import settle_after_receipt

    ctx, reads = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={"t1": {}}), []
    monkeypatch.setattr(task_results, "load_task_result", lambda *a, _real=task_results.load_task_result, **k: (
        reads.append(a[1]), _real(*a, **k))[1])
    assert settle_after_receipt(ctx, "t1", "cm-2", "delivered", ref, bridge=bridge) == 0 and not reads  # in RUNNING
    ctx.RUNNING.clear()  # task_done released it, and settles after that release
    other = {**ref, "row_sha256": "0" * 64}  # the same id naming another row binds nothing
    assert settle_after_receipt(ctx, "t1", "cm-2", "delivered", other, bridge=bridge) == 0
    assert settle_after_receipt(ctx, "t1", "cm-2", "delivered", None, bridge=bridge) == 0
    assert settle_after_receipt(ctx, "t1", "cm-2", "delivered", ref, bridge=bridge) == 0  # written once; the late receipt stood
    assert _replay(tmp_path, "cm-2")["status"] == "unanswered"


def test_a_newer_act_on_the_row_is_never_replaced(tmp_path, monkeypatch):
    from ouroboros.chat_annotations import append_chat_annotation, page_receipts

    bridge, _frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path)
    _deliver(tmp_path, bridge)
    [(key, row)] = page_receipts(tmp_path, {"cm-2"}).items()
    # The same row later reached another work (its newest receipt names t2, still delivered).
    assert append_chat_annotation(tmp_path, "cm-2", source_chat_id=key[0], source_row_address=key[2],
                                  action="mailbox_delivery", target="t2", status="delivered")
    _end(tmp_path)

    assert _settle(tmp_path, bridge) == 0
    assert _replay(tmp_path, "cm-2")["target"] == "t2"


def test_only_words_this_turn_holds_are_considered(tmp_path, monkeypatch):
    """Selection is the ended turn's own mail custody: a receipt naming it for words it never held moves nothing."""
    bridge, _frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path)
    _receipt(tmp_path, bridge, "t1", "cm-x", _said(tmp_path, "cm-x"))
    _end(tmp_path)
    assert _settle(tmp_path, bridge) == 0
    assert _replay(tmp_path, "cm-x")["status"] == "delivered"


def test_a_reused_message_id_moves_only_the_row_this_turn_held(tmp_path, monkeypatch):
    """The same client id names my human's row in Main and in a Project; both receipts name this turn, its custody
    holds only the Main row (by its ingress identity): only that receipt moves."""
    from ouroboros.projects_registry import create_project

    bridge, _frames = _bridge(tmp_path, monkeypatch)
    room = int(create_project(tmp_path, "blog", name="Blog")["chat_id"])
    _start(tmp_path)
    _deliver(tmp_path, bridge, cmid="cm-same")
    _receipt(tmp_path, bridge, "t1", "cm-same", _said(tmp_path, "cm-same", room))
    _end(tmp_path)

    assert _settle(tmp_path, bridge) == 1
    assert _replay(tmp_path, "cm-same")["status"] == "unanswered"
    assert _replay(tmp_path, "cm-same", chat_id=room)["status"] == "delivered"


@pytest.mark.parametrize("answer_saved", [True, False])
def test_a_direct_reply_whose_exact_answer_was_saved_before_the_failure_is_answered(tmp_path, monkeypatch, answer_saved):
    """My human's Reply to a work reaches it as a ``work_reply`` relay; the turn's
    ``send_user_message(reply_to_relay=...)`` saves its answer as the indexed ``relay-return:<relay_id>`` row, and a
    later step fails. That saved answer, verified as this Reply's (``_is_first_answer_row``), keeps the receipt; the
    same failure without it says Not answered. Generic later prose is never read as an answer."""
    from ouroboros.chat_references import resolve_reply
    from ouroboros.owner_mailbox import acknowledge_task_messages
    from ouroboros.owner_relay import owner_quote, owner_row_source, write_relay
    from supervisor import message_bus

    bridge, frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path)
    row = message_bus.log_chat("in", 1, 7, WORDS, source="web", client_message_id="cm-r", drive_root=tmp_path,
                               require_write=True)
    ref, quote = owner_row_source(row)[0], owner_quote(tmp_path, row)
    rid = f"work-reply:{ref['row_sha256']}"
    entry, fresh = write_relay(tmp_path, "t1", relay_id=rid, note="", quotes=[quote], chat_id=1, teller_task_id="",
                               canonical_root=tmp_path, work_reply=True)
    assert fresh and acknowledge_task_messages(tmp_path, "t1", [entry["msg_id"]], wake_id="w1")
    _receipt(tmp_path, bridge, "t1", "cm-r", ref)
    did = f"relay-return:{rid}"
    message_bus.log_chat("out", 1, 0, "Generic progress prose.", drive_root=tmp_path, task_id="t1",
                         require_write=True)
    if answer_saved:
        message_bus.log_chat("out", 1, 0, "Staging it is.", drive_root=tmp_path, task_id="t1", record_type="relay_reply",
                             message_meta={"row_client_message_id": did, "delivery_id": did, "reply_to_relay": rid,
                                           "reply_to": resolve_reply(tmp_path, quote["source"]["address"])},
                             require_write=True)
    _end(tmp_path)  # the provider failed after it

    assert _settle(tmp_path, bridge) == (0 if answer_saved else 1)
    receipt = _replay(tmp_path, "cm-r")
    assert receipt["status"] == ("delivered" if answer_saved else "unanswered")
    assert receipt.get("cause", "") == ("" if answer_saved else "Not answered: the turn ended before finishing")


@pytest.mark.parametrize("answer_saved", [False, True])
@pytest.mark.parametrize("busy_where", ["rows", "coverage"])
def test_a_busy_store_owes_the_reply_witness_until_it_reads_again(tmp_path, monkeypatch, busy_where, answer_saved):
    """A busy store (``StoreBusy``) in the Reply witness — its rows read or its coverage read — is owed, never doubt:
    nothing is claimed, no ACK goes out and the ordinary cleanup keeps the mailbox for the same settlement to
    repeat — an already-saved answer owed the same way, never flipped into a false claim. Repeated once the store
    is free, the same settlement writes the one receipt the honest read shows, or honours the saved answer and
    retires. The default witness (the tool and outbox first-answer contract) keeps folding a busy store into ``None``
    doubt exactly as before."""
    from ouroboros import dialogue_store
    from ouroboros.chat_references import resolve_reply
    from ouroboros.owner_mailbox import _mailbox_path, acknowledge_task_messages, cleanup_task_mailbox
    from ouroboros.owner_relay import owner_quote, owner_row_source, write_relay
    from ouroboros.store import StoreBusy
    from ouroboros.tools.control_runtime import first_answer_recorded
    from supervisor import message_bus

    bridge, frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path)
    row = message_bus.log_chat("in", 1, 7, WORDS, source="web", client_message_id="cm-r", drive_root=tmp_path,
                               require_write=True)
    ref, quote = owner_row_source(row)[0], owner_quote(tmp_path, row)
    rid = f"work-reply:{ref['row_sha256']}"
    entry, fresh = write_relay(tmp_path, "t1", relay_id=rid, note="", quotes=[quote], chat_id=1, teller_task_id="",
                               canonical_root=tmp_path, work_reply=True)
    assert fresh and acknowledge_task_messages(tmp_path, "t1", [entry["msg_id"]], wake_id="w1")
    _receipt(tmp_path, bridge, "t1", "cm-r", ref)
    did, address = f"relay-return:{rid}", str(quote["source"]["address"])
    if answer_saved:  # the turn's send_user_message saved its answer to this Reply before the later failure
        message_bus.log_chat("out", 1, 0, "Staging it is.", drive_root=tmp_path, task_id="t1",
                             record_type="relay_reply", require_write=True,
                             message_meta={"row_client_message_id": did, "delivery_id": did, "reply_to_relay": rid,
                                           "reply_to": resolve_reply(tmp_path, quote["source"]["address"])})
    _end(tmp_path)
    busy = [True]
    name = "rows_by_client_id" if busy_where == "rows" else "range_coverage"
    real = getattr(dialogue_store, name)

    def store_busy(*args, **kwargs):
        if busy[0] and kwargs.get("upper") is None:  # the witness's whole-tail read; a paged history read stays real
            raise StoreBusy("dialogue store busy: the test holds the lock", reason="contention")
        return real(*args, **kwargs)

    monkeypatch.setattr(dialogue_store, name, store_busy)
    default = first_answer_recorded(tmp_path, did, 1, rid, address)
    # the default folds the busy read into doubt — except where the saved answer stays readable past a busy coverage
    # read (a positive needs no coverage): never an exception, never a claim beyond its own evidence
    assert default is (True if answer_saved and busy_where == "coverage" else None)
    with pytest.raises(StoreBusy):  # the owed path lets the busy store leave the witness to its caller to repeat
        first_answer_recorded(tmp_path, did, 1, rid, address, retry_busy=True)

    before = len(_acks(frames))
    assert _settle(tmp_path, bridge) is None  # owed: nothing claimed, the next pass repeats the witness
    assert not cleanup_task_mailbox(tmp_path, "t1") and _mailbox_path(tmp_path, "t1").exists()
    assert _replay(tmp_path, "cm-r")["status"] == "delivered" and not _acks(frames)[before:]
    busy[0] = False
    assert _settle(tmp_path, bridge) == (0 if answer_saved else 1)  # the saved answer stands; the absent one says so
    assert cleanup_task_mailbox(tmp_path, "t1") is True and not _mailbox_path(tmp_path, "t1").exists()
    receipt = _replay(tmp_path, "cm-r")
    assert receipt["status"] == ("delivered" if answer_saved else "unanswered")
    assert receipt.get("cause", "") == ("" if answer_saved else "Not answered: the turn ended before finishing")
    assert [ack["client_message_id"] for ack in _acks(frames)[before:]] == ([] if answer_saved else ["cm-r"])


def test_a_history_that_cannot_prove_absence_stays_no_claim_never_an_owed_retry(tmp_path, monkeypatch):
    """Coverage that reads but shows a hole is doubt, not a busy store: the Reply may stand — no receipt, nothing owed,
    no eternal retention of the mailbox for a history that will never prove absence — like the fixed read bound."""
    from ouroboros import dialogue_store
    from ouroboros.owner_mailbox import acknowledge_task_messages
    from ouroboros.owner_relay import owner_quote, owner_row_source, write_relay
    from ouroboros.tools.control_runtime import first_answer_recorded
    from supervisor import message_bus

    bridge, frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path)
    row = message_bus.log_chat("in", 1, 7, WORDS, source="web", client_message_id="cm-r", drive_root=tmp_path,
                               require_write=True)
    ref, quote = owner_row_source(row)[0], owner_quote(tmp_path, row)
    rid = f"work-reply:{ref['row_sha256']}"
    entry, fresh = write_relay(tmp_path, "t1", relay_id=rid, note="", quotes=[quote], chat_id=1, teller_task_id="",
                               canonical_root=tmp_path, work_reply=True)
    assert fresh and acknowledge_task_messages(tmp_path, "t1", [entry["msg_id"]], wake_id="w1")
    _receipt(tmp_path, bridge, "t1", "cm-r", ref)
    _end(tmp_path)  # no answer was saved; the history, though, cannot prove its absence
    did, address = f"relay-return:{rid}", str(quote["source"]["address"])
    real_coverage = dialogue_store.range_coverage

    def holes_not_busy(*args, **kwargs):
        if kwargs.get("upper") is None:  # the witness's whole-tail read; a paged history read stays real
            return {"imported": True, "gaps": ["skipped:1"]}
        return real_coverage(*args, **kwargs)

    monkeypatch.setattr(dialogue_store, "range_coverage", holes_not_busy)
    assert first_answer_recorded(tmp_path, did, 1, rid, address, retry_busy=True) is None  # a hole is doubt, not busy

    before = len(_acks(frames))
    assert _settle(tmp_path, bridge) == 0  # no claim: the receipt stays and nothing is owed for a later pass
    assert _replay(tmp_path, "cm-r")["status"] == "delivered" and not _acks(frames)[before:]


@pytest.mark.parametrize("where", ["main", "project"])
def test_words_answered_live_before_the_failure_stay_answered_and_a_newer_one_does_not(tmp_path, monkeypatch, where):
    """An ordinary follow-up joins, the turn answers it live (``send_user_message``), my human writes again, the turn
    reads that too, and the provider fails: the first stays as it was, the newer one says Not answered. A host notice,
    a progress row, a card and (from a Project) a Main notice that names no newer row are no answer to it."""
    from ouroboros.projects_registry import create_project

    bridge, frames = _bridge(tmp_path, monkeypatch)
    room = 1 if where == "main" else int(create_project(tmp_path, "blog", name="Blog")["chat_id"])
    _start(tmp_path, chat_id=room)
    ctx = _turn(tmp_path)
    if where == "project":
        ctx.task_metadata = {"chat_id": room}
        from ouroboros.projects_registry import bind_task_to_project
        bind_task_to_project(tmp_path, "t1", "blog", room, origin={"absent": "system"})
    first = _deliver(tmp_path, bridge, cmid="cm-2", chat_id=room)
    _drain(ctx, tmp_path, "cm-2", room)
    from ouroboros.chat_chain import format_address
    assert _answer(ctx, tmp_path, chat_id=room) == [format_address(first)]
    if where == "project":  # its Main notice lands in Main; it names only the rows it answered (none new here)
        assert _answer(ctx, tmp_path, "Asked about staging in the blog.", chat_id=1, system_type="main_notice") == []
    _deliver(tmp_path, bridge, cmid="cm-3", chat_id=room)
    _drain(ctx, tmp_path, "cm-3", room)
    _live(tmp_path, "Provider unavailable.", chat_id=room, role="system", system_type="task_failure_notice",
          narration=False)
    _live(tmp_path, "Working...", chat_id=room, is_progress=True, system_type="")
    from supervisor import message_bus

    message_bus.log_chat("out", room, 0, "Card", drive_root=tmp_path, task_id="t1", record_type="card",
                         require_write=True)
    _end(tmp_path)
    before = len(_acks(frames))

    assert _settle(tmp_path, bridge) == 1
    assert _replay(tmp_path, "cm-2", chat_id=room)["status"] == "delivered"
    newer = _replay(tmp_path, "cm-3", chat_id=room)
    assert (newer["status"], newer["cause"]) == ("unanswered", "Not answered: the turn ended before finishing")
    assert [ack["client_message_id"] for ack in _acks(frames)[before:]] == ["cm-3"]


def test_a_direct_reply_whose_answer_is_still_owed_in_the_outbox_says_nothing_yet(tmp_path, monkeypatch):
    """The Reply's ``relay-return`` send is registered and not yet delivered when the turn fails: it may still land,
    so the receipt stays; a local result or later prose is no proof either way."""
    from ouroboros.owner_mailbox import acknowledge_task_messages
    from ouroboros.owner_relay import owner_quote, owner_row_source, write_relay
    from supervisor import message_bus
    from supervisor.terminal_delivery import register_pending_delivery

    bridge, _frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path)
    row = message_bus.log_chat("in", 1, 7, WORDS, source="web", client_message_id="cm-r", drive_root=tmp_path,
                               require_write=True)
    ref, quote = owner_row_source(row)[0], owner_quote(tmp_path, row)
    rid = f"work-reply:{ref['row_sha256']}"
    entry, _fresh = write_relay(tmp_path, "t1", relay_id=rid, note="", quotes=[quote], chat_id=1, teller_task_id="",
                                canonical_root=tmp_path, work_reply=True)
    assert acknowledge_task_messages(tmp_path, "t1", [entry["msg_id"]], wake_id="w1")
    _receipt(tmp_path, bridge, "t1", "cm-r", ref)
    _live(tmp_path, "Generic live prose.")  # an ordinary send answers no Reply
    assert register_pending_delivery(tmp_path, {"type": "send_message", "delivery_id": f"relay-return:{rid}",
                                                "task_id": "t1", "chat_id": 1, "text": "Staging it is."})
    _end(tmp_path)

    assert _settle(tmp_path, bridge) == 0
    assert _replay(tmp_path, "cm-r")["status"] == "delivered"


def test_a_live_answer_covers_only_the_rows_the_turn_had_when_it_went_out(tmp_path, monkeypatch):
    """FIRST and SECOND are both stored (chat and mailbox) while a model request is in flight; the live reply covers
    only FIRST, which alone the turn had drained, though its row is stored after SECOND's. The model then reads
    SECOND and the provider fails: FIRST stays as it was, SECOND says Not answered."""
    from ouroboros import dialogue_store

    bridge, frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path)
    ctx = _turn(tmp_path)
    _deliver(tmp_path, bridge, cmid="cm-first")
    _drain(ctx, tmp_path, "cm-first")
    _deliver(tmp_path, bridge, cmid="cm-second", read=False)  # stored, not yet drained into the turn
    covered = _answer(ctx, tmp_path)
    assert ctx._owner_reply_revision == 1  # the in-run witness (``owner_reply_owed``) agrees with the stored fact
    second = dialogue_store.accepted_row(tmp_path, 1, "cm-second")
    [reply] = [row for row in dialogue_store.task_rows(tmp_path, ["t1"], stream="chat")
               if row.row.get("answers_owner_rows") is not None]
    assert reply.seq > second.seq and reply.row["answers_owner_rows"] == covered and len(covered) == 1
    from ouroboros.owner_mailbox import acknowledge_task_messages
    _drain(ctx, tmp_path, "cm-second")
    assert acknowledge_task_messages(tmp_path, "t1", ["cm-second:t1"], wake_id="w2")
    _end(tmp_path)
    before = len(_acks(frames))

    assert _settle(tmp_path, bridge) == 1
    assert _replay(tmp_path, "cm-first")["status"] == "delivered"
    assert (_replay(tmp_path, "cm-second")["status"], _replay(tmp_path, "cm-second")["cause"]) == (
        "unanswered", "Not answered: the turn ended before finishing")
    assert [ack["client_message_id"] for ack in _acks(frames)[before:]] == ["cm-second"]


def test_a_live_text_saved_without_the_fact_leaves_every_read_row_unknown_and_order_proves_nothing(tmp_path,
                                                                                                    monkeypatch):
    """An older text or one whose sender could not read the room is a possible answer, with or without a durable
    read ACK. No position stands in for the fact; the saved text stays ambiguous on subsequent checks, not owed."""
    bridge, _frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path)
    _live(tmp_path, "Before, without the fact.")
    _deliver(tmp_path, bridge, cmid="cm-2")
    _deliver(tmp_path, bridge, cmid="cm-3", read=False)
    _end(tmp_path)

    assert _settle(tmp_path, bridge) == 0  # neither the terminal record nor the missing ACK proves silence
    assert _replay(tmp_path, "cm-2")["status"] == "delivered"
    assert _replay(tmp_path, "cm-3")["status"] == "delivered"  # no cause on a row that stays open


def test_an_exact_answer_wins_over_a_read_ack_that_was_never_written(tmp_path, monkeypatch):
    """The turn drained the row and answered it live, but its read ACK was never written (custody still says
    unread): the saved answer naming the row's address is the witness, so the receipt stays as it was."""
    bridge, _frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path)
    ctx = _turn(tmp_path)
    _deliver(tmp_path, bridge, cmid="cm-2", read=False)
    _drain(ctx, tmp_path, "cm-2")
    assert len(_answer(ctx, tmp_path)) == 1
    _end(tmp_path)
    from ouroboros.task_results import load_task_result

    assert "cm-2" in json.dumps(load_task_result(tmp_path, "t1").get("unread_mailbox"))
    assert _settle(tmp_path, bridge) == 0
    assert _replay(tmp_path, "cm-2")["status"] == "delivered"


def test_a_deferred_copy_names_its_rows_and_a_row_still_waiting_for_its_save_is_a_witness(tmp_path, monkeypatch):
    """With no live queue the producer defers the text: its copy names the rows it answers exactly as a live one
    would. Shown but not yet saved (``dialogue_retry`` holds it after a busy store), it still answers its row."""
    import threading
    from collections import OrderedDict
    from ouroboros import dialogue_retry
    from ouroboros.tools.owner_delivery import deliver_owner_event

    monkeypatch.setattr(dialogue_retry, "_rows", OrderedDict())
    monkeypatch.setattr(dialogue_retry, "_bytes", 0)
    monkeypatch.setattr(dialogue_retry, "_requested", threading.Event())
    bridge, _frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path)
    ctx = _turn(tmp_path)
    first = _deliver(tmp_path, bridge, cmid="cm-2")
    _drain(ctx, tmp_path, "cm-2")
    assert deliver_owner_event(ctx, {"type": "send_message", "chat_id": 1, "text": "Staging it is.",
                                     "is_progress": False, "system_type": "proactive_message"}) == "deferred"
    from ouroboros.chat_chain import format_address
    [copy] = ctx.pending_events
    assert copy["progress_meta"]["answers_owner_rows"] == [format_address(first)]
    assert not getattr(ctx, "_owner_reply_revision", None)  # a deferred text discharges nothing in the run
    dialogue_retry.retain(tmp_path, "chat", {
        "direction": "out", "role": "assistant", "chat_id": 1, "task_id": "t1", "ts": "2026-12-11T00:00:01+00:00",
        "text": "Staging it is.", "system_type": "proactive_message",
        "answers_owner_rows": copy["progress_meta"]["answers_owner_rows"]})
    _end(tmp_path)

    assert _settle(tmp_path, bridge) == 0
    assert _replay(tmp_path, "cm-2")["status"] == "delivered"


def test_a_row_that_saves_while_the_store_is_read_is_still_a_witness(tmp_path, monkeypatch):
    """A stamped answer still only in the retry buffer can land in the store between this read's two sources; the
    buffer is sampled first (``dialogue_retry.drain`` saves a row before it leaves the buffer), so the row is a
    witness whichever side of the drain it falls on — never missed by both sources at once (``_live_answers``)."""
    import threading
    from collections import OrderedDict
    from ouroboros import dialogue_retry, dialogue_store
    from ouroboros.chat_chain import format_address

    monkeypatch.setattr(dialogue_retry, "_rows", OrderedDict())
    monkeypatch.setattr(dialogue_retry, "_bytes", 0)
    monkeypatch.setattr(dialogue_retry, "_requested", threading.Event())
    bridge, _frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path)
    ctx = _turn(tmp_path)
    first = _deliver(tmp_path, bridge, cmid="cm-2")
    _drain(ctx, tmp_path, "cm-2")
    dialogue_retry.retain(tmp_path, "chat", {
        "direction": "out", "role": "assistant", "chat_id": 1, "task_id": "t1", "ts": "2026-12-11T00:00:01+00:00",
        "text": "Staging it is.", "system_type": "proactive_message",
        "answers_owner_rows": [format_address(first)]})
    real = dialogue_store.task_rows

    def store_read_then_drain(root, ids, **kwargs):
        rows = real(root, ids, **kwargs)  # the store read: the buffer's row is not saved yet
        dialogue_retry.drain()            # the race: it lands only now, after the read, and leaves the buffer
        return rows

    monkeypatch.setattr(dialogue_store, "task_rows", store_read_then_drain)
    _end(tmp_path)

    assert _settle(tmp_path, bridge) == 0
    assert _replay(tmp_path, "cm-2")["status"] == "delivered"


def test_a_receipt_the_journal_declines_keeps_the_mailbox_and_the_next_settlement_writes_it(tmp_path, monkeypatch):
    """A declined write (lock timeout, disk) is not a newer act on the row: the settlement answers None, mailbox
    settlement keeps the mailbox, and the next call moves the receipt once."""
    from ouroboros import chat_annotations
    from ouroboros.owner_mailbox import _mailbox_path, cleanup_task_mailbox

    bridge, _frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path)
    _deliver(tmp_path, bridge)
    _end(tmp_path)
    real = chat_annotations.append_chat_annotation

    def declined(*args, **kwargs):
        return False if kwargs.get("status") == "unanswered" else real(*args, **kwargs)

    monkeypatch.setattr(chat_annotations, "append_chat_annotation", declined)
    assert _settle(tmp_path, bridge) is None
    assert cleanup_task_mailbox(tmp_path, "t1") is False and _mailbox_path(tmp_path, "t1").exists()
    assert _replay(tmp_path, "cm-2")["status"] == "delivered"
    monkeypatch.setattr(chat_annotations, "append_chat_annotation", real)
    assert cleanup_task_mailbox(tmp_path, "t1") is True
    assert _replay(tmp_path, "cm-2")["status"] == "unanswered"
    assert _settle(tmp_path, bridge) == 0


@pytest.mark.parametrize(("words_read", "lineage"), [
    (True, {}),  # a root's read row: the terminal capture keeps every row in owner_mailbox (ACKed ones included)
    (False, {"parent_task_id": "t-parent", "root_task_id": "t-parent"}),  # a child's unread row: owner_mailbox is
    # a root's terminal capture (``task_results``), so unread_mailbox is the row's only durable custody
])
def test_a_lost_first_receipt_is_written_from_the_keyed_acceptance_and_a_late_one_does_not_undo_it(
        tmp_path, monkeypatch, words_read, lineage):
    """The journal was busy when routing sent its live ack, so no receipt row was ever written: the mailbox's own
    keyed acceptance opens the row as unanswered once — an unread child's row, whose only durable custody is
    unread_mailbox, included — with the ending its own custody records; a late regular receipt for the same turn
    leaves it. A copy the custody holds under another id (carried, contextual) proves no direct acceptance and
    opens nothing."""
    bridge, frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path, **lineage)
    ref = _deliver(tmp_path, bridge, receipt=False, read=words_read)
    _end(tmp_path)
    if not words_read:
        from ouroboros.task_results import load_task_result

        result = load_task_result(tmp_path, "t1")
        assert not (result.get("owner_mailbox") or {}).get("rows")
        assert any(json.loads(line)["client_message_id"] == "cm-2" for line in result["unread_mailbox"]["rows"])
    assert _replay(tmp_path, "cm-2") == {}

    assert _settle(tmp_path, bridge) == 1
    settled = _replay(tmp_path, "cm-2")
    assert settled["status"] == "unanswered"
    assert settled["cause"] == ("Not answered: the turn ended before finishing" if words_read
                                else "Not answered: the turn ended before reading this message")
    assert _settle(tmp_path, bridge) == 0  # written once
    live = _acks(frames)[-1]
    assert live["status"] == "unanswered" and live["source_row_address"] == _replay(tmp_path, "cm-2")["source_row_address"]

    from ouroboros.chat_annotations import append_chat_annotation

    # Even if an earlier ingress read predated settlement, the append's own lock sees the terminal fact.
    assert not append_chat_annotation(tmp_path, "cm-2", source_chat_id=1,
                                      source_row_address=live["source_row_address"],
                                      action="mailbox_delivery", target="t1", status="delivered")
    _receipt(tmp_path, bridge, "t1", "cm-2", ref)  # the same send's late receipt
    assert _replay(tmp_path, "cm-2")["status"] == "unanswered"
    assert _acks(frames)[-1]["status"] == "unanswered"

    from ouroboros.owner_mailbox import write_owner_message

    _start(tmp_path, task="t2")
    assert write_owner_message(tmp_path, WORDS, "t2", msg_id="relay:carried:t2", client_message_id="cm-2",
                               origin_message_ref=ref)
    _end(tmp_path, task="t2")
    assert _settle(tmp_path, bridge, task="t2") == 0  # no keyed acceptance of its own: no claim, no row


def test_a_short_read_of_a_room_showing_a_main_row_joins_on_the_rows_own_address(tmp_path, monkeypatch):
    """``memory_read(rows=true)`` of any room keys the fact on the row's own address (its chat), so a Main row a
    Project shows wears it too."""
    from ouroboros import dialogue_store
    from ouroboros.owner_relay import owner_row_source
    from ouroboros.unanswered_owner_mail import unanswered_row_facts

    bridge, _frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path)
    _deliver(tmp_path, bridge)
    _end(tmp_path)
    assert _settle(tmp_path, bridge) == 1
    row = dialogue_store.accepted_row(tmp_path, 1, "cm-2").row
    texts = unanswered_row_facts(tmp_path, [(owner_row_source(row)[0], row, 0)], ["the words"])
    assert texts == ["the words\n  [Host fact: Turn t1. Not answered: the turn ended before finishing.]"]


@pytest.mark.parametrize(("ending", "cause"), [
    ({"status": "failed", "reason_code": "owner_requested_finalization", "terminal_origin": "host_notice"},
     "Not answered: the turn was stopped before finishing"),  # my human's Wrap up, without an answer of its own
    ({"status": "cancelled", "cancel_origin": {"source": "owner_restart"}},
     "Not answered: the turn ended before finishing"),  # the host's own Restart is no Stop of my human's
])
def test_who_ended_the_turn_is_the_wake_s_own_owner_ended(tmp_path, monkeypatch, ending, cause):
    bridge, _frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path)
    _deliver(tmp_path, bridge)
    _end(tmp_path, **ending)
    assert _settle(tmp_path, bridge) == 1
    assert _replay(tmp_path, "cm-2")["cause"] == cause


def test_a_direct_reply_is_not_answered_by_the_works_local_final(tmp_path, monkeypatch):
    """The work finished with its own final answer in its room, never returning to my human's Reply: the Reply says
    so; an ordinary row the same final covered keeps its receipt."""
    from ouroboros.owner_mailbox import acknowledge_task_messages
    from ouroboros.owner_relay import owner_quote, owner_row_source, write_relay
    from supervisor import message_bus

    bridge, _frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path)
    _deliver(tmp_path, bridge)
    row = message_bus.log_chat("in", 1, 7, WORDS, source="web", client_message_id="cm-r", drive_root=tmp_path,
                               require_write=True)
    ref, quote = owner_row_source(row)[0], owner_quote(tmp_path, row)
    entry, _fresh = write_relay(tmp_path, "t1", relay_id=f"work-reply:{ref['row_sha256']}", note="", quotes=[quote],
                                chat_id=1, teller_task_id="", canonical_root=tmp_path, work_reply=True)
    assert acknowledge_task_messages(tmp_path, "t1", [entry["msg_id"]], wake_id="w1")
    _receipt(tmp_path, bridge, "t1", "cm-r", ref)
    _end(tmp_path, status="completed")

    assert _settle(tmp_path, bridge) == 1
    assert _replay(tmp_path, "cm-2")["status"] == "delivered"
    assert _replay(tmp_path, "cm-r")["cause"] == "Not answered: the turn finished without replying to this message"


def test_late_mail_custody_settles_before_the_mailbox_goes_and_a_crash_repeats_it(tmp_path, monkeypatch):
    """Words routed after the turn's terminal capture join its custody only at mailbox settlement: their receipt moves
    there, before the unlink, so a crash between the two leaves the mailbox and the next settlement repeats nothing."""
    from ouroboros import task_custody
    from ouroboros.owner_mailbox import _mailbox_path, cleanup_task_mailbox

    bridge, frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path)
    _end(tmp_path)
    _deliver(tmp_path, bridge, read=False)  # after the turn's capture: not in its record yet
    assert _settle(tmp_path, bridge) == 0

    class Crash(BaseException):
        pass

    def crash(*_a, **_k):
        raise Crash

    real = task_custody.settle_quiz_mailbox_receipts
    monkeypatch.setattr(task_custody, "settle_quiz_mailbox_receipts", crash)
    with pytest.raises(Crash):
        cleanup_task_mailbox(tmp_path, "t1")
    assert _mailbox_path(tmp_path, "t1").exists()
    replay = _replay(tmp_path, "cm-2")
    assert (replay["status"], replay["cause"]) == ("unanswered", "Not answered: the turn ended before reading this message")
    monkeypatch.setattr(task_custody, "settle_quiz_mailbox_receipts", real)
    assert cleanup_task_mailbox(tmp_path, "t1") is True
    assert _replay(tmp_path, "cm-2")["status"] == "unanswered"


def test_task_done_and_mailbox_settlement_carry_the_settlement(tmp_path, monkeypatch):
    """The real seams: the supervisor's task_done finish (with the live bus), after it released the turn from RUNNING
    (the ingress settles a late receipt only for a turn no longer there), and the mailbox cleanup (no bus)."""
    from supervisor import events_task_done
    from supervisor.events_task_done import _finish_task_done_dispatch
    from ouroboros.task_results import load_task_result

    bridge, frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path)
    _deliver(tmp_path, bridge)
    _end(tmp_path)
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, bridge=bridge, RUNNING={"t1": {}}, WORKERS={},
                          send_with_budget=lambda *_a, **_k: None)
    before, still_running = len(_acks(frames)), []
    settle = events_task_done.settle_unanswered

    def observed(root, task_id, **kwargs):
        still_running.append(task_id in ctx.RUNNING)
        return settle(root, task_id, **kwargs)

    class Reached(BaseException):  # the mailbox cleanup after it needs a whole supervisor: the seam is reached
        pass

    def stop(*_args, **_kwargs):
        raise Reached

    from supervisor import events, terminal_delivery

    monkeypatch.setattr(events_task_done, "settle_unanswered", observed)
    monkeypatch.setattr(terminal_delivery, "cleanup_settled_owner_mailbox", stop)
    monkeypatch.setattr(events, "_maybe_notify_provider_death", lambda *_a, **_k: None)
    ctx.persist_queue_snapshot = lambda **_k: None
    with pytest.raises(Reached):
        _finish_task_done_dispatch({"task_id": "t1"}, ctx, task_id="t1", worker_id=0, task={},
                                   final_task_result=load_task_result(tmp_path, "t1"), task_done_event={})
    assert still_running == [False]
    assert _replay(tmp_path, "cm-2")["status"] == "unanswered"
    assert [ack["cause"] for ack in _acks(frames)[before:] if ack.get("status") == "unanswered"]

    # A worker that died before storing any result: task_done stores the fallback (capturing its mail), then settles
    # with the live bus, so the words still say so live.
    _deliver(tmp_path, bridge, task="t4", cmid="cm-4")
    ctx.RUNNING["t4"] = {}
    before = len(_acks(frames))
    with pytest.raises(Reached):
        _finish_task_done_dispatch({"task_id": "t4"}, ctx, task_id="t4", worker_id=0, task={},
                                   final_task_result={}, task_done_event={})
    assert load_task_result(tmp_path, "t4")["reason_code"] == "missing_task_result"
    assert _replay(tmp_path, "cm-4")["status"] == "unanswered"
    assert [ack["client_message_id"] for ack in _acks(frames)[before:]] == ["cm-4"]
    monkeypatch.setattr(events_task_done, "settle_unanswered", settle)

    # A second turn whose mailbox is settled later (sweep, drive settlement): no bus, the row still moves.
    from ouroboros.owner_mailbox import cleanup_task_mailbox

    _start(tmp_path, "t2")
    _deliver(tmp_path, bridge, task="t2", cmid="cm-3")
    _end(tmp_path, "t2")
    assert cleanup_task_mailbox(tmp_path, "t2") is True
    assert _replay(tmp_path, "cm-3")["status"] == "unanswered"


def test_the_cleanup_ingress_carries_exactly_one_live_receipt_when_new_custody_only_lands_there(tmp_path, monkeypatch):
    """Words routed after the turn's terminal capture join its custody only at mailbox settlement: the real cleanup
    ingress (``terminal_delivery.cleanup_settled_owner_mailbox``, the task-done finish's own call) reuses its caller's
    live bus, so the receipt that first moves there is carried to every surface exactly once; a repeat over the
    unlinked mailbox repeats nothing. The boot and off-loop sweeps' busless call stays durable-only."""
    from ouroboros.owner_mailbox import _mailbox_path, cleanup_task_mailbox
    from supervisor.terminal_delivery import cleanup_settled_owner_mailbox

    bridge, frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path)
    _end(tmp_path)
    _deliver(tmp_path, bridge, read=False)  # after the capture: joins its custody only at the settlement
    assert _settle(tmp_path, bridge) == 0  # the task_done settle found nothing to move

    before = len(_acks(frames))
    cleanup_settled_owner_mailbox(tmp_path, "t1", {"drive_root": str(tmp_path)}, bridge=bridge)
    moved = [ack for ack in _acks(frames)[before:] if ack.get("status") == "unanswered"]
    assert [ack["client_message_id"] for ack in moved] == ["cm-2"]
    assert _replay(tmp_path, "cm-2")["status"] == "unanswered"
    assert not _mailbox_path(tmp_path, "t1").exists()

    cleanup_task_mailbox(tmp_path, "t1", bridge=bridge)  # the mailbox is gone: a repeat moves and carries nothing
    assert [ack["client_message_id"] for ack in _acks(frames)[before:] if ack.get("status") == "unanswered"] == ["cm-2"]


def test_legacy_completed_work_without_the_origin_field_is_never_claimed_ended(tmp_path, monkeypatch):
    """``terminal_origin`` absent is a valid legacy state (``task_finalization``): completed work that predates the
    field — an adopted finalization-incomplete answer included — is never claimed "ended before finishing" for a
    read row on the field's absence alone; a tracked unread row and a typed failure still are."""
    from ouroboros.task_results import write_task_result

    bridge, _frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path, "t1")
    _deliver(tmp_path, bridge, task="t1")  # read during the turn
    write_task_result(tmp_path, "t1", "completed", chat_id=1, result="ended")  # legacy: no terminal_origin
    assert _settle(tmp_path, bridge, task="t1") == 0
    assert _replay(tmp_path, "cm-2")["status"] == "delivered"

    _start(tmp_path, "t2")
    _deliver(tmp_path, bridge, task="t2", cmid="cm-u", read=False)  # the custody holds it unread
    write_task_result(tmp_path, "t2", "completed", chat_id=1, result="ended")
    assert _settle(tmp_path, bridge, task="t2") == 1
    assert _replay(tmp_path, "cm-u")["cause"] == "Not answered: the turn ended before reading this message"

    _start(tmp_path, "t3")
    _deliver(tmp_path, bridge, task="t3", cmid="cm-f")
    write_task_result(tmp_path, "t3", "failed", chat_id=1, result="ended", reason_code="provider_unavailable")
    assert _settle(tmp_path, bridge, task="t3") == 1  # a typed failure ends the turn whatever the field says
    assert _replay(tmp_path, "cm-f")["cause"] == "Not answered: the turn ended before finishing"


def test_a_main_notice_answers_a_project_follow_up_by_its_exact_row_address(tmp_path, monkeypatch):
    """A Project follow-up answered by ``send_user_message(destination="main")``: the row is a ``main_notice``
    physically in Main and shown by the Project too (``control_runtime``), stamped with the follow-up's exact
    Project row address (``answers_owner_rows``). The settlement reads the stamp wherever the row stands, so those
    words are not labelled Not answered; an unstamped Main notice after newer words still answers nothing (the
    parametrized live test's Project arm)."""
    import queue
    from ouroboros.chat_chain import format_address
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.tools.owner_delivery import deliver_owner_event
    from supervisor import message_bus

    bridge, _frames = _bridge(tmp_path, monkeypatch)
    room = int(create_project(tmp_path, "blog", name="Blog")["chat_id"])
    _start(tmp_path, chat_id=room)
    ctx = _turn(tmp_path)
    ctx.task_metadata = {"chat_id": room}
    bind_task_to_project(tmp_path, "t1", "blog", room, origin={"absent": "system"})
    follow = _deliver(tmp_path, bridge, cmid="cm-p", chat_id=room)
    _drain(ctx, tmp_path, "cm-p", room)

    ctx.event_queue = queue.Queue()
    assert deliver_owner_event(ctx, {"type": "send_message", "chat_id": room, "text": "Staging it is.",
                                     "format": "markdown", "is_progress": False, "system_type": "main_notice"}) == "live"
    live = ctx.event_queue.get_nowait()
    assert live["progress_meta"]["answers_owner_rows"] == [format_address(follow)]  # its exact Project row
    message_bus.send_with_budget(1, live["text"], task_id="t1", require_write=True, system_type="main_notice",
                                 progress_meta=live["progress_meta"], narration=True)  # destination="main": in Main
    _end(tmp_path)

    assert _settle(tmp_path, bridge) == 0  # the stamped Main notice answered it: no false Not answered
    assert _replay(tmp_path, "cm-p", chat_id=room)["status"] == "delivered"


def test_the_next_view_adds_one_fact_beside_the_words_never_the_words_again(tmp_path):
    from ouroboros.unanswered_owner_mail import annotate_unanswered_words
    from ouroboros.chat_annotations import append_chat_annotation

    line = f"[10:01] Anton: {WORDS}"
    items = [{"owner_side": True, "ref": "chat 1 / cm-2", "address": "row:1@a#1", "line": line},
             {"owner_side": True, "ref": "chat 1 / cm-4", "address": "row:1@b#2", "line": "other"},
             {"owner_side": True, "ref": "chat 1 / cm-2", "address": "row:1@a#1", "line": "copy", "again": "row:1@a#1"}]
    append_chat_annotation(tmp_path, "cm-2", source_chat_id=1, source_row_address="row:1@a#1",
                           action="mailbox_delivery", target="t1", status="unanswered", reason="turn_ended_before_finishing",
                           cause="Not answered: the turn ended before finishing")
    append_chat_annotation(tmp_path, "cm-4", source_chat_id=1, source_row_address="row:1@b#2",
                           action="mailbox_delivery", target="t1", status="delivered")
    annotate_unanswered_words(tmp_path, items)
    assert items[0]["line"] == line + "\n  [Host fact: Turn t1. Not answered: the turn ended before finishing.]"
    assert items[1]["line"] == "other" and items[2]["line"] == "copy"


def test_a_short_read_of_the_rows_and_the_works_words_keep_the_settled_row(tmp_path, monkeypatch):
    """``memory_read(rows=true)`` shows the same fact beside the row it reads; the work's own words section still
    carries the row its receipt delivered (``owner_words`` annotation carrier), now unanswered."""
    from ouroboros import owner_words
    from ouroboros.tools.chronicle import _read_rows

    bridge, _frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path)
    _deliver(tmp_path, bridge)
    from ouroboros.owner_mailbox import write_owner_message

    write_owner_message(tmp_path, WORDS, "t1", msg_id="relay:carried:t1", client_message_id="cm-5",
                        origin_message_ref=_said(tmp_path, "cm-5"))  # carried under another id: no keyed acceptance, no receipt: no fact
    _end(tmp_path)
    assert _settle(tmp_path, bridge) == 1

    page = _read_rows(tmp_path, "1", {}, 0, 20000)
    fact = "[Host fact: Turn t1. Not answered: the turn ended before finishing.]"
    assert page.count(fact) == 1 and page.count(WORDS) == 2
    assert page.index(WORDS) < page.index(fact)
    carried = owner_words._annotation_carrier(tmp_path, "t1", {}, None)
    assert [row.get("source") for row in carried] == ["mailbox_delivery"]


def test_a_main_turn_and_its_wake_see_the_fact_under_main_and_project_words_once(tmp_path, monkeypatch):
    """The view an ordinary Main turn (and so a consciousness wake, an ordinary Main turn nobody typed) starts from:
    Main's own words in ``## This room`` and a Project room's in ``## Other conversations``, each whole once with one
    fact beside it; the next Project turn reads its room's words with the same fact."""
    from ouroboros import memory_view as mv
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.projects_registry import bind_task_to_project, create_project

    bridge, _frames = _bridge(tmp_path, monkeypatch)
    project = create_project(tmp_path, "blog", name="Blog")
    room = int(project["chat_id"])
    _start(tmp_path, "t1")
    _deliver(tmp_path, bridge, task="t1", cmid="cm-main")
    bind_task_to_project(tmp_path, "p1", "blog", room, origin={"absent": "system"})
    _start(tmp_path, "p1", chat_id=room)
    _deliver(tmp_path, bridge, task="p1", cmid="cm-project", chat_id=room)
    _end(tmp_path, "t1")
    _end(tmp_path, "p1", status="cancelled", cancel_origin={"source": "http_single"})
    assert _settle(tmp_path, bridge, task="t1") == 1 and _settle(tmp_path, bridge, task="p1") == 1
    assert ChronicleStore(tmp_path).ensure_activated()["kind"] == "activation"

    def view(task):
        return mv.render_room(mv.capture_memory_view(tmp_path, task, mv.view_spec_for_task(task, tmp_path)))

    main = view({"id": "turn0002", "type": "task", "chat_id": 1, "_is_direct_chat": True})
    main_fact = "[Host fact: Turn t1. Not answered: the turn ended before finishing.]"
    project_fact = "[Host fact: Turn p1. Not answered: the turn was stopped before finishing.]"
    assert main.count(WORDS) == 2 and main.count(main_fact) == 1 and main.count(project_fact) == 1
    this_room, other = main.split("## Other conversations", 1)
    assert main_fact in this_room and project_fact in other
    assert this_room.index(WORDS) < this_room.index(main_fact)

    in_project = view({"id": "turn0003", "type": "task", "chat_id": room, "_is_direct_chat": True})
    assert in_project.count(project_fact) == 1

    from ouroboros.consciousness_authority import CONSCIOUSNESS_CATEGORY

    wake_task = {"id": "wake0001", "type": "task", "chat_id": 1, "metadata": {"usage_category": CONSCIOUSNESS_CATEGORY}}
    assert mv.view_role(wake_task) == "consciousness"
    wake = view(wake_task)
    assert wake.count(main_fact) == 1 and wake.count(project_fact) == 1 and wake.count(WORDS) == 2


def _live_bus(monkeypatch, bus=None, *, liveness=False, initialized=True, missing="not_attached"):
    """The supervisor as the settle's two probes read it (``_answers_may_still_be_queued``): a serving one
    (``initialized`` with a real ``ObservedEventQueue`` and the producer's liveness verdict — ``False`` proven past,
    ``None``/``True`` not), a busless one (``bus=None``: ``missing='not_attached'`` no bus was ever attached in this
    process — nothing was ever queued here; ``missing='lost'`` a bus that served this generation and is gone) and a
    context without a supervisor at all (``initialized=False``: boot, a standalone process). The real queue is used
    so the delivery membership's own counting — put, batch ``drain`` out of the lanes, the consumer's per-event
    release — is what the tests observe; never a stubbed depth."""
    from supervisor import queue as supervisor_queue, workers

    monkeypatch.setattr(supervisor_queue, "INITIALIZED", initialized)
    monkeypatch.setattr(supervisor_queue, "task_settlement_liveness", lambda _task: liveness)
    if bus is None:
        if missing == "lost":
            def gone(**_k):
                raise workers.EventBusLost(1)
        else:
            def gone(**_k):
                raise RuntimeError("supervisor event bus is not attached")

        monkeypatch.setattr(workers, "get_event_q", gone)
    else:
        monkeypatch.setattr(workers, "get_event_q", lambda **_k: bus)
    return bus


def test_an_off_lane_settlement_waits_for_an_accepted_answer_still_queued(tmp_path, monkeypatch):
    """The #5099 race, case 1: the turn's terminal result is stored while its accepted ``send_message`` answer is still
    on the bus for the supervisor's single consumer. The delivery membership's derived task key is counted from the
    put until the consumer's per-event receipt — so a batch ``drain`` already took out of the lanes but has not
    dispatched still counts (no depth would prove it) — and a settlement off that consumer moves no receipt and stays
    owed, the mailbox keeping it; once the consumer's handler wrote the row and released the send, no receipt was ever
    owed."""
    from ouroboros.owner_mailbox import _mailbox_path, cleanup_task_mailbox
    from ouroboros.tools.owner_delivery import deliver_owner_event
    from supervisor.event_observation import ObservedEventQueue

    bridge, _frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path)
    ctx = _turn(tmp_path)
    _deliver(tmp_path, bridge)
    _drain(ctx, tmp_path, "cm-2")
    bus = _live_bus(monkeypatch, ObservedEventQueue())  # a serving supervisor, the producer proven past
    ctx.event_queue = bus
    assert deliver_owner_event(ctx, {"type": "send_message", "chat_id": 1, "text": "Staging it is.",
                                     "format": "markdown", "is_progress": False,
                                     "system_type": "proactive_message"}) == "live"
    _end(tmp_path)  # the terminal result is stored while the answer still rides the bus

    assert _settle(tmp_path, bridge) is None  # queued: the receipt stays owed, the mailbox keeps it
    assert _replay(tmp_path, "cm-2")["status"] == "delivered"
    assert not cleanup_task_mailbox(tmp_path, "t1") and _mailbox_path(tmp_path, "t1").exists()

    (envelope,) = bus.drain(1)  # the consumer's batch took the send out of the lanes...
    assert _settle(tmp_path, bridge) is None  # ...but its dispatch has not released it: still owed, still not written

    evt = envelope[0]
    from supervisor import message_bus

    message_bus.send_with_budget(evt["chat_id"], evt["text"], task_id=evt["task_id"], require_write=True,
                                 system_type="proactive_message", progress_meta=evt["progress_meta"], narration=True)
    bus.release_answers_delivery(evt["task_id"])  # the consumer's per-event receipt, after the handler
    assert _settle(tmp_path, bridge) == 0  # the saved answer names the row: no receipt was ever owed
    assert _replay(tmp_path, "cm-2")["status"] == "delivered"
    assert cleanup_task_mailbox(tmp_path, "t1") is True  # nothing owed: the mailbox may go


def test_a_genuinely_unanswered_turn_settles_off_lane_once_its_own_answers_are_past(tmp_path, monkeypatch):
    """Case 2: a genuinely failed turn still gets its receipt without waiting for a restart — at ``task_done`` (the
    lane's own settlement, whose FIFO order past the turn's answers is its proof, whatever the probes say) and, off the
    consumer, once its own answers are past: the producer proven gone, and no answer-bearing send of ITS task still
    outstanding (another task's outstanding send never defers it). A producer not proven past holds the settlement —
    its own buffer may still save an answer — and so does a busless generation (nothing it held can still be saved).
    A context with no supervisor at all never writes: it does not serve the queue, so another process's buffer may
    still hold an answer; the receipt stays owed for the server's own pass."""
    import os

    from supervisor.event_observation import ObservedEventQueue

    bridge, _frames = _bridge(tmp_path, monkeypatch)
    bus = ObservedEventQueue()

    _start(tmp_path)
    _deliver(tmp_path, bridge)
    _end(tmp_path)
    _live_bus(monkeypatch, bus, liveness=None)  # the producer is not proven past
    assert _settle(tmp_path, bridge) is None  # its own buffer may still save an answer: owed, not written
    from ouroboros.owner_mailbox import cleanup_task_mailbox
    from supervisor import queue as supervisor_queue

    probed = []
    monkeypatch.setattr(supervisor_queue, "task_settlement_liveness", probed.append)
    assert not cleanup_task_mailbox(tmp_path, "t1")
    assert probed == ["t1"]  # None is an observed unknown, not an invitation to read Q again under the mail lock
    _live_bus(monkeypatch, bus, liveness=False)  # the producer proven past, nothing of its own outstanding
    assert _settle(tmp_path, bridge) == 1  # the off-lane pass writes: no restart, no quieter route needed
    assert _replay(tmp_path, "cm-2")["cause"] == "Not answered: the turn ended before finishing"
    _live_bus(monkeypatch, bus, liveness=True)
    _start(tmp_path, "t2")
    _deliver(tmp_path, bridge, task="t2", cmid="cm-3")
    _end(tmp_path, "t2")
    assert _settle(tmp_path, bridge, task="t2", lane=True) == 1  # task_done's own order is the proof, live or not

    _start(tmp_path, "t3")
    _deliver(tmp_path, bridge, task="t3", cmid="cm-4")
    _end(tmp_path, "t3")
    _live_bus(monkeypatch, bus, liveness=False)
    bus.put_nowait({"type": "send_message", "chat_id": 1, "task_id": "t9", "text": "Elsewhere.",
                    "progress_meta": {"answers_owner_rows": ["row / 1 / elsewhere"]}})  # another work's answer
    assert _settle(tmp_path, bridge, task="t3") == 1  # scoped: another task's outstanding send never defers this one

    _start(tmp_path, "t4")
    _deliver(tmp_path, bridge, task="t4", cmid="cm-5")
    _end(tmp_path, "t4")
    _live_bus(monkeypatch, None, missing="lost")  # a bus that served this generation and is gone
    assert _settle(tmp_path, bridge, task="t4") is None  # unknown, never quiet: the next pass repeats it
    _live_bus(monkeypatch, None)  # no bus was ever attached in this process
    assert _settle(tmp_path, bridge, task="t4") == 1  # nothing was ever queued here: quiet

    _start(tmp_path, "t5")
    _deliver(tmp_path, bridge, task="t5", cmid="cm-6")
    _end(tmp_path, "t5")
    _live_bus(monkeypatch, None, initialized=False)  # boot, a standalone process
    from ouroboros.owner_mailbox import _mailbox_path

    assert _settle(tmp_path, bridge, task="t5") is None  # not the queue's serving process: owed, never an absence
    assert _replay(tmp_path, "cm-6")["status"] == "delivered"
    assert not cleanup_task_mailbox(tmp_path, "t5") and _mailbox_path(tmp_path, "t5").exists()
    _live_bus(monkeypatch, None)  # initialized here, but owned by another pid: a child forked with a copy of the maps
    monkeypatch.setattr(supervisor_queue, "OWNER_PID", os.getpid() + 1)
    assert _settle(tmp_path, bridge, task="t5") is None
    assert _replay(tmp_path, "cm-6")["status"] == "delivered"
    monkeypatch.setattr(supervisor_queue, "OWNER_PID", os.getpid())  # the server's own sweep repeats it and writes
    assert cleanup_task_mailbox(tmp_path, "t5") is True
    assert _replay(tmp_path, "cm-6")["cause"] == "Not answered: the turn ended before finishing"


def test_the_lane_waits_for_the_answer_it_put_back_for_a_busy_room(tmp_path, monkeypatch):
    """A busy room's ``send_message`` goes back on the bus by the handler itself (``events_chat_delivery``, after
    ``StoreBusy``, without a ``delivery_id``) while the turn's ``task_done`` — taken in the same batch — reaches its
    lane settlement first. The lane is the consumer, past the producer, but the requeued answer is still outstanding on
    the bus's own membership: the receipt stays owed there, the retry saves the answer naming the row, and no
    negative receipt is ever written or shown."""
    from ouroboros.chat_chain import format_address
    from ouroboros.tools.owner_delivery import deliver_owner_event
    from supervisor import message_bus
    from supervisor.event_observation import ObservedEventQueue

    bridge, frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path)
    ref = _deliver(tmp_path, bridge)
    ctx = _turn(tmp_path)
    _drain(ctx, tmp_path, "cm-2")
    bus = _live_bus(monkeypatch, ObservedEventQueue())
    ctx.event_queue = bus
    assert deliver_owner_event(ctx, {"type": "send_message", "chat_id": 1, "text": "Staging it is.",
                                     "format": "markdown", "is_progress": False,
                                     "system_type": "proactive_message"}) == "live"
    (envelope,) = bus.drain(1)  # the consumer's batch: the answer ahead of the turn's task_done
    evt = envelope[0]
    assert evt["progress_meta"]["answers_owner_rows"] == [format_address(ref)]
    _end(tmp_path)  # the terminal row is stored before the consumer reaches task_done
    bus.put_nowait({**evt, "_room_retries": 1})  # the handler's own requeue; nothing of the answer was written yet
    bus.release_answers_delivery(evt["task_id"])  # the failed dispatch's per-event receipt
    assert _settle(tmp_path, bridge, lane=True) is None  # task_done's settlement: the requeued answer is outstanding
    assert _replay(tmp_path, "cm-2")["status"] == "delivered"

    (retry,) = bus.drain(1)  # a later pass takes the retry
    message_bus.send_with_budget(retry[0]["chat_id"], retry[0]["text"], task_id=evt["task_id"], require_write=True,
                                 system_type="proactive_message", progress_meta=retry[0]["progress_meta"], narration=True)
    bus.release_answers_delivery(evt["task_id"])  # its handler returned
    assert _settle(tmp_path, bridge, lane=True) == 0  # the saved answer names the row: nothing was ever owed
    assert _replay(tmp_path, "cm-2")["status"] == "delivered"
    assert not [ack for ack in _acks(frames) if ack.get("status") == "unanswered"]


@pytest.mark.parametrize("restart", [False, True], ids=["behind-progress", "taken-restart-tail"])
def test_registered_relay_return_transfers_ordinary_answer_coverage(tmp_path, monkeypatch, restart):
    import threading
    from collections import OrderedDict, deque

    from ouroboros import dialogue_retry
    from ouroboros.chat_chain import format_address
    from ouroboros.server_event_consumers import release_delivery
    from ouroboros.tools.owner_delivery import deliver_owner_event
    from supervisor import events_chat_delivery, message_bus, progress_delivery, terminal_delivery
    from supervisor.event_observation import ObservedEventQueue
    from tests._dialogue import chat_rows

    # drain() serves every root. Neither inherit another test's backlog nor leave our Restart tail for it.
    monkeypatch.setattr(dialogue_retry, "_rows", OrderedDict())
    monkeypatch.setattr(dialogue_retry, "_bytes", 0)
    monkeypatch.setattr(dialogue_retry, "_requested", threading.Event())
    # Both variants use the same relay id. They cannot share a process's send receipts.
    monkeypatch.setattr(events_chat_delivery, "_DELIVERED_MESSAGE_IDS", deque(maxlen=256))
    bridge, frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path)
    first = _deliver(tmp_path, bridge)
    ctx = _turn(tmp_path)
    _drain(ctx, tmp_path, "cm-2")
    bus = _live_bus(monkeypatch, ObservedEventQueue())
    ctx.event_queue = bus
    did = "relay-return:held-reply"
    event = {"type": "send_message", "chat_id": 1, "task_id": "t1", "text": "Staging it is.",
             "system_type": "relay_reply", "delivery_id": did, "format": "markdown"}
    assert terminal_delivery.register_pending_delivery(tmp_path, event)  # tool's original, before _answering stamps it
    assert deliver_owner_event(ctx, event) == "live"
    (envelope,) = bus.drain(1)
    live = envelope[0]
    assert live["progress_meta"]["answers_owner_rows"] == [format_address(first)]
    assert dialogue_retry.retain_progress(tmp_path, {"chat_id": 1, "task_id": "t1", "text": "earlier step",
                                                    "ts": "2026-01-01T00:00:00Z", "is_progress": True}, lineage=("t1",))
    host = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={}, EVENT_Q=bus,
                           send_with_budget=message_bus.send_with_budget, append_jsonl=lambda *_a, **_kw: None)
    if restart:
        import time

        from ouroboros import owned_shutdown, server_control, server_maintenance

        latch = threading.Lock()
        monkeypatch.setattr(server_maintenance, "host_duty", lambda _: SimpleNamespace(latch=latch))
        monkeypatch.setattr(server_control, "panic_termination_requested", lambda: False)
        monkeypatch.setattr(owned_shutdown, "stop_deadline", lambda: None)
        before, = terminal_delivery.pending_deliveries(tmp_path)
        missing = {**live, "delivery_id": "relay-return:no-such-debt"}
        server_control.finish_supervisor_progress(tmp_path, None, deadline=time.monotonic() + 2,
                                                  taken_tail=(live, missing))
        saved, = terminal_delivery.pending_deliveries(tmp_path)
        assert saved == {**before, "progress_meta": {**(before.get("progress_meta") or {}),
                                                      "answers_owner_rows": [format_address(first)]}}
        assert not [row for row in chat_rows(tmp_path) if row.get("delivery_id") == did]
        assert events_chat_delivery.unsaved_deferred_delivery_count(tmp_path) == 0
    else:
        assert not events_chat_delivery._handle_send_message(live, host)
    release_delivery(bus, live)
    assert not bus.answers_delivery_outstanding("t1")
    assert progress_delivery.awaiting_owner_answer(tmp_path, "t1") is not restart
    if restart:
        host.EVENT_Q = bus = _live_bus(monkeypatch, ObservedEventQueue())  # the successor's own bus
    _deliver(tmp_path, bridge, cmid="cm-3")  # a different, later correction was never covered by this answer
    _end(tmp_path)
    assert _settle(tmp_path, bridge, lane=True) is None and _replay(tmp_path, "cm-2")["status"] == "delivered"
    if not restart:
        assert terminal_delivery.replay_pending_deliveries(tmp_path, event_queue=bus) == []
    owed, = terminal_delivery.pending_deliveries(tmp_path)
    assert owed["progress_meta"]["answers_owner_rows"] == [format_address(first)]
    assert not [row for row in chat_rows(tmp_path) if row.get("delivery_id") == did]
    if restart:
        monkeypatch.setattr(terminal_delivery, "_REPLAY_MIN_AGE_SEC", 0.0)
    else:
        assert dialogue_retry.drain() == 1
    assert terminal_delivery.replay_pending_deliveries(tmp_path, event_queue=bus) == [did]
    if restart:  # the serving generation resumes the persisted, ordinary delivery via its bus
        assert bus.delivery_outstanding(did) and bus.answers_delivery_outstanding("t1")
        assert not terminal_delivery.already_delivered(tmp_path, did)
        (replayed,) = bus.drain(1)
        assert events_chat_delivery._handle_send_message(replayed[0], host)
        release_delivery(bus, replayed[0])
    assert terminal_delivery.already_delivered(tmp_path, did)
    assert terminal_delivery.replay_pending_deliveries(tmp_path, event_queue=bus) == []
    assert not bus.delivery_outstanding(did)
    row, = [row for row in chat_rows(tmp_path) if row.get("delivery_id") == did]
    assert row["answers_owner_rows"] == [format_address(first)]
    assert _settle(tmp_path, bridge, lane=True) == (0 if restart else 1)
    assert _replay(tmp_path, "cm-2")["status"] == "delivered"
    assert _replay(tmp_path, "cm-3")["status"] == "unanswered"
    assert len([ack for ack in _acks(frames) if ack.get("status") == "unanswered"]) == 1


@pytest.mark.parametrize("answers_after_recovery", [False, True], ids=["unknown-only", "known-next-send"])
def test_a_text_whose_sender_could_not_read_the_room_never_reads_as_no_answer(
        tmp_path, monkeypatch, answers_after_recovery):
    """The sender's room lookup fails once with ``StoreBusy``: the text goes out with ``answers_owner_rows`` ``None``
    (unknown), not an authoritative ``[]``, and moves no revision — the owed check still reads a number; the receiver
    reads the room and saves it unstamped. The queued copy holds the settlement like a named one, and once saved the
    row is unknown — no receipt either way — never unanswered. The turn's next live send, its registry read recovered,
    stamps the exact row it answers and discharges it with a numeric revision."""
    from ouroboros.chat_chain import format_address
    from ouroboros.loop_messages import owner_reply_owed
    from ouroboros.store import StoreBusy
    from ouroboros.tools import owner_delivery
    from ouroboros.tools.owner_delivery import deliver_owner_event
    from supervisor import message_bus
    from supervisor.event_observation import ObservedEventQueue

    bridge, frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path)
    ref = _deliver(tmp_path, bridge)
    ctx = _turn(tmp_path)
    _drain(ctx, tmp_path, "cm-2")
    bus = _live_bus(monkeypatch, ObservedEventQueue())
    ctx.event_queue = bus
    real = owner_delivery._resolved_room

    def busy(*_args, **_kwargs):
        raise StoreBusy("the room is busy now", reason="contention")

    monkeypatch.setattr(owner_delivery, "_resolved_room", busy)
    assert deliver_owner_event(ctx, {"type": "send_message", "chat_id": 1, "text": "Staging it is.",
                                     "format": "markdown", "is_progress": False,
                                     "system_type": "proactive_message"}) == "live"
    (envelope,) = bus.drain(1)
    evt = envelope[0]
    assert evt["progress_meta"]["answers_owner_rows"] is None
    assert bus.answers_delivery_outstanding("t1")  # a copy that may answer any row is counted until it is consumed
    assert not getattr(ctx, "_owner_reply_revision", None)  # the unread sentinel stays on the event, never the revision
    assert owner_reply_owed(ctx) is True  # an unknown send discharges no row, and the owed check reads a number

    monkeypatch.setattr(owner_delivery, "_resolved_room", real)  # the sender's registry read recovers
    if answers_after_recovery:
        assert _answer(ctx, tmp_path, text="The staging version is ready.") == [format_address(ref)]
        assert ctx._owner_reply_revision == 1
        assert owner_reply_owed(ctx) is False
    _end(tmp_path)  # the turn then ends without a final; its unknown copy still rides the bus
    assert _settle(tmp_path, bridge) is None  # its answer may still land: owed, not a negative receipt
    assert _replay(tmp_path, "cm-2")["status"] == "delivered"

    message_bus.send_with_budget(evt["chat_id"], evt["text"], task_id=evt["task_id"], require_write=True,
                                 system_type="proactive_message", progress_meta=evt["progress_meta"], narration=True)
    bus.release_answers_delivery(evt["task_id"])  # the receiver's own room read succeeded: the copy lands unstamped
    assert _settle(tmp_path, bridge) == 0  # even without the recovered send, the unstamped copy decides nothing
    assert _replay(tmp_path, "cm-2")["status"] == "delivered"
    assert not [ack for ack in _acks(frames) if ack.get("status") == "unanswered"]


def test_an_unreadable_witness_keeps_the_mailbox_until_the_store_answers(tmp_path, monkeypatch):
    """The sweep's settlement meets ``StoreBusy`` reading the turn's answers once: unknown, so the mailbox stays owed
    (a settled 0 would unlink it and lose the words' fact for good); the next pass, with the store readable, writes the
    one receipt. A sending turn's own rows are read alone: a tree's child chatter past the read bound never hides them."""
    from ouroboros import dialogue_store
    from ouroboros.owner_mailbox import _mailbox_path, cleanup_task_mailbox
    from ouroboros.store import StoreBusy

    bridge, _frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path)
    _deliver(tmp_path, bridge)
    _end(tmp_path)
    real = dialogue_store.probe_rows

    def busy(*_args, **_kwargs):
        raise StoreBusy("the store is busy now", reason="contention")

    monkeypatch.setattr(dialogue_store, "probe_rows", busy)
    assert _settle(tmp_path, bridge) is None
    assert not cleanup_task_mailbox(tmp_path, "t1") and _mailbox_path(tmp_path, "t1").exists()
    monkeypatch.setattr(dialogue_store, "probe_rows", real)
    assert _replay(tmp_path, "cm-2")["status"] == "delivered"  # owed: nothing was written while the store was busy
    assert cleanup_task_mailbox(tmp_path, "t1") is True
    assert _replay(tmp_path, "cm-2")["cause"] == "Not answered: the turn ended before finishing"

    import ouroboros.unanswered_owner_mail as unanswered

    monkeypatch.setattr(unanswered, "_LIVE_WITNESS_LIMIT", 3)
    _start(tmp_path, "t6")
    _deliver(tmp_path, bridge, task="t6", cmid="cm-7")
    for index in range(4):  # a helper's rows under this turn's tree, past the bound
        _live(tmp_path, f"Helper note {index}.", task="t6-helper", progress_meta={"parent_task_id": "t6"})
    _end(tmp_path, "t6")
    assert _settle(tmp_path, bridge, task="t6") == 1
    assert _replay(tmp_path, "cm-7")["cause"] == "Not answered: the turn ended before finishing"


def test_a_turn_whose_own_rows_fill_the_read_bound_claims_nothing_and_the_mailbox_retires(tmp_path, monkeypatch):
    """The sending turn's own texts fill the witness bound: a deterministic bound, not a busy store — a retry reads
    the same rows — so like a history not imported whole it claims nothing, never owes, and once the result's custody
    holds the exact words the mailbox retires; the row's delivered receipt is never marked unanswered on an unread
    page. The stamped texts name another row's address, so a false mark is the only other outcome this fixture could
    produce were the bound read as an absence instead."""
    import ouroboros.unanswered_owner_mail as unanswered
    from ouroboros.owner_mailbox import cleanup_task_mailbox
    from ouroboros.task_results import load_task_result

    bridge, _frames = _bridge(tmp_path, monkeypatch)
    monkeypatch.setattr(unanswered, "_LIVE_WITNESS_LIMIT", 3)
    _start(tmp_path, "t6")
    _deliver(tmp_path, bridge, task="t6", cmid="cm-7")
    for index in range(3):  # this turn's own stamped texts fill the page: not read to their end
        _live(tmp_path, f"Turn note {index}.", task="t6", progress_meta={"answers_owner_rows": ["row:9@z#elsewhere"]})
    _end(tmp_path, "t6")

    assert _settle(tmp_path, bridge, task="t6") == 0  # the bound claims nothing; a busy store would owe (None)
    custody = json.dumps(load_task_result(tmp_path, "t6"))
    assert "cm-7" in custody and WORDS in custody  # the exact words outlive the mailbox in the canonical result
    assert cleanup_task_mailbox(tmp_path, "t6") is True  # nothing owed: it retires, unlike a busy store's mailbox
    assert _replay(tmp_path, "cm-7")["status"] == "delivered"  # no false Not answered from the unread page


def test_an_unwritable_journal_keeps_the_settlement_owed_instead_of_settling_an_absence(tmp_path, monkeypatch):
    """A receipt the journal cannot write right now (an ``OSError`` from its compare-and-append, a busy store) is
    retryable — None, the mailbox stays, the next pass repeats it — never a settled 0 that would unlink the mailbox
    and lose the words' fact; a no-op (a turn still working) stays a plain 0."""
    from ouroboros import chat_annotations
    from ouroboros.owner_mailbox import _mailbox_path, cleanup_task_mailbox
    from ouroboros.unanswered_owner_mail import settle_unanswered_owner_words

    bridge, _frames = _bridge(tmp_path, monkeypatch)
    _start(tmp_path, "t-run")
    _deliver(tmp_path, bridge, task="t-run", cmid="cm-run")
    assert settle_unanswered_owner_words(tmp_path, "t-run") == 0  # still working: a no-op, not a failure

    _start(tmp_path)
    _deliver(tmp_path, bridge)
    _end(tmp_path)

    def unwritable(*_args, **_kwargs):
        raise OSError("journal is being rewritten")

    real = chat_annotations.append_chat_annotation
    monkeypatch.setattr(chat_annotations, "append_chat_annotation", unwritable)
    assert settle_unanswered_owner_words(tmp_path, "t1") is None  # retryable: not a settled absence
    assert not cleanup_task_mailbox(tmp_path, "t1") and _mailbox_path(tmp_path, "t1").exists()
    monkeypatch.setattr(chat_annotations, "append_chat_annotation", real)
    assert cleanup_task_mailbox(tmp_path, "t1") is True
    assert _replay(tmp_path, "cm-2")["cause"] == "Not answered: the turn ended before finishing"


def test_a_drive_phase_a_custodies_still_settles_before_it_goes_and_an_owed_receipt_keeps_it(tmp_path, monkeypatch):
    """A late owner row only Phase A's publication custodied was not in the row the pre-secure settlement read
    (``_prepare_occupant``): ``settle_child_drive`` settles again after the verified publication, still at its
    not-live boundary, and a receipt still owed there — a declined write, or a live bus's unprovable absence — keeps
    the drive for the next pass instead of removing it owing the words' fact."""
    import ouroboros.unanswered_owner_mail as unanswered
    from ouroboros import artifacts, headless, task_custody
    from supervisor import queue as supervisor_queue
    from ouroboros.task_results import write_task_result

    task, data = "settle1", tmp_path / "data"
    monkeypatch.setattr(supervisor_queue, "DRIVE_ROOT", data)  # this process serves the canonical root it settles
    drive = headless.prepare_task_drive(data, task, "empty")
    source = tmp_path / "source.txt"
    source.write_text("captured report", encoding="utf-8")
    record = artifacts.copy_file_to_task_artifacts(SimpleNamespace(drive_root=drive, task_id=task), source,
                                                 immutable=True)
    write_task_result(drive, task, "running", artifacts=[record])
    write_task_result(data, task, "cancelled", result="Cancelled.", child_drive_root=str(drive))

    calls = []
    real = unanswered.settle_unanswered_owner_words

    def owed_after_the_publication(*args, **kwargs):
        calls.append(1)
        return None if len(calls) > 1 else real(*args, **kwargs)

    monkeypatch.setattr(unanswered, "settle_unanswered_owner_words", owed_after_the_publication)
    outcome = task_custody.settle_child_drive(data, task, drive, live=lambda _task: False)
    assert (outcome["status"], outcome["reason"]) == ("retained", "owner_receipt_owed")
    assert len(calls) == 2 and drive.is_dir()  # the pre-secure pass alone never reaches Phase B's gate

    monkeypatch.setattr(unanswered, "settle_unanswered_owner_words", real)
    outcome = task_custody.settle_child_drive(data, task, drive, live=lambda _task: False)
    assert outcome["status"] == "removed" and not drive.is_dir()  # nothing owed: the quiet-routes pass removes it


@pytest.mark.parametrize("compaction", ["normal", "busy", "escaped_receipt"])
def test_the_drive_custody_sweep_publishes_the_recovered_mark_live_once(tmp_path, monkeypatch, compaction):
    """The serving process's drive-custody pass settles a crashed turn's leaked mailbox (#5099): the first pass, its
    receipt write declined by a busy journal, keeps the mailbox and publishes nothing; the retry publishes the
    recovered ``unanswered`` mark live exactly once — an open page reads it without a reload — and a later pass at
    rest adds nothing. Compaction after the durable append must handle a busy store or an already readable receipt
    with an escape-only value without losing the live mark."""
    from ouroboros import chat_annotations, dialogue_store, server_maintenance, store_import
    from ouroboros.owner_mailbox import _mailbox_path
    from ouroboros.store import StoreBusy

    bridge, frames = _bridge(tmp_path, monkeypatch)
    store_import.ensure_current_store(tmp_path)
    _start(tmp_path, "t-crash")
    _deliver(tmp_path, bridge, task="t-crash", cmid="cm-s")
    _end(tmp_path, "t-crash")
    monkeypatch.setattr(server_maintenance, "DATA_DIR", tmp_path)
    declined = [True]
    real = chat_annotations.append_chat_annotation

    def maybe_declined(*args, **kwargs):
        return False if declined[0] else real(*args, **kwargs)

    monkeypatch.setattr(chat_annotations, "append_chat_annotation", maybe_declined)
    server_maintenance._sweep_settled_mailboxes()
    assert _mailbox_path(tmp_path, "t-crash").exists()  # the declined write keeps the mailbox: nothing published
    assert _replay(tmp_path, "cm-s")["status"] == "delivered"
    before = len(_acks(frames))
    declined[0] = False
    compaction_reads = []
    if compaction == "escaped_receipt":
        legacy_id = chat_annotations.AGENT_RECEIPT_ID_PREFIX + "kept"
        legacy = {"type": "chat_annotation", "client_message_id": legacy_id, "action": "steer_task",
                  "status": "delivered", "attachment_manifest": [{"name": "archive_\udcff.txt"}]}
        path = tmp_path / "logs" / "chat_annotations.jsonl"
        with path.open("ab") as journal:
            for row in (legacy, {**legacy, "client_message_id": "cm-expired"}):
                journal.write((json.dumps(row, ensure_ascii=True) + "\n").encode("ascii"))

    def busy_during_compaction(root, client_message_ids):
        # This lookup is used only by journal compaction, not by the answer witness or live ACK.
        assert root == tmp_path and "cm-s" in client_message_ids
        compaction_reads.append(True)
        raise StoreBusy("annotation compaction source lookup temporarily busy", reason="contention")

    with monkeypatch.context() as fault:
        if compaction != "normal":
            fault.setattr(chat_annotations, "_COMPACT_AT_BYTES", 1)
        if compaction == "busy":
            fault.setattr(dialogue_store, "carried_ids", busy_during_compaction)
        server_maintenance._sweep_settled_mailboxes()
    assert compaction_reads == ([True] if compaction == "busy" else [])
    receipt = _replay(tmp_path, "cm-s")  # the append is already durable, even if compaction failed
    assert (receipt["status"], receipt["cause"]) == ("unanswered", "Not answered: the turn ended before finishing")
    assert not _mailbox_path(tmp_path, "t-crash").exists()
    acks = [ack for ack in _acks(frames)[before:] if ack["client_message_id"] == "cm-s"]
    assert [(ack["status"], ack["cause"]) for ack in acks] == [
        ("unanswered", "Not answered: the turn ended before finishing")]
    server_maintenance._sweep_settled_mailboxes()  # at rest: the pass adds no second ACK and no new claim
    assert not [ack for ack in _acks(frames)[before:] if ack["client_message_id"] == "cm-s"][1:]
    if compaction == "escaped_receipt":
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        assert legacy in rows  # the stored name round-trips, including its escape-only code point
        assert not any(row["client_message_id"] == "cm-expired" for row in rows)

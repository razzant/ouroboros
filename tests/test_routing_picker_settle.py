"""#5691 picker settlement after a refusal or a proved not-started admission: a card that its own claim's outcome
reopened stays answerable whatever order the refusal's receipt, its write failure or a restart lands in.
Real files under tmp_path; only the worker-event queue is faked."""

import errno
import os
from contextlib import contextmanager

import pytest

from ouroboros.gateway.routing_decision import (
    _derived_identity,
    _picker_state,
    handle_routing_decision,
)
from ouroboros.project_dialogue import chat_annotation_receipt
from tests.test_routing_decision import (
    OPTIONS,
    _journal,
    _manual_picker,
    _Queue,
    _record_refusal,
    _seed_origin,
    _seed_refusal,
    _wire_queue,
)


def _short_wait(monkeypatch):
    from ouroboros import routing_wait

    monkeypatch.setattr(routing_wait, "_confirm_wait_sec", lambda _timeout: 0)


def _reopened_by_its_waiter(tmp_path, monkeypatch):
    """The admission record says rejected before the supervisor writes its refusal receipt, so the click's waiter
    reopens the card first. Returns the queue, the held queued copy (it names its claim) and a supervisor context."""
    from types import SimpleNamespace

    from ouroboros.task_results import write_task_result

    _seed_refusal(tmp_path)
    _seed_origin(tmp_path)
    dispatch_token, task_id = _derived_identity("cm-1", "tok-1", 1)
    held = []

    def admission_refuses_first(evt):
        if evt["type"] == "promote_chat_to_task":
            write_task_result(tmp_path, task_id, "failed", promotion_admission={
                "status": "rejected", "routing_token": dispatch_token, "reason": "worker_pool_unavailable"})
            held.append(evt)

    queue = _Queue(on_put=admission_refuses_first)
    _wire_queue(monkeypatch, queue)
    status, body = handle_routing_decision(tmp_path, request_id="r1", decision_id="routing:cm-1:tok-1", option_index=1)
    assert (status, body["state"]) == (409, "open"), body
    acks, frames = [], []
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={}, PENDING=[], bridge=SimpleNamespace(
        send_routing_ack=lambda chat, **ack: acks.append(ack), broadcast=frames.append))
    return queue, held[0], ctx, acks, frames


def _late_refusal(ctx, evt):
    """The supervisor's real producer writes the promotion's canonical refusal receipt late."""
    from supervisor.events_project_routing import _emit_routing_receipt

    return _emit_routing_receipt(ctx, evt, action="route_to_project", target=evt["task_id"],
                                 status="needs_manual_target", reason="worker_pool_unavailable")


def test_a_late_refusal_receipt_after_the_waiter_reopened_the_card_writes_nothing(tmp_path, monkeypatch):
    """C1, no act between: the late refusal is obsolete. It writes no row over the reopened card, sends no ACK, and
    the card stays answerable: the next pick claims and dispatches instead of meeting decision_superseded."""
    queue, evt, ctx, acks, frames = _reopened_by_its_waiter(tmp_path, monkeypatch)
    receipt = _late_refusal(ctx, evt)
    assert not receipt["persisted"] and acks == []
    assert not (chat_annotation_receipt(tmp_path, "cm-1", evt["routing_token"]) or {}).get("status")
    _, card, _ = _picker_state(tmp_path, "cm-1", "tok-1")
    assert card.get("status") == "needs_manual_target" and len(card.get("options") or []) == 2
    assert all(frame.get("routing_token") == "tok-1" and frame.get("options") for frame in frames)
    _short_wait(monkeypatch)
    status, body = handle_routing_decision(tmp_path, request_id="r2", decision_id="routing:cm-1:tok-1", option_index=0)
    assert body.get("error") != "decision_superseded", body
    assert queue.events[-1]["type"] == "steer_task"


def test_a_late_refusal_receipt_after_a_newer_choice_never_supersedes_it(tmp_path, monkeypatch):
    """C1, the owner picked another option after the reopen and before the late refusal: that newer claim stays the
    card's newest act; the obsolete refusal neither lands over it nor reopens nor sends the card."""
    queue, evt, ctx, acks, frames = _reopened_by_its_waiter(tmp_path, monkeypatch)
    _short_wait(monkeypatch)
    status, body = handle_routing_decision(tmp_path, request_id="r2", decision_id="routing:cm-1:tok-1", option_index=0)
    assert queue.events[-1]["type"] == "steer_task", body
    _, newer, _ = _picker_state(tmp_path, "cm-1", "tok-1")
    assert newer["status"] == "dispatch_pending" and newer["reason"] == "claimed_option:0"
    receipt = _late_refusal(ctx, evt)
    assert not receipt["persisted"] and acks == [] and frames == []
    _, card, latest = _picker_state(tmp_path, "cm-1", "tok-1")
    assert card == newer and latest == newer


class _CloseFails:
    """``os`` for the annotation journal whose next close reports EIO after the descriptor is released."""

    def __init__(self):
        self.armed = False

    def __getattr__(self, name):
        return getattr(os, name)

    def close(self, fd):
        os.close(fd)
        if self.armed:
            self.armed = False
            raise OSError(errno.EIO, "close failed after the row was written")


def test_a_refusal_whose_receipt_close_fails_after_writing_still_reopens_the_card(tmp_path, monkeypatch):
    """C5: the steer's click timed out, so no waiter reads its refusal. The supervisor writes that refusal receipt in
    full, but closing the journal reports EIO. The row may exist, so the refusal is still settled: the card reopens
    after its exact claim and is sent to the windows, which can pick again without their lost request id."""
    from ouroboros import chat_annotations

    client, click, card, queue, workers, frames = _manual_picker(tmp_path, monkeypatch)
    token = card["routing_token"]
    dispatch, held = queue._on_put, []
    monkeypatch.setattr(queue, "_on_put", held.append)
    _short_wait(monkeypatch)
    first = client.post("/api/decisions", json={**click, "option_index": 0})
    assert (first.status_code, first.json()["error"]) == (503, "dispatch_unconfirmed"), first.text
    fake_os = _CloseFails()
    monkeypatch.setattr(chat_annotations, "os", fake_os)
    fake_os.armed = True
    dispatch(held.pop())  # t-live is not running: refused, and its receipt's close fails
    assert not fake_os.armed
    dispatch_token, _ = _derived_identity("cm-1", token, 0)
    assert chat_annotation_receipt(tmp_path, "cm-1", dispatch_token)["status"] == "needs_manual_target"
    assert chat_annotation_receipt(tmp_path, "cm-1", token)["status"] == "needs_manual_target"
    reopened = [frame for frame in frames if frame.get("routing_token") == token and frame.get("options")]
    assert len(reopened) == 2  # the original card and its reopening


class _Unreadable:
    """``latest_picker_annotation`` whose next ``failures`` reads raise, as an unreadable journal does."""

    def __init__(self, real):
        self.real, self.failures = real, 0

    def __call__(self, *args, **kwargs):
        if self.failures:
            self.failures -= 1
            raise OSError(errno.EIO, "journal unreadable")
        return self.real(*args, **kwargs)


def _held_new_task(tmp_path, monkeypatch):
    """A New task click whose queued copy is held: the waiter gives up (unconfirmed), the claim stays pending."""
    from ouroboros import chat_annotations

    client, click, card, queue, workers, frames = _manual_picker(tmp_path, monkeypatch)
    dispatch, held = queue._on_put, []
    monkeypatch.setattr(queue, "_on_put", held.append)
    _short_wait(monkeypatch)
    first = client.post("/api/decisions", json={**click, "option_index": 1})
    assert (first.status_code, first.json()["error"]) == (503, "dispatch_unconfirmed"), first.text
    reads = _Unreadable(chat_annotations.latest_picker_annotation)
    monkeypatch.setattr(chat_annotations, "latest_picker_annotation", reads)
    return card["routing_token"], dispatch, held.pop(), reads, workers, (client, click, queue)


def _boot(root):
    """The real startup recovery, the prior workers proved ended: it reconciles prepared promotion intents."""
    from ouroboros import server_maintenance

    return server_maintenance._run_startup_task_recovery(root, root / "repo", skip_live_data=False,
                                                         prior_worker_pids={})


def _addressed_card(root, evt):
    """The newest act on the click's physical source row, as the saved history shows it."""
    from ouroboros.chat_annotations import addressed_chat_annotations, routing_source_address

    address = routing_source_address(evt["source_ref"], evt["chat_id"], "cm-1")
    assert address, evt
    return address, addressed_chat_annotations(root, message_ids={"cm-1"}).get((evt["chat_id"], "cm-1", address)) or {}


def test_an_unreadable_claim_admits_nothing_and_boot_gives_back_its_card(tmp_path, monkeypatch):
    """N1: the supervisor cannot read the card's journal (twice, a persistent fault): uncertain, not superseded.
    Nothing is admitted, the claim stays pending; the real startup recovery proves the prepared intent not_started and
    the addressed saved history shows the card open with its options before any POST; another choice is accepted."""
    from ouroboros.task_results import load_task_result

    token, dispatch, evt, reads, workers, (client, click, queue) = _held_new_task(tmp_path, monkeypatch)
    reads.failures = 2
    outcome, admitted = dispatch(evt), list(workers.PENDING)
    unread, reads.failures = reads.failures, 0
    assert chat_annotation_receipt(tmp_path, "cm-1", token)["status"] == "dispatch_pending"
    _boot(tmp_path)
    assert load_task_result(tmp_path, evt["task_id"])["promotion_admission"]["status"] == "not_started"
    _, card = _addressed_card(tmp_path, evt)
    assert (card.get("routing_token"), card.get("status")) == (token, "needs_manual_target"), card
    assert len(card.get("options") or []) == 2
    assert (outcome["status"], outcome["reason"]) == ("unconfirmed", "claim_unreadable"), outcome
    assert unread == 0 and admitted == []  # read twice; nothing admitted
    later = []
    monkeypatch.setattr(queue, "_on_put", later.append)
    second = client.post("/api/decisions", json={**click, "option_index": 0})
    assert second.json().get("error") != "decision_superseded", second.text
    assert [event["type"] for event in later] == ["steer_task"], later


def test_boot_leaves_a_later_choice_on_the_card_untouched(tmp_path, monkeypatch):
    """N1 control: after the unreadable copy, a later act (another option's claim) is the card's newest act; boot
    proving the intent not_started must not reopen over it or rewrite it."""
    from ouroboros.gateway.routing_decision import _record_picker

    token, dispatch, evt, reads, workers, _ = _held_new_task(tmp_path, monkeypatch)
    reads.failures = 2
    dispatch(evt)
    address, claim = _addressed_card(tmp_path, evt)
    source = {"source_chat_id": evt["chat_id"], "source_row_address": address}
    assert _record_picker(tmp_path, "cm-1", source, token, "route_decision", "dispatch_pending",
                          reason="claimed_option:0", detail="request:later", claim_id="later-claim",
                          options=claim.get("options"))
    _, later = _addressed_card(tmp_path, evt)
    _boot(tmp_path)
    _, card = _addressed_card(tmp_path, evt)
    assert card == later and card["claim_id"] == "later-claim"


def test_a_transient_read_failure_rechecks_the_exact_claim_once(tmp_path, monkeypatch):
    """N1: one failed read is read again before admission. A stale twin of the copy (another claim) still admits
    nothing and says nothing; the copy of the newest claim is admitted once."""
    token, dispatch, evt, reads, workers, _ = _held_new_task(tmp_path, monkeypatch)
    twin = {**evt, "picker_claim": {**evt["picker_claim"], "claim_id": "an-older-claim"}}
    reads.failures = 1
    assert dispatch(twin)["status"] == "superseded" and workers.PENDING == []
    reads.failures = 1
    dispatch(evt)
    assert reads.failures == 0 and [task["id"] for task in workers.PENDING] == [evt["task_id"]]


def test_a_legacy_claim_without_an_id_never_matches_a_newer_claim_id():
    """C1: a legacy queued claim (no claim id) requires the newest act to have none, never a newer claim's id."""
    from ouroboros.gateway.routing_decision import picker_refusal_guard

    claim = {"routing_token": "tok-1", "status": "dispatch_pending", "detail": "request:r1",
             "reason": "claimed_option:1", "claim_id": "", "source_chat_id": 0, "source_row_address": "a"}
    fields = picker_refusal_guard({"picker_claim": claim}, "needs_manual_target")["require_latest_fields"]
    newer = {**claim, "claim_id": "newer"}
    assert fields["claim_id"] is None and any(newer.get(key) != value for key, value in fields.items())


def _reopens(root, token):
    """How many times the journal holds this card's give-back (a reopen after its first pending claim)."""
    import json

    path = root / "logs" / "chat_annotations.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    card = [row.get("status") for row in rows if row.get("routing_token") == token]
    return card[card.index("dispatch_pending"):].count("needs_manual_target")


def _debts(root):
    from ouroboros import obligations

    return obligations.members(root, "picker_give_back")


def _boot_without_give_back(tmp_path, monkeypatch, fault):
    """Boot proves the held intent not_started (its result final) while the card's journal is unreadable or busy:
    the card stays pending and its addressed give-back debt stays owed."""
    from ouroboros import chat_annotations
    from ouroboros.gateway import routing_decision
    from ouroboros.task_results import load_task_result

    token, dispatch, evt, reads, workers, rest = _held_new_task(tmp_path, monkeypatch)
    reads.failures = 2
    dispatch(evt)
    reads.failures = 0
    with monkeypatch.context() as during_boot:
        if fault == "unreadable":
            def unreadable(*_a, **_k):
                raise OSError(errno.EIO, "journal unreadable")
            during_boot.setattr(chat_annotations, "addressed_chat_annotations", unreadable)
        else:  # the append lock stays busy: the conditional reopen writes nothing
            during_boot.setattr(routing_decision, "_record_picker", lambda *_a, **_k: False)
        _boot(tmp_path)
    result = load_task_result(tmp_path, evt["task_id"])
    assert (result["status"], result["promotion_admission"]["status"]) == ("failed", "not_started"), result
    claim = _addressed_card(tmp_path, evt)[1]
    assert claim.get("status") == "dispatch_pending"
    owed = _debts(tmp_path)  # asserted by the callers after the behaviour, so an older body shows the stuck card
    return token, evt, rest, owed, claim["claim_id"]


@pytest.mark.parametrize("fault", ["unreadable", "busy"])
def test_a_card_boot_could_not_give_back_is_given_back_by_the_next_healthy_boot(tmp_path, monkeypatch, fault):
    """N1 double fault: the claim's copy was unreadable twice and boot's give-back met an unreadable journal or a
    busy lock after the result became failed/not_started. The next healthy boot alone (no history read, no POST)
    reopens the addressed card once with its options and retires the debt; a third boot changes nothing; the
    owner's other choice is then accepted."""
    token, evt, (client, click, queue), owed, claim_id = _boot_without_give_back(tmp_path, monkeypatch, fault)
    _boot(tmp_path)
    card = _addressed_card(tmp_path, evt)[1]
    assert (card.get("routing_token"), card.get("status"), len(card.get("options") or [])) == (
        token, "needs_manual_target", 2), card
    assert owed == {evt["task_id"]: {"claim_id": claim_id}}
    assert _reopens(tmp_path, token) == 1 and _debts(tmp_path) == {}
    _boot(tmp_path)
    assert _addressed_card(tmp_path, evt)[1] == card and _reopens(tmp_path, token) == 1 and _debts(tmp_path) == {}
    later = []
    monkeypatch.setattr(queue, "_on_put", later.append)
    second = client.post("/api/decisions", json={**click, "option_index": 0})
    assert second.json().get("error") != "decision_superseded", second.text
    assert [event["type"] for event in later] == ["steer_task"], later


def test_a_copy_of_a_press_the_boot_proved_never_started_frees_its_card_and_starts_nothing(tmp_path, monkeypatch):
    """N1: the boot recorded a New task press as never started but could not reopen its card. A late copy of that POST
    reopens the card itself and hears that verdict, as often as it comes, and starts nothing. Only a new press sends a
    start, under an id of its own."""
    token, evt, (client, click, queue), _owed, _claim_id = _boot_without_give_back(tmp_path, monkeypatch, "busy")
    sent = []
    monkeypatch.setattr(queue, "_on_put", sent.append)
    copies = [client.post("/api/decisions", json={**click, "option_index": 1}) for _ in range(2)]
    assert [(copy.status_code, copy.json()["state"], copy.json()["reason"]) for copy in copies] == [
        (409, "open", "the program restarted before it was admitted")] * 2
    assert sent == [] and _reopens(tmp_path, token) == 1
    fresh = client.post("/api/decisions", json={**click, "request_id": "r2", "option_index": 1})
    assert fresh.json().get("error") == "dispatch_unconfirmed", fresh.text
    assert [event["type"] for event in sent] == ["promote_chat_to_task"] and sent[0]["task_id"] != evt["task_id"]


@pytest.mark.parametrize("fault", ["unreadable", "busy"])
@pytest.mark.parametrize("option", [0, 1])
def test_a_later_boot_never_reopens_over_a_newer_choice(tmp_path, monkeypatch, option, fault):
    """N1 control: once another act followed the pending claim (another option, or the same option again under a
    newer claim id), the next boot leaves that act as it is and retires the debt."""
    from ouroboros.gateway.routing_decision import _record_picker

    token, evt, _, owed, claim_id = _boot_without_give_back(tmp_path, monkeypatch, fault)
    address, claim = _addressed_card(tmp_path, evt)
    source = {"source_chat_id": evt["chat_id"], "source_row_address": address}
    assert _record_picker(tmp_path, "cm-1", source, token, "route_decision", "dispatch_pending",
                          reason=f"claimed_option:{option}", detail="request:later", claim_id="later-claim",
                          options=claim.get("options"))
    _, later = _addressed_card(tmp_path, evt)
    _boot(tmp_path)
    assert _addressed_card(tmp_path, evt)[1] == later and _reopens(tmp_path, token) == 0
    assert owed == {evt["task_id"]: {"claim_id": claim_id}} and _debts(tmp_path) == {}


@pytest.mark.parametrize("newest_claim_id", ["", "newer-claim"])
def test_boot_gives_back_a_legacy_intent_only_over_a_claim_without_an_id(tmp_path, monkeypatch, newest_claim_id):
    """N1 legacy: a picker intent prepared before claim ids (base 275a31a5) owes an empty claim id in the same atomic
    debt; after an unreadable first boot, the healthy boot gives its card back only when the pending claim has no id
    either, never over a newer claim that has one, and retires the debt either way."""
    from ouroboros import promotion_intent
    from ouroboros.gateway.routing_decision import _record_picker

    prepare = promotion_intent.prepare_promotion_intent
    monkeypatch.setattr(promotion_intent, "prepare_promotion_intent", lambda root, event, **_: prepare(root, event))
    token, dispatch, evt, reads, workers, _ = _held_new_task(tmp_path, monkeypatch)
    reads.failures = 2
    dispatch(evt)
    address, claim = _addressed_card(tmp_path, evt)
    assert _record_picker(tmp_path, "cm-1", {"source_chat_id": evt["chat_id"], "source_row_address": address}, token,
                          "route_decision", "dispatch_pending", reason="claimed_option:1", detail="request:legacy",
                          claim_id=newest_claim_id, options=claim.get("options"))
    _, pending = _addressed_card(tmp_path, evt)
    from ouroboros import chat_annotations

    def unreadable(*_a, **_k):
        raise OSError(errno.EIO, "journal unreadable")

    with monkeypatch.context() as during_boot:  # the first boot cannot read the journal: the debt stays owed
        during_boot.setattr(chat_annotations, "addressed_chat_annotations", unreadable)
        _boot(tmp_path)
    assert _debts(tmp_path) == {evt["task_id"]: {"claim_id": ""}} and _addressed_card(tmp_path, evt)[1] == pending
    _boot(tmp_path)
    card = _addressed_card(tmp_path, evt)[1]
    if newest_claim_id:
        assert card == pending and _reopens(tmp_path, token) == 0
    else:
        assert (card.get("status"), len(card.get("options") or [])) == ("needs_manual_target", 2), card
    assert _debts(tmp_path) == {}


@pytest.mark.parametrize("again", ["r1", "r2"], ids=["the-same-request", "a-new-one"])
def test_a_same_option_repick_after_a_failed_handoff_is_given_back_under_its_own_claim(tmp_path, monkeypatch, again):
    """N1 re-pick: the first click's queue handoff fails (queue.Full) and the card reopens; nothing was sent, so no
    refusal is kept. The owner picks the same option again (that request retried, or a fresh one), the queue takes that
    copy and holds it. The prepared admission now owes the NEW claim id, and boot gives that legitimate claim back once."""
    import queue as queue_module

    from ouroboros.task_results import load_task_result

    client, click, card, queue, workers, frames = _manual_picker(tmp_path, monkeypatch)
    token = card["routing_token"]

    def full(evt):
        raise queue_module.Full

    monkeypatch.setattr(queue, "put_nowait", full)
    first = client.post("/api/decisions", json={**click, "option_index": 1})
    assert first.json().get("error") == "dispatch_unavailable", first.text
    reopened = chat_annotation_receipt(tmp_path, "cm-1", token)
    assert reopened["status"] == "needs_manual_target" and "refused_requests" not in reopened, reopened
    held = []
    monkeypatch.setattr(queue, "put_nowait", lambda event: (queue.events.append(event), held.append(event)))
    _short_wait(monkeypatch)
    second = client.post("/api/decisions", json={**click, "request_id": again, "option_index": 1})
    assert second.json().get("error") == "dispatch_unconfirmed", second.text
    evt = held.pop()
    admission = load_task_result(tmp_path, evt["task_id"])["promotion_admission"]
    newer = _addressed_card(tmp_path, evt)[1]
    assert newer["status"] == "dispatch_pending" and admission["claim_id"] == newer["claim_id"], (admission, newer)
    import json

    rows = [json.loads(line) for line in (tmp_path / "logs" / "chat_annotations.jsonl").read_text().splitlines() if line]
    claims = [row.get("claim_id") for row in rows if row.get("routing_token") == token
              and row.get("status") == "dispatch_pending"]
    assert len(claims) == 2 and claims[0] != claims[1] == admission["claim_id"], claims
    _boot(tmp_path)
    card = _addressed_card(tmp_path, evt)[1]
    assert (card.get("status"), len(card.get("options") or [])) == ("needs_manual_target", 2), card
    assert _reopens(tmp_path, token) == 2 and _debts(tmp_path) == {}
    _boot(tmp_path)
    assert _reopens(tmp_path, token) == 2


class _Stopped(BaseException):
    """The process stops here: no handler of the click runs after it."""


@pytest.mark.parametrize("annotated", [False, True])
def test_boot_returns_a_picker_after_a_recorded_refusal_even_if_its_waiter_left(tmp_path, monkeypatch, annotated):
    import supervisor.workers as workers_module
    from supervisor import events_project_routing
    from ouroboros.gateway import routing_decision

    token, dispatch, evt, _, workers, (client, click, queue) = _held_new_task(tmp_path, monkeypatch)

    def stop(*args, **kwargs):
        raise _Stopped

    with monkeypatch.context() as refusing:
        refusing.setattr(workers_module, "worker_pool_admission_state",
                         lambda _ctx: {"available": False, "disabled_reason": "the pool is down"})
        if annotated:
            refusing.setattr(routing_decision, "settle_picker_refusal", stop)
        else:
            refusing.setattr(events_project_routing, "_emit_start_receipt", stop)
        with pytest.raises(_Stopped):
            dispatch(evt)
    assert _debts(tmp_path) == {evt["task_id"]: {"claim_id": evt["picker_claim"]["claim_id"]}}
    _boot(tmp_path)
    assert _debts(tmp_path) == {} and _reopens(tmp_path, token) == 1
    again = client.post("/api/decisions", json={**click, "option_index": 1})
    assert (again.status_code, again.json()["reason"]) == (409, "worker_pool_unavailable")
    assert not workers.PENDING


@pytest.mark.parametrize("refusal,claimed", [
    ("", True), ("task_id_lookup_failed", True), ("worker_pool_unavailable", True), ("worker_pool_unavailable", False),
], ids=["first-press", "after-a-lookup-failure", "after-a-recorded-refusal", "before-its-claim"])
def test_a_new_task_press_stopped_around_its_claim_leaves_an_open_card_after_the_next_boot(
        tmp_path, monkeypatch, refusal, claimed):
    """N4: the process stops as a New task press writes its claim: a first press, a re-pick after a lookup failure (the
    same intent, prepared again) or after a recorded refusal (an identity of its own). The press saved its intent first,
    under that claim's id, so a claim that landed is given back once by the healthy boot alone, and one that did not
    left the card open. No refused record changes and no debt stays. The boot's verdict answered a claimed press: its
    copy starts nothing, and the next press sends a start under a new id. An unclaimed press may simply come again."""
    from ouroboros import project_dialogue
    from ouroboros.task_results import load_task_result
    from supervisor import queue as supervisor_queue

    client, click, card, queue, workers, frames = _manual_picker(tmp_path, monkeypatch)
    token = card["routing_token"]
    original = _derived_identity("cm-1", token, 1)[1]
    if refusal:
        with monkeypatch.context() as refusing:
            refusing.setattr(supervisor_queue, "reserve_task_admission",
                             lambda *_a, **_k: {"status": "blocked", "reason": refusal})
            first = client.post("/api/decisions", json={**click, "option_index": 1})
        assert (first.status_code, first.json()["state"], first.json()["reason"]) == (409, "open", refusal), first.text
    refused, claims = load_task_result(tmp_path, original), []
    append = project_dialogue.append_chat_annotation

    def stop_at_the_claim(*args, **fields):
        if fields["status"] == "dispatch_pending":
            claims.append(fields["claim_id"])
            if claimed:
                assert append(*args, **fields)
            raise _Stopped
        return append(*args, **fields)

    with monkeypatch.context() as stopping:
        stopping.setattr(project_dialogue, "append_chat_annotation", stop_at_the_claim)
        with pytest.raises(_Stopped):
            handle_routing_decision(tmp_path, request_id="r2", decision_id=f"routing:cm-1:{token}", option_index=1)
    [claim_id] = claims
    pressed = _derived_identity("cm-1", token, 1, claim_id)[1]
    own_id = refusal == "worker_pool_unavailable"  # a lookup failure left no record of a refusal: its intent goes on
    assert (pressed != original) == own_id
    assert _picker_state(tmp_path, "cm-1", token)[1]["status"] == (
        "dispatch_pending" if claimed else "needs_manual_target")
    _boot(tmp_path)
    result = load_task_result(tmp_path, pressed)
    admission = result["promotion_admission"]
    assert (result["status"], admission["status"], admission["claim_id"]) == ("failed", "not_started", claim_id), result
    assert not own_id or load_task_result(tmp_path, original) == refused
    card = _addressed_card(tmp_path, result["promotion_intent"])[1]
    assert (card.get("routing_token"), card.get("status"), len(card.get("options") or [])) == (
        token, "needs_manual_target", 2), card
    assert _reopens(tmp_path, token) == bool(refusal) + claimed and _debts(tmp_path) == {}
    sent, press = [], {**click, "request_id": "r2", "option_index": 1}
    monkeypatch.setattr(queue, "_on_put", sent.append)
    _short_wait(monkeypatch)
    if claimed:
        copy = client.post("/api/decisions", json=press)
        assert (copy.status_code, copy.json()["state"], copy.json()["reason"], sent) == (
            409, "open", "the program restarted before it was admitted", []), copy.text
        press["request_id"] = "r3"
    again = client.post("/api/decisions", json=press)
    assert again.json().get("error") == "dispatch_unconfirmed", again.text
    assert [event["type"] for event in sent] == ["promote_chat_to_task"]
    assert sent[0]["task_id"] not in {original, pressed}


@pytest.mark.parametrize("then", ["paid", "restart"])
def test_a_repick_while_a_busy_store_owes_the_refused_record_starts_under_its_own_id(tmp_path, monkeypatch, then):
    """The pool refuses a New task press and a busy store cannot record it: the refusal is told and the card reopens,
    while the record still says admitting and its id stays reserved for the writer that owes it. A new press leaves
    both alone and sends a start of its own. The refusal is recorded at the next tick and that start is admitted; or a
    restart settles both as never started and reopens the card of the newer press, and no copy of either starts again."""
    import supervisor.workers as workers_module
    from ouroboros.store import StoreBusy
    from ouroboros.task_results import load_task_result
    from supervisor import events_project_routing, steering
    from supervisor import queue as supervisor_queue

    monkeypatch.setattr(supervisor_queue, "ADMISSION_RESERVATIONS", {})
    client, click, card, queue, workers, frames = _manual_picker(tmp_path, monkeypatch)
    token = card["routing_token"]
    refused_token, refused_id = _derived_identity("cm-1", token, 1)
    dispatch, contexts = queue._on_put, []

    def busy(ctx, *_a, **_k):
        contexts.append(ctx)
        raise StoreBusy("another writer", reason="contention")

    with monkeypatch.context() as down:
        down.setattr(workers_module, "worker_pool_admission_state",
                     lambda _ctx: {"available": False, "disabled_reason": "the pool is down"})
        down.setattr(events_project_routing, "_persist_promote_rejection", busy)
        first = client.post("/api/decisions", json={**click, "option_index": 1})
    assert (first.status_code, first.json()["state"], first.json()["reason"]) == (
        409, "open", "worker_pool_unavailable"), first.text
    owed = load_task_result(tmp_path, refused_id)
    assert (owed["status"], owed["promotion_admission"]["phase"]) == ("requested", "admitting")
    assert supervisor_queue.ADMISSION_RESERVATIONS == {refused_id: refused_token}

    held = []
    monkeypatch.setattr(queue, "_on_put", held.append)
    _short_wait(monkeypatch)
    second = client.post("/api/decisions", json={**click, "request_id": "r2", "option_index": 1})
    assert second.json().get("error") == "dispatch_unconfirmed", second.text
    [evt] = held
    assert evt["task_id"] != refused_id and load_task_result(tmp_path, refused_id) == owed

    def admission(task_id):
        result = load_task_result(tmp_path, task_id)
        return result["status"], result["promotion_admission"]["status"]

    if then == "paid":
        steering.return_letters(contexts[-1])  # the supervisor's tick, the store free again
        assert admission(refused_id) == ("failed", "rejected") and supervisor_queue.ADMISSION_RESERVATIONS == {}
        dispatch(evt)
        assert [task["id"] for task in workers.PENDING] == [evt["task_id"]]
        assert admission(evt["task_id"]) == ("scheduled", "scheduled")
    else:
        supervisor_queue.ADMISSION_RESERVATIONS.clear()  # process memory, as the debt and the queued copy
        _boot(tmp_path)
        assert admission(refused_id) == admission(evt["task_id"]) == ("failed", "not_started")
        card = _addressed_card(tmp_path, evt)[1]
        assert (card.get("status"), len(card.get("options") or [])) == ("needs_manual_target", 2), card
        assert _reopens(tmp_path, token) == 2 and _debts(tmp_path) == {}
        copies = [client.post("/api/decisions", json={**click, "request_id": request, "option_index": 1}).json()
                  for request in ("r1", "r2")]
        assert [(copy["state"], copy["reason"]) for copy in copies] == [
            ("open", "worker_pool_unavailable"), ("open", "the program restarted before it was admitted")]
        assert held == [evt]  # neither copy started anything


def test_a_repick_of_a_start_the_boot_holds_starts_under_its_own_id(tmp_path, monkeypatch):
    """A lookup failure refuses a New task press after its admission began, and the card reopens. The boot cannot prove
    that start unadmitted and holds its record, which admits nothing ever after. A new press leaves it as it is and
    sends a start of its own, never a copy the held record would silently absorb."""
    from ouroboros.promotion_intent import claim_promotion_intent, start_held
    from ouroboros.task_results import load_task_result
    from supervisor import queue as supervisor_queue

    client, click, card, queue, workers, frames = _manual_picker(tmp_path, monkeypatch)
    held_id = _derived_identity("cm-1", card["routing_token"], 1)[1]

    def begun_then_unreadable(task_id, routing_token, **_k):
        claim_promotion_intent(tmp_path, {"task_id": task_id, "routing_token": routing_token})
        return {"status": "blocked", "reason": "task_id_lookup_failed"}

    with monkeypatch.context() as refusing:
        refusing.setattr(supervisor_queue, "reserve_task_admission", begun_then_unreadable)
        first = client.post("/api/decisions", json={**click, "option_index": 1})
    assert (first.status_code, first.json()["state"], first.json()["reason"]) == (
        409, "open", "task_id_lookup_failed"), first.text
    _boot(tmp_path)
    record = load_task_result(tmp_path, held_id)
    assert start_held(record)
    sent = []
    monkeypatch.setattr(queue, "_on_put", sent.append)
    _short_wait(monkeypatch)
    second = client.post("/api/decisions", json={**click, "request_id": "r2", "option_index": 1})
    assert second.json().get("error") == "dispatch_unconfirmed", second.text
    assert [event["type"] for event in sent] == ["promote_chat_to_task"] and sent[0]["task_id"] != held_id
    assert load_task_result(tmp_path, held_id) == record


@pytest.mark.parametrize("earlier,verdict", [("", "boot"), ("worker_pool_unavailable", "boot"), ("", "late-refusal")],
                         ids=["first-press", "after-a-recorded-refusal", "refused-without-a-restart"])
def test_a_press_whose_admission_met_a_busy_store_gives_its_card_back_once_its_record_is_final(
        tmp_path, monkeypatch, earlier, verdict):
    """The store is busy as the supervisor claims a New task start: nothing was admitted, and the line it writes says that
    nobody can tell. That line is the newest act after the card's claim. Once the start's own record is final (a boot
    proves it never began, or its refusal is recorded), the card returns once and keeps the request: every copy hears that
    verdict and starts nothing, and the next press starts one work of its own."""
    from ouroboros import promotion_intent
    from ouroboros.store import StoreBusy
    from ouroboros.task_results import load_task_result
    from supervisor import queue as supervisor_queue

    client, click, card, queue, workers, _frames = _manual_picker(tmp_path, monkeypatch)
    token, told = card["routing_token"], {}

    def press(request):
        answer = client.post("/api/decisions", json={**click, "request_id": request, "option_index": 1})
        return answer.status_code, answer.json()

    def busy(*_a, **_k):
        raise StoreBusy("another writer", reason="contention")

    if earlier:
        with monkeypatch.context() as refusing:
            refusing.setattr(supervisor_queue, "reserve_task_admission",
                             lambda *_a, **_k: {"status": "blocked", "reason": earlier})
            told["r1"] = press("r1")
        assert told["r1"][1]["reason"] == earlier
    with monkeypatch.context() as contended:
        contended.setattr(promotion_intent, "claim_promotion_intent", busy)
        status, body = press("r2")
    assert (status, body["reason"]) == (503, "promotion_persistence_failed"), body
    evt = queue.events[-1]
    admission = load_task_result(tmp_path, evt["task_id"])["promotion_admission"]
    assert (admission["status"], admission["phase"]) == ("emitted", "prepared")
    line = _addressed_card(tmp_path, evt)[1]
    assert (line["routing_token"], line["status"]) == (evt["routing_token"], "unconfirmed")
    assert press("r3")[1]["error"] == "dispatch_in_flight"  # nobody can tell yet, so the card stays taken
    if verdict == "boot":
        _boot(tmp_path)
        card = _addressed_card(tmp_path, evt)[1]
        assert (card["routing_token"], card["status"], len(card["options"])) == (token, "needs_manual_target", 2), card
    else:
        _record_refusal(tmp_path, evt)  # the supervisor's own later write of that start's refusal
    reason = "the program restarted before it was admitted" if verdict == "boot" else "worker_pool_unavailable"
    copies = [press("r2"), press("r2")]
    assert [(status, body["state"], body["reason"]) for status, body in copies] == [(409, "open", reason)] * 2
    assert not earlier or press("r1") == told["r1"]
    assert _reopens(tmp_path, token) == 1 + bool(earlier) and _debts(tmp_path) == {} and not workers.PENDING
    status, body = press("r3")
    assert (status, body.get("dispatched")) == (200, "scheduled"), body
    assert [task["id"] for task in workers.PENDING] == [body["task_id"]]
    assert body["task_id"] not in {evt["task_id"], _derived_identity("cm-1", token, 1)[1]}


@pytest.mark.parametrize("after", ["admission-may-have-begun", "another-act"])
def test_an_unconfirmed_line_keeps_its_card_while_its_start_is_uncertain_or_another_act_followed(
        tmp_path, monkeypatch, after):
    """Control for the card given back past its own unconfirmed line. The busy store may have taken the admission before
    it failed to answer: a boot holds that start, so nothing is proved and the card stays taken. Or another act on the
    same message followed that line: it keeps the card even though the boot proves the start never began."""
    from ouroboros import promotion_intent
    from ouroboros.project_dialogue import append_chat_annotation
    from ouroboros.store import StoreBusy
    from ouroboros.task_results import load_task_result

    client, click, _card, queue, workers, _frames = _manual_picker(tmp_path, monkeypatch)
    claim = promotion_intent.claim_promotion_intent

    def press(request):
        return client.post("/api/decisions", json={**click, "request_id": request, "option_index": 1}).json()

    def answer_lost(root, event):
        if after == "admission-may-have-begun":
            claim(root, event)
        raise StoreBusy("another writer", reason="contention")

    with monkeypatch.context() as contended:
        contended.setattr(promotion_intent, "claim_promotion_intent", answer_lost)
        assert press("r1")["reason"] == "promotion_persistence_failed"
    evt = queue.events[-1]
    if after == "another-act":
        assert append_chat_annotation(tmp_path, "cm-1", action="steer_task", target="t-live", status="delivered",
                                      routing_token="another-turn", source_chat_id=evt["chat_id"],
                                      source_row_address=_addressed_card(tmp_path, evt)[0])
    journal = _journal(tmp_path)
    _boot(tmp_path)
    status = load_task_result(tmp_path, evt["task_id"])["promotion_admission"]["status"]
    assert (status, _debts(tmp_path)) == ("not_started" if after == "another-act" else "unconfirmed", {})
    assert [press("r1")["error"], press("r2")["error"]] == (
        ["decision_superseded"] * 2 if after == "another-act" else ["dispatch_unconfirmed", "dispatch_in_flight"])
    assert _journal(tmp_path) == journal and not workers.PENDING


@contextmanager
def _older_version(monkeypatch):
    """The gateway as the version before this one saved its cards: claims without a tag, and no refused request kept."""
    from ouroboros import project_dialogue
    from ouroboros.gateway import routing_decision

    append = project_dialogue.append_chat_annotation
    with monkeypatch.context() as older:
        older.setattr(routing_decision, "_PRESS_CLAIM_PREFIX", "")
        older.setattr(project_dialogue, "append_chat_annotation",
                      lambda *args, refused_requests=None, **fields: append(*args, **fields))
        yield older


@pytest.mark.parametrize("left,compacted", [
    ("refused", False), ("refused", True), ("lookup-failed", True), ("never-started", True), ("pressed-again", True),
    ("stopped-before-its-claim", True),
])
def test_a_card_that_kept_no_refused_request_starts_a_new_press_only_under_a_new_token(
        tmp_path, monkeypatch, left, compacted):
    """An older version refused a New task press, or a boot proved that it never started, and the card kept no request:
    a compaction may have dropped the claim that named it. Any POST on that card may then be a copy of the refused one.
    The first after the upgrade hears the recorded answer and starts nothing, and the card returns under a new token with
    all it offered. Every copy on the old token is superseded, and a press on the new one starts one work."""
    from types import SimpleNamespace

    from ouroboros import chat_annotations, project_dialogue
    from ouroboros.gateway import routing_decision
    from ouroboros.task_results import load_task_result
    from supervisor import message_bus
    from supervisor import queue as supervisor_queue

    client, click, card, queue, workers, _frames = _manual_picker(tmp_path, monkeypatch, reasoning_effort="xhigh")
    token, append = card["routing_token"], project_dialogue.append_chat_annotation
    original = _derived_identity("cm-1", token, 1)[1]
    reason = {"refused": "worker_pool_unavailable", "pressed-again": "worker_pool_unavailable",
              "lookup-failed": "task_id_lookup_failed"}.get(left, "the program restarted before it was admitted")

    def press(request, card_token=token):
        answer = client.post("/api/decisions", json={
            "request_id": request, "decision_id": f"routing:cm-1:{card_token}", "option_index": 1})
        return answer.status_code, answer.json()

    def stop_at_the_claim(*args, **fields):
        if fields["status"] == "dispatch_pending":
            raise _Stopped
        return append(*args, **fields)

    if left == "stopped-before-its-claim":  # this version's own first press: its start is saved, its request is not
        with monkeypatch.context() as stopping:
            stopping.setattr(project_dialogue, "append_chat_annotation", stop_at_the_claim)
            with pytest.raises(_Stopped):
                handle_routing_decision(tmp_path, request_id="r1", decision_id=f"routing:cm-1:{token}", option_index=1)
    else:
        with _older_version(monkeypatch) as older:
            if left == "never-started":
                _short_wait(older)
                older.setattr(queue, "_on_put", lambda _evt: None)  # the queued copy ends with its process
            else:
                older.setattr(supervisor_queue, "reserve_task_admission",
                              lambda *_a, **_k: {"status": "blocked", "reason": reason})
            status, body = press("r1")
            assert (status, body["error"]) == (
                (503, "dispatch_unconfirmed") if left == "never-started" else (409, "dispatch_rejected")), body
            if left == "pressed-again":  # the same start pressed once more: that claim is all its process left
                row = chat_annotation_receipt(tmp_path, "cm-1", token)
                assert project_dialogue.append_chat_annotation(tmp_path, "cm-1", **{key: row[key] for key in (
                    "source_chat_id", "source_row_address", "action", "routing_token", "options", "reasoning_effort")},
                    status="dispatch_pending", detail="request:r2", reason="claimed_option:1", claim_id="0123456789abcdef")
        claims = [row["claim_id"] for row in _journal(tmp_path) if row["status"] == "dispatch_pending"]
        assert claims and not any(claim.startswith(("press-", "retry-")) for claim in claims)
    assert not any("refused_requests" in row for row in _journal(tmp_path))
    _boot(tmp_path)
    if compacted:
        with monkeypatch.context() as small:
            small.setattr(chat_annotations, "_COMPACT_AT_BYTES", 1)
            assert append(tmp_path, "cm-other", action="steer_task", status="delivered")
    assert any(row.get("detail") == "request:r1" for row in _journal(tmp_path)) != compacted

    record, sent, shown = load_task_result(tmp_path, original), len(queue.events), []
    with monkeypatch.context() as window:
        window.setattr(message_bus, "try_get_bridge", lambda: SimpleNamespace(broadcast=shown.append))
        with monkeypatch.context() as busy:
            busy.setattr(routing_decision, "_record_picker", lambda *_a, **_k: False)
            assert press("r1")[0] == 409 and shown == []  # a busy journal moves nothing, and nothing starts
        status, body = press("r1")
        assert (status, body["error"], body["state"], body["reason"]) == (409, "dispatch_rejected", "open", reason), body
        renewed = shown[-1]
        assert (renewed["status"], renewed["options"], renewed["reasoning_effort"]) == (
            "needs_manual_target", OPTIONS, "xhigh")
        assert [press(request)[1]["error"] for request in ("r1", "r2", "r3")] == ["decision_superseded"] * 3
    assert renewed["routing_token"] != token and len(queue.events) == sent and not workers.PENDING
    assert load_task_result(tmp_path, original) == record

    status, body = press("r3", renewed["routing_token"])
    assert (status, body.get("dispatched")) == (200, "scheduled"), body
    assert [task["id"] for task in workers.PENDING] == [body["task_id"]] and body["task_id"] != original
    assert press("r3", renewed["routing_token"])[1]["duplicate"] and len(workers.PENDING) == 1

"""#5691 picker settlement after a refusal or a proved not-started admission: a card that its own claim's outcome
reopened stays answerable whatever order the refusal's receipt, its write failure or a restart lands in.
Real files under tmp_path; only the worker-event queue is faked."""

import errno
import os

import pytest

from ouroboros.gateway.routing_decision import (
    _derived_identity,
    _picker_state,
    handle_routing_decision,
)
from ouroboros.project_dialogue import chat_annotation_receipt
from tests.test_routing_decision import _Queue, _manual_picker, _seed_origin, _seed_refusal, _wire_queue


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
                                                         prior_worker_pids=set())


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


def test_a_same_option_repick_after_a_failed_handoff_is_given_back_under_its_own_claim(tmp_path, monkeypatch):
    """N1 re-pick: the first click's queue handoff fails (queue.Full) and the card reopens; the owner picks the same
    option again (a fresh request), the queue takes that copy and holds it. The prepared admission now owes the NEW
    claim id, and boot gives that legitimate claim back once."""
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
    assert reopened["status"] == "needs_manual_target", reopened
    held = []
    monkeypatch.setattr(queue, "put_nowait", lambda event: (queue.events.append(event), held.append(event)))
    _short_wait(monkeypatch)
    second = client.post("/api/decisions", json={**click, "request_id": "r2", "option_index": 1})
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


def test_a_same_option_repick_stopped_before_its_prepare_is_given_back_under_its_own_claim(tmp_path, monkeypatch):
    """N4: the first New task's admission refuses as task_id_lookup_failed; the real refusal writer records the
    derived token's refusal, reopens the card (409, open) and the prepared intent keeps claim A. The owner picks the
    same option again; claim B is in the journal and the process stops before that click's prepare runs. The intent
    already owes B (named before B was exposed), so the healthy boot reopens the card once with its options instead
    of retiring A's debt over B and leaving a pending claim the browser cannot answer."""
    from ouroboros import promotion_intent
    from ouroboros.task_results import load_task_result
    from supervisor import queue as supervisor_queue

    client, click, card, queue, workers, frames = _manual_picker(tmp_path, monkeypatch)
    token = card["routing_token"]
    dispatch_token, task_id = _derived_identity("cm-1", token, 1)
    monkeypatch.setattr(supervisor_queue, "reserve_task_admission",
                        lambda *_a, **_k: {"status": "blocked", "reason": "task_id_lookup_failed"})
    first = client.post("/api/decisions", json={**click, "option_index": 1})
    assert first.status_code == 409, first.text
    assert (first.json()["state"], first.json()["reason"]) == ("open", "task_id_lookup_failed")
    assert chat_annotation_receipt(tmp_path, "cm-1", dispatch_token)["status"] == "needs_manual_target"
    older = load_task_result(tmp_path, task_id)["promotion_admission"]["claim_id"]

    def stop(*_a, **_k):
        raise _Stopped

    monkeypatch.setattr(promotion_intent, "prepare_promotion_intent", stop)
    with pytest.raises(_Stopped):
        handle_routing_decision(tmp_path, request_id="r2", decision_id=f"routing:cm-1:{token}", option_index=1)
    _, pending, _ = _picker_state(tmp_path, "cm-1", token)
    assert pending["status"] == "dispatch_pending" and pending["claim_id"] != older, pending
    _boot(tmp_path)
    result = load_task_result(tmp_path, task_id)
    admission = result["promotion_admission"]
    assert (result["status"], admission["status"], admission["claim_id"]) == (
        "failed", "not_started", pending["claim_id"]), result
    card = _addressed_card(tmp_path, result["promotion_intent"])[1]
    assert (card.get("routing_token"), card.get("status"), len(card.get("options") or [])) == (
        token, "needs_manual_target", 2), card
    assert _reopens(tmp_path, token) == 2 and _debts(tmp_path) == {}

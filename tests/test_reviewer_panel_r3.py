"""Configuration refusals, pending custody and reliable counted-completion notices."""
import copy
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from ouroboros import owner_mailbox, plan_record, task_custody
from ouroboros.review_records import ReviewActorRecord, ReviewRequest
from ouroboros.tools import plan_ask
from tests._plan_tool_calls import _call, _reply
from tests._skill_review_shared import _build_skill, _make_ctx
from tests.review_pool_rosters import pool_roster, pool_seat, set_review_pool
from tests.test_plan_review_event_route import _mailbox_entries
from tests.test_plan_task_tool import CLEAN, _record, _slots, _write, harness as _harness
from tests.test_skill_source_tools import _typed_call


PENDING = {"status": "pending", "raw_text": "", "operation_state": "pending_dispatch", "late_result_pending": True}
EARLIER_KEY = "plan_ask:task-1:a1"  # an ask dispatched before its key named its ledger record


def _lose_plan_record(root, task_id="task-1"):
    """#4928's loss: the task row stays, its plan record is gone, so the next ask is again ``a1``."""
    from ouroboros import task_store

    task_store.patch_document(root, task_id, lambda doc: {k: v for k, v in doc.items() if k != "plan_record"})


def _replace_lost_a1(root, task_id="task-1", *, seat_id="s9"):
    """That loss, then a later council recorded as ``a1``: its own ledger record, its seat running under its receipt."""
    _lose_plan_record(root, task_id)
    return plan_record.append_ask(root, task_id, {
        "ask_id": "a1", "revision": None, "record_id": "rl-replacement", "retry_key": f"plan_ask:{task_id}:a1:rl-replacement",
        "participants": [{"seat_id": seat_id, "model": "m/replacement", "status": "pending", "dispatched": True, "owner_marked": True,
                          "operation_id": "op-replacement", "delegated_run_id": "run-replacement"}]})


def _answer(slot, prose, **fields):
    return ReviewActorRecord(slot_id=slot.slot_id, model=slot.model, status="ok", raw_text=_reply(prose),
                             operation_state="settled", **fields)


def _earlier_version_ask(ctx, seat=None):
    """An ``a1`` asked before this version: its row and its released request carry the bare dispatch key."""
    _write(ctx)
    plan_record.append_ask(plan_ask.state_location(ctx)[0], "task-1", {
        "ask_id": "a1", "revision": 1, "retry_key": EARLIER_KEY,
        "participants": [{"seat_id": "s1", "model": "m/a", "status": "pending", "dispatched": True, **(seat or {})}]})
    return ReviewRequest(surface="plan_review", goal="review", task_id="task-1", retry_key=EARLIER_KEY,
                         reconciliation_identity={"subject_hash": "f" * 64, "plan_ask_id": "a1"})


def _adviser(harness):
    row = SimpleNamespace(subagent_id="critic", slot_id="critic", target_id="m/critic")
    harness.monkeypatch.setattr("ouroboros.reviewer_slot_config.catalog_review_row", lambda *_: row)
    harness.monkeypatch.setattr("ouroboros.reviewer_slot_config._delivery_slot", lambda *a, **kw: _slots(("critic", "m/critic"))[0])


harness = _harness


@pytest.mark.parametrize("surface", ["direct", "lifecycle", "install", "update"])
@pytest.mark.parametrize("problem", ["malformed_pool", "unknown_reviewer", "missing_reason", "invalid_type"])
def test_skill_pool_configuration_failures_are_not_argument_errors(tmp_path, monkeypatch, surface, problem):
    from ouroboros.skill_review import review_skill
    from ouroboros.skill_review_runner import run_skill_review_lifecycle_blocking

    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(_build_skill(tmp_path)))
    set_review_pool(monkeypatch, pool_roster(pool_seat("counted", "openai/reviewer"),
                                           pool_seat("peer", "openai/peer")))
    monkeypatch.setenv("OUROBOROS_REVIEW_ENFORCEMENT", "advisory")
    if problem == "malformed_pool":
        monkeypatch.setenv("OUROBOROS_SUBAGENTS", "{broken")
    reviewers = {"malformed_pool": [], "unknown_reviewer": ["not-a-catalog-row"],
                 "missing_reason": ["counted"], "invalid_type": "counted"}[problem]
    ctx = _make_ctx(tmp_path)

    def no_effect(*args, **kwargs):
        raise AssertionError("a refused review must neither dispatch nor install")

    monkeypatch.setattr("ouroboros.tools.review._handle_multi_model_review", no_effect)
    monkeypatch.setattr("ouroboros.skill_source_install.install_item", no_effect)
    monkeypatch.setattr("ouroboros.skill_source_install.update_installed", no_effect)
    monkeypatch.setattr("ouroboros.skill_source_install.start_review", no_effect)
    if surface == "direct":
        outcome = review_skill(ctx, "weather", reviewers=reviewers)
        assert outcome.status == "pending"
        code, message = outcome.dispatch_refusal_code, outcome.error
    elif surface == "lifecycle":
        outcome = run_skill_review_lifecycle_blocking(ctx, "weather", source="tool", reviewers=reviewers)
        assert outcome["status"] == "pending"
        code, message = outcome.get("dispatch_refusal_code", ""), outcome["error"]
    else:
        arguments = ({"id": "community/weather", "reason": "weather needed"} if surface == "install"
                     else {"name": "weather", "mode": "replace"})
        outcome = _typed_call("skill_" + surface, ctx, **arguments, reviewers=reviewers)
        assert outcome.status == "error"
        code, message = outcome.code, outcome.text
    if problem == "malformed_pool":
        assert code == ("TOOL_ERROR" if surface in {"install", "update"} else ""), message
        assert "invalid review pool configuration blocks skill review" in message
        assert "not valid JSON" in message
    else:
        assert code == "TOOL_ARG_ERROR", message
        assert {"unknown_reviewer": "REVIEWER_UNKNOWN", "missing_reason": "REVIEW_PANEL_REASON_REQUIRED",
                "invalid_type": "REVIEW_PANEL_ARGUMENT"}[problem] in message
        assert "invalid review pool configuration" not in message


@pytest.mark.parametrize("initial_lock", ["available", "refused", "raised", "lost_receipt"])
def test_later_adviser_callback_retries_only_an_undelivered_completion(harness, monkeypatch, initial_lock):
    _adviser(harness)
    sub = harness.install({"s1": PENDING, "critic": PENDING})
    ctx = harness.make_ctx()
    _write(ctx, ask=["s1", "critic"])
    request = sub.calls[0]["request"]
    slots = {slot.slot_id: slot for slot in sub.calls[0]["slots"]}
    actors = {sid: ReviewActorRecord(slot_id=sid, model=slot.model, status="ok", raw_text=CLEAN,
                                    operation_state="settled") for sid, slot in slots.items()}
    real_lock, real_write = task_custody.task_mail_lock, owner_mailbox.write_task_message
    attempts, results = [], []

    @contextmanager
    def unavailable_lock(*args, **kwargs):
        yield False

    def observe_write(*args, **kwargs):
        attempts.append(kwargs["msg_id"])
        if initial_lock == "raised" and len(attempts) == 1:
            results.append("raised")
            raise OSError("completion writer unavailable")
        result = real_write(*args, **kwargs)
        if initial_lock == "lost_receipt" and len(attempts) == 1:
            assert result  # simulate loss of the receipt after the complete row lands
            result = False
        results.append(result)
        return result

    monkeypatch.setattr(owner_mailbox, "write_task_message", observe_write)
    if initial_lock == "refused":
        monkeypatch.setattr(task_custody, "task_mail_lock", unavailable_lock)
    plan_ask.settle_released_reply(ctx, request=request, task_id=ctx.task_id, actor=actors["s1"], slot=slots["s1"],
                                  settled_wave={"s1": "ok", "critic": ""})
    ask = _record(harness)["asks"][0]
    assert bool(ask.get("completion_announced")) is (initial_lock == "available")
    assert len(_mailbox_entries(harness.drive, ctx.task_id)) == int(initial_lock in {"available", "lost_receipt"})
    assert [p["status"] for p in ask["participants"]] == ["answered", "pending"]

    monkeypatch.setattr(task_custody, "task_mail_lock", real_lock)
    for _ in range(2):  # the ordinary later callback, then a repeated callback
        plan_ask.settle_released_reply(ctx, request=request, task_id=ctx.task_id, actor=actors["critic"], slot=slots["critic"],
                                      settled_wave={"s1": "ok", "critic": "ok"})
    ask = _record(harness)["asks"][0]
    assert ask["completion_announced"]
    assert all(p["status"] == "answered" and p["reply"]["prose"] == "Looks sound to me." for p in ask["participants"])
    [frame] = _mailbox_entries(harness.drive, ctx.task_id)
    assert frame["msg_id"] == f"plan-complete:{ctx.task_id}:{ask['ask_id']}:{ask['record_id']}"
    [written] = owner_mailbox.iter_mail_records(owner_mailbox._mailbox_path(harness.drive, ctx.task_id))
    assert written["msg_id"] == frame["msg_id"]  # the drain alone can hide a physical duplicate
    assert results == {"available": [True], "refused": [False, True], "raised": ["raised", True],
                       "lost_receipt": [False, True]}[initial_lock]
    assert attempts == [frame["msg_id"]] * len(results)


@pytest.mark.parametrize("prior", ["earlier_version", "own_record"])
@pytest.mark.parametrize("layout", ["canonical", "fork"])
def test_a_reused_ask_number_wakes_the_original_warm_worker(harness, monkeypatch, layout, prior):
    """#4928: after a lost plan record the next council is again ``a1``. It is a dispatch of its own (the ledger
    record minted before its send in its key and frame id), so the worker parked warm on any mail wakes, however
    the earlier ``a1`` frame was spelled and acknowledged; the read then collects the answer at $0."""
    import os
    import pathlib
    import queue
    import time

    from ouroboros import owner_wait
    from ouroboros.review_custody import _attempt_key
    from supervisor import worker_owner_wait
    from tests._budget_pause_exact_helpers import _install_queue
    from tests.test_model_sleep import _ctx as _sleeping
    from tests.worker_pool_support import ParkedWorkerInbox

    ctx = harness.make_ctx()
    if layout == "fork":  # the record in the canonical root, the mail in the task's own execution drive
        ctx.drive_root, ctx.budget_drive_root = harness.drive / "task_drives" / "task-1", str(harness.drive)
        ctx.task_metadata.update(budget_drive_root=str(harness.drive))
    mail = pathlib.Path(ctx.drive_root)
    if prior == "earlier_version":
        first, slot = _earlier_version_ask(ctx), _slots(("s1", "m/a"))[0]
    else:
        sub = harness.install({"s1": PENDING})
        _write(ctx, ask=["s1"])
        first, slot = sub.calls[0]["request"], sub.calls[0]["slots"][0]
    plan_ask.settle_released_reply(ctx, request=first, task_id="task-1", actor=_answer(slot, "Old council."), slot=slot,
                                   settled_wave={"s1": "ok"})
    first_ask = _record(harness)["asks"][0]
    [earlier] = [frame["msg_id"] for frame in _mailbox_entries(mail, "task-1")]
    # Delivered by the loop: an earlier version's acknowledgement is global, an attempt's own is scoped to it.
    assert owner_mailbox.acknowledge_task_messages(mail, "task-1", [earlier], wake_id="w0",
                                                   **({} if prior == "earlier_version" else {"attempt_key": 1}))
    _lose_plan_record(harness.drive)
    second = harness.install({"s1": PENDING})
    assert _write(ctx, ask=["s1"])[1].meta["plan_pending_asks"] == 1
    request, later_slot = second.calls[0]["request"], second.calls[0]["slots"][0]

    _queue, _state, workers = _install_queue(harness.drive, monkeypatch)
    monkeypatch.setattr(worker_owner_wait, "_resume_memory_allowed", lambda *_a: True)
    monkeypatch.setattr(worker_owner_wait, "_resume_authority_allowed", lambda *_a: True)
    sleeper = _sleeping(harness.drive, "task-1", root="task-1")
    sleeper.drive_root, sleeper._loop_mailbox_seen_ids = mail, {earlier}
    meta = {"task": {"id": "task-1", "root_task_id": "task-1"}, "worker_id": 0, "attempt": 1, "started_at": time.time() - 10}

    def later_council_settles():  # while the worker is parked
        plan_ask.settle_released_reply(ctx, request=request, task_id="task-1", slot=later_slot,
                                       actor=_answer(later_slot, "Second council."), settled_wave={"s1": "ok"})

    commands = queue.Queue()
    worker = SimpleNamespace(wid=0, proc=SimpleNamespace(pid=os.getpid(), is_alive=lambda: True), busy_task_id="task-1",
                             reaping=False, active_capacity=True, in_q=commands)
    workers.WORKERS[0], workers.RUNNING["task-1"] = worker, meta
    pool = SimpleNamespace(RUNNING=workers.RUNNING, WORKERS=workers.WORKERS, DRIVE_ROOT=harness.drive)
    checkpoint = {"wait_id": "w1", "task_attempt": 1, "source_ref": {"x": 1}, "reason": "sleep", "budget_paused_sec": 0.0,
                  "sleep_started_at": time.time(), "sleep": {"any_mail": True}}
    out_q = SimpleNamespace(put=lambda event: worker_owner_wait.handle_owner_wait(event, pool))
    inbox = ParkedWorkerInbox(commands, "task-1", meta, worker, arrive=later_council_settles)
    assert owner_wait.worker_owner_wait(0, inbox, out_q, sleeper, checkpoint) == "mail:task-1"
    assert inbox.phases == ["parked", "resume_granted"]

    ask = _record(harness)["asks"][0]
    assert ask["ask_id"] == "a1" and ask["retry_key"] == request.retry_key == f"plan_ask:task-1:a1:{ask['record_id']}"
    assert request.reconciliation_identity["plan_record_id"] == ask["record_id"] != first_ask.get("record_id")
    assert _attempt_key(first, slot) != _attempt_key(request, later_slot)  # custody replays nothing of the first
    assert [frame["msg_id"] for frame in _mailbox_entries(mail, "task-1")] == [f"plan-complete:task-1:a1:{ask['record_id']}"]
    assert earlier == "plan-complete:task-1:a1" + ("" if prior == "earlier_version" else f":{first_ask['record_id']}")
    assert _call(ctx)[1].meta["plan_pending_asks"] == 0 and len(second.calls) == 1
    assert ask["participants"][0]["reply"]["prose"] == "Second council."


@pytest.mark.parametrize("second_read", ["readable", "busy"])
@pytest.mark.parametrize("displaced", ["own_dispatch", "earlier_version", "read_before_the_replacement"])
def test_a_displaced_councils_callback_writes_nothing_into_the_ask_now_holding_its_number(harness, monkeypatch, displaced,
                                                                                         second_read):
    """The council the lost record held still has a reply in custody: its callback (its own key, an earlier
    version's bare key, or one whose record read still saw it just before the later ``a1`` replaced it) writes no
    seat, claim or frame there. That read's answer stands: no second read follows, so a store busy after it never
    becomes the unreadable-store fallback's frame. The paid reply settles into the ledger record captured at its
    send, never the later council's; the later council still completes as its own."""
    from ouroboros.review_ledger import load_record
    from ouroboros.store import StoreBusy

    ctx = harness.make_ctx()
    if displaced == "earlier_version":  # outstanding across the upgrade
        old, slot = _earlier_version_ask(ctx), _slots(("s1", "m/a"))[0]
    else:
        first = harness.install({"s1": PENDING})
        _write(ctx, ask=["s1"])
        old, slot = first.calls[0]["request"], first.calls[0]["slots"][0]
    stale, reads = _record(harness), []
    _lose_plan_record(harness.drive)
    second = harness.install({"s1": PENDING})
    _write(ctx, ask=["s1"])
    current, real = _record(harness), plan_record.load_plan_record

    def read(root, task_id):  # the callback's own read, then any later one
        reads.append(task_id)
        if len(reads) > 1 and second_read == "busy":
            raise StoreBusy("the plan record is busy after the callback's read")
        return copy.deepcopy(stale) if len(reads) == 1 and displaced == "read_before_the_replacement" else real(root, task_id)

    announcements = []
    operation = stale["asks"][0]["participants"][0].get("operation_id", "")
    with monkeypatch.context() as race:
        race.setattr(plan_record, "load_plan_record", read)
        race.setattr(plan_ask, "_announce_reply", lambda _ctx, _participant, facts: announcements.append(facts["status"]))
        plan_ask.settle_released_reply(ctx, request=old, task_id="task-1", slot=slot, settled_wave={"s1": "ok"},
                                       actor=_answer(slot, "Old council.", operation_id=operation))
    assert announcements == []  # a guarded write that lands nowhere never announces an answer
    assert reads == ["task-1"]
    assert _record(harness) == current and _mailbox_entries(harness.drive, "task-1") == []

    def ledger_seat(record_id):
        return next(row for row in load_record(harness.drive, record_id)["rows"] if row["seat_id"] == "s1")["status"]

    assert ledger_seat(current["asks"][0]["record_id"]) == "pending"
    if displaced != "earlier_version":  # an earlier version's request captured no ledger record id
        own = old.reconciliation_identity["plan_record_id"]
        original = load_record(harness.drive, own)
        [seat] = original["rows"]
        assert seat["status"] == "responded" and len([ref for ref in seat["source_refs"] if ref["role"] == "response"]) == 1
        if displaced == "own_dispatch" and second_read == "readable":
            assert seat["usd"] is None
            for cost, known in ((0.25, 0.25), (None, 0.25), (0, 0), (None, 0), (0.30, 0.30)):
                plan_ask.settle_released_reply(ctx, request=old, task_id="task-1", slot=slot, settled_wave={"s1": "ok"},
                                               actor=_answer(slot, "Old council.", operation_id=operation, usage={"cost": cost}))
                revised = load_record(harness.drive, own)
                [refined] = revised["rows"]
                assert refined["operation_id"] == operation and refined["usd"] == known
                assert refined["source_refs"] == seat["source_refs"]
                assert revised["cost"]["usd"] == known and not revised["cost"]["unknown"]
                assert revised["revision"] == original["revision"] + int(cost is not None)
                original = revised
            assert _record(harness) == current and _mailbox_entries(harness.drive, "task-1") == []
    request, later_slot = second.calls[0]["request"], second.calls[0]["slots"][0]
    plan_ask.settle_released_reply(ctx, request=request, task_id="task-1", actor=_answer(later_slot, "Second council."),
                                   slot=later_slot, settled_wave={"s1": "ok"})
    ask = _record(harness)["asks"][0]
    assert ask["participants"][0]["reply"]["prose"] == "Second council." and ask["completion_announced"]
    assert [frame["msg_id"] for frame in _mailbox_entries(harness.drive, "task-1")] == [f"plan-complete:task-1:a1:{ask['record_id']}"]


@pytest.mark.parametrize("route", ["api", "session"])
def test_displaced_released_masked_reply_keeps_its_exact_source_and_cost(harness, monkeypatch, route):
    """The released actor's own masked producer receipt must settle the old ledger even when Plan reuses a1."""
    from dataclasses import replace

    from ouroboros import review_ledger, review_substrate, task_store
    from ouroboros.observability import read_call_payload
    from ouroboros.review_dispatch import review_operation_binding

    h, ctx = harness, harness.make_ctx()
    task = ctx.task_id
    h.state["slots"] = _slots(("s1", "cursor=grok", "session") if route == "session" else ("s1", "m/a"))
    first = h.install({"s1": PENDING})

    def release(request, *, reserved_operations, bind_pending_invocation=None, **kwargs):
        if bind_pending_invocation is None:
            operation = reserved_operations["s1"]
        else:
            operation = "first-session-operation"
            bind_pending_invocation("s1", operation, "first-invocation")
        reply = first(request, **kwargs)
        reply.actors[0]["operation_id"] = operation
        return reply

    monkeypatch.setattr(review_substrate, "run_review_request", release)
    _write(ctx, ask=["s1"])
    request, slot = first.calls[0]["request"], first.calls[0]["slots"][0]
    [old_ask] = _record(h)["asks"]
    [pending] = old_ask["participants"]
    assert pending["status"] == "pending"
    operation, own = pending["operation_id"], old_ask["record_id"]
    binding = review_operation_binding(request, slot, operation)
    if route == "session":
        assert pending["pending_invocation_id"] == "first-invocation"
        binding["pending_invocation_id"] = pending["pending_invocation_id"]

    _lose_plan_record(h.drive)
    second = h.install({"s1": PENDING})
    _write(ctx, ask=["s1"])
    current = _record(h)
    newer = current["asks"][0]
    assert newer["ask_id"] == old_ask["ask_id"] == "a1" and newer["retry_key"] != old_ask["retry_key"]
    assert newer["participants"][0]["operation_id"] != operation
    signature = task_store.signature(h.drive, task)
    old_before, new_before = (review_ledger.load_record(h.drive, rid) for rid in (own, newer["record_id"]))

    monkeypatch.delenv("OUROBOROS_OBSERVABILITY_KEEP_RAW", raising=False)
    original = _reply("First council only.", objections=[("rollback", "https://example.test/login?token=example")])
    actor = ReviewActorRecord(slot_id="s1", model=slot.model, status="ok", raw_text=original, operation_id=operation,
                              operation_state="settled", usage={"cost": 0.25}, recovery_binding=binding)
    actor.response_ref = review_substrate.ReviewCoordinator(drive_root=h.drive)._persist_producer_outcome(
        request, actor, operation, request.call_type, {"message": {"content": original}})
    manifest, body, _ = read_call_payload(h.drive, task_id=task, call_id=actor.response_ref["call_id"])
    assert manifest["producer_complete"] and manifest["review_operation_binding"] == binding
    assert "token=***REDACTED***" in body["message"]["content"] and "token=example" not in body["message"]["content"]
    sha = manifest["plan_original"]["sha256"]
    progress = list(h.progress)

    def publish(result):
        plan_ask.settle_released_reply(ctx, request=request, task_id=task, actor=result, slot=slot,
                                       settled_wave={"s1": "ok"}, settled_actors={"s1": {"actor": result, "slot": slot}})

    publish(replace(actor, recovery_binding={**binding, "request_key": "different-dispatch"}))
    assert review_ledger.load_record(h.drive, own) == old_before
    publish(actor)
    settled = review_ledger.load_record(h.drive, own)
    [seat] = settled["rows"]
    assert (seat["status"], seat["operation_id"], seat["usd"]) == ("responded", operation, 0.25)
    assert seat["intention"]["objections"] == ["rollback"]
    assert settled["cost"]["usd"] == 0.25 and not settled["cost"]["unknown"]
    assert review_ledger.read_selected_source(h.drive, task, own, "s1", role="response", part="intention", sha256=sha) == original.encode()
    publish(actor)
    assert review_ledger.load_record(h.drive, own) == settled

    def reopen(record):
        record["rows"][0].update(operation_id="old-council-successor", superseded_operation_ids=[operation])
        return record

    successor = review_ledger.revise_record(h.drive, own, reopen)
    publish(actor)
    assert review_ledger.load_record(h.drive, own) == successor
    assert review_ledger.load_record(h.drive, newer["record_id"]) == new_before
    assert _record(h) == current and task_store.signature(h.drive, task) == signature
    assert h.progress == progress and not _mailbox_entries(h.drive, task)
    assert len(first.calls) == len(second.calls) == 1


def test_a_displaced_councils_unwritten_frame_releases_no_claim_of_the_later_council(harness, monkeypatch):
    """The earlier council claimed its frame; while that write is under way the record is lost and the later ``a1``
    settles and announces itself; the earlier write then fails. Releasing the unwritten claim for a retry must not
    reopen the later council's announced completion."""
    first = harness.install({"s1": PENDING})
    ctx = harness.make_ctx()
    _write(ctx, ask=["s1"])
    old, slot = first.calls[0]["request"], first.calls[0]["slots"][0]
    real_write, writes = owner_mailbox.write_task_message, []

    def replaced_meanwhile(*args, **kwargs):
        writes.append(kwargs["msg_id"])
        if len(writes) > 1:  # the later council's own frame
            return real_write(*args, **kwargs)
        _lose_plan_record(harness.drive)
        second = harness.install({"s1": PENDING})
        _write(ctx, ask=["s1"])
        request, later_slot = second.calls[0]["request"], second.calls[0]["slots"][0]
        plan_ask.settle_released_reply(ctx, request=request, task_id="task-1", actor=_answer(later_slot, "Second council."),
                                       slot=later_slot, settled_wave={"s1": "ok"})
        raise OSError("completion writer unavailable")

    monkeypatch.setattr(owner_mailbox, "write_task_message", replaced_meanwhile)
    plan_ask.settle_released_reply(ctx, request=old, task_id="task-1", actor=_answer(slot, "Old council."), slot=slot,
                                   settled_wave={"s1": "ok"})
    ask = _record(harness)["asks"][0]
    assert ask.get("completion_announced") and ask["participants"][0]["reply"]["prose"] == "Second council."
    assert [frame["msg_id"] for frame in _mailbox_entries(harness.drive, "task-1")] == [f"plan-complete:task-1:a1:{ask['record_id']}"]


def test_a_council_displaced_between_its_read_and_its_locked_claim_claims_nothing(harness, monkeypatch):
    """Its reply lands and its read still sees its own ask; the record is then lost and the later ``a1`` recorded before
    its completion claim takes the record lock. The claim compares the dispatch under that lock: the later council's
    pending seat, which this callback's custody wave also names, is never announced, and nothing is written."""
    from ouroboros import task_store

    first = harness.install({"s1": PENDING})
    ctx = harness.make_ctx()
    _write(ctx, ask=["s1"])
    old, slot = first.calls[0]["request"], first.calls[0]["slots"][0]
    real_claim, later = plan_record.claim_ask_completion, {}

    def replaced_before_the_lock(*args, **kwargs):
        _lose_plan_record(harness.drive)
        harness.install({"s1": PENDING})
        _write(ctx, ask=["s1"])
        later.update(record=_record(harness), signature=task_store.signature(harness.drive, "task-1"))
        return real_claim(*args, **kwargs)

    monkeypatch.setattr(plan_record, "claim_ask_completion", replaced_before_the_lock)
    plan_ask.settle_released_reply(ctx, request=old, task_id="task-1", actor=_answer(slot, "Old council."), slot=slot,
                                   settled_wave={"s1": "ok"})
    [ask] = later["record"]["asks"]
    assert ask["record_id"] != old.reconciliation_identity["plan_record_id"] and ask["participants"][0]["status"] == "pending"
    assert task_store.signature(harness.drive, "task-1") == later["signature"] and _record(harness) == later["record"]
    assert not ask.get("completion_announced") and _mailbox_entries(harness.drive, "task-1") == []


def test_a_claim_or_release_finding_nothing_of_its_dispatch_writes_nothing(harness):
    """Under the record lock a completion claim or release that finds no ask of its dispatch, or nothing to change,
    writes nothing: no task row or plan record is recreated and an ask it leaves as it was is not rewritten."""
    from ouroboros import task_store

    sub = harness.install({"s1": PENDING, "s2": PENDING})
    ctx = harness.make_ctx()
    root = plan_ask.state_location(ctx)[0]
    _write(ctx, ask=["s1", "s2"])
    key = sub.calls[0]["request"].retry_key

    def untouched(task_id, act):
        before = task_store.signature(root, task_id)
        assert act() is None
        return task_store.signature(root, task_id) == before

    # Its own ask: a claim not taken (s2 neither settled nor in custody) and a release with no claim to release.
    assert untouched("task-1", lambda: plan_record.claim_ask_completion(root, "task-1", "a1", {"s1": "ok"}, retry_key=key))
    assert untouched("task-1", lambda: plan_record.release_ask_completion(root, "task-1", "a1", retry_key=key))
    _lose_plan_record(root)
    for dispatch in (key, ""):  # a lost record is never recreated, by an addressed or an earlier-schema callback
        assert untouched("task-1", lambda: plan_record.claim_ask_completion(root, "task-1", "a1", {"s1": "ok", "s2": "ok"},
                                                                             retry_key=dispatch))
        assert untouched("task-1", lambda: plan_record.release_ask_completion(root, "task-1", "a1", retry_key=dispatch))
    assert "plan_record" not in task_store.read_document(root, "task-1")
    assert untouched("task-9", lambda: plan_record.claim_ask_completion(root, "task-9", "a1", {}))  # no task row at all
    assert untouched("task-9", lambda: plan_record.release_ask_completion(root, "task-9", "a1"))
    assert task_store.signature(root, "task-9") is None


@pytest.mark.parametrize("ack", ["lost", "returned"])
@pytest.mark.parametrize("replaced", [True, False, None])  # lost with replacement, normal, lost without replacement
def test_an_asks_receipt_names_its_own_dispatch_when_a_later_ask_holds_its_number(harness, replaced, ack):
    """#4928 at the receipt: while the ask is sent its record is lost and a later council recorded as ``a1`` runs under
    its own receipt. The call's receipt keeps this dispatch's number AND ledger record id with its outcome unknown, its
    summary names none of the later council's seats, and the finish's plan-record proof gives that council no quota
    Continue. With its row in place (``replaced=False``) the same call is that row's receipt."""
    from ouroboros import review_ledger
    from ouroboros.loop_tool_execution import _typed_result_metadata
    from ouroboros.task_finalization import _prior_tools_allow_quota_continue

    ctx = harness.make_ctx()
    _write(ctx)

    def send(_request):
        if replaced:
            _replace_lost_a1(harness.drive)
        elif replaced is None:
            _lose_plan_record(harness.drive)
        if ack == "lost":
            raise OSError("synthetic lost hand-off acknowledgment")
        return CLEAN

    sub = harness.install({"s1": send})
    text, result = _call(ctx, ask=["s1"])
    own, summary = sub.calls[0]["request"].reconciliation_identity["plan_record_id"], text.split("\n\n", 1)[0]
    row = {"tool": "plan_task", **_typed_result_metadata("plan_task", text, False, result)}
    proven = _prior_tools_allow_quota_continue([row], (harness.drive, "task-1"))
    assert (result.meta["plan_ask_id"], result.meta["plan_ask_record"]) == ("a1", own), result.meta
    assert [ask["record_id"] for ask in _record(harness)["asks"]] == (["rl-replacement"] if replaced else [own] if replaced is False else [])
    if replaced is not False:
        assert result.meta["operation_outcome"] == "unknown" and not proven, (result.meta, summary)
        assert "dispatch outcome unknown" in summary and "s9" not in summary and "m/replacement" not in summary, summary
        assert "A new ask may pay twice" in summary and "Awaiting dispatch confirmation" not in summary
        assert result.meta["plan_revision"] == 0 and result.meta["plan_pending_asks"] == int(bool(replaced))
    else:
        assert result.meta["operation_outcome"] == ("completed" if ack == "returned" else "unknown")
        assert proven is (ack == "returned") and summary.startswith("Ask a1 on ") and "s1" in summary, summary
    [seat] = review_ledger.load_record(harness.drive, own)["rows"]
    replies = [ref for ref in seat["source_refs"] if ref["role"] == "response"]
    if ack == "returned":
        [reply] = replies
        assert review_ledger.read_source(harness.drive, "task-1", reply) == CLEAN.encode("utf-8")
        assert seat["status"] == "responded" and seat["usd"] == 0.01
    else:
        assert seat["status"] == "pending" and seat["usd"] is None and not replies
    assert len(sub.calls) == 1 and not _mailbox_entries(harness.drive, "task-1")


def test_displacement_at_the_barrier_uses_the_locked_snapshot_even_if_the_old_ask_looked_complete(harness, monkeypatch):
    """One seat is already answered before the barrier; the other answers concurrently just before the
    final compare-and-set. That write finds a replacement `a1` with the SAME seat, not a completed ask."""
    from ouroboros import review_ledger
    from ouroboros.loop_tool_execution import _typed_result_metadata
    from ouroboros.store import StoreBusy
    from ouroboros.task_finalization import _prior_tools_allow_quota_continue

    h, ctx = harness, harness.make_ctx()
    s1 = h.state["slots"][0]
    _write(ctx)

    at_barrier = False

    def reply_before_barrier(request, slot, prose):
        # Another collector already linked this result, without claiming a completion frame.
        actor = _answer(slot, prose, operation_id=f"op-{slot.slot_id}-1", usage={"cost": 0.01})
        plan_ask.record_reply(None, state_root=h.drive, task_id="task-1", ask_id="a1", seat_id=slot.slot_id,
                             row=plan_ask._actor_row(actor, slot), retry_key=request.retry_key)
        return _reply(prose)

    def second(_request):
        nonlocal at_barrier
        at_barrier = True
        return _reply("Second seat.")

    real_update, real_read = plan_record.update_participant, plan_record.load_plan_record
    later = {}

    def replace_at_last_write(root, task_id, **kwargs):
        if at_barrier and kwargs["seat_id"] == "s2" and kwargs["facts"].get("reply_ref"):
            old = real_read(root, task_id)
            assert [p["status"] for p in old["asks"][0]["participants"]] == ["answered", "pending"]
            # Leave the second seat pending until the barrier's unlocked read has taken its snapshot.
            # A second collector then accepts this exact reply, before the old ask is displaced.
            settled = real_update(root, task_id, **{**kwargs, "on_reply": None})
            assert [p["status"] for p in settled["asks"][0]["participants"]] == ["answered", "answered"]
            later["record"] = _replace_lost_a1(root, task_id, seat_id="s2")
        return real_update(root, task_id, **kwargs)

    def read(root, task_id):
        if later:
            raise StoreBusy("no further read after the compare-and-set returned its observed snapshot")
        return real_read(root, task_id)

    sub = h.install({"s1": lambda request: reply_before_barrier(request, s1, "First seat."), "s2": second})
    with monkeypatch.context() as race:
        race.setattr(plan_record, "update_participant", replace_at_last_write)
        race.setattr(plan_record, "load_plan_record", read)
        text, result = _call(ctx, ask=["s1", "s2"])
    own = sub.calls[0]["request"].reconciliation_identity["plan_record_id"]
    assert later  # the compare-and-set was reached; an unchanged answered observation does not count
    assert (result.meta["plan_ask_id"], result.meta["plan_ask_record"], result.meta["operation_outcome"]) == ("a1", own, "unknown")
    summary, _, plan = text.partition("\n\n")
    assert "dispatch outcome unknown" in summary and "A new ask may pay twice" in summary and "m/replacement" in plan
    row = {"tool": "plan_task", **_typed_result_metadata("plan_task", text, False, result)}
    assert not _prior_tools_allow_quota_continue([row], (h.drive, "task-1"))
    assert _record(h) == later["record"] and len(sub.calls) == 1 and not _mailbox_entries(h.drive, "task-1")
    own_record = review_ledger.load_record(h.drive, own)
    for seat, prose in zip(own_record["rows"], ("First seat.", "Second seat.")):
        [ref] = [value for value in seat["source_refs"] if value["role"] == "response"]
        assert seat["status"] == "responded" and seat["usd"] == 0.01
        assert review_ledger.read_source(h.drive, "task-1", ref) == _reply(prose).encode("utf-8")


@pytest.mark.parametrize("second_state", ["two-ready-replies", "next-seat-still-pending", "masked", "masked-superseded"])
def test_a_displacement_on_the_first_reply_keeps_its_barrier_snapshot(harness, monkeypatch, second_state):
    """After the first locked write sees another a1, even an unreadable Plan cannot cost us the receipt
    or any of the other replies returned at this barrier. A pending echo has no Plan write left to do."""
    from ouroboros import review_ledger, task_store
    from ouroboros.loop_tool_execution import _typed_result_metadata
    from ouroboros.observability import read_call_payload
    from ouroboros.plan_intention_ledger import producer_answer
    from ouroboros.review_dispatch import review_operation_binding
    from ouroboros.review_substrate import ReviewCoordinator
    from ouroboros.store import StoreBusy
    from ouroboros.task_finalization import _prior_tools_allow_quota_continue

    h, ctx = harness, harness.make_ctx()
    _write(ctx)
    first, second = _reply("First seat."), _reply("Second seat.")
    pending = second_state == "next-seat-still-pending"
    masked = second_state in {"masked", "masked-superseded"}
    if masked:
        monkeypatch.delenv("OUROBOROS_OBSERVABILITY_KEEP_RAW", raising=False)
        second = _reply("Second seat.", objections=[("followup", "https://example.test/login?token=example")])
    later, reads, writes, announcements, invalidations = {}, [], [], [], []
    real_update, real_read = plan_record.update_participant, plan_record.load_plan_record
    real_reference = plan_ask._reference
    producer = {}

    def masked_reply(request):
        slot = h.state["slots"][1]
        [ask] = real_read(h.drive, "task-1")["asks"]
        operation = ask["participants"][1]["operation_id"]  # the API address reserved by the real ask
        actor = ReviewActorRecord(slot_id="s2", model=slot.model, status="ok", raw_text=second,
                                  operation_id=operation, operation_state="settled", usage={"cost": 0.02},
                                  recovery_binding=review_operation_binding(request, slot, operation))
        ref = ReviewCoordinator(drive_root=h.drive)._persist_producer_outcome(
            request, actor, operation, request.call_type, {"message": {"content": actor.raw_text}})
        producer.update(operation_id=operation, response_ref=ref, record_id=ask["record_id"])
        return {"raw_text": second, "usage": actor.usage, "response_ref": ref, "operation_id": operation}

    sub = h.install({"s1": first, "s2": masked_reply if masked else PENDING if pending else {
        "raw_text": second, "usage": {"cost": 0.02}}})

    def replace_at_first_reply(root, task_id, **kwargs):
        if not later and kwargs["seat_id"] == "s1" and kwargs["facts"].get("reply_ref"):
            assert [p["status"] for p in real_read(root, task_id)["asks"][0]["participants"]] == ["pending", "pending"]
            later["record"] = _replace_lost_a1(root, task_id, seat_id="s2")
            later["signature"] = task_store.signature(root, task_id)
            if masked:
                replacement = later["record"]["asks"][0]
                original = review_ledger.load_record(root, producer["record_id"])
                later["replacement_ledger"] = review_ledger.write_record(root, {
                    **original, "record_id": replacement["record_id"], "review_wave_id": replacement["retry_key"],
                    "subject": {**original["subject"], "plan_revision": None},
                    "rows": [{**original["rows"][1], "operation_id": "op-replacement", "source_refs": []}],
                })
            if second_state == "masked-superseded":
                # Simulate the original ledger's seat already having been reopened by a successor.
                def reopen(record):
                    record["rows"][1].update(operation_id="op-successor", superseded_operation_ids=[producer["operation_id"]])
                    return record

                later["ledger"] = review_ledger.revise_record(root, producer["record_id"], reopen)
        writes.append(kwargs["seat_id"])
        return real_update(root, task_id, **kwargs)

    def read(root, task_id):
        if later:
            reads.append(task_id)
            raise StoreBusy("the Plan is unreadable after the first reply saw its replacement")
        return real_read(root, task_id)

    def reference(*args):
        if later:
            invalidations.append(args[2])
        return real_reference(*args)

    with monkeypatch.context() as fault:
        fault.setattr(plan_record, "load_plan_record", read)
        fault.setattr(plan_record, "update_participant", replace_at_first_reply)
        fault.setattr(plan_ask, "_announce_reply", lambda *_: announcements.append(True))
        fault.setattr(plan_ask, "_reference", reference)
        text, result = _call(ctx, ask=["s1", "s2"])
    assert not reads and writes == ["s1"] and not announcements and not invalidations
    own = sub.calls[0]["request"].reconciliation_identity["plan_record_id"]
    assert (result.meta["plan_ask_id"], result.meta["plan_ask_record"], result.meta["operation_outcome"]) == ("a1", own, "unknown")
    summary, _, plan = text.partition("\n\n")
    assert "dispatch outcome unknown" in summary and "A new ask may pay twice" in summary
    assert "Awaiting dispatch confirmation" not in summary and "m/replacement" not in summary and "m/replacement" in plan
    row = {"tool": "plan_task", **_typed_result_metadata("plan_task", text, False, result)}
    assert not _prior_tools_allow_quota_continue([row], (h.drive, "task-1"))
    assert _record(h) == later["record"] and task_store.signature(h.drive, "task-1") == later["signature"]
    assert len(sub.calls) == 1 and not _mailbox_entries(h.drive, "task-1")

    ledger = review_ledger.load_record(h.drive, own)
    seats = ledger["rows"]
    assert [seat["seat_id"] for seat in seats] == ["s1", "s2"]
    if masked:
        assert review_ledger.load_record(h.drive, later["replacement_ledger"]["record_id"]) == later["replacement_ledger"]
        assert "token=example" not in text
        operation, ref = producer["operation_id"], producer["response_ref"]
        manifest, payload, _ = read_call_payload(h.drive, task_id="task-1", call_id=ref["call_id"])
        assert manifest["producer_complete"] and manifest["plan_original"] == ref["plan_original"]
        assert "token=***REDACTED***" in payload["message"]["content"] and "token=example" not in payload["message"]["content"]
        source, exact = producer_answer(h.drive, "task-1", own, "s2", operation,
                                        {"response_ref": {**ref, "producer_projection": True}})
        assert exact == second
        if second_state == "masked-superseded":
            assert ledger == later["ledger"]  # the successor's seat and cost are undisturbed
        else:
            assert seats[1]["operation_id"] == operation
            assert [r for r in seats[1]["source_refs"] if r["role"] == "response"] == [source]
            assert ledger["cost"]["usd"] == 0.03 and not ledger["cost"]["unknown"]
    expected = [(first, 0.01), (None, None) if pending or second_state == "masked-superseded" else (second, 0.02)]
    for seat, (answer, usd) in zip(seats, expected):
        refs = [ref for ref in seat["source_refs"] if ref["role"] == "response"]
        assert seat["status"] == ("pending" if answer is None else "responded") and seat["usd"] == usd
        assert [review_ledger.read_source(h.drive, "task-1", ref) for ref in refs] == ([] if answer is None else [answer.encode("utf-8")])


@pytest.mark.parametrize("own_row", [True, False])
def test_a_receipt_without_its_own_row_is_unknown_whatever_its_seats_said(harness, own_row):
    """A continuation whose chosen seats were all classified (``operation_unknown=False``, e.g. none sent) keeps its own
    pair; with that row gone from the record it read last, its outcome is unknown, never completed."""
    from ouroboros.tools import plan_review
    from ouroboros.tools.tool_result import _install_tool_result_sidecar, _published_tool_result, _restore_tool_result_sidecar

    sub = harness.install({"s1": CLEAN})
    ctx = harness.make_ctx()
    _write(ctx, ask=["s1"])
    own, sentinel = sub.calls[0]["request"].reconciliation_identity["plan_record_id"], object()
    if not own_row:
        _replace_lost_a1(harness.drive)
    token = _install_tool_result_sidecar(ctx, sentinel)
    try:
        plan_review._publish(ctx, _record(harness), effect="continue", notes=[], ask_id="a1", ask_record=own,
                             operation_unknown=False)
        meta = _published_tool_result(ctx, sentinel).meta
    finally:
        _restore_tool_result_sidecar(token)
    assert (meta["plan_ask_id"], meta["plan_ask_record"], meta["operation_outcome"]) == (
        "a1", own, "completed" if own_row else "unknown")


def test_a_siblings_copy_finding_its_ask_displaced_ends_the_callback_before_any_fallback_frame(harness, monkeypatch):
    """The callback's read sees its own ask; while it records a sibling from custody's copy the record is lost and a later
    ``a1`` recorded. That write finding the ask displaced is as final as a first answer: a completion claim failing
    afterwards never becomes the unreadable-store fallback's frame."""
    from ouroboros.store import StoreBusy

    sub = harness.install({"s1": PENDING, "s2": PENDING})
    ctx = harness.make_ctx()
    _write(ctx, ask=["s1", "s2"])
    request, slots = sub.calls[0]["request"], {slot.slot_id: slot for slot in sub.calls[0]["slots"]}
    real_reply, absorbed = plan_ask.record_reply, []

    def sibling_after_the_loss(usage_ctx, **kw):
        if usage_ctx is None:  # custody's copy of the sibling, after the callback's matched read
            _replace_lost_a1(harness.drive)
            absorbed.append(real_reply(usage_ctx, **kw))
            return absorbed[-1]
        return real_reply(usage_ctx, **kw)

    def claim_busy(*_args, **_kwargs):
        raise StoreBusy("the plan record is busy at the completion claim")

    monkeypatch.setattr(plan_ask, "record_reply", sibling_after_the_loss)
    monkeypatch.setattr(plan_record, "claim_ask_completion", claim_busy)
    plan_ask.settle_released_reply(ctx, request=request, task_id="task-1", actor=_answer(slots["s1"], "First seat."),
                                   slot=slots["s1"], settled_wave={"s1": "ok", "s2": "ok"},
                                   settled_actors={"s2": {"actor": _answer(slots["s2"], "Second seat.", operation_id="op-s2-1"),
                                                          "slot": slots["s2"]}})
    assert absorbed == [None] and _mailbox_entries(harness.drive, "task-1") == []
    assert [ask["record_id"] for ask in _record(harness)["asks"]] == ["rl-replacement"]


@pytest.mark.parametrize("displaced_seat", ["s1", "s2"])
def test_a_reply_reference_write_observing_a_displaced_ask_does_not_send_a_fallback_frame(harness, monkeypatch, displaced_seat):
    from ouroboros.review_ledger import load_record
    from ouroboros.store import StoreBusy

    seat_ids = ["s1"] if displaced_seat == "s1" else ["s1", "s2"]
    sub = harness.install(dict.fromkeys(seat_ids, PENDING))
    ctx = harness.make_ctx()
    _write(ctx, ask=seat_ids)
    request, slots = sub.calls[0]["request"], {slot.slot_id: slot for slot in sub.calls[0]["slots"]}
    update, load, claim = plan_record.update_participant, plan_record.load_plan_record, plan_record.claim_ask_completion
    link_observations = []

    def lose_before_link(root, task_id, **kwargs):
        if kwargs["seat_id"] == displaced_seat and kwargs["facts"].get("reply_ref"):
            _replace_lost_a1(root, task_id)
            observed = update(root, task_id, **kwargs)
            link_observations.extend(ask["record_id"] for ask in observed["asks"])
            return observed
        return update(root, task_id, **kwargs)

    def busy_after_link(read_or_claim):
        def call(*args, **kwargs):
            if link_observations:
                raise StoreBusy("the store is busy after the reply reference write")
            return read_or_claim(*args, **kwargs)
        return call

    with monkeypatch.context() as race:
        race.setattr(plan_record, "update_participant", lose_before_link)
        race.setattr(plan_record, "load_plan_record", busy_after_link(load))
        race.setattr(plan_record, "claim_ask_completion", busy_after_link(claim))
        plan_ask.settle_released_reply(ctx, request=request, task_id="task-1", actor=_answer(slots["s1"], "Old council."),
                                       slot=slots["s1"], settled_wave=dict.fromkeys(seat_ids, "ok"),
                                       settled_actors={sid: {"actor": _answer(slots[sid], "Sibling answer.", operation_id=f"op-{sid}-1"),
                                                              "slot": slots[sid]} for sid in seat_ids[1:]})
    assert link_observations == ["rl-replacement"]
    new_ask = _record(harness)["asks"][0]
    assert new_ask["record_id"] == "rl-replacement" and new_ask["participants"][0]["status"] == "pending"
    original = load_record(harness.drive, request.reconciliation_identity["plan_record_id"])
    assert [r["status"] for r in original["rows"]] == ["responded"] * len(seat_ids)
    assert _mailbox_entries(harness.drive, "task-1") == []


def test_a_displaced_dispatchs_write_ahead_address_binds_nothing_into_the_later_ask(harness, monkeypatch):
    """A session seat's write-ahead invocation address of the council the lost record held, bound after the loss
    or after the later ``a1`` was recorded, is refused (so that turn is never sent); the later council binds its own."""
    import ouroboros.review_substrate as rs
    from ouroboros.task_store import read_document

    harness.state["slots"] = _slots(("s2", "cursor=grok", "session"))
    binders, refused = [], []

    def install(answers):
        sub = harness.install(answers)

        def run(request, **kwargs):
            binders.append(kwargs.get("bind_pending_invocation"))
            return sub(request, **kwargs)

        monkeypatch.setattr(rs, "run_review_request", run)

    def earlier_binds_now(_request):  # the later ask's row exists, its own turn not yet addressed
        try:
            binders[0]("s2", "op-earlier", "tok-earlier")
        except plan_record.PlanRecordInvalid as exc:
            refused.append(str(exc))
        return PENDING

    ctx = harness.make_ctx()
    install({"s2": PENDING})
    _write(ctx, ask=["s2"])
    _lose_plan_record(harness.drive)
    with pytest.raises(plan_record.PlanRecordInvalid):  # lost, not yet replaced: refused, nothing written
        binders[0]("s2", "op-earlier", "tok-earlier")
    assert "plan_record" not in read_document(harness.drive, "task-1")
    install({"s2": earlier_binds_now})
    _write(ctx, ask=["s2"])
    [seat] = _record(harness)["asks"][0]["participants"]
    assert len(refused) == 1 and "no longer holds this dispatch" in refused[0], refused
    assert seat.get("pending_invocation_id") is None and seat["operation_id"] != "op-earlier"
    binders[1]("s2", seat["operation_id"], "tok-later")
    assert _record(harness)["asks"][0]["participants"][0]["pending_invocation_id"] == "tok-later"


def test_a_callback_whose_ask_was_lost_after_its_read_writes_and_promises_nothing(harness, monkeypatch):
    """#4928's loss before any later ask: the record goes between the callback's read and its locked write. The
    settlement writes no seat, claim or frame and promises no $0 collection of an ask that is gone (its reply stays
    in its own custody); an earlier version's unaddressed write into the lost ask keeps its refusal."""
    sub = harness.install({"s1": PENDING})
    ctx = harness.make_ctx()
    _write(ctx, ask=["s1"])
    request, slot, stale = sub.calls[0]["request"], sub.calls[0]["slots"][0], _record(harness)
    _lose_plan_record(harness.drive)
    real, reads = plan_record.load_plan_record, []

    def read_before_the_loss(root, task_id):
        reads.append(task_id)
        return copy.deepcopy(stale) if len(reads) == 1 else real(root, task_id)

    monkeypatch.setattr(plan_record, "load_plan_record", read_before_the_loss)
    plan_ask.settle_released_reply(ctx, request=request, task_id="task-1", actor=_answer(slot, "Old council."), slot=slot,
                                   settled_wave={"s1": "ok"})
    assert reads and _record(harness)["asks"] == [] and _mailbox_entries(harness.drive, "task-1") == []
    assert not [line for line in harness.progress if "could not take it" in line], harness.progress
    with pytest.raises(plan_record.PlanRecordInvalid, match="no participant"):
        plan_record.update_participant(plan_ask.state_location(ctx)[0], "task-1", ask_id="a1", seat_id="s1",
                                       facts={"status": "answered"})


@pytest.mark.parametrize("continued", [False, True])
def test_an_earlier_version_ask_keeps_its_exact_frame_id(harness, continued):
    """An ask dispatched before its key named its ledger record keeps the frame id it always had, an explicit
    continuation's own suffix included."""
    ctx = harness.make_ctx()
    request = _earlier_version_ask(ctx, {"operation_id": "op-2", "superseded_operation_ids": ["op-1"]} if continued else None)
    slot = _slots(("s1", "m/a"))[0]
    plan_ask.settle_released_reply(ctx, request=request, task_id="task-1", slot=slot, settled_wave={"s1": "ok"},
                                   actor=_answer(slot, "Earlier council.", operation_id="op-2" if continued else ""))
    assert _record(harness)["asks"][0]["participants"][0]["reply"]["prose"] == "Earlier council."
    assert [frame["msg_id"] for frame in _mailbox_entries(harness.drive, "task-1")] == [
        "plan-complete:task-1:a1" + (":op-2" if continued else "")]

"""Continue at the boundaries between a claim, a saved queue and a successor's receipt.

test_batch4_launch_completion checks the offer after a failed snapshot. Here we interrupt
publication itself to race retries, controls and stops against each write and its rollback.
"""

import sqlite3

import pytest

from ouroboros import owner_model, task_results
from ouroboros.owner_continue import successor_id
from ouroboros.store import StoreBusy, StoreError, StoreLost
from ouroboros.utils import JsonDamaged
from supervisor import continuation_admission as admission
from tests._budget_pause_exact_helpers import _install_queue
from tests._owner_continue_helpers import NONCE, _interrupted
from tests._task_settings_helpers import isolated_runtime as isolated_runtime, save_owner


PRED = "pred-1"
NEXT = successor_id(PRED, NONCE)
FAST = {"source": "room", "tier": "fast"}


@pytest.fixture
def host(isolated_runtime, monkeypatch):
    queue, _, _ = _install_queue(isolated_runtime, monkeypatch)
    save_owner({"OUROBOROS_MODEL": "openai::a"})
    _interrupted(isolated_runtime, task_attempt=1, metadata={"lead": {"source": "main"}, "processing": FAST})
    return queue


def _press():
    return admission.admit_continuation(PRED, action_nonce=NONCE)


def _result(q, tid=NEXT):
    return task_results.load_task_result(q.DRIVE_ROOT, tid, strict=True)


def _admissions(host):
    from ouroboros.utils import iter_jsonl_objects

    return [event for event in iter_jsonl_objects(host.DRIVE_ROOT / "logs" / "events.jsonl")
            if event.get("type") == "owner_continue_admitted" and event.get("predecessor_task_id") == PRED]


def _restore():
    return owner_model.admit_processing(PRED, {
        "request_id": "restore", "action": "processing", "processing": "", "restore_source": "default",
        "if_current": {"task_attempt": 1, "model": "openai::a", "use_local": False, **FAST,
                       "model_request_id": None, "processing_request_id": None},
    })[0]


def _running_writer(host, task_id="pred-child"):
    task_results.write_task_result(host.DRIVE_ROOT, task_id, "running", chat_id=7)
    host.RUNNING[task_id] = {"task": {"id": task_id, "chat_id": 7, "type": "task", "_attempt": 1,
                                      "root_task_id": PRED, "parent_task_id": PRED},
                             "worker_id": len(host.RUNNING), "attempt": 1}


@pytest.mark.parametrize("waiting", [True, False], ids=["writers_released", "new_pause"])
def test_scheduled_replay_before_restore_separates_admission_from_the_current_hold(host, waiting):
    from supervisor.owner_pause_control import request_owner_pause

    if waiting:
        _running_writer(host)
    first = _press()
    assert first["held"] is waiting and bool(first.get("blockers")) is waiting
    if waiting:
        host.RUNNING.pop("pred-child")
        assert admission.release_settled_continuations(PRED) == [NEXT]
    else:
        assert request_owner_pause(NEXT, request_id="new-pause")["ok"]
    assert _press()["held"] is not waiting
    receipt = _result(host)["continuation_admission"]
    assert receipt["held"] is waiting
    host.PENDING.clear()
    host.init(host.DRIVE_ROOT, restore_owed=True)
    replay = _continue_http(NONCE)
    assert replay.status_code == 200, replay.text
    body = replay.json()
    assert body["ok"] and body["replay"] and body["status"] == "scheduled" and body["successor_task_id"] == NEXT
    assert not {"held", "blockers"} & body.keys()
    assert _result(host)["continuation_admission"] == receipt and not host.PENDING and len(_admissions(host)) == 1
    assert host.restore_pending_from_snapshot() == 1
    assert [row["id"] for row in host.PENDING] == [NEXT] and "held" in _press()


@pytest.mark.parametrize("captured", [False, True], ids=["at-replay", "at-claim"])
def test_other_nonce_cannot_block_the_publishers_next_step(host, monkeypatch, captured):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import contextmanager
    from threading import Event, current_thread

    from ouroboros import owner_continue, owner_keep

    claim, lock = owner_continue.claim_on_predecessor, owner_keep.claim_lock
    publisher = current_thread()
    read, bound, held_or_done, release = Event(), Event(), Event(), Event()

    def compete(root, task, nonce, *args, **kwargs):
        if nonce != NONCE:
            read.set()  # both requests saw the unclaimed predecessor
            assert bound.wait(10)
            return claim(root, task, nonce, *args, **kwargs)
        result = claim(root, task, nonce, *args, **kwargs)
        bound.set()
        assert held_or_done.wait(10)
        return result

    @contextmanager
    def pause_contender(root, task):
        with lock(root, task) as taken:
            if taken and task == PRED and bound.is_set() and current_thread() is not publisher:
                held_or_done.set()
                assert release.wait(10)
            yield taken

    def other():
        if not captured:
            assert bound.wait(10)
        try:
            return admission.admit_continuation(PRED, action_nonce="other-press")
        finally:
            held_or_done.set()  # the loser can answer without taking the lock at all

    monkeypatch.setattr(owner_continue, "claim_on_predecessor", compete)
    monkeypatch.setattr(owner_keep, "claim_lock", pause_contender)
    with ThreadPoolExecutor(max_workers=1) as pool:
        late = pool.submit(other)
        try:
            assert not captured or read.wait(10)
            answer = _press()
        finally:
            release.set()
        refused = late.result()
    assert answer.get("ok") and answer["task_id"] == NEXT, answer
    assert refused["error"] == "already_continued" and refused["successor_task_id"] == NEXT
    assert _result(host, PRED)["continued_by"]["state"] == "admitted"
    assert [row["id"] for row in host.PENDING] == [NEXT] and len(_admissions(host)) == 1


@pytest.mark.parametrize("during", ["owner_continue_admitted", "owner_continue_rollback"])
def test_one_request_owns_the_row_until_publication_or_rollback(host, monkeypatch, during):
    publish, observed = host.publish_queue_snapshot, []

    def fail_first(reason):
        if reason == during and not observed:
            observed.append(None)  # a nested retry at this exact boundary, without sleeps
            observed[0] = (_press(), _result(host), _result(host, PRED)["continued_by"]["state"],
                           [bool(row.get("_continuation_prepared")) for row in host.PENDING])
        return reason != "owner_continue_admitted" and publish(reason=reason)

    with monkeypatch.context() as fault:
        fault.setattr(host, "publish_queue_snapshot", fail_first)
        first = _press()
    assert first["error"] == "queue_snapshot_persist_failed"
    [(retry, stored, state, holds)] = observed
    assert retry.get("error") == "continuation_unconfirmed" and retry.get("unconfirmed"), retry
    assert stored is None and state == "bound" and holds == ([True] if during == "owner_continue_admitted" else [])
    assert not host.PENDING and not host.ADMISSION_RESERVATIONS
    assert _press()["task_id"] == NEXT
    assert [row["id"] for row in host.PENDING] == [NEXT]


def test_dispatch_waits_for_the_release_on_the_first_press_and_retry(host, monkeypatch):
    from ouroboros.queue_observation import load_queue_document, queue_stamp
    from supervisor import dispatch_choice, queue_publication

    publish, choices = queue_publication._publish, []

    def intercept(capture, **kwargs):
        reason = capture["reason"]
        if reason in {"owner_continue_committed", "owner_continue_binding_recovered"}:
            assert not host._queue_lock._is_owned()
            choices.append([row["id"] for row in dispatch_choice.choose(host, 10)])
            if reason == "owner_continue_committed":
                return False
            # A newer capture can land first. The barrier then accepts that image instead of its own.
            assert host.publish_queue_snapshot(reason="another_change")
        return publish(capture, **kwargs)

    monkeypatch.setattr(queue_publication, "_publish", intercept)
    assert _press()["error"] == "queue_snapshot_persist_failed"
    [row] = host.PENDING
    assert choices == [[]] and dispatch_choice.choose(host, 10) == []
    assert _result(host, PRED)["continued_by"]["state"] == "bound" and not _admissions(host)
    retry = _press()
    assert retry["ok"] and retry["replay"] and choices == [[], []]
    saved = load_queue_document(host.DRIVE_ROOT, fresh=True)
    assert queue_stamp(saved) and not saved["pending"][0]["task"].get("_continuation_prepared")
    assert dispatch_choice.choose(host, 10) == [row] and len(_admissions(host)) == 1


def test_a_pause_during_release_still_needs_publication_before_resume(host, monkeypatch):
    from supervisor.owner_pause_control import request_owner_pause

    publish = host.publish_queue_snapshot

    def pause_then_fail(reason):
        if reason != "owner_continue_committed":
            return publish(reason=reason)
        assert request_owner_pause(NEXT, request_id="during-release")["ok"]
        assert host.resume_budget_paused_task(NEXT)["error"] == "continuation_publication_unconfirmed"
        return False

    with monkeypatch.context() as fault:
        fault.setattr(host, "publish_queue_snapshot", pause_then_fail)
        assert _press()["error"] == "queue_snapshot_persist_failed"
    with pytest.raises(owner_model.ModelActRefused) as refused:
        _restore()  # the Pause's own save could already show the release
    assert (refused.value.status, refused.value.code) == (503, "continuation_unconfirmed")
    assert host.resume_budget_paused_task(NEXT)["error"] == "continuation_publication_unconfirmed"
    assert _press()["held"] and _admissions(host)[0]["held"]
    assert host.resume_budget_paused_task(NEXT)["owner_pause_released"]


@pytest.mark.parametrize("own_tier,panic", [(False, False), (True, False), (True, True)])
def test_a_control_seed_can_finish_only_its_own_admission_after_losing_the_queue(host, monkeypatch, own_tier, panic):
    from supervisor.restart_retention import hold_after_stop

    def seed_then_fail(reason):
        if reason != "owner_continue_admitted":
            return False
        host.ensure_control_task_result(NEXT)
        if own_tier:
            owner_model.admit_processing(NEXT, {"request_id": "choice", "action": "processing", "processing": "economy"})
        if panic:
            hold_after_stop(host.PENDING[0], host.DRIVE_ROOT, "panic_hold")
        return False

    with monkeypatch.context() as fault:
        fault.setattr(host, "persist_queue_snapshot", lambda reason: None)  # the choice's mark waits for the tick
        fault.setattr(host, "publish_queue_snapshot", seed_then_fail)
        first = _press()
    assert first["error"] == "queue_snapshot_persist_failed" and first["unconfirmed"]
    [prepared] = host.PENDING
    assert prepared["_continuation_prepared"]
    host.PENDING.clear()  # crash before any snapshot reached disk
    host.init(host.DRIVE_ROOT, restore_owed=True)
    assert host.restore_pending_from_snapshot() == 0
    seed = _result(host)
    assert not host.PENDING and "continuation_admission" not in seed
    assert seed["metadata"]["continuation"]["admission"]["binding"]["successor_task_id"] == NEXT
    assert _restore()["applied"] == "on_continue"
    expected = {"source": "owner", "tier": "economy"} if own_tier else {"source": "default"}
    # A reader that knows only metadata can already recover from the seed alone.
    assert _result(host)["metadata"]["processing"] == expected
    assert "continuation_admission" not in _result(host) and not host.PENDING
    answer = _press()
    assert answer.get("task_id") == NEXT, answer
    [row] = host.PENDING
    if panic:
        assert answer["held"] and row["_budget_pause_hold"] == prepared["_budget_pause_hold"]
        assert _result(host)["resource_limit"] == seed["resource_limit"]
        assert host.resume_budget_paused_task(NEXT)["error"] == "panic_requires_owner_resume"
    assert row["metadata"]["processing"] == _result(host)["metadata"]["processing"] == expected
    if own_tier:
        assert row["owner_processing"] == _result(host)["owner_processing"] == seed["owner_processing"]
    prior = _result(host, PRED)
    assert prior["metadata"]["processing"] == {"source": "default"} and prior["continued_by"]["state"] == "admitted"
    assert prior["owner_processing"]["ending"] == {"processing": FAST, "request_id": None}
    assert _press()["replay"] and len(host.PENDING) == 1


def _only_stop_card_survives(host, monkeypatch, stop):
    from supervisor.restart_retention import hold_after_stop
    from tests._store_shared import result_signature

    def stop_before_snapshot(reason):
        if reason == "owner_continue_admitted":
            hold_after_stop(host.PENDING[0], host.DRIVE_ROOT, stop)
        return False

    with monkeypatch.context() as fault:
        fault.setattr(host, "ensure_control_task_result", lambda *_: pytest.fail("a stop must not seed separately"))
        fault.setattr(host, "publish_queue_snapshot", stop_before_snapshot)
        assert _press()["unconfirmed"]
    assert result_signature(host.DRIVE_ROOT, NEXT)[0] == 1  # the stop itself was the only card write
    [row] = host.PENDING
    assert row["_continuation_prepared"] and row["admitted_dispatch"] == "none"
    host.PENDING.clear()  # crash before any snapshot, only project_hold_result's card survived
    host.init(host.DRIVE_ROOT, restore_owed=True)
    assert host.restore_pending_from_snapshot() == 0
    assert not host.PENDING and not _admissions(host)
    return row


@pytest.mark.parametrize("stop", ["owner_restart_hold", "saved_work_hold", "panic_hold"])
def test_the_same_press_recovers_an_unissued_continue_from_its_stop_card(host, monkeypatch, stop):
    from ouroboros.control_actor import owner_door
    from ouroboros.usage_admission import task_billing_fields
    from supervisor import dispatch_choice

    row = _only_stop_card_survives(host, monkeypatch, stop)
    prior, card = _result(host, PRED), _result(host)
    assert card["reason_code"] == stop and "continuation_admission" not in card
    link = card["metadata"]["continuation"]
    assert "admission" not in link  # an older reader would confirm it even without a queue
    assert link["prepared_stop"]["binding"] == prior["continued_by"]["binding"]
    group = prior["billing_group"]
    assert card["metadata"]["billing_group"] == row["metadata"]["billing_group"] == group
    assert card["task_attempt"] == 1 and card["admitted_dispatch"] == "none"
    assert "owner_corpus" not in card["metadata"] and "owner_sources" not in card["metadata"]["continuation"]
    assert _continue_http("other-press").json()["state"] == "bound" and not host.PENDING
    assert _result(host) == card and _result(host, PRED) == prior
    expected = FAST
    if stop == "owner_restart_hold":
        assert _restore()["applied"] == "on_continue" and not host.PENDING
        expected = {"source": "default"}
    response = _continue_http(NONCE)
    assert response.status_code == 200, response.text
    answer = response.json()
    assert answer["successor_task_id"] == NEXT and answer["held"] and "blockers" not in answer
    [restored] = host.PENDING
    assert restored["id"] == NEXT and restored["_budget_pause_hold"] == row["_budget_pause_hold"]
    assert restored["metadata"]["billing_group"] == group
    assert restored["metadata"]["processing"] == _result(host)["metadata"]["processing"] == expected
    assert restored["metadata"]["owner_corpus"] == row["metadata"]["owner_corpus"]
    assert _result(host)["resource_limit"] == card["resource_limit"]
    assert _result(host)["continuation_admission"]["binding"] == prior["continued_by"]["binding"]
    assert _result(host, PRED)["continued_by"]["state"] == "admitted"
    assert _press()["replay"] and host.PENDING == [restored] and len(_admissions(host)) == 1
    assert admission.recheck_held_continuations() == [] and dispatch_choice.choose(host, 10) == []
    if stop == "panic_hold":
        assert host.resume_budget_paused_task(NEXT)["error"] == "panic_requires_owner_resume"
    with owner_door("api_task_resume"):
        assert host.resume_budget_paused_task(NEXT)["ok"]
    assert dispatch_choice.choose(host, 10) == [restored]
    # The worker pins the original group even with a different per-task limit at launch.
    billing = task_billing_fields(restored, NEXT, 5.0, host.DRIVE_ROOT, pin_initial=True)
    assert billing == {"root_limit_usd": 5.0, **group} and _result(host)["billing_group"] == group


def test_a_stop_card_with_an_unreadable_group_cannot_obtain_a_fresh_budget(host, monkeypatch):
    from tests._store_shared import seed_result

    _only_stop_card_survives(host, monkeypatch, "saved_work_hold")
    card = _result(host)
    del card["metadata"]["billing_group"]["billing_group_limit_usd"]
    seed_result(host.DRIVE_ROOT, NEXT, card)
    response = _continue_http(NONCE)
    assert response.status_code == 409 and response.json()["reason_code"] == "billing_authority_unavailable"
    assert not host.PENDING and not _admissions(host) and _result(host) == card
    assert _result(host, PRED)["continued_by"]["state"] == "bound"


@pytest.mark.parametrize("damage", ["admitted_dispatch", "task_attempt", "resource_limit", "dispatch", "token",
                                     "binding", "predecessor", "different_stop"])
def test_incomplete_or_conflicting_stop_proof_never_readmits_work(host, monkeypatch, damage):
    from tests._store_shared import seed_result

    _only_stop_card_survives(host, monkeypatch, "panic_hold")
    card = _result(host)
    if damage in {"admitted_dispatch", "task_attempt", "resource_limit"}:
        card.pop(damage)
    elif damage == "dispatch":
        card["admitted_dispatch"] = "possible"
    elif damage == "token":
        card["_admission_owner_token"] = "another"
    elif damage == "binding":
        card["metadata"]["continuation"]["prepared_stop"]["binding"]["action_nonce"] = "other-press"
    elif damage == "predecessor":
        card["metadata"]["continuation"]["predecessor_task_id"] = "different-root"
    else:
        card["resource_limit"]["held_at"] = "another-stop"
    seed_result(host.DRIVE_ROOT, NEXT, card)
    assert _press()["error"] == "continuation_identity_conflict"
    assert not host.PENDING and not _admissions(host) and _result(host) == card
    assert _result(host, PRED)["continued_by"]["state"] == "bound"


def test_a_stop_card_alone_confirms_neither_a_seed_nor_an_identity_conflict(host, monkeypatch):
    from ouroboros.owner_continue import binding_sha
    from tests._store_shared import seed_result

    _only_stop_card_survives(host, monkeypatch, "panic_hold")
    # Previous versions wrote only the stop. A matching successor id alone cannot authorize a retry.
    missing = {"metadata", "root_task_id", "task_attempt", "_admission_owner_token", "admitted_dispatch"}
    seed_result(host.DRIVE_ROOT, NEXT, {k: v for k, v in _result(host).items() if k not in missing})
    prior, card = _result(host, PRED), _result(host)
    assert card["reason_code"] == "panic_hold" and "metadata" not in card
    refused = _continue_http(NONCE)
    assert refused.status_code == 503 and refused.json()["reason_code"] == "continuation_unconfirmed"
    with pytest.raises(owner_model.ModelActRefused) as refused:
        _restore()
    assert (refused.value.status, refused.value.code) == (503, "continuation_unconfirmed")
    assert _result(host) == card and _result(host, PRED) == prior and not host.PENDING

    other = {**prior["continued_by"]["binding"], "action_nonce": "other-press"}
    task_results.write_task_result(host.DRIVE_ROOT, NEXT, "scheduled",
                                   continuation_admission={"binding": other, "binding_sha256": binding_sha(other)})
    assert _press()["error"] == "continuation_identity_conflict"
    with pytest.raises(owner_model.ModelActRefused) as refused:
        _restore()
    assert (refused.value.status, refused.value.code) == (409, "continuation_identity_conflict")


def _unpublished_writer_wait(host, monkeypatch):
    from ouroboros.work_stop import writer_wait

    _running_writer(host)
    write = task_results.write_task_result

    def lose_receipt(*args, **kwargs):
        if "continuation_admission" in kwargs:
            raise OSError("receipt unavailable")
        return write(*args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(task_results, "write_task_result", lose_receipt)
        first = _press()
    assert not first["ok"] and first["unconfirmed"] and _result(host) is None
    [row] = host.PENDING
    assert row["_continuation_prepared"] and writer_wait(row)
    return row


@pytest.mark.parametrize("source", ["queue", "control", "late-queue", "late-control"])
def test_continue_checks_the_address_used_to_find_writers(host, monkeypatch, source):
    from supervisor import dispatch_choice
    from tests._store_shared import seed_result

    row = _unpublished_writer_wait(host, monkeypatch)
    host.ensure_control_task_result(NEXT)
    card = _result(host)
    link = (card if source.endswith("control") else row)["metadata"]["continuation"]
    write = task_results.write_task_result

    def damage():
        link["predecessor_task_id"] = "different-root"
        if source.endswith("control"):
            seed_result(host.DRIVE_ROOT, NEXT, card)

    def change_before_commit(*args, **fields):
        if "continuation_admission" in fields:
            damage()
        return write(*args, **fields)

    with monkeypatch.context() as fault:
        if source.startswith("late-"):
            fault.setattr(task_results, "write_task_result", change_before_commit)
        else:
            damage()
        assert _press()["error"] == "continuation_identity_conflict"
    assert link["predecessor_task_id"] == "different-root"
    assert link["admission"]["binding"]["predecessor_task_id"] == PRED
    assert _result(host) == card and _result(host, PRED)["continued_by"]["state"] == "bound"
    assert not admission.recheck_held_continuations() and not dispatch_choice.choose(host, 10)
    assert row["_continuation_prepared"] and not _admissions(host)


@pytest.mark.parametrize("paused", [False, True], ids=["writer-wait", "owner-pause"])
def test_published_continue_cannot_switch_writer_trees_on_release(host, paused):
    from ouroboros.control_actor import owner_door
    from ouroboros.work_stop import writer_wait
    from supervisor import dispatch_choice
    from supervisor.owner_pause_control import request_owner_pause

    _running_writer(host)
    assert _press()["held"]
    [row] = host.PENDING
    if paused:
        pause = request_owner_pause(NEXT, request_id="pause")
        assert pause["ok"] and not writer_wait(row)
    link = row["metadata"]["continuation"]
    link["predecessor_task_id"] = "different-root"
    assert link["admission"]["binding"]["predecessor_task_id"] == PRED
    assert not admission.recheck_held_continuations() and not dispatch_choice.choose(host, 10)
    with owner_door("api_task_resume"):
        assert host.resume_budget_paused_task(NEXT)["error"] == "selection_authority_changed"
    link["predecessor_task_id"] = PRED
    if paused:
        assert host.BUDGET_ROOT_FENCES[NEXT]["fence_id"] == pause["fence_id"]
        with owner_door("api_task_resume"):
            resumed = host.resume_budget_paused_task(NEXT)
        assert resumed["owner_pause_released"] and resumed["held"] and resumed["blockers"]
    assert writer_wait(row) and not admission.recheck_held_continuations() and not dispatch_choice.choose(host, 10)
    host.RUNNING.pop("pred-child")
    assert admission.recheck_held_continuations() == [NEXT]
    assert dispatch_choice.choose(host, 10) == [row]


def _stop_before_receipt(host, monkeypatch, reason, *, control=False):
    from ouroboros.work_stop import writer_wait
    from supervisor.restart_retention import retained_pending

    row = _unpublished_writer_wait(host, monkeypatch)
    if control:
        host.ensure_control_task_result(NEXT)
    assert retained_pending(row, sleep_hold_reason=reason)
    host.RUNNING.pop("pred-child")
    card = _result(host)
    assert not writer_wait(row) and card["reason_code"] == reason
    assert "continuation_admission" not in card
    proof = "admission" if control else "prepared_stop"
    assert card["metadata"]["continuation"][proof]["binding_sha256"] == row["_continuation_prepared"]
    return row, card


def _fail_after_receipt(host, monkeypatch):
    publish = host.publish_queue_snapshot
    with monkeypatch.context() as fault:
        fault.setattr(host, "publish_queue_snapshot",
                      lambda reason: reason != "owner_continue_committed" and publish(reason=reason))
        assert _press()["error"] == "queue_snapshot_persist_failed"
    [row] = host.PENDING
    card = _result(host)
    assert row["_continuation_prepared"] and card["continuation_admission"]
    return row, card


def test_replay_keeps_the_current_writers_of_the_receipted_wait(host, monkeypatch):
    from ouroboros.queue_observation import load_queue_document
    from supervisor import dispatch_choice

    _running_writer(host)
    _running_writer(host, "pred-other")
    row, card = _fail_after_receipt(host, monkeypatch)
    assert {b["task_id"] for b in card["resource_limit"]["blockers"]} == {"pred-child", "pred-other"}
    host.RUNNING.pop("pred-other")
    task_results.write_task_result(host.DRIVE_ROOT, "pred-other", "completed", result="done")
    assert admission.recheck_held_continuations() == []
    blockers = [{"kind": "running_member", "task_id": "pred-child"}]
    assert row["_budget_pause_hold"]["blockers"] == blockers and _result(host) == card

    answer = _press()
    assert answer.get("ok") and answer["replay"] and not answer["recovered"], answer
    assert answer["task_id"] == NEXT and answer["held"] and answer["blockers"] == blockers
    assert _result(host) == card and _result(host, PRED)["continued_by"]["state"] == "admitted"
    [event] = _admissions(host)
    assert event["held"] and event["blockers"] == blockers
    saved = load_queue_document(host.DRIVE_ROOT, fresh=True)["pending"][0]["task"]
    assert not saved.get("_continuation_prepared") and saved["_budget_pause_hold"] == row["_budget_pause_hold"]
    assert not admission.recheck_held_continuations() and not dispatch_choice.choose(host, 10)
    host.RUNNING.pop("pred-child")
    assert admission.recheck_held_continuations() == [NEXT]
    assert dispatch_choice.choose(host, 10) == [row] and len(_admissions(host)) == 1


@pytest.mark.parametrize("damage", [{"held_at": "another-wait"}, {"blockers": []}, {"blockers": [{}]}])
def test_replay_refuses_a_damaged_writer_wait(host, monkeypatch, damage):
    _running_writer(host)
    row, card = _fail_after_receipt(host, monkeypatch)
    row["_budget_pause_hold"].update(damage)
    assert _press()["error"] == "continuation_identity_conflict"
    assert row["_continuation_prepared"] and _result(host) == card and not _admissions(host)


def _stop_after_receipt(host, monkeypatch, reason):
    from supervisor.restart_retention import retained_pending

    _running_writer(host)
    row, card = _fail_after_receipt(host, monkeypatch)
    receipt = card["continuation_admission"]
    assert receipt["held"]
    assert retained_pending(row, sleep_hold_reason=reason)
    host.RUNNING.pop("pred-child")
    assert _result(host)["reason_code"] == reason and _result(host)["continuation_admission"] == receipt


def _restore_prepared_stop(host, monkeypatch, *, read_gap=False, after_projection=None):
    from supervisor import queue_snapshot, workers

    host.PENDING.clear()
    # A new process inherits the snapshot. A supervisor revival in the same process
    # also remembers which paths it already restored, even across queue.init().
    monkeypatch.setattr(queue_snapshot, "_RESTORED", set())
    monkeypatch.setattr(queue_snapshot, "_RESTORING", {})
    monkeypatch.setattr(queue_snapshot, "_RESTORE_FAILED", {})
    host.init(host.DRIVE_ROOT, restore_owed=True)
    host.init_queue_refs(workers.PENDING, workers.RUNNING, workers.QUEUE_SEQ_COUNTER_REF)
    assert queue_snapshot.saved_queue_undecided()
    before, early = _result(host), _press()
    assert early.get("unconfirmed") and not early["ok"] and early["error"] == "continuation_unconfirmed", early
    assert not host.PENDING and _result(host) == before
    load, unread = task_results.load_task_result, []

    def fail_read_once(drive_root, task_id, **options):
        if (task_id == NEXT and options.get("strict") and not unread
                and (after_projection is None or after_projection)):
            unread.append(task_id)
            if read_gap is StoreError:
                raise StoreError("read stop card") from sqlite3.OperationalError("disk I/O error")
            if read_gap is not True:
                raise read_gap("invalid stop card")
            raise StoreBusy("read stop card", reason="contention")
        return load(drive_root, task_id, **options)

    with monkeypatch.context() as fault:
        if read_gap:
            fault.setattr(task_results, "load_task_result", fail_read_once)
        assert host.restore_pending_from_snapshot() == 1
    assert unread == ([NEXT] if read_gap else [])
    [row] = host.PENDING
    return row


def _miss_boot_projection(host, monkeypatch, first="owner_restart_hold", door="panic", *,
                          control=False, paused=False, read_gap=False, receipted=False):
    from ouroboros import delegate_recovery, installation_stop
    from ouroboros.queue_observation import load_queue_document
    from ouroboros.work_stop import writer_wait
    from supervisor import events_budget
    from supervisor.owner_pause_control import request_owner_pause

    root = host.DRIVE_ROOT
    with monkeypatch.context() as clock:
        clock.setattr(events_budget, "utc_now_iso", lambda: "2025-01-01T00:00:00+00:00")
        if receipted:
            _stop_after_receipt(host, monkeypatch, first)
        else:
            _stop_before_receipt(host, monkeypatch, first, control=control)
    task_results.write_task_result(root, "pred-child", "completed", result="done")
    if paused:
        assert request_owner_pause(NEXT, request_id="pause")["snapshot_persisted"]
    else:
        assert writer_wait(load_queue_document(root, fresh=True)["pending"][0]["task"])
    if door == "panic":
        installation_stop.panic_input_path(root).write_bytes(b"panic")
    else:
        delegate_recovery.prepare_owner_restart(root, legacy=True)
    old, write, missed = _result(host), events_budget.write_task_result, []

    def busy_once(path, task_id, status, **fields):
        if task_id == NEXT and "resource_limit" in fields and not missed:
            missed.append((fields["reason_code"], fields["resource_limit"]))
            raise StoreBusy("stop card", reason="contention")
        return write(path, task_id, status, **fields)

    with monkeypatch.context() as fault:
        fault.setattr(events_budget, "write_task_result", busy_once)
        row = _restore_prepared_stop(host, monkeypatch, read_gap=read_gap, after_projection=missed)
    if door == "panic":
        assert installation_stop.held_input(root)
        installation_stop.panic_input_path(root).unlink()
    else:
        delegate_recovery.consume_owner_restart(root, delegate_recovery.owner_restart_held(root))
    [projection] = missed
    assert _result(host) == old and projection[1]["held_at"] != old["resource_limit"]["held_at"]
    return row, old, projection


@pytest.mark.parametrize("read_gap", [False, True, StoreError], ids=["readable", "busy-read", "disk-io"])
@pytest.mark.parametrize("first,door,again,control,paused", [
    pytest.param("owner_restart_hold", "panic", False, False, False, id="panic"),
    pytest.param("owner_restart_hold", "panic", True, False, False, id="panic-next-boot"),
    pytest.param("owner_restart_hold", "panic", True, True, False, id="control-seed"),
    pytest.param("owner_restart_hold", "panic", True, False, True, id="pause-and-panic"),
    pytest.param("owner_restart_hold", "owner_restart", False, True, True, id="pause-and-restart"),
    pytest.param("panic_hold", "owner_restart", True, False, False, id="no-downgrade"),
    pytest.param("panic_hold", "owner_restart", False, True, False, id="no-downgrade-on-retry"),
    pytest.param("owner_restart_hold", "owner_restart", True, False, False, id="same-door"),
    pytest.param("panic_hold", "panic", False, False, False, id="panic-again"),
])
def test_continue_reconciles_a_missed_boot_stop_on_the_same_receipt(
        host, monkeypatch, first, door, again, control, paused, read_gap):
    from ouroboros.control_actor import owner_door
    from ouroboros.queue_observation import load_queue_document
    from supervisor import dispatch_choice
    from tests._store_shared import result_signature

    row, old, missed = _miss_boot_projection(host, monkeypatch, first, door, control=control, paused=paused,
                                             read_gap=read_gap)
    code, limit = missed if first != "panic_hold" and door == "panic" else (first, old["resource_limit"])
    assert code == ("panic_hold" if first == "panic_hold" or door == "panic" else "owner_restart_hold")
    assert limit["release"] == ("owner" if code == "panic_hold" else "resume")
    assert limit["auto_resume"] is False and limit["resume_policy"] == "explicit_selection_same_seam"
    flags = {"status", "auto_resume", "exact_continuation", "resume_policy"}
    hold = {k: v for k, v in limit.items() if k not in flags}
    initial = {k: v for k, v in missed[1].items() if k not in flags} if read_gap else hold
    saved = load_queue_document(host.DRIVE_ROOT, fresh=True)["pending"][0]["task"]
    assert saved["_budget_pause_hold"] == row["_budget_pause_hold"] == initial
    assert saved["_continuation_prepared"] and not _admissions(host)
    if read_gap:
        assert saved["_continuation_prepared"]["unverified_boot_stop"] == initial
    assert not dispatch_choice.choose(host, 10)
    with owner_door("api_task_resume"):
        assert host.resume_budget_paused_task(NEXT)["error"] == "continuation_publication_unconfirmed"
    if again:
        row = _restore_prepared_stop(host, monkeypatch)
        assert row["_budget_pause_hold"] == hold
    assert not admission.recheck_held_continuations() and not dispatch_choice.choose(host, 10)
    assert _result(host, PRED)["continued_by"]["state"] == "bound"
    assert "continuation_admission" not in _result(host)
    writes = result_signature(host.DRIVE_ROOT, NEXT)[0]
    answer = _press()
    assert answer.get("task_id") == NEXT and answer["held"] and answer["recovered"] and "blockers" not in answer, answer
    assert result_signature(host.DRIVE_ROOT, NEXT)[0] == writes + 1
    card = _result(host)
    assert (card["reason_code"], card["resource_limit"]) == (code, limit)
    assert card["continuation_admission"]["binding"] == _result(host, PRED)["continued_by"]["binding"]
    assert _result(host, PRED)["continued_by"]["state"] == "admitted"
    if paused:
        assert card["owner_pause"] == old["owner_pause"]
        assert host.BUDGET_ROOT_FENCES[NEXT]["fence_id"] == card["owner_pause"]["fence_id"]
    assert _press()["held"] and len(_admissions(host)) == 1 and host.PENDING == [row]
    saved = load_queue_document(host.DRIVE_ROOT, fresh=True)["pending"][0]["task"]
    assert not row.get("_continuation_prepared") and not saved.get("_continuation_prepared")
    assert saved["_budget_pause_hold"] == row["_budget_pause_hold"] == hold
    assert not admission.recheck_held_continuations() and not dispatch_choice.choose(host, 10)
    if code == "panic_hold":
        assert host.resume_budget_paused_task(NEXT)["error"] == "panic_requires_owner_resume"
        assert not dispatch_choice.choose(host, 10)
    with owner_door("api_task_resume"):
        resumed = host.resume_budget_paused_task(NEXT)
    assert resumed["ok"] and (not paused or resumed["owner_pause_released"]), resumed
    assert dispatch_choice.choose(host, 10) == [row]


@pytest.mark.parametrize("damage", [ValueError, JsonDamaged, StoreLost])
def test_bad_stop_data_cannot_explain_a_different_restart(host, monkeypatch, damage):
    row, card, _ = _miss_boot_projection(host, monkeypatch, door="owner_restart", read_gap=damage)
    assert row["_continuation_prepared"] == card["metadata"]["continuation"]["prepared_stop"]["binding_sha256"]
    assert _press()["error"] == "continuation_identity_conflict"
    assert _result(host) == card and not _admissions(host)


@pytest.mark.parametrize("first,door,read_gap,receipted,paused", [
    ("panic_hold", "owner_restart", False, False, False), ("panic_hold", "owner_restart", True, True, False),
    pytest.param("panic_hold", "owner_restart", True, True, True, id="pause-before-retry"),
    ("owner_restart_hold", "owner_restart", False, False, False), ("panic_hold", "panic", True, False, False),
])
def test_older_boot_without_read_proof_can_only_tighten_a_stop(
        host, monkeypatch, first, door, read_gap, receipted, paused):
    from ouroboros.control_actor import owner_door
    from supervisor import dispatch_choice
    from supervisor.owner_pause_control import request_owner_pause

    row, card, _ = _miss_boot_projection(host, monkeypatch, first, door, read_gap=True, receipted=receipted)
    # Before read failures were recorded, boot saved the original digest beside its new hold.
    row["_continuation_prepared"] = digest = row["_continuation_prepared"]["binding_sha256"]
    held = row["_budget_pause_hold"]
    assert host.publish_queue_snapshot(reason="older_boot")
    row = _restore_prepared_stop(host, monkeypatch, read_gap=read_gap)
    assert row["_continuation_prepared"] == digest and _result(host) == card
    assert not dispatch_choice.choose(host, 10)
    if held["release"] == card["resource_limit"]["release"]:
        assert _press()["error"] == "continuation_identity_conflict"
        assert row["_budget_pause_hold"] == held and _result(host) == card and not _admissions(host)
        return
    panic = admission.card_stop(card, NEXT)
    assert row["_budget_pause_hold"] == (held if read_gap else panic)
    if paused:
        pause = request_owner_pause(NEXT, request_id="before-retry")
        assert pause["snapshot_persisted"] and not row.get("_budget_pause_hold")
    answer = _press()
    assert answer.get("held") and answer["task_id"] == NEXT and not row.get("_continuation_prepared"), answer
    assert _press()["held"] and len(_admissions(host)) == 1 and host.PENDING == [row]
    stored = _result(host)
    assert row["_budget_pause_hold"] == panic and stored["resource_limit"] == card["resource_limit"]
    if receipted:
        assert stored["continuation_admission"] == card["continuation_admission"] and not answer["recovered"]
    assert host.resume_budget_paused_task(NEXT)["error"] == "panic_requires_owner_resume"
    assert not dispatch_choice.choose(host, 10)
    if paused:
        assert host.BUDGET_ROOT_FENCES[NEXT]["fence_id"] == stored["owner_pause"]["fence_id"] == pause["fence_id"]
        with owner_door("api_task_resume"):
            assert host.resume_budget_paused_task(NEXT)["owner_pause_released"]
        assert dispatch_choice.choose(host, 10) == [row]


@pytest.mark.parametrize("first,second_boot", [
    ("panic_hold", None), ("panic_hold", "readable"), ("panic_hold", "busy"),
    ("panic_hold", "panic-busy"), ("owner_restart_hold", "panic-busy"), ("owner_restart_hold", "panic-readable"),
])
def test_pause_while_the_card_is_unread_cannot_replace_its_panic(host, monkeypatch, first, second_boot):
    from ouroboros import installation_stop
    from ouroboros.control_actor import owner_door
    from supervisor import dispatch_choice
    from supervisor.owner_pause_control import request_owner_pause

    row, old, _ = _miss_boot_projection(host, monkeypatch, first, "owner_restart", read_gap=True)
    pause = request_owner_pause(NEXT, request_id="before-retry")
    assert pause["snapshot_persisted"] and not row.get("_budget_pause_hold")
    flag = installation_stop.panic_input_path(host.DRIVE_ROOT)
    if second_boot and second_boot.startswith("panic"):
        flag.write_bytes(b"panic")
    if second_boot:
        row = _restore_prepared_stop(host, monkeypatch, read_gap=second_boot.endswith("busy"))
    if flag.exists():
        assert installation_stop.held_input(host.DRIVE_ROOT) and row["_budget_pause_hold"]["door"] == "panic"
        flag.unlink()
    answer, card = _press(), _result(host)
    assert answer.get("held") and answer["recovered"] and card["reason_code"] == "panic_hold", answer
    assert card["resource_limit"]["release"] == row["_budget_pause_hold"]["release"] == "owner"
    if first == "panic_hold" and second_boot != "panic-busy":
        assert card["resource_limit"] == old["resource_limit"]
    assert host.BUDGET_ROOT_FENCES[NEXT]["fence_id"] == card["owner_pause"]["fence_id"] == pause["fence_id"]
    assert not row.get("_continuation_prepared") and len(_admissions(host)) == 1
    assert host.resume_budget_paused_task(NEXT)["error"] == "panic_requires_owner_resume"
    assert not dispatch_choice.choose(host, 10)
    with owner_door("api_task_resume"):
        assert host.resume_budget_paused_task(NEXT)["owner_pause_released"]
    assert dispatch_choice.choose(host, 10) == [row]


@pytest.mark.parametrize("first,door,again", [
    ("owner_restart_hold", "panic", False), ("owner_restart_hold", "panic", True),
    ("panic_hold", "owner_restart", False), ("panic_hold", "owner_restart", True),
])
def test_replay_repairs_the_stop_without_replacing_the_receipt(host, monkeypatch, first, door, again):
    from ouroboros.control_actor import owner_door
    from ouroboros.queue_observation import load_queue_document
    from supervisor import dispatch_choice, events_budget
    from tests._store_shared import result_signature

    row, old, missed = _miss_boot_projection(host, monkeypatch, first, door, read_gap=True, receipted=True)
    limit = missed[1] if door == "panic" else old["resource_limit"]
    if again:
        # The control's card lands, but the last queue image is still the one kept by boot.
        with monkeypatch.context() as fault:
            fault.setattr(host, "persist_queue_snapshot", lambda reason: None)
            owner_model.admit(NEXT, {"request_id": "later-model", "action": "set", "model": "openai::b"})
        row = _restore_prepared_stop(host, monkeypatch)
    assert not dispatch_choice.choose(host, 10) and not _admissions(host)
    if door == "panic":
        probes = []

        def miss(*args, **kwargs):
            probes.append(host._queue_lock._is_owned())
            if again:
                return old  # a declined write can return the unchanged, receipted card
            raise StoreBusy("repair stop", reason="contention")

        with monkeypatch.context() as fault:
            fault.setattr(task_results, "write_task_result", miss)
            response = _continue_http(NONCE)
        assert probes == [False] and response.status_code == 503 and response.json()["unconfirmed"]
        assert row["_continuation_prepared"] and _result(host)["resource_limit"] == old["resource_limit"]
        assert not _admissions(host) and not dispatch_choice.choose(host, 10)
    owner_model.admit_processing(NEXT, {"request_id": "later", "action": "processing", "processing": "economy"})
    choice, writes = _result(host), result_signature(host.DRIVE_ROOT, NEXT)[0]
    answer = _press()
    assert answer.get("held") and answer["replay"] and not answer["recovered"], answer
    assert _press()["held"] and len(_admissions(host)) == 1 and host.PENDING == [row]
    card = _result(host)
    assert card["reason_code"] == "panic_hold" and card["resource_limit"] == limit
    assert card["continuation_admission"] == old["continuation_admission"]
    assert card["owner_processing"] == choice["owner_processing"] == row["owner_processing"]
    assert card["metadata"]["processing"] == row["metadata"]["processing"] == {"source": "owner", "tier": "economy"}
    if again:
        assert card["owner_model"] == choice["owner_model"] == row["owner_model"]
        assert card["metadata"]["lead"] == row["metadata"]["lead"] == choice["metadata"]["lead"]
    assert result_signature(host.DRIVE_ROOT, NEXT)[0] == writes + int(door == "panic")
    saved = load_queue_document(host.DRIVE_ROOT, fresh=True)["pending"][0]["task"]
    assert not saved.get("_continuation_prepared") and saved["_budget_pause_hold"] == row["_budget_pause_hold"]
    assert events_budget.hold_result_fields(row["_budget_pause_hold"], "panic_hold")["resource_limit"] == limit
    assert not admission.recheck_held_continuations() and not dispatch_choice.choose(host, 10)
    assert host.resume_budget_paused_task(NEXT)["error"] == "panic_requires_owner_resume"
    with owner_door("api_task_resume"):
        assert host.resume_budget_paused_task(NEXT)["ok"]
    assert dispatch_choice.choose(host, 10) == [row]


def test_boot_cannot_project_restart_over_a_receipted_panic(host, monkeypatch):
    from ouroboros import delegate_recovery

    _stop_after_receipt(host, monkeypatch, "panic_hold")
    task_results.write_task_result(host.DRIVE_ROOT, "pred-child", "completed", result="done")
    before = _result(host)
    delegate_recovery.prepare_owner_restart(host.DRIVE_ROOT, legacy=True)
    row = _restore_prepared_stop(host, monkeypatch)
    delegate_recovery.consume_owner_restart(host.DRIVE_ROOT, delegate_recovery.owner_restart_held(host.DRIVE_ROOT))
    assert _result(host) == before and row["_budget_pause_hold"] == admission.card_stop(before, NEXT)
    assert _press()["held"] and _result(host) == before
    assert host.resume_budget_paused_task(NEXT)["error"] == "panic_requires_owner_resume"


@pytest.mark.parametrize("change", [
    {"status": "cancelled"}, {"admitted_dispatch": "possible"}, {"continuation_admission": {"binding_sha256": "other"}},
])
def test_stop_repair_rechecks_the_receipted_card_at_write(host, monkeypatch, change):
    from supervisor import dispatch_choice
    from tests._store_shared import seed_result

    row, card, _ = _miss_boot_projection(host, monkeypatch, read_gap=True, receipted=True)
    write = task_results.write_task_result

    def replace(root, task_id, status, **kwargs):
        seed_result(root, task_id, {**card, **change})
        return write(root, task_id, status, **kwargs)

    monkeypatch.setattr(task_results, "write_task_result", replace)
    answer = _press()
    assert not answer["ok"] and row["_continuation_prepared"] and _result(host) == {**card, **change}
    assert _result(host, PRED)["continued_by"]["state"] == "bound"
    assert not _admissions(host) and not dispatch_choice.choose(host, 10)


@pytest.mark.parametrize("legacy", [False, True], ids=["read-proof", "old-digest"])
@pytest.mark.parametrize("damage", ["latch", "card", "released", "queue-token", "card-link"])
def test_a_pause_must_explain_the_missing_boot_hold(host, monkeypatch, damage, legacy):
    from supervisor import dispatch_choice
    from supervisor.owner_pause_control import request_owner_pause
    from tests._store_shared import seed_result

    row, _, _ = _miss_boot_projection(host, monkeypatch, "panic_hold", "owner_restart",
                                      read_gap=True, receipted=legacy)
    proof = row["_continuation_prepared"]
    assert proof["unverified_boot_stop"]["release"] == "resume"
    if legacy:
        row["_continuation_prepared"] = proof["binding_sha256"]
    assert request_owner_pause(NEXT, request_id="before-retry")["snapshot_persisted"]
    assert not row.get("_budget_pause_hold")
    card = _result(host)
    if damage == "latch":
        host.BUDGET_ROOT_FENCES.pop(NEXT)
    elif damage == "queue-token":
        row["_admission_owner_token"] = "other"
    else:
        if damage == "card-link":
            card["metadata"]["continuation"]["predecessor_task_id"] = "other"
        else:
            card["owner_pause"].update({"state": "released"} if damage == "released" else {"fence_id": "other"})
        seed_result(host.DRIVE_ROOT, NEXT, card)
    assert _press()["error"] == "continuation_identity_conflict"
    assert row["_continuation_prepared"] and not row.get("_budget_pause_hold")
    if not legacy:
        assert row["_continuation_prepared"]["unverified_boot_stop"]["release"] == "resume"
    assert _result(host) == card and not _admissions(host) and not dispatch_choice.choose(host, 10)


@pytest.mark.parametrize("writer", [False, True], ids=["missing", "writer-wait"])
@pytest.mark.parametrize("read_gap", [False, True], ids=["readable", "busy-again"])
def test_second_boot_cannot_forget_an_unverified_panic(host, monkeypatch, writer, read_gap):
    from ouroboros.queue_observation import load_queue_document
    from supervisor import dispatch_choice, events_budget

    row, card, _ = _miss_boot_projection(host, monkeypatch, read_gap=True)
    panic = row.pop("_budget_pause_hold")
    assert panic["release"] == "owner"
    if writer:
        events_budget.hold_continuation_writers(row, PRED, [])
    assert host.publish_queue_snapshot(reason="damaged")
    row = _restore_prepared_stop(host, monkeypatch, read_gap=read_gap)
    saved = load_queue_document(host.DRIVE_ROOT, fresh=True)["pending"][0]["task"]
    assert saved["_continuation_prepared"]["unverified_boot_stop"] == panic
    assert _press()["error"] == "continuation_identity_conflict"
    assert _result(host) == card and _result(host, PRED)["continued_by"]["state"] == "bound"
    assert row["_continuation_prepared"] and not _admissions(host) and not dispatch_choice.choose(host, 10)


@pytest.mark.parametrize("damage", ["queue-binding", "card-binding", "different-stop", "lost-panic"])
def test_an_unread_stop_cannot_reconcile_different_evidence(host, monkeypatch, damage):
    from supervisor import dispatch_choice
    from tests._store_shared import seed_result

    first, door = ("owner_restart_hold", "panic") if damage == "lost-panic" else ("panic_hold", "owner_restart")
    row, card, _ = _miss_boot_projection(host, monkeypatch, first, door, read_gap=True)
    if damage == "lost-panic":
        # Even matching the stale card cannot displace the Panic recorded during the failed read.
        row["_budget_pause_hold"] = admission.card_stop(card, NEXT)
    elif damage == "different-stop":
        row["_budget_pause_hold"]["held_at"] = "another-stop"
    else:
        target = row if damage == "queue-binding" else card
        target["metadata"]["continuation"]["predecessor_task_id"] = "another-root"
        if target is card:
            seed_result(host.DRIVE_ROOT, NEXT, card)
    before = dict(row["_budget_pause_hold"])
    assert _press()["error"] == "continuation_identity_conflict"
    assert _result(host) == card and _result(host, PRED)["continued_by"]["state"] == "bound"
    assert row["_budget_pause_hold"] == before and row["_continuation_prepared"]
    assert not _admissions(host) and not dispatch_choice.choose(host, 10)


@pytest.mark.parametrize("damage", ["queue-root", "queue-time", "queue-release", "queue-reason", "queue-flags",
                                    "card-release", "card-stop", "late-token", "late-card"])
def test_a_missed_panic_projection_cannot_repair_damaged_evidence(host, monkeypatch, damage):
    from supervisor import dispatch_choice
    from tests._store_shared import seed_result

    row, card, _ = _miss_boot_projection(host, monkeypatch)
    hold = row["_budget_pause_hold"]
    if damage.startswith("queue-"):
        key, value = {"queue-root": ("root_task_id", PRED), "queue-time": ("held_at", ""),
                      "queue-release": ("release", "resume"), "queue-reason": ("reason", "owner_restart_hold"),
                      "queue-flags": ("auto_resume", True)}[damage]
        hold[key] = value
    elif damage.startswith("card-"):
        if damage == "card-release":
            card["metadata"]["continuation"]["prepared_stop"]["release"] = card["resource_limit"]["release"] = "owner"
        else:
            card["resource_limit"]["held_at"] = "another-stop"
        seed_result(host.DRIVE_ROOT, NEXT, card)
    else:
        write = task_results.write_task_result

        def change_before_commit(*args, **fields):
            if "continuation_admission" in fields:
                if damage == "late-token":
                    row["_admission_owner_token"] = "other"
                else:
                    card["admitted_dispatch"] = "possible"
                    seed_result(host.DRIVE_ROOT, NEXT, card)
            return write(*args, **fields)

        monkeypatch.setattr(task_results, "write_task_result", change_before_commit)
    assert _press()["error"] == "continuation_identity_conflict"
    if damage == "late-token":
        assert row["_admission_owner_token"] == "other"
    if damage == "late-card":
        assert card["admitted_dispatch"] == "possible"
    assert _result(host) == card and _result(host, PRED)["continued_by"]["state"] == "bound"
    assert row["_continuation_prepared"] and not _admissions(host) and not dispatch_choice.choose(host, 10)


@pytest.mark.parametrize("first,door,paused,expected", [
    ("owner_restart_hold", "owner_restart", False, "owner_restart_hold"),
    ("panic_hold", "panic", False, "panic_hold"),
    ("owner_restart_hold", "panic", False, "panic_hold"),
    ("panic_hold", "owner_restart", False, "panic_hold"),
    ("panic_hold", "", False, "panic_hold"),
    ("owner_restart_hold", "", False, "owner_restart_hold"),
    ("owner_restart_hold", "", True, "saved_work_hold"),
    ("owner_restart_hold", "panic", True, "panic_hold"),
])
def test_boot_rejoins_the_unissued_continue_with_its_current_stop(host, monkeypatch, first, door, paused, expected):
    from ouroboros import delegate_recovery, installation_stop
    from ouroboros.control_actor import owner_door
    from ouroboros.queue_observation import load_queue_document
    from ouroboros.work_stop import writer_wait
    from supervisor import dispatch_choice, events_budget
    from supervisor.owner_pause_control import request_owner_pause
    from tests._store_shared import result_signature

    root = host.DRIVE_ROOT
    with monkeypatch.context() as clock:
        clock.setattr(events_budget, "utc_now_iso", lambda: "2025-01-01T00:00:00+00:00")
        before, _ = _stop_before_receipt(host, monkeypatch, first)
    task_results.write_task_result(root, "pred-child", "completed", result="done")
    if paused:
        assert host.publish_queue_snapshot(reason="stopped")
        owner_model.admit(NEXT, {"request_id": "lead", "action": "set", "model": "openai::b"})
        owner_model.admit_processing(NEXT, {"request_id": "tier", "action": "processing", "processing": "economy"})
        pause = request_owner_pause(NEXT, request_id="again")
        assert pause["ok"] and pause["snapshot_persisted"] and not before.get("_budget_pause_hold")
    else:
        # The first barrier landed. The stop card reached the store but its queue image never landed.
        assert writer_wait(load_queue_document(root, fresh=True)["pending"][0]["task"])
    old = _result(host)
    writes = result_signature(root, NEXT)[0]
    if door == "owner_restart":
        delegate_recovery.prepare_owner_restart(root, legacy=True)
    elif door == "panic":
        installation_stop.panic_input_path(root).write_bytes(b"panic")
    row = _restore_prepared_stop(host, monkeypatch)
    if door == "panic":
        assert installation_stop.held_input(root)
        installation_stop.panic_input_path(root).unlink()  # the test installation has been started by its owner
    card, hold = _result(host), row["_budget_pause_hold"]
    assert result_signature(root, NEXT)[0] <= writes + 1
    assert card["reason_code"] == expected and not writer_wait(row)
    proof = card["metadata"]["continuation"]["prepared_stop"]
    assert proof["binding"] == _result(host, PRED)["continued_by"]["binding"]
    assert all(proof[k] == card["resource_limit"][k] == hold[k] for k in ("reason", "held_at", "release"))
    assert "continuation_admission" not in card and row["_continuation_prepared"] and not _admissions(host)
    if paused:
        assert hold["reason"] == "saved_work_hold" and hold["door"] == (door or "app_stop")
        assert host.BUDGET_ROOT_FENCES[NEXT]["fence_id"] == pause["fence_id"]
    answer = _press()
    assert answer.get("ok") and answer["recovered"] and answer["held"] and "blockers" not in answer, answer
    stored = _result(host)
    assert stored["resource_limit"] == card["resource_limit"]
    assert stored["continuation_admission"]["binding"] == proof["binding"]
    for key in ("billing_group", "lead", "processing"):
        assert row["metadata"][key] == stored["metadata"][key] == old["metadata"][key]
    if paused:
        for key in ("owner_pause", "pause_notices", "owner_model", "owner_processing"):
            assert stored[key] == old[key]
    assert _press()["held"] and len(_admissions(host)) == 1 and not dispatch_choice.choose(host, 10)
    if expected == "panic_hold":
        assert host.resume_budget_paused_task(NEXT)["error"] == "panic_requires_owner_resume"
    with owner_door("api_task_resume"):
        resumed = host.resume_budget_paused_task(NEXT)
    assert resumed["ok"] and (not paused or resumed["owner_pause_released"]), resumed
    assert dispatch_choice.choose(host, 10) == [row]


@pytest.mark.parametrize("damage", ["held_at", "auto_resume", "binding", "dispatch", "queue"])
def test_boot_cannot_repair_bad_stop_evidence_by_projecting_another_hold(host, monkeypatch, damage):
    from ouroboros import delegate_recovery
    from tests._store_shared import seed_result

    row, card = _stop_before_receipt(host, monkeypatch, "owner_restart_hold")
    if damage == "queue":
        row["_budget_pause_hold"]["held_at"] = "another-stop"
        assert host.publish_queue_snapshot(reason="stopped")
    elif damage == "binding":
        card["metadata"]["continuation"]["prepared_stop"]["binding"]["action_nonce"] = "another-press"
    elif damage == "dispatch":
        card["admitted_dispatch"] = "possible"
    else:
        card["resource_limit"][damage] = True if damage == "auto_resume" else "another-stop"
    seed_result(host.DRIVE_ROOT, NEXT, card)
    delegate_recovery.prepare_owner_restart(host.DRIVE_ROOT, legacy=True)
    host.PENDING.clear()
    host.init(host.DRIVE_ROOT, restore_owed=True)
    assert host.restore_pending_from_snapshot() == 1
    assert _press()["error"] == "continuation_identity_conflict"
    assert _result(host) == card and host.PENDING[0]["_continuation_prepared"] and not _admissions(host)
    assert _result(host, PRED)["continued_by"]["state"] == "bound"


@pytest.mark.parametrize("reason,own_tier", [("owner_restart_hold", False), ("panic_hold", True)])
def test_prepared_stop_survives_restore_and_receipt_retry(host, monkeypatch, reason, own_tier):
    before, card = _stop_before_receipt(host, monkeypatch, reason)
    assert not _admissions(host)
    assert host.publish_queue_snapshot(reason="stopped")
    row = _restore_prepared_stop(host, monkeypatch)
    assert row["_continuation_prepared"] == before["_continuation_prepared"]
    if own_tier:
        owner_model.admit_processing(NEXT, {"request_id": "choice", "action": "processing", "processing": "economy"})
    with pytest.raises(owner_model.ModelActRefused) as refused:
        _restore()
    answer = _press()
    assert answer.get("ok") and answer["recovered"] and answer["held"] and "blockers" not in answer, answer
    assert (refused.value.status, refused.value.code) == (503, "continuation_unconfirmed")
    assert len(host.PENDING) == 1 and host.PENDING[0] is row and "_continuation_prepared" not in row
    assert row["_budget_pause_hold"] == before["_budget_pause_hold"]
    stored = _result(host)
    assert stored["resource_limit"] == card["resource_limit"] and stored["reason_code"] == reason
    expected = {"source": "owner", "tier": "economy"} if own_tier else FAST
    assert row["metadata"]["processing"] == stored["metadata"]["processing"] == expected
    assert stored["continuation_admission"]["binding"] == _result(host, PRED)["continued_by"]["binding"]
    assert _result(host, PRED)["continued_by"]["state"] == "admitted"
    assert admission.recheck_held_continuations() == [] and _press()["held"]
    [event] = _admissions(host)
    assert event["task_id"] == NEXT and event["held"] and event["blockers"] == []


def test_other_owner_actions_survive_recovery_of_the_prepared_card(host, monkeypatch):
    from ouroboros.owner_hurry import record_requested
    from ouroboros.owner_keep import set_owner_keep

    row, _ = _stop_before_receipt(host, monkeypatch, "owner_restart_hold")
    record_requested(host.DRIVE_ROOT, NEXT, request_id="soon", attempt=1)
    assert set_owner_keep(host.DRIVE_ROOT, NEXT, keep=True, source={"basis": "fixture"})["keep"]
    before = _result(host)
    answer = _press()
    assert answer["ok"] and answer["held"] and answer["recovered"]
    assert host.PENDING == [row] and len(_admissions(host)) == 1
    after = _result(host)
    for key in ("owner_hurry", "owner_keep", "resource_limit"):
        assert after[key] == before[key]


@pytest.mark.parametrize("stale", [False, True], ids=["pause_after_restore", "pause_newer_than_snapshot"])
def test_pause_replacing_a_prepared_restart_survives_publication(host, monkeypatch, stale):
    from ouroboros.queue_observation import load_queue_document
    from supervisor.owner_pause_control import request_owner_pause
    from supervisor.queue_transitions import budget_pause_fact

    row, stop = _stop_before_receipt(host, monkeypatch, "owner_restart_hold")
    assert host.publish_queue_snapshot(reason="stopped")
    if not stale:
        row = _restore_prepared_stop(host, monkeypatch)
    with monkeypatch.context() as fault:
        if stale:
            fault.setattr(host, "publish_queue_snapshot", lambda reason: False)
        pause = request_owner_pause(NEXT, request_id="again")
        if stale:
            joined = request_owner_pause(NEXT, request_id="also")
            assert joined["ok"] and pause["fence_id"] == joined["fence_id"]
    assert pause["ok"] and not row.get("_budget_pause_hold")
    if stale:
        row = _restore_prepared_stop(host, monkeypatch)
        assert row["_budget_pause_hold"]["reason"] == "owner_restart_hold"
        assert host.resume_budget_paused_task(NEXT)["error"] == "continuation_publication_unconfirmed"
        with pytest.raises(owner_model.ModelActRefused) as refused:
            _restore()
        assert (refused.value.status, refused.value.code) == (503, "continuation_unconfirmed")
    paused = _result(host)
    assert paused["resource_limit"] == stop["resource_limit"]
    assert paused["pause_notices"]
    if stale:
        assert set(paused["owner_pause"]["requests"]) == {"again", "also"} and not paused["resume_attempt"]["ok"]
    answer = _press()
    assert answer.get("ok") and answer["held"] and answer["recovered"] and "blockers" not in answer, answer
    stored = _result(host)
    for key in ("resource_limit", "reason_code", "owner_pause", "pause_notices", "resume_attempt"):
        assert stored.get(key) == paused.get(key)
    assert stored["continuation_admission"]["binding"] == _result(host, PRED)["continued_by"]["binding"]
    assert host.PENDING == [row] and not host.RUNNING and "_continuation_prepared" not in row
    assert budget_pause_fact(row)["fence_id"] == pause["fence_id"]
    saved = load_queue_document(host.DRIVE_ROOT, fresh=True)
    assert saved["budget_root_fences"] == [host.BUDGET_ROOT_FENCES[NEXT]]
    assert saved["pending"][0]["task"]["_budget_pause_hold"] == row.get("_budget_pause_hold")
    assert admission.recheck_held_continuations() == [] and _press()["held"]
    assert host.resume_budget_paused_task(NEXT)["owner_pause_released"]
    assert budget_pause_fact(row) is None and not _press()["held"] and len(_admissions(host)) == 1


@pytest.mark.parametrize("damage", ["different_stop", "foreign_seed", "foreign_control", "late_seed", "foreign_queue",
                                     "foreign_pause", "late_dispatch", "late_token", "api", "seed_api", "late_api",
                                     "never_admitted"])
def test_prepared_stop_requires_the_same_hold_and_admission(host, monkeypatch, damage):
    from supervisor.owner_pause_control import request_owner_pause

    row, card = _stop_before_receipt(host, monkeypatch, "owner_restart_hold")
    api = {"token": "other", "status": "accepted"}
    if damage in {"foreign_pause", "late_dispatch", "late_token"}:
        assert request_owner_pause(NEXT, request_id="again")["ok"]
    if damage == "different_stop":
        task_results.write_task_result(host.DRIVE_ROOT, NEXT, "scheduled",
                                       resource_limit={**card["resource_limit"], "held_at": "another-stop"})
    elif damage == "foreign_seed":
        task_results.write_task_result(host.DRIVE_ROOT, NEXT, "scheduled", _admission_owner_token="other")
    elif damage == "never_admitted":
        task_results.write_task_result(host.DRIVE_ROOT, NEXT, "scheduled", admission_outcome="never_admitted")
    elif damage in {"api", "seed_api"}:
        seed = dict(root_task_id=NEXT, task_attempt=1, admitted_dispatch="none", metadata=row["metadata"],
                    _admission_owner_token=row["_admission_owner_token"]) if damage == "seed_api" else {}
        task_results.write_task_result(host.DRIVE_ROOT, NEXT, "scheduled", api_admission=api, **seed)
    elif damage == "foreign_control":
        task_results.write_task_result(host.DRIVE_ROOT, NEXT, "scheduled", root_task_id=NEXT, task_attempt=1,
                                       admitted_dispatch="none", _admission_owner_token="other", metadata=row["metadata"])
    elif damage == "foreign_pause":
        host.BUDGET_ROOT_FENCES[NEXT]["fence_id"] = "other"
    elif damage.startswith("late_"):
        write = task_results.write_task_result

        def replace_before_write(*args, **kwargs):
            if "continuation_admission" in kwargs:
                if damage == "late_token":
                    row["_admission_owner_token"] = "other"
                elif damage == "late_dispatch":
                    write(host.DRIVE_ROOT, NEXT, "scheduled", admitted_dispatch="possible")
                elif damage == "late_api":
                    write(host.DRIVE_ROOT, NEXT, "scheduled", api_admission=api)
                else:
                    write(host.DRIVE_ROOT, NEXT, "scheduled", _admission_owner_token="other")
            return write(*args, **kwargs)

        monkeypatch.setattr(task_results, "write_task_result", replace_before_write)
    else:
        row["_admission_owner_token"] = "other"
    assert _press()["error"] == "continuation_identity_conflict"
    assert row["_continuation_prepared"] and "continuation_admission" not in _result(host)
    assert _result(host, PRED)["continued_by"]["state"] == "bound"
    if damage in {"api", "seed_api", "late_api"}:
        assert _result(host)["api_admission"] == api


@pytest.mark.parametrize("pause_saved", [False, True])
def test_pause_before_failed_publication_keeps_the_successor_for_resume(host, monkeypatch, pause_saved):
    from ouroboros import owner_pause
    from ouroboros.queue_observation import load_queue_document, queue_stamp
    from supervisor.owner_pause_control import request_owner_pause

    publish, pauses = host.publish_queue_snapshot, []

    def pause_then_fail(reason):
        if reason == "owner_continue_admitted":
            pauses.append(request_owner_pause(NEXT, request_id="pause"))
            return False
        if reason in {"owner_pause_requested", "owner_continue_held"} and not pause_saved:
            return False
        return publish(reason=reason)

    with monkeypatch.context() as fault:
        fault.setattr(host, "publish_queue_snapshot", pause_then_fail)
        first = _press()
    [pause] = pauses
    assert pause["ok"] and pause["snapshot_persisted"] is pause_saved
    assert host.BUDGET_ROOT_FENCES[NEXT]["fence_id"] == pause["fence_id"]
    [row] = host.PENDING
    assert first["error"] == "queue_snapshot_persist_failed" and first["unconfirmed"]
    assert row["_continuation_prepared"] and "continuation_admission" not in _result(host)
    if pause_saved:
        [saved] = load_queue_document(host.DRIVE_ROOT, fresh=True)["pending"]
        assert saved["id"] == NEXT and saved["task"]["_continuation_prepared"] == row["_continuation_prepared"]
    assert host.resume_budget_paused_task(NEXT)["error"] == "continuation_publication_unconfirmed"
    assert admission.admit_continuation(PRED, action_nonce="other-press")["error"] == "already_continued"
    with monkeypatch.context() as fault:
        fault.setattr(host, "publish_queue_snapshot", lambda reason: False)
        retry = _press()
    assert not retry["ok"] and retry["unconfirmed"] and "continuation_admission" not in _result(host)
    assert _result(host, PRED)["continued_by"]["state"] == "bound"
    answer = _press()
    assert answer.get("ok") and answer["recovered"] and answer["held"], answer
    assert len(host.PENDING) == 1 and host.PENDING[0] is row and "_continuation_prepared" not in row
    assert row["metadata"]["processing"] == _result(host)["metadata"]["processing"] == FAST
    saved = load_queue_document(host.DRIVE_ROOT, fresh=True)
    [durable] = saved["pending"]
    assert queue_stamp(saved) and durable["id"] == NEXT and not durable["task"].get("_continuation_prepared")
    assert durable["task"]["metadata"]["processing"] == FAST
    assert owner_pause.fence_closed(owner_pause.read_fence(host.DRIVE_ROOT, NEXT))
    assert host.BUDGET_ROOT_FENCES[NEXT]["fence_id"] == pause["fence_id"]
    resumed = host.resume_budget_paused_task(NEXT)
    assert resumed["ok"] and resumed["owner_pause_released"], resumed
    assert NEXT not in host.BUDGET_ROOT_FENCES and not _press()["held"]
    assert owner_pause.read_fence(host.DRIVE_ROOT, NEXT)["state"] == owner_pause.FENCE_RELEASED


def test_pause_already_committed_before_its_queue_latch_prevents_withdrawal(host, monkeypatch):
    from ouroboros.owner_pause import install_fence

    publish = host.publish_queue_snapshot

    def fence_then_fail(reason):
        if reason == "owner_continue_admitted":
            host.ensure_control_task_result(NEXT)
            install_fence(host.DRIVE_ROOT, NEXT, request_id="before-latch", actor_id=NEXT)
            return False
        return publish(reason=reason)

    with monkeypatch.context() as fault:
        fault.setattr(host, "publish_queue_snapshot", fence_then_fail)
        first = _press()
    assert first.get("unconfirmed") and NEXT not in host.BUDGET_ROOT_FENCES
    [row] = host.PENDING
    assert row["_continuation_prepared"] and "continuation_admission" not in _result(host)
    answer = _press()
    assert answer.get("ok") and answer["held"] and not row.get("_continuation_prepared"), answer
    assert host.resume_budget_paused_task(NEXT)["owner_pause_released"]


@pytest.mark.parametrize("crash", [False, True], ids=["live", "only_card_survives"])
def test_pause_seeds_the_card_then_continue_fails_before_the_fence_is_written(host, monkeypatch, crash):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from ouroboros import owner_pause
    from supervisor.owner_pause_control import request_owner_pause

    publishing, seeded = Event(), Event()
    publish, install = host.publish_queue_snapshot, owner_pause.install_fence

    def fail_after_seed(reason):
        if reason != "owner_continue_admitted":
            return not crash and publish(reason=reason)
        publishing.set()
        assert seeded.wait(10)
        return False

    def install_after_withdrawal(*args, **kwargs):
        assert not host._queue_lock._is_owned()
        seed = _result(host)
        assert seed["status"] == "scheduled" and "owner_pause" not in seed and NEXT not in host.BUDGET_ROOT_FENCES
        seeded.set()
        assert first.result(timeout=10)["error"] == "queue_snapshot_persist_failed"
        return install(*args, **kwargs)

    with monkeypatch.context() as fault, ThreadPoolExecutor(max_workers=1) as pool:
        fault.setattr(host, "publish_queue_snapshot", fail_after_seed)
        fault.setattr(owner_pause, "install_fence", install_after_withdrawal)
        first = pool.submit(_press)
        try:
            assert publishing.wait(10)
            [row] = host.PENDING
            pause = request_owner_pause(NEXT, request_id="during-publication")
        finally:
            seeded.set()
    assert pause["ok"] and pause["snapshot_persisted"] is (not crash), pause
    assert len(host.PENDING) == 1 and host.PENDING[0] is row and row["_continuation_prepared"]
    assert first.result()["unconfirmed"] and "continuation_admission" not in _result(host)
    assert host.resume_budget_paused_task(NEXT)["error"] == "continuation_publication_unconfirmed"
    if crash:
        host.PENDING.clear()
        host.init(host.DRIVE_ROOT, restore_owed=True)
        assert _press()["unconfirmed"] and not host.PENDING
        assert host.restore_pending_from_snapshot() == 0 and NEXT not in host.BUDGET_ROOT_FENCES
    answer = _press()
    assert answer["ok"] and answer["held"] and "blockers" not in answer, answer
    assert host.BUDGET_ROOT_FENCES[NEXT]["fence_id"] == pause["fence_id"]
    [event] = _admissions(host)
    assert event["task_id"] == NEXT and event["held"] and not event["blockers"]
    assert host.resume_budget_paused_task(NEXT)["owner_pause_released"]
    assert not _press()["held"] and [task["id"] for task in host.PENDING] == [NEXT]


def test_an_exception_before_enqueue_releases_the_reservation(host, monkeypatch):
    def busy(_task):
        raise StoreBusy("billing", reason="contention")

    with monkeypatch.context() as fault:
        fault.setattr(host, "prepare_root_billing", busy)
        with pytest.raises(StoreBusy):
            _press()
    assert not host.ADMISSION_RESERVATIONS and not host.PENDING
    assert _press()["task_id"] == NEXT


@pytest.mark.parametrize("seeded", [False, True])
def test_restore_waits_for_the_saved_preparation_after_an_unconfirmed_publication(host, monkeypatch, seeded):
    from supervisor import workers

    publish = host.publish_queue_snapshot

    def uncertain(reason):
        if reason == "owner_continue_admitted":
            if seeded:
                host.ensure_control_task_result(NEXT)
            assert publish(reason=reason)
            return False
        return reason != "owner_continue_rollback" and publish(reason=reason)

    def still_prepared():
        with pytest.raises(owner_model.ModelActRefused) as refused:
            _restore()
        assert (refused.value.status, refused.value.code) == (503, "continuation_unconfirmed")
        assert _result(host, PRED)["metadata"]["processing"] == FAST
        assert "owner_processing" not in _result(host, PRED)
        if seeded:
            assert _result(host)["metadata"]["processing"] == FAST

    with monkeypatch.context() as fault:
        fault.setattr(host, "publish_queue_snapshot", uncertain)
        assert _press()["unconfirmed"]
    assert bool(host.PENDING) is seeded  # only the unseeded row was withdrawn
    host.PENDING.clear()
    still_prepared()
    host.init(host.DRIVE_ROOT, restore_owed=True)
    host.init_queue_refs(workers.PENDING, workers.RUNNING, workers.QUEUE_SEQ_COUNTER_REF)
    assert _press()["error"] == ("continuation_unconfirmed" if seeded else "queue_not_restored")
    assert not host.PENDING
    assert "continuation_admission" not in (_result(host) or {})
    assert _result(host, PRED)["continued_by"]["state"] == "bound"
    still_prepared()
    assert host.restore_pending_from_snapshot() == 1
    still_prepared()
    assert _press()["replay"]
    [row] = host.PENDING
    assert not row.get("_continuation_prepared") and row["id"] == NEXT
    assert row["metadata"]["processing"] == _result(host)["metadata"]["processing"] == FAST
    with pytest.raises(owner_model.ModelActRefused) as refused:
        _restore()
    assert (refused.value.code, refused.value.successor) == ("already_continued", NEXT)


@pytest.mark.parametrize("committed", [False, True])
def test_retry_finishes_a_failed_predecessor_mark_without_another_enqueue(host, monkeypatch, committed):
    from ouroboros import owner_continue

    mark = owner_continue.mark_claim_admitted

    def lost(*args):
        if committed:
            mark(*args)
            raise OSError("lost answer after commit")
        raise StoreBusy("predecessor", reason="contention")

    with monkeypatch.context() as fault:
        fault.setattr(owner_continue, "mark_claim_admitted", lost)
        answer = _press()
    if committed:
        assert answer["ok"] and len(_admissions(host)) == 1
    else:
        assert answer["unconfirmed"] and not answer["ok"]
        assert _result(host, PRED)["continued_by"]["state"] == "bound" and not _admissions(host)
        # Dispatch was already released. A failed retry must never put that hold back on an eligible row.
        with monkeypatch.context() as fault:
            fault.setattr(host, "publish_queue_snapshot", lambda reason: False)
            assert _press()["unconfirmed"]
        assert not host.PENDING[0].get("_continuation_prepared")
        assert _press()["replay"]
    assert _press()["replay"]
    assert _result(host, PRED)["continued_by"]["state"] == "admitted"
    assert [row["id"] for row in host.PENDING] == [NEXT]
    [event] = _admissions(host)
    assert event["task_id"] == NEXT and event["cause"] == _result(host, PRED)["continued_by"]["binding"]["cause"]
    assert not event["held"] and not event["blockers"]


@pytest.mark.parametrize("busy_probes", [1, 2])
def test_mind_continue_can_finish_its_own_publication_after_queue_contention(host, monkeypatch, busy_probes):
    import json
    from types import SimpleNamespace

    from ouroboros.tool_call_log import invocation_scope
    from ouroboros.tools.control_mind import _continue_task
    from supervisor.events_mind_controls import _apply

    def call(actor, call_id):
        ctx = SimpleNamespace(task_id=actor, drive_root=host.DRIVE_ROOT, pending_events=[], event_queue=None)
        with invocation_scope({"tool_call_id": call_id}):
            request = json.loads(_continue_task(ctx, PRED, call_id))
        [event] = ctx.pending_events
        return request["action_nonce"], _apply(event)

    probes, inherit, acquire = [], admission._inherit_processing, host._queue_lock.acquire

    def busy(blocking=True):
        probes.append(blocking)
        return False if len(probes) <= busy_probes else acquire(blocking)

    def contend(*args):
        check = inherit(*args)

        def last_word(*params):
            with monkeypatch.context() as blocked:
                blocked.setattr(host._queue_lock, "acquire", busy)
                return check(*params)
        return last_word

    with monkeypatch.context() as fault:
        fault.setattr(admission, "_inherit_processing", contend)
        nonce, answer = call("mind-1", "first-call")
    assert probes == [False, False]
    successor = successor_id(PRED, nonce)
    [row] = host.PENDING
    if busy_probes == 2:
        assert answer["unconfirmed"] and not answer["ok"] and not _admissions(host)
        assert _result(host, successor) is None and row["_continuation_prepared"]
        assert call("mind-2", "other-task")[1]["error"] == "already_continued"
        assert _press()["error"] == "already_continued" and not _admissions(host)
        new_nonce, answer = call("mind-1", "second-call")
        assert new_nonce != nonce and answer.get("replay"), answer
    assert answer.get("ok") and answer["task_id"] == successor, answer
    assert len(host.PENDING) == 1 and host.PENDING[0] is row and "_continuation_prepared" not in row
    claim = _result(host, PRED)["continued_by"]
    assert claim["state"] == "admitted" and claim["action_nonce"] == nonce
    assert claim["by"]["text"] == "first-call" and _result(host, successor)["metadata"]["processing"] == FAST
    assert call("mind-1", "third-call")[1]["error"] == "already_continued"
    [event] = _admissions(host)
    assert event["task_id"] == successor


def test_a_declared_http_author_cannot_bind_a_later_mind_call(host, monkeypatch):
    from supervisor.events_mind_controls import _apply

    with monkeypatch.context() as fault:
        fault.setattr(host, "publish_queue_snapshot", lambda reason: False)
        failed = admission.admit_continuation(PRED, action_nonce=NONCE, declared_by={
            "actor": "ouroboros", "task_id": "mind-1", "declared": True})
    assert failed["error"] == "queue_snapshot_persist_failed"
    answer = _apply({"action": "continue_task", "task_id": PRED, "actor_task_id": "mind-1",
                     "action_nonce": "different-call"})
    assert answer["error"] == "already_continued" and answer["state"] == "bound" and not host.PENDING
    assert not _admissions(host) and _press()["task_id"] == NEXT


def test_a_damaged_claim_is_not_an_unused_predecessor(host):
    task_results.write_task_result(host.DRIVE_ROOT, PRED, _result(host, PRED)["status"], continued_by={})
    assert _press()["error"] == "continuation_identity_conflict"
    assert _result(host, PRED)["continued_by"] == {}
    assert not host.PENDING and _result(host) is None


@pytest.mark.parametrize("bad", [{}, "damaged", {"binding": {}}, {"binding": {"action_nonce": "another"}}])
def test_a_damaged_receipt_cannot_be_replaced_by_a_queue_hint(host, monkeypatch, bad):
    publish = host.publish_queue_snapshot

    def damage(reason):
        if reason == "owner_continue_admitted":
            host.ensure_control_task_result(NEXT)
            task_results.write_task_result(host.DRIVE_ROOT, NEXT, "scheduled", continuation_admission=bad)
        return publish(reason=reason)

    monkeypatch.setattr(host, "publish_queue_snapshot", damage)
    first = _press()
    assert not first["ok"], first
    assert _press()["error"] == "continuation_identity_conflict"
    assert _result(host)["continuation_admission"] == bad
    assert _result(host, PRED)["continued_by"]["state"] == "bound"
    assert host.PENDING[0]["_continuation_prepared"]


def test_a_stop_during_the_receipt_write_cannot_leave_a_scheduled_card(host, monkeypatch):
    write = task_results.write_task_result

    def take(*args, **kwargs):
        if "continuation_admission" in kwargs:
            with host._queue_lock:
                host.PENDING.clear()
        return write(*args, **kwargs)

    monkeypatch.setattr(task_results, "write_task_result", take)
    assert _press()["unconfirmed"]
    assert _result(host) is None and _result(host, PRED)["continued_by"]["state"] == "bound"


@pytest.mark.parametrize("foreign", [False, True], ids=["dispatch", "other_admission"])
def test_old_preparation_cannot_release_a_conflicting_receipt(host, monkeypatch, foreign):
    row, card = _fail_after_receipt(host, monkeypatch)
    receipt = card["continuation_admission"]
    if foreign:
        task_results.write_task_result(host.DRIVE_ROOT, NEXT, "scheduled", api_admission={"token": "other", "status": "accepted"})
        assert _press()["error"] == "continuation_identity_conflict"
    else:
        task_results.write_task_result(host.DRIVE_ROOT, NEXT, "scheduled", admitted_dispatch="possible",
                                       admitted_dispatch_attempt=1, admitted_dispatch_mark="earlier")
        assert _press()["unconfirmed"]
    assert row["_continuation_prepared"] and _result(host, PRED)["continued_by"]["state"] == "bound"
    assert _result(host)["continuation_admission"] == receipt and not _admissions(host)


def test_a_newer_choice_wins_between_the_receipt_and_queue_release(host, monkeypatch):
    write = task_results.write_task_result

    def choose(*args, **kwargs):
        result = write(*args, **kwargs)
        if "continuation_admission" in kwargs:
            owner_model.admit_processing(NEXT, {"request_id": "choice", "action": "processing", "processing": "economy"})
        return result

    monkeypatch.setattr(task_results, "write_task_result", choose)
    assert _press()["ok"]
    [row] = host.PENDING
    assert row["metadata"]["processing"] == _result(host)["metadata"]["processing"] == {"source": "owner", "tier": "economy"}


def test_a_raised_barrier_withdraws_and_frees_staged_files_outside_q(host, monkeypatch):
    from ouroboros import artifacts

    publish, removed = host.publish_queue_snapshot, []

    def fail(reason):
        if reason == "owner_continue_admitted":
            raise OSError("snapshot failed")
        return publish(reason=reason)

    def remove(staged):
        removed.append((staged, host._queue_lock._is_owned(), NEXT in host.ADMISSION_RESERVATIONS))

    monkeypatch.setattr(host, "publish_queue_snapshot", fail)
    monkeypatch.setattr(admission, "_carry_inputs", lambda *args: ["input"])
    monkeypatch.setattr(artifacts, "remove_staged_attachments", remove)
    assert _press()["error"] == "queue_snapshot_persist_failed"
    assert removed == [(["input"], False, True)]
    assert not host.ADMISSION_RESERVATIONS and not host.PENDING


def test_continue_receipt_io_never_holds_the_queue_lock(host, monkeypatch):
    reads, writes = [], []
    load, write = task_results.load_task_result, task_results.write_task_result

    def read(root, task_id, **kwargs):
        if task_id == NEXT:
            reads.append(host._queue_lock._is_owned())
        return load(root, task_id, **kwargs)

    def record(*args, **kwargs):
        if "continuation_admission" in kwargs:
            writes.append(host._queue_lock._is_owned())
        return write(*args, **kwargs)

    monkeypatch.setattr(task_results, "load_task_result", read)
    monkeypatch.setattr(task_results, "write_task_result", record)
    assert _press()["ok"] and _press()["replay"]
    assert writes == [False] and reads and not any(reads), (writes, reads)


def _continue_http(nonce):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway.task_continue import api_task_continue

    path = f"/api/tasks/{PRED}/continue"
    client = TestClient(Starlette(routes=[Route("/api/tasks/{task_id}/continue", api_task_continue, methods=["POST"])]))
    return client.post(path, json={"action_nonce": nonce})


@pytest.mark.parametrize("damaged", [b'{"pending":', b'{"running": []}'])
def test_unreadable_saved_queue_does_not_invalidate_the_http_nonce(host, damaged):
    from supervisor.queue_snapshot import saved_queue_decision

    path = host.QUEUE_SNAPSHOT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(damaged)
    assert saved_queue_decision() is None
    response = _continue_http(NONCE)
    assert response.status_code == 503 and response.json()["reason_code"] == "queue_not_restored", response.text
    assert path.read_bytes() == damaged and not host.PENDING and not _admissions(host)
    assert "continued_by" not in _result(host, PRED) and _result(host) is None
    bad = _continue_http("short")
    assert bad.status_code == 400 and bad.json()["reason_code"] == "invalid_action_nonce"


def test_unconfirmed_custody_is_retryable_over_http(host, monkeypatch):
    from ouroboros.gateway.schema import contract_document, contract_typed_dict, validate_ingress
    from ouroboros.owner_keep import claim_lock

    assert _continue_http(12345678).status_code == 400
    with monkeypatch.context() as fault:
        publish = host.publish_queue_snapshot
        fault.setattr(host, "publish_queue_snapshot",
                      lambda reason: reason != "owner_continue_admitted" and publish(reason=reason))
        assert _press()["error"] == "queue_snapshot_persist_failed"
    conflict = _continue_http("other-press")
    assert conflict.status_code == 409 and conflict.json()["reason_code"] == "already_continued"
    assert conflict.json()["state"] == "bound" and conflict.json()["action_nonce"] == NONCE
    assert _continue_http(conflict.json()["action_nonce"]).json()["ok"]
    with claim_lock(host.DRIVE_ROOT, PRED) as locked:
        assert locked
        response = _continue_http(NONCE)
    assert response.status_code == 503, response.text
    assert response.json()["unconfirmed"] and response.json()["reason_code"] == "continuation_custody_busy"
    document = contract_document()
    [route] = [entry for entry in document["http"] if entry["method"] == "POST"
               and entry["path"] == "/api/tasks/{task_id}/continue"]
    [success] = route["responses"]["200"]["schemas"]
    assert "held" not in document["schemas"][success].get("required", ())
    for reply in (conflict, response):
        schemas = route["responses"][str(reply.status_code)]["schemas"]
        body = reply.json()
        assert body["task_id"] == PRED and body["successor_task_id"] == NEXT
        # The open ErrorResponse would accept the extra fields without publishing them.
        assert any(body.keys() <= document["schemas"][name]["properties"].keys()
                   and not validate_ingress(body, contract_typed_dict(name)) for name in schemas)
    assert "ErrorResponse" in route["responses"]["503"]["schemas"]  # a bare json_exception
    assert _continue_http(NONCE).json()["task_id"] == NEXT
    assert _continue_http("other-press").status_code == 409

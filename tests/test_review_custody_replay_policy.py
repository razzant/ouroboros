"""Focused terminal replay and physical-attempt history regressions."""

from __future__ import annotations

import pytest


def _freeze_slot_clock(monkeypatch, *slot_ids):
    """Classification is the contract where this is used; the late cases pin expiry. Worker start
    and custody-write latency is not a classification change, so the named slots (default all)
    never reach their window (#1889)."""
    import time

    from ouroboros import review_custody

    start, real = time.monotonic(), review_custody.monotonic_now
    monkeypatch.setattr(review_custody, "monotonic_now",
                        lambda slot: start if not slot_ids or slot in slot_ids else real(slot))


@pytest.mark.parametrize('unpriced_rejection', [False, True], ids=['http', 'zai-rejection-with-unresolved-price'])
def test_keyed_terminal_api_error_is_replayed_while_sibling_is_late(tmp_path, monkeypatch, unpriced_rejection):
    """A settled API slot must not be bought twice while its cycle sibling settles."""
    import threading
    from types import SimpleNamespace

    from ouroboros.llm_stream import RejectedProviderStream
    from ouroboros.review_custody import _attach_worker_exception_facts, run_custodied_review_slots
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_substrate import ReviewActorRecord, ReviewRequest, ReviewSlot
    from ouroboros.usage_accounting import UsageScope

    calls = []
    late_started = threading.Event()
    late_finished = threading.Event()
    release_late = threading.Event()
    ctx = SimpleNamespace()
    _freeze_slot_clock(monkeypatch, "fast")
    request = ReviewRequest(
        surface="plan_review", goal="review", task_id="mixed-cycle",
        retry_key="plan_review:mixed-cycle:1",
    )
    slots = [
        ReviewSlot(slot_id="fast", model="test/model", route=ReviewRouteKind.API_CHAT,
                   timeout_sec=0.2),
        ReviewSlot(slot_id="late", model="test/model", route=ReviewRouteKind.API_CHAT,
                   timeout_sec=0.01),
    ]

    def run_slot(slot, operation_id, _retry_state, _deadline, _checkpoint):
        calls.append(slot.slot_id)
        if slot.slot_id == "late":
            late_started.set()
            assert release_late.wait(60), "late sibling was never released"
            late_finished.set()
        actor = ReviewActorRecord(
            slot_id=slot.slot_id, model=slot.model, status="error",
            error=f"{slot.slot_id} terminal API error", operation_id=operation_id,
            http_status=(None if unpriced_rejection else 500) if slot.slot_id == 'fast' else 503,
            usage={},
        )
        if slot.slot_id == 'fast' and unpriced_rejection:
            error = RejectedProviderStream('Interrupted direct reply')
            error.interrupted_tool_batch = True
            error.stream_receipt = {'attempt_id': 'zai-wire', 'complete': True}
            error.physical_attempt_capture = SimpleNamespace(provider='zai', attempt_id='zai-wire', state='unresolved')
            _attach_worker_exception_facts(actor, error)
        return actor

    def error_actor(slot, error, operation_id="", operation_state="settled"):
        return ReviewActorRecord(
            slot_id=slot.slot_id, model=slot.model, status="error", error=error,
            operation_id=operation_id, operation_state=operation_state,
        )

    args = dict(
        request=request, slots=slots, usage_ctx=ctx, task_id=request.task_id,
        usage_meta={}, review_usage_scope=UsageScope(drive_root=tmp_path, task_id=request.task_id),
        run_slot=run_slot, error_actor=error_actor,
    )
    try:
        first = run_custodied_review_slots(**args)
        assert {actor.slot_id: actor.operation_state for actor in first} == {
            "fast": "settled", "late": "in_flight",
        }
        assert late_started.wait(60), "late sibling never started"
        assert getattr(ctx, "_review_settled_attempts", {})
        second = run_custodied_review_slots(**args)
        # Both slots run on independent workers; custody guarantees one call each,
        # not which worker the scheduler enters first.
        assert sorted(calls) == ["fast", "late"]
        assert {actor.slot_id: actor.operation_state for actor in second} == {
            "fast": "settled", "late": "in_flight",
        }
        if unpriced_rejection:
            before, after = (next(actor for actor in wave if actor.slot_id == 'fast') for wave in (first, second))
            assert before.operation_id == after.operation_id and not after.late_result_pending
            assert after.usage['physical_attempt_state'] == 'unresolved'
            assert after.usage['interrupted_batch_end_attempt_id'] == 'zai-wire'
    finally:
        release_late.set()
        assert late_finished.wait(60), "late sibling did not finish"


def test_a_call_notes_only_what_its_own_workers_may_still_pay(tmp_path, monkeypatch):
    """#3418: as a call returns or fails, custody notes in that call's own ledger (``review_price.note_send``) each
    worker it started that could still hand off, send or read. Neither strict JSON nor an unparsed verdict proves a
    new Light call; a first handoff stays first. A relay to the live worker and a replay of settled answers are
    joins and add nothing to the observing call's ledger."""
    import threading
    from types import SimpleNamespace

    from ouroboros.review_custody import run_custodied_review_slots
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_price import note_send
    from ouroboros.review_substrate import ReviewActorRecord, ReviewRequest, ReviewSlot
    from ouroboros.review_wave import ReviewWave
    from ouroboros.usage_accounting import UsageScope

    methods = {"strict": "strict", "unparsed": "unparsed", "handed": "unparsed"}
    release, started = threading.Event(), threading.Condition()
    started_left = set()
    threads = []
    caller, real_start = threading.current_thread(), threading.Thread.start

    def track_start(thread):
        real_start(thread)
        if threading.current_thread() is caller and thread.name.startswith("ouroboros-review-"):
            threads.append(thread)

    monkeypatch.setattr(threading.Thread, "start", track_start)
    ctx = SimpleNamespace(_review_continuation_sends={})
    _freeze_slot_clock(monkeypatch)
    request = ReviewRequest(surface="plan_review", goal="review", task_id="own-ledger",
                            retry_key="plan_review:own-ledger:1")
    slots = [ReviewSlot(slot_id=slot_id, model="test/model", route=ReviewRouteKind.API_CHAT,
                        timeout_sec=0.2 if slot_id in methods else 0.01) for slot_id in (*methods, "left")]

    def run_slot(slot, operation_id, _retry_state, _deadline, _checkpoint):
        if slot.slot_id == "handed":  # as ``continuation_send_admitted`` notes a start it handed off first
            note_send(ctx._review_continuation_sends, operation_id, True)
        if slot.slot_id == "left":
            with started:
                started_left.add(operation_id)
                started.notify_all()
            assert release.wait(60), "a left worker was never released"
        return ReviewActorRecord(slot_id=slot.slot_id, model=slot.model, status="ok", raw_text="[]",
                                 operation_id=operation_id, usage={"verdict_method": methods.get(slot.slot_id, "")})

    def error_actor(slot, error, operation_id="", operation_state="settled"):
        return ReviewActorRecord(slot_id=slot.slot_id, model=slot.model, status="error", error=error,
                                 operation_id=operation_id, operation_state=operation_state)

    failing = ReviewRequest(surface="plan_review", goal="review", task_id="own-ledger",
                            retry_key="plan_review:own-ledger:2")
    failure = OSError("the call failed after it started its worker")
    failed_operation_id = None
    real_collect = ReviewWave.collect

    def collect(wave, request, slot_entries, slot_deadlines, *args, clock, **kwargs):
        nonlocal failed_operation_id
        entry = slot_entries["left"]
        assert not entry.returned.is_set(), "the left worker returned before it could block"
        with started:
            assert started.wait_for(lambda: entry.operation_id in started_left, timeout=10), (
                f"left worker {entry.operation_id} did not enter run_slot"
            )
        if request.retry_key == failing.retry_key:
            failed_operation_id = entry.operation_id
            raise failure
        # Expire only the blocked seat, and only after it has entered run_slot.
        return real_collect(
            wave, request, slot_entries, slot_deadlines, *args,
            clock=lambda slot_id: slot_deadlines[slot_id] if slot_id == "left" else clock(slot_id),
            **kwargs,
        )

    monkeypatch.setattr(ReviewWave, "collect", collect)
    args = dict(request=request, slots=slots, usage_ctx=ctx, task_id=request.task_id, usage_meta={},
                review_usage_scope=UsageScope(drive_root=tmp_path, task_id=request.task_id),
                run_slot=run_slot, error_actor=error_actor)
    try:
        first = run_custodied_review_slots(**args)
        ops = {actor.slot_id: actor.operation_id for actor in first}
        assert [actor.operation_state for actor in first if actor.slot_id == "left"] == ["in_flight"]
        assert ctx._review_continuation_sends == {ops["handed"]: True, ops["left"]: False}
        ctx._review_continuation_sends = {}
        second = run_custodied_review_slots(**args)
        assert {actor.slot_id: actor.operation_id for actor in second} == ops
        assert ctx._review_continuation_sends == {}, "a relay and a replay are joins this call did not pay"
        with pytest.raises(OSError, match="after it started") as raised:
            run_custodied_review_slots(**{**args, "request": failing, "slots": slots[-1:]})
        assert raised.value is failure
        assert failed_operation_id and failed_operation_id != ops["left"]
        assert ctx._review_continuation_sends == {failed_operation_id: False}, (
            "only the failed call's own blocked worker may still pay"
        )
    finally:
        release.set()
        for thread in threads:
            thread.join(timeout=10)
    assert not [thread.name for thread in threads if thread.is_alive()], "review threads did not finish"


def test_a_change_purchase_sends_its_own_reservation_where_another_purchase_settled_the_seat(tmp_path, monkeypatch):
    """#3418: a change review's retry key omits its question, so a later purchase under that key (a changed question, or
    a repeat whose earlier row was compacted) finds the first purchase's settled answers cached. A seat cached under
    another operation than this purchase reserved sends its reservation; one reserved under the cached operation still
    replays free, a live seat is joined and an unknown one never re-sent; a commit keeps its own replay policy; and the
    dispatch plan read before any send says the same."""
    import threading
    import time
    from types import SimpleNamespace

    from ouroboros.review_custody import _ACTIVE, _ACTIVE_LOCK, _attempt_key, review_dispatch_plan, run_custodied_review_slots
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_substrate import ReviewActorRecord, ReviewRequest, ReviewSlot
    from ouroboros.usage_accounting import UsageScope

    sent, started, release, finished = [], threading.Event(), threading.Event(), threading.Event()
    _freeze_slot_clock(monkeypatch, "asked", "same", "unknown")  # "live" keeps the real clock: its window ends
    request = ReviewRequest(surface="multi_model_review", goal="review", task_id="purchase-compare",
                            retry_key="review:purchase-compare")
    slots = [ReviewSlot(slot_id=slot_id, model="test/model", route=ReviewRouteKind.API_CHAT,
                        timeout_sec=0.01 if slot_id == "live" else 0.2) for slot_id in ("asked", "same", "unknown", "live")]

    def run_slot(slot, operation_id, _retry_state, _deadline, _checkpoint):
        sent.append(operation_id)
        if slot.slot_id == "live":
            started.set()
            assert release.wait(60), "the live seat was never released"
            finished.set()
        if slot.slot_id == "unknown":  # its outcome is unknown: never sent again
            return ReviewActorRecord(slot_id=slot.slot_id, model=slot.model, status="error", error="socket outcome "
                                     "unknown", operation_id=operation_id, usage={"physical_attempt_state": "unresolved"})
        return ReviewActorRecord(slot_id=slot.slot_id, model=slot.model, status="ok", raw_text="[]", operation_id=operation_id)

    def error_actor(slot, error, operation_id="", operation_state="settled"):
        return ReviewActorRecord(slot_id=slot.slot_id, model=slot.model, status="error", error=error,
                                 operation_id=operation_id, operation_state=operation_state)

    ctx = SimpleNamespace()

    def purchase(tool, **reserved):
        ctx._current_review_tool_name, ctx._review_reserved_operations = tool, {"multi_model_review": reserved}
        plan = {slot_id: kind for slot_id, (kind, _operation) in review_dispatch_plan(request, slots, ctx).items()}
        actors = run_custodied_review_slots(
            request=request, slots=slots, usage_ctx=ctx, task_id=request.task_id, usage_meta={}, run_slot=run_slot,
            review_usage_scope=UsageScope(drive_root=tmp_path, task_id=request.task_id), error_actor=error_actor)
        keys, deadline = {_attempt_key(request, slot) for slot in slots[:3]}, time.monotonic() + 60
        while time.monotonic() < deadline:  # a settled worker leaves the live registry as its publication ends
            with _ACTIVE_LOCK:
                if not keys & set(_ACTIVE):
                    break
            time.sleep(0.01)
        return plan, {actor.slot_id: actor for actor in actors}

    try:
        purchase("review_change", asked="op-1", same="op-same", unknown="op-unknown", live="op-live")
        assert started.wait(60) and sorted(sent) == ["op-1", "op-live", "op-same", "op-unknown"]
        plan, second = purchase("review_change", asked="op-2", same="op-same", unknown="op-2u", live="op-2l")
        assert plan == {"asked": "send", "same": "settled", "unknown": "settled", "live": "relay"}, plan
        assert sorted(sent) == ["op-1", "op-2", "op-live", "op-same", "op-unknown"], "only the asked seat sends again"
        assert (second["asked"].operation_id, second["asked"].status) == ("op-2", "ok")
        assert second["same"].operation_id == "op-same" and second["live"].operation_state == "in_flight"
        assert (second["unknown"].operation_id, second["unknown"].failure_code) == ("op-unknown", "provider_outcome_unknown")
        plan, commit = purchase("commit_reviewed", asked="op-3", same="op-3s", unknown="op-3u", live="op-3l")
        assert (plan["asked"], commit["asked"].operation_id) == ("settled", "op-2"), "the commit gate's own replays"
        assert len(sent) == 5
    finally:
        release.set()
        assert finished.wait(60), "the live seat did not finish"


def test_unresolved_terminal_http_capture_is_replayed_without_second_dispatch(tmp_path, monkeypatch):
    """A typed provider response makes an unresolved ledger row known-terminal."""
    from types import SimpleNamespace

    from ouroboros.review_custody import run_custodied_review_slots
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_substrate import ReviewActorRecord, ReviewRequest, ReviewSlot
    from ouroboros.usage_accounting import UsageScope

    calls = []
    ctx = SimpleNamespace()
    _freeze_slot_clock(monkeypatch)
    request = ReviewRequest(
        surface="plan_review", goal="review", task_id="terminal-capture",
        retry_key="plan_review:terminal-capture:1",
    )
    slot = ReviewSlot(
        slot_id="only", model="test/model", route=ReviewRouteKind.API_CHAT,
        timeout_sec=0.2,
    )

    def run_slot(slot, operation_id, _retry_state, _deadline, _checkpoint):
        calls.append(slot.slot_id)
        return ReviewActorRecord(
            slot_id=slot.slot_id, model=slot.model, status="error",
            error="provider returned 503", operation_id=operation_id,
            http_status=503,
            usage={"physical_attempt_state": "unresolved", "provider_status_code": 503},
        )

    def error_actor(slot, error, operation_id="", operation_state="settled"):
        return ReviewActorRecord(
            slot_id=slot.slot_id, model=slot.model, status="error", error=error,
            operation_id=operation_id, operation_state=operation_state,
        )

    args = dict(
        request=request, slots=[slot], usage_ctx=ctx, task_id=request.task_id,
        usage_meta={}, review_usage_scope=UsageScope(drive_root=tmp_path, task_id=request.task_id),
        run_slot=run_slot, error_actor=error_actor,
    )
    first = run_custodied_review_slots(**args)
    second = run_custodied_review_slots(**args)

    assert calls == ["only"]
    assert first[0].operation_state == "settled"
    assert second[0].operation_id == first[0].operation_id
    assert second[0].usage["physical_attempt_state"] == "unresolved"
    assert second[0].http_status == 503


def test_unresolved_capture_without_terminal_status_is_no_resend_without_typed_code(tmp_path, monkeypatch):
    """A legacy actor cannot turn an unknown physical outcome into a resend."""
    from types import SimpleNamespace

    from ouroboros.review_custody import run_custodied_review_slots
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_substrate import ReviewActorRecord, ReviewRequest, ReviewSlot
    from ouroboros.usage_accounting import UsageScope

    calls = []
    ctx = SimpleNamespace()
    _freeze_slot_clock(monkeypatch)
    request = ReviewRequest(
        surface="plan_review", goal="review", task_id="unknown-capture",
        retry_key="plan_review:unknown-capture:1",
    )
    slot = ReviewSlot(
        slot_id="only", model="test/model", route=ReviewRouteKind.API_CHAT,
        timeout_sec=0.2,
    )

    def run_slot(slot, operation_id, _retry_state, _deadline, _checkpoint):
        calls.append(slot.slot_id)
        return ReviewActorRecord(
            slot_id=slot.slot_id, model=slot.model, status="error",
            error="socket outcome unknown", operation_id=operation_id,
            usage={"physical_attempt_state": "unresolved"},
        )

    def error_actor(slot, error, operation_id="", operation_state="settled"):
        return ReviewActorRecord(
            slot_id=slot.slot_id, model=slot.model, status="error", error=error,
            operation_id=operation_id, operation_state=operation_state,
        )

    args = dict(
        request=request, slots=[slot], usage_ctx=ctx, task_id=request.task_id,
        usage_meta={}, review_usage_scope=UsageScope(drive_root=tmp_path, task_id=request.task_id),
        run_slot=run_slot, error_actor=error_actor,
    )
    first = run_custodied_review_slots(**args)
    second = run_custodied_review_slots(**args)

    assert calls == ["only"]
    assert first[0].operation_state == "custody_lost"
    assert second[0].operation_state == "custody_lost"
    assert second[0].failure_code == "provider_outcome_unknown"
    assert second[0].late_result_pending is True


def test_unknown_physical_capture_state_is_no_resend_even_with_terminal_status(tmp_path, monkeypatch):
    """Malformed physical provenance must win over an otherwise typed status."""
    from types import SimpleNamespace

    from ouroboros.review_custody import (
        _NO_RESEND, _attempt_key, run_custodied_review_slots,
    )
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_substrate import ReviewActorRecord, ReviewRequest, ReviewSlot
    from ouroboros.usage_accounting import UsageScope

    calls = []
    ctx = SimpleNamespace()
    _freeze_slot_clock(monkeypatch)
    request = ReviewRequest(
        surface="plan_review", goal="review", task_id="unknown-physical-state",
        retry_key="plan_review:unknown-physical-state:1",
    )
    slot = ReviewSlot(
        slot_id="only", model="test/model", route=ReviewRouteKind.API_CHAT,
        timeout_sec=0.2,
    )

    def run_slot(slot, operation_id, _retry_state, _deadline, _checkpoint):
        calls.append(operation_id)
        return ReviewActorRecord(
            slot_id=slot.slot_id, model=slot.model, status="error",
            error="malformed physical state", operation_id=operation_id,
            http_status=503,
            usage={"physical_attempt_state": "future_state", "provider_status_code": 503},
        )

    def error_actor(slot, error, operation_id="", operation_state="settled"):
        return ReviewActorRecord(
            slot_id=slot.slot_id, model=slot.model, status="error", error=error,
            operation_id=operation_id, operation_state=operation_state,
        )

    args = dict(
        request=request, slots=[slot], usage_ctx=ctx, task_id=request.task_id,
        usage_meta={}, review_usage_scope=UsageScope(
            drive_root=tmp_path, task_id=request.task_id,
        ), run_slot=run_slot, error_actor=error_actor,
    )
    first = run_custodied_review_slots(**args)
    second = run_custodied_review_slots(**args)

    assert len(calls) == 1
    assert first[0].operation_state == "custody_lost"
    assert first[0].failure_code == "provider_outcome_unknown"
    assert first[0].late_result_pending is True
    assert first[0].usage["physical_attempt_state"] == "unresolved"
    assert first[0].usage.get("provider_status_code") is None
    assert first[0].http_status is None
    assert second[0].operation_state == "custody_lost"
    assert second[0].operation_id == first[0].operation_id
    assert _attempt_key(request, slot) in _NO_RESEND


def test_unknown_exception_capture_projects_custody_loss_over_http_status():
    """Exception capture validation must not let status text launder custody."""
    from types import SimpleNamespace

    from ouroboros.review_custody import _ReviewAttemptHistory, _review_exception_projection

    exc = RuntimeError("provider returned 503")
    exc.physical_attempt_capture = SimpleNamespace(
        state="future_state", provider_status_code=503,
    )
    history = _ReviewAttemptHistory()
    history.observe(exc)

    custody, state, status, operation_state, failure_code = _review_exception_projection(
        exc, {"provider_status_code": 503}, history, {},
    )

    assert state == "unresolved"
    assert status is None
    assert operation_state == "custody_lost"
    assert failure_code == "provider_outcome_unknown"
    assert custody == {"physical_attempt_state": "unresolved", "review_failure_phase": "delivery"}


def test_coordinator_does_not_retry_malformed_physical_capture(tmp_path, monkeypatch):
    """A typed 503 cannot launder an unknown capture into retry authority."""
    from types import SimpleNamespace

    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_substrate import ReviewRequest, ReviewSlot, run_review_request

    class MalformedCaptureExecutor:
        def __init__(self):
            self.execute_calls = 0

        class ProviderFailure(RuntimeError):
            @property
            def code(self):
                return ""

        def restore_custody(self, _state):
            return None

        def set_pending_invocation_checkpoint(self, _checkpoint):
            return None

        def prompt_payload(self):
            return {"messages": []}

        def prompt_chars(self):
            return 0

        def execute(self):
            self.execute_calls += 1
            error = self.ProviderFailure("provider returned 503")
            error.status_code = 503
            error.physical_attempt_capture = SimpleNamespace(
                state="future_state", provider_status_code=503,
            )
            raise error

        def failure_custody(self):
            return {}

    executor = MalformedCaptureExecutor()
    monkeypatch.setattr(
        "ouroboros.review_substrate._review_route_executor",
        lambda *_args, **_kwargs: executor,
    )
    result = run_review_request(
        ReviewRequest(
            surface="multi_model_review", goal="review",
            task_id="malformed-capture-retry",
            retry_key="commit_review:malformed-capture-retry:1",
        ),
        slots=[ReviewSlot(
            slot_id="only", model="test/model", route=ReviewRouteKind.API_CHAT,
        )],
        drive_root=tmp_path, usage_ctx=SimpleNamespace(),
    )

    assert executor.execute_calls == 1
    assert result.actors[0]["operation_state"] == "custody_lost"
    assert result.actors[0]["failure_code"] == "provider_outcome_unknown"
    assert result.actors[0]["late_result_pending"] is True
    assert "provider returned 503" in result.actors[0]["error"]


def test_coordinator_propagates_terminal_capture_status_for_same_cycle_replay(
    tmp_path, monkeypatch,
):
    """The coordinator must carry capture status into custody, not just its state."""
    from types import SimpleNamespace

    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_substrate import ReviewRequest, ReviewSlot, run_review_request

    class ProviderFailure(RuntimeError):
        pass

    class TerminalExecutor:
        def __init__(self):
            self.execute_calls = 0

        def restore_custody(self, _state):
            return None

        def set_pending_invocation_checkpoint(self, _checkpoint):
            return None

        def prompt_payload(self):
            return {"messages": []}

        def prompt_chars(self):
            return 0

        def execute(self):
            self.execute_calls += 1
            error = ProviderFailure("provider HTTP 503")
            error.physical_attempt_capture = SimpleNamespace(
                state="unresolved", provider_status_code=503,
            )
            raise error

        def failure_custody(self):
            return {}

    executor = TerminalExecutor()
    monkeypatch.setattr(
        "ouroboros.review_substrate._review_route_executor",
        lambda *_args, **_kwargs: executor,
    )
    request = ReviewRequest(
        surface="plan_review", goal="review", task_id="capture-propagation",
        retry_key="plan_review:capture-propagation:1",
    )
    slot = ReviewSlot(slot_id="only", model="test/model", route=ReviewRouteKind.API_CHAT)
    ctx = SimpleNamespace()
    first = run_review_request(request, slots=[slot], drive_root=tmp_path, usage_ctx=ctx)
    second = run_review_request(request, slots=[slot], drive_root=tmp_path, usage_ctx=ctx)

    assert executor.execute_calls == 1
    assert first.actors[0]["http_status"] == 503
    assert first.actors[0]["usage"]["provider_status_code"] == 503
    assert second.actors[0]["operation_id"] == first.actors[0]["operation_id"]


@pytest.mark.parametrize("capture_path", ["exception_only", "fresh_thread_local", "unrelated_incoming", "canonical"])
def test_late_strict_paid_stamp_failure_keeps_the_send_failure_and_sends_once(tmp_path, monkeypatch, caplog,
                                                                              capture_path):
    """#1652 on the packet rail through the real API executor. A compatibility transport that sent
    without the canonical marker, then failed, keeps ITS exception, capture and attempt id when the
    strict paid stamp then fails: one send, no retry, the failed send observed, the stamp failure
    logged. The capture rides on the exception alone, on a fresh thread-local too, or beside an
    unrelated earlier one; a canonical transport is still refused before any send."""
    from types import SimpleNamespace

    from ouroboros import review_execution
    from ouroboros import usage_accounting as ua
    from ouroboros.review_dispatch import ReviewPaidStamp
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_substrate import ReviewRequest, ReviewSlot, run_review_request

    def capture(attempt_id, state):
        return ua.PhysicalAttemptCapture(attempt_id=attempt_id, model="test/model", provider="test", state=state,
                                         candidate_measurement_kind="opaque")

    sends, errors, writes, observed = [], [], [], []
    task_id = f"late-stamp-{capture_path}"  # custody replays a settled operation by its identity

    class Transport:
        def chat(self, **_kwargs):
            if capture_path == "canonical":
                return ua.execute_physical_attempt(ua.AttemptRequest(model="test/model", provider="test",
                    reservation_usd=1.0, drive_root=tmp_path, task_id=task_id, root_task_id=task_id),
                    lambda: sends.append("send"))
            sends.append("send")
            error = RuntimeError("socket reset after the request left")
            error.physical_attempt_capture = capture("attempt-sent", "dispatched")
            if capture_path == "fresh_thread_local":
                ua.adopt_physical_attempt_capture(error.physical_attempt_capture)
            errors.append(error)
            raise error

    def stamp_write():
        writes.append("write")
        raise RuntimeError("commit review paid write-ahead could not be verified")

    real_observe = review_execution.observe_failed_review_send

    def observe(observer, exc):
        observed.append(exc)
        real_observe(lambda row: (observed.append(row), observer(row)), exc)

    monkeypatch.setattr(review_execution, "observe_failed_review_send", observe)
    previous = ua.last_physical_attempt_capture()  # this thread's own receipt, restored below
    ua.adopt_physical_attempt_capture(capture("attempt-earlier", "settled") if capture_path == "unrelated_incoming" else None)
    try:
        result = run_review_request(
            ReviewRequest(surface="multi_model_review", goal="review", task_id=task_id,
                          retry_key=f"commit_review:{task_id}:1"),
            slots=[ReviewSlot(slot_id="only", model="test/model", route=ReviewRouteKind.API_CHAT)],
            drive_root=tmp_path, llm=Transport(),
            usage_ctx=SimpleNamespace(_review_paid_stamp=ReviewPaidStamp(stamp_write, fail_closed=True)))
    finally:
        ua.adopt_physical_attempt_capture(previous)
    actor = result.actors[0]
    if capture_path == "canonical":
        assert sends == [] and writes == ["write"] and actor["operation_state"] == "not_dispatched"
        assert "after a dispatched send" not in caplog.text
        return
    assert sends == ["send"] and writes == ["write"], "one physical send; the late stamp ran once"
    assert observed[0] is errors[0], "the failed-send observer saw the send's own exception"
    attempts = {attempt for row in observed[1:] for attempt in row.get("ledger_attempt_ids") or []}
    assert attempts == {"attempt-sent"}
    assert "socket reset after the request left" in actor["error"]
    assert (actor["operation_state"], actor["failure_code"]) == ("custody_lost", "provider_outcome_unknown")
    assert actor["usage"]["physical_attempt_state"] == "dispatched"
    assert "commit review paid write-ahead could not be verified" in caplog.text


def test_budget_exceeded_review_failure_remains_retryable(tmp_path, monkeypatch):
    """A budget refusal before reserve is a $0 row, never sticky custody."""
    from types import SimpleNamespace

    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_substrate import ReviewRequest, ReviewSlot, run_review_request
    from ouroboros.usage_accounting import BudgetExceeded

    class BudgetExecutor:
        execute_calls = 0

        def restore_custody(self, _state):
            return None

        def set_pending_invocation_checkpoint(self, _checkpoint):
            return None

        def prompt_payload(self):
            return {"messages": []}

        def prompt_chars(self):
            return 0

        def execute(self):
            self.execute_calls += 1
            raise BudgetExceeded("review budget exhausted")

        def failure_custody(self):
            return {}

    executor = BudgetExecutor()
    monkeypatch.setattr(
        "ouroboros.review_substrate._review_route_executor",
        lambda *_args, **_kwargs: executor,
    )
    request = ReviewRequest(
        surface="plan_review", goal="review", task_id="budget-refusal",
        retry_key="plan_review:budget-refusal:1",
    )
    slot = ReviewSlot(slot_id="only", model="test/model", route=ReviewRouteKind.API_CHAT)
    ctx = SimpleNamespace()
    first = run_review_request(request, slots=[slot], drive_root=tmp_path, usage_ctx=ctx)
    second = run_review_request(request, slots=[slot], drive_root=tmp_path, usage_ctx=ctx)

    assert executor.execute_calls == 2
    assert first.actors[0]["operation_state"] == "not_dispatched"
    assert second.actors[0]["operation_state"] == "not_dispatched"
    assert not getattr(ctx, "_review_settled_attempts", {})


def test_not_dispatched_error_remains_retryable_for_same_cycle(tmp_path, monkeypatch):
    """A $0 admission refusal must not become a sticky replay actor."""
    from types import SimpleNamespace

    from ouroboros.review_custody import run_custodied_review_slots
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_substrate import ReviewActorRecord, ReviewRequest, ReviewSlot
    from ouroboros.usage_accounting import UsageScope

    calls = []
    ctx = SimpleNamespace()
    _freeze_slot_clock(monkeypatch)
    request = ReviewRequest(
        surface="plan_review", goal="review", task_id="retryable-refusal",
        retry_key="plan_review:retryable-refusal:1",
    )
    slot = ReviewSlot(
        slot_id="only", model="test/model", route=ReviewRouteKind.API_CHAT,
        timeout_sec=0.2,
    )

    def run_slot(slot, operation_id, _retry_state, _deadline, _checkpoint):
        calls.append(slot.slot_id)
        return ReviewActorRecord(
            slot_id=slot.slot_id, model=slot.model, status="error",
            error="deadline exhausted before dispatch", operation_id=operation_id,
            operation_state="not_dispatched",
        )

    def error_actor(slot, error, operation_id="", operation_state="settled"):
        return ReviewActorRecord(
            slot_id=slot.slot_id, model=slot.model, status="not_dispatched",
            error=error, operation_id=operation_id, operation_state=operation_state,
        )

    args = dict(
        request=request, slots=[slot], usage_ctx=ctx, task_id=request.task_id,
        usage_meta={}, review_usage_scope=UsageScope(drive_root=tmp_path, task_id=request.task_id),
        run_slot=run_slot, error_actor=error_actor,
    )
    first = run_custodied_review_slots(**args)
    second = run_custodied_review_slots(**args)

    assert [actor.operation_state for actor in first] == ["not_dispatched"]
    assert [actor.operation_state for actor in second] == ["not_dispatched"]
    assert calls == ["only", "only"]
    assert not getattr(ctx, "_review_settled_attempts", {})


@pytest.mark.parametrize("physical_state", ["reserved", "released"])
def test_pre_dispatch_capture_state_remains_retryable_for_same_cycle(
    tmp_path, monkeypatch, physical_state,
):
    """Explicit pre-dispatch capture facts must not become sticky replay rows."""
    import time
    from types import SimpleNamespace

    from ouroboros.review_custody import (
        _ACTIVE, _ACTIVE_LOCK, _attempt_key, run_custodied_review_slots,
    )
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_substrate import ReviewActorRecord, ReviewRequest, ReviewSlot
    from ouroboros.usage_accounting import UsageScope

    calls = []
    ctx = SimpleNamespace()
    _freeze_slot_clock(monkeypatch)
    request = ReviewRequest(
        surface="plan_review", goal="review", task_id=f"retryable-{physical_state}",
        retry_key=f"plan_review:retryable-{physical_state}:1",
    )
    slot = ReviewSlot(
        slot_id="only", model="test/model", route=ReviewRouteKind.API_CHAT,
        timeout_sec=0.2,
    )

    def run_slot(slot, operation_id, _retry_state, _deadline, _checkpoint):
        calls.append(slot.slot_id)
        return ReviewActorRecord(
            slot_id=slot.slot_id, model=slot.model, status="error",
            error="pre-dispatch failure", operation_id=operation_id,
            usage={"physical_attempt_state": physical_state},
        )

    def error_actor(slot, error, operation_id="", operation_state="settled"):
        return ReviewActorRecord(
            slot_id=slot.slot_id, model=slot.model, status="error", error=error,
            operation_id=operation_id, operation_state=operation_state,
        )

    args = dict(
        request=request, slots=[slot], usage_ctx=ctx, task_id=request.task_id,
        usage_meta={},
        review_usage_scope=UsageScope(drive_root=tmp_path, task_id=request.task_id),
        run_slot=run_slot, error_actor=error_actor,
    )
    first = run_custodied_review_slots(**args)
    # Publication precedes leaving custody; the retry must follow that handoff.
    key = _attempt_key(request, slot)
    deadline = time.monotonic() + 1.0
    while True:
        with _ACTIVE_LOCK:
            settled = key not in _ACTIVE
        if settled:
            break
        assert time.monotonic() < deadline
        time.sleep(0.001)
    second = run_custodied_review_slots(**args)

    assert [actor.operation_state for actor in first] == ["settled"]
    assert [actor.operation_state for actor in second] == ["settled"]
    assert calls == ["only", "only"]
    assert not getattr(ctx, "_review_settled_attempts", {})


def test_late_pre_dispatch_capture_state_remains_retryable_for_same_cycle(tmp_path, monkeypatch):
    """A late worker release must not become a sticky replay row either."""
    import threading
    import time
    from types import SimpleNamespace

    from ouroboros.review_custody import (
        _ACTIVE,
        _ACTIVE_LOCK,
        _attempt_key,
        run_custodied_review_slots,
    )
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_substrate import ReviewActorRecord, ReviewRequest, ReviewSlot
    from ouroboros.usage_accounting import UsageScope

    calls = []
    late_started = threading.Event()
    release_late = threading.Event()
    late_finished = threading.Event()
    ctx = SimpleNamespace()
    clock_start = time.monotonic()

    def logical_now(_slot):
        # Expire the first attempt only once its worker is blocked. Keep the
        # retry inside its own unchanged 10ms logical window: wall-clock worker
        # startup/publication latency is not the retryability contract here.
        return clock_start + (1.0 if late_started.is_set() else 0.0)

    monkeypatch.setattr("ouroboros.review_custody.monotonic_now", logical_now)
    request = ReviewRequest(
        surface="plan_review", goal="review", task_id="late-retryable-release",
        retry_key="plan_review:late-retryable-release:1",
    )
    slot = ReviewSlot(
        slot_id="only", model="test/model", route=ReviewRouteKind.API_CHAT,
        timeout_sec=0.01,
    )
    key = _attempt_key(request, slot)

    def run_slot(slot, operation_id, _retry_state, _deadline, _checkpoint):
        calls.append(slot.slot_id)
        if len(calls) == 1:
            late_started.set()
            assert release_late.wait(1.0)
            late_finished.set()
        return ReviewActorRecord(
            slot_id=slot.slot_id, model=slot.model, status="error",
            error="pre-dispatch failure", operation_id=operation_id,
            usage={"physical_attempt_state": "released"},
        )

    def error_actor(slot, error, operation_id="", operation_state="settled"):
        return ReviewActorRecord(
            slot_id=slot.slot_id, model=slot.model, status="error", error=error,
            operation_id=operation_id, operation_state=operation_state,
        )

    args = dict(
        request=request, slots=[slot], usage_ctx=ctx, task_id=request.task_id,
        usage_meta={},
        review_usage_scope=UsageScope(drive_root=tmp_path, task_id=request.task_id),
        run_slot=run_slot, error_actor=error_actor,
    )
    first = run_custodied_review_slots(**args)
    assert [actor.operation_state for actor in first] == ["in_flight"]
    assert late_started.wait(1.0)
    release_late.set()
    assert late_finished.wait(1.0)
    # The worker signals just before returning, while settlement and removal
    # from process-local custody happen in the coordinator thread afterwards.
    # Wait for that handoff so the second call cannot race the first settlement.
    deadline = time.monotonic() + 1.0
    while True:
        with _ACTIVE_LOCK:
            settled = key not in _ACTIVE
        if settled:
            break
        assert time.monotonic() < deadline
        time.sleep(0.001)
    assert not getattr(ctx, "_review_settled_attempts", {})

    second = run_custodied_review_slots(**args)
    assert [actor.operation_state for actor in second] == ["settled"]
    assert calls == ["only", "only"]
    assert not getattr(ctx, "_review_settled_attempts", {})


def test_frozen_reconciliation_preserves_typed_custody_facts(tmp_path):
    """Durable rows must round-trip the typed failure and capture evidence."""
    from types import SimpleNamespace

    from ouroboros.review_custody import (
        prepare_frozen_review_reconciliation, run_custodied_review_slots,
    )
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_substrate import ReviewRequest, ReviewSlot
    from ouroboros.usage_accounting import UsageScope

    ctx = SimpleNamespace()
    prepare_frozen_review_reconciliation(ctx, SimpleNamespace(
        triad_raw_results=[{
            "slot_id": "only", "model_id": "test/model", "status": "error",
            "text": "", "error": "provider HTTP 503", "operation_id": "op-1",
            "operation_state": "settled", "late_result_pending": False,
            "failure_code": "provider_http_error", "reset_at": "2030-01-01T00:00:00Z",
            "http_status": 503, "transport_status": "http_error",
            "physical_attempt_state": "unresolved", "provider_status_code": 503,
        }],
        scope_raw_result={},
    ))
    request = ReviewRequest(
        surface="multi_model_review", goal="review", task_id="frozen-facts",
        retry_key="commit_review:frozen-facts", reconcile_only=True,
    )
    slot = ReviewSlot(
        slot_id="only", model="test/model", route=ReviewRouteKind.API_CHAT,
    )
    actors = run_custodied_review_slots(
        request=request, slots=[slot], usage_ctx=ctx, task_id=request.task_id,
        usage_meta={}, review_usage_scope=UsageScope(
            drive_root=tmp_path, task_id=request.task_id,
        ),
        run_slot=lambda *_args: pytest.fail("frozen row must not dispatch"),
        error_actor=lambda *_args, **_kwargs: pytest.fail("frozen row must not error"),
    )

    actor = actors[0]
    assert actor.failure_code == "provider_http_error"
    assert actor.reset_at == "2030-01-01T00:00:00Z"
    assert actor.http_status == 503
    assert actor.transport_status == "http_error"
    assert actor.late_result_pending is False
    assert actor.usage["physical_attempt_state"] == "unresolved"
    assert actor.usage["provider_status_code"] == 503


@pytest.mark.parametrize('code', ['api_chat_unavailable', 'degraded_source_unreachable'])
def test_pre_dispatch_route_refusal_is_retryable_not_sticky(tmp_path, monkeypatch, code):
    """A typed route admission refusal is $0 and can be retried on recovery."""
    from types import SimpleNamespace

    from ouroboros.review_execution import ReviewRouteKind, ReviewRouteUnavailable
    from ouroboros.review_substrate import ReviewRequest, ReviewSlot, run_review_request

    class NoTransport:
        def __init__(self):
            self.calls = 0

        def restore_custody(self, _state):
            return None

        def set_pending_invocation_checkpoint(self, _checkpoint):
            return None

        def prompt_payload(self):
            return {"messages": []}

        def prompt_chars(self):
            return 0

        def execute(self):
            self.calls += 1
            if self.calls == 1:
                raise ReviewRouteUnavailable("transport unavailable", code=code)
            from ouroboros.review_execution import ReviewAttemptResult
            return ReviewAttemptResult(message={"content": "[]"}, usage={}, raw_text="[]")

        def failure_custody(self):
            return {}

    executor = NoTransport()
    monkeypatch.setattr(
        "ouroboros.review_substrate._review_route_executor",
        lambda *_args, **_kwargs: executor,
    )
    request = ReviewRequest(
        surface="plan_review", goal="review", task_id="route-refusal",
        retry_key="plan_review:route-refusal:1",
    )
    slot = ReviewSlot(slot_id="only", model="test/model", route=ReviewRouteKind.API_CHAT)
    ctx = SimpleNamespace()
    first = run_review_request(request, slots=[slot], drive_root=tmp_path, usage_ctx=ctx)
    second = run_review_request(request, slots=[slot], drive_root=tmp_path, usage_ctx=ctx)

    assert first.actors[0]["operation_state"] == "not_dispatched"
    assert second.actors[0]["status"] == "ok"
    assert executor.calls == 2
    cached = getattr(ctx, "_review_settled_attempts", {})
    assert all(getattr(actor, "status", "") == "ok" for actor in cached.values())


def test_explicit_custody_lost_worker_actor_cannot_be_cached(tmp_path):
    """A missing exact recovery remains no-resend even without a failure code."""
    from types import SimpleNamespace

    from ouroboros.review_custody import run_custodied_review_slots
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_substrate import ReviewActorRecord, ReviewRequest, ReviewSlot
    from ouroboros.usage_accounting import UsageScope

    calls = []
    ctx = SimpleNamespace()
    request = ReviewRequest(
        surface="plan_review", goal="review", task_id="custody-lost-worker",
        retry_key="plan_review:custody-lost-worker:1",
    )
    slot = ReviewSlot(slot_id="only", model="test/model", route=ReviewRouteKind.API_CHAT)

    def run_slot(*_args):
        calls.append(1)
        from ouroboros.review_execution import ReviewRouteUnavailable
        raise ReviewRouteUnavailable("custody missing", code="review_custody_lost")

    def error_actor(slot, error, operation_id="", operation_state="settled"):
        return ReviewActorRecord(
            slot_id=slot.slot_id, model=slot.model, status="error", error=error,
            operation_id=operation_id, operation_state=operation_state,
        )

    args = dict(
        request=request, slots=[slot], usage_ctx=ctx, task_id=request.task_id,
        usage_meta={}, review_usage_scope=UsageScope(
            drive_root=tmp_path, task_id=request.task_id,
        ), run_slot=run_slot, error_actor=error_actor,
    )
    first = run_custodied_review_slots(**args)
    second = run_custodied_review_slots(**args)

    assert calls == [1]
    assert first[0].operation_state == "custody_lost"
    assert second[0].operation_state == "custody_lost"
    assert not getattr(ctx, "_review_settled_attempts", {})


def test_terminal_status_overrides_legacy_unknown_code(tmp_path):
    """A typed terminal HTTP response stays replayable despite stale legacy code."""
    from types import SimpleNamespace

    from ouroboros.review_custody import run_custodied_review_slots
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_substrate import ReviewActorRecord, ReviewRequest, ReviewSlot
    from ouroboros.usage_accounting import UsageScope

    calls = []
    ctx = SimpleNamespace()
    request = ReviewRequest(
        surface="plan_review", goal="review", task_id="terminal-precedence",
        retry_key="plan_review:terminal-precedence:1",
    )
    slot = ReviewSlot(slot_id="only", model="test/model", route=ReviewRouteKind.API_CHAT)

    def run_slot(slot, operation_id, *_args):
        calls.append(1)
        return ReviewActorRecord(
            slot_id=slot.slot_id, model=slot.model, status="error",
            error="HTTP 503", operation_id=operation_id,
            failure_code="provider_outcome_unknown", http_status=503,
            usage={"physical_attempt_state": "unresolved", "provider_status_code": 503},
        )

    args = dict(
        request=request, slots=[slot], usage_ctx=ctx, task_id=request.task_id,
        usage_meta={}, review_usage_scope=UsageScope(
            drive_root=tmp_path, task_id=request.task_id,
        ), run_slot=run_slot,
        error_actor=lambda slot, error, operation_id="", operation_state="settled":
            ReviewActorRecord(
                slot_id=slot.slot_id, model=slot.model, status="error", error=error,
                operation_id=operation_id, operation_state=operation_state,
            ),
    )
    first = run_custodied_review_slots(**args)
    second = run_custodied_review_slots(**args)

    assert calls == [1]
    assert first[0].operation_state == "settled"
    assert second[0].http_status == 503
    assert getattr(ctx, "_review_settled_attempts", {})


def test_rail_exhaustion_after_paid_attempts_is_not_zero_dispatch(tmp_path, monkeypatch):
    """A released rail reservation cannot erase earlier paid attempts."""
    from types import SimpleNamespace

    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_substrate import ReviewRequest, ReviewSlot, run_review_request
    from ouroboros.usage_accounting import AttemptRequest, execute_physical_attempt

    class Provider503(RuntimeError):
        status_code = 503

    class RailExecutor:
        def __init__(self):
            self.calls = 0
            self.physical_sends = 0

        def restore_custody(self, _state):
            return None

        def set_pending_invocation_checkpoint(self, _checkpoint):
            return None

        def prompt_payload(self):
            return {"messages": []}

        def prompt_chars(self):
            return 0

        def execute(self):
            self.calls += 1
            request = AttemptRequest(
                model="test/model", provider="openrouter", reservation_usd=0.01,
                drive_root=tmp_path, task_id="rail-exhaustion",
                root_task_id="rail-exhaustion",
            )

            def send():
                self.physical_sends += 1
                raise Provider503("provider HTTP 503")

            for _ in range(3):
                try:
                    execute_physical_attempt(request, send)
                except Provider503:
                    continue

        def failure_custody(self):
            return {}

    executor = RailExecutor()
    monkeypatch.setattr(
        "ouroboros.review_substrate._review_route_executor",
        lambda *_args, **_kwargs: executor,
    )
    request = ReviewRequest(
        surface="multi_model_review", goal="review", task_id="rail-exhaustion",
        retry_key="commit_review:rail-exhaustion:1",
    )
    slot = ReviewSlot(slot_id="only", model="test/model", route=ReviewRouteKind.API_CHAT)
    ctx = SimpleNamespace()
    first = run_review_request(request, slots=[slot], drive_root=tmp_path, usage_ctx=ctx)
    second = run_review_request(request, slots=[slot], drive_root=tmp_path, usage_ctx=ctx)

    assert executor.calls == 1
    assert executor.physical_sends == 2
    assert first.actors[0]["status"] == "error"
    assert first.actors[0]["operation_state"] == "custody_lost"
    assert first.actors[0]["failure_code"] == "provider_outcome_unknown"
    assert first.actors[0]["usage"]["physical_attempt_state"] == "unresolved"
    assert second.actors[0]["operation_state"] == "custody_lost"


def test_unknown_rail_capture_cannot_be_overwritten_by_later_terminal_status():
    """Unknown paid custody is monotonic across one actor's retry rail."""
    from types import SimpleNamespace

    from ouroboros.review_custody import _ReviewAttemptHistory

    history = _ReviewAttemptHistory()
    first = RuntimeError("unknown socket outcome")
    first.physical_attempt_capture = SimpleNamespace(
        state="unresolved", provider_status_code=None,
    )
    later = RuntimeError("later terminal response")
    later.physical_attempt_capture = SimpleNamespace(
        state="unresolved", provider_status_code=503,
    )
    history.observe(first)
    history.observe(later)
    custody = {"physical_attempt_state": "released", "provider_status_code": 503}
    history.preserve(custody, "released")

    assert custody == {"physical_attempt_state": "unresolved"}

    # A later Ollama metadata read did not submit its prepared model request.
    # Its HTTP status cannot resolve the earlier attempt on the same rail.
    from ouroboros.llm_ollama import OllamaRouteUnsettledError
    from ouroboros.review_custody import _review_exception_projection
    withheld = OllamaRouteUnsettledError("metadata not available")
    withheld.status_code = 429
    withheld.physical_attempt_capture = SimpleNamespace(state="released", provider_status_code=None)
    history.observe(withheld)
    facts, _, status, state, code = _review_exception_projection(withheld, {}, history, None)
    assert (facts["physical_attempt_state"], status, state, code) == (
        "unresolved", None, "custody_lost", "provider_outcome_unknown")


def test_agent_session_config_refusal_is_zero_send_not_dispatched(tmp_path):
    """A typed route-construction failure is visible but spends no review cycle."""
    from types import SimpleNamespace

    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_substrate import (
        ReviewRequest, ReviewSlot, run_review_request,
    )

    paid = []
    ctx = SimpleNamespace(
        drive_root=tmp_path, task_id="zero-send-config",
        _review_paid_stamp=lambda: paid.append("paid"),
    )
    result = run_review_request(
        ReviewRequest(
            surface="plan_review", goal="review", task_id="zero-send-config",
            retry_key="plan_review:zero-send-config:1",
            session_root=str(tmp_path), session_task="",
        ),
        slots=[ReviewSlot(
            slot_id="slot-1", model="test/model",
            route=ReviewRouteKind.AGENT_SESSION,
        )],
        drive_root=tmp_path, usage_ctx=ctx,
    )

    actor = result.actors[0]
    assert paid == []
    assert actor["status"] == "not_dispatched"
    assert actor["operation_state"] == "not_dispatched"
    assert actor["failure_code"] == "session_task_missing"
    assert not actor.get("late_result_pending")


def test_native_pre_send_refusals_are_zero_send_not_dispatched():
    """A native tool-round refusal raised BEFORE the first provider send (no
    inspection registry; a bound below the first send) is a $0 retryable row,
    never a settled paid attempt."""
    from ouroboros.review_custody import _worker_exception_operation_state
    from ouroboros.review_execution import ReviewRouteUnavailable

    for code in ("native_inspection_unavailable", "native_bound_below_first_send"):
        error = ReviewRouteUnavailable("refused before any send", code=code)
        assert _worker_exception_operation_state(error, {}) == "not_dispatched", code
    # Ends AFTER a paid round stay settled.
    for code in ("native_transcript_cap_exceeded", "native_round_without_progress"):
        error = ReviewRouteUnavailable("refused after a paid round", code=code)
        assert _worker_exception_operation_state(error, {}) == "settled", code


def test_native_episode_with_paid_rounds_is_dispatched_whatever_ended_it():
    """A mid-episode owner deadline after one paid native round must not
    project as a $0 retryable row: the executor's own `native_rounds` fact
    makes the actor dispatched (settled), whatever the exception's capture."""
    from ouroboros.review_custody import _ReviewAttemptHistory, _review_exception_projection
    from ouroboros.review_execution import ReviewRouteUnavailable

    error = ReviewRouteUnavailable("owner deadline exhausted mid native review episode", code="deadline_exhausted")
    custody = {"delivery": "native_tool_rounds", "native_rounds": 1, "native_end_reason": "deadline_exhausted",
               "ledger_attempt_ids": ["attempt-1"], "resolved_model": "m"}
    _custody, _capture, _http, operation_state, failure_code = _review_exception_projection(
        error, custody, _ReviewAttemptHistory(), {},
    )
    assert operation_state == "settled" and failure_code == "deadline_exhausted"
    # The same exception with NO paid round stays a $0 row.
    _custody, _capture, _http, operation_state, _code = _review_exception_projection(
        error, {"delivery": "native_tool_rounds", "native_rounds": 0}, _ReviewAttemptHistory(), {},
    )
    assert operation_state == "not_dispatched"


def test_post_stamp_checkpoint_refusal_cannot_be_relabelled_zero_send():
    """Missing capture metadata must not erase a failure after write-ahead."""
    from ouroboros.review_custody import _worker_exception_operation_state
    from ouroboros.review_execution import ReviewRouteUnavailable

    error = ReviewRouteUnavailable(
        "pending invocation could not be checkpointed",
        code="review_custody_checkpoint_unwritable",
    )

    assert _worker_exception_operation_state(error, {}) == "settled"


def test_post_stamp_start_row_refusal_cannot_be_relabelled_zero_send():
    """The paid write-ahead precedes the durable START_REQUESTED write."""
    from ouroboros.review_custody import _worker_exception_operation_state
    from ouroboros.review_execution import ReviewRouteUnavailable

    error = ReviewRouteUnavailable(
        "start-request row could not be written",
        code="start_request_row_unwritable",
    )

    assert _worker_exception_operation_state(error, {}) == "settled"

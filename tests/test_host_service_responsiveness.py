"""The Host Service keeps the owner's surfaces responsive while Presence turns wait (TZ3).

Before: token/grant/admission reads ran inline on the ASGI loop the owner's API shares, and
each admitted turn — including its wait on the presence gate and its model/quota waits — ran
on the shared default executor. These tests pin the replacement: blocking checks leave the
loop, a queued turn holds no thread, an executing turn owns its thread, a cancelled HTTP wait
neither stops the work nor frees its capacity early, and a retry of the same event joins it.
"""

import asyncio
import contextvars
import json
import pathlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from ouroboros import presence_runner
from ouroboros.gateway import host_service
from ouroboros.gateway.host_service import create_host_service_app
from ouroboros.presence_runner import PresenceTurnError, PresenceTurnGate
from tests.test_host_service_api import _seed_presence_behavior, _seed_token

@pytest.fixture(autouse=True)
def _host_lane_roots(tmp_path, monkeypatch):
    """A Host-only process: its turns run on the disclosed degraded executor in this process (no pool generation)."""
    from tests.conversation_carrier_support import host_lane, join_host_lane_carriers

    host_lane(monkeypatch, tmp_path)
    yield
    join_host_lane_carriers()  # its carriers settle after the waiters: that tail stays in this world

TOKEN = "presence-token"
BUDGET = "telegram-bot:presence"


@pytest.fixture(autouse=True)
def _isolated_gates(monkeypatch):
    """The configured-gate cache is process-global; each test gets its own, at two active turns."""
    monkeypatch.setattr(presence_runner, "_GATES", {})
    monkeypatch.setenv("OUROBOROS_PRESENCE_MAX_ACTIVE", "2")


@pytest.fixture(autouse=True)
def _isolated_presence_runner(monkeypatch):
    """The injected-runner registry is process-global; keep each test's own out of the next."""
    from ouroboros import presence_carrier
    monkeypatch.setattr(presence_carrier, "_RUNNERS", {})


def _event(source_event_id: str, conversation_id: str = "room-1") -> dict:
    return {
        "source_event_id": source_event_id, "provider": "telegram", "account_id": "bot-1",
        "conversation_id": conversation_id, "thread_id": "topic-1", "conversation_key": "ignored",
        "actor": {"platform_actor_id": "user-7"}, "conversation": {}, "message": {}, "text": "Hello",
    }


def _request(app, body=None):
    async def payload():
        return body

    return SimpleNamespace(app=app, headers={"x-skill-token": TOKEN}, json=payload)


def _turn(app, binding_id: str, source_event_id: str, conversation_id: str = "room-1"):
    return host_service._api_presence_turn(
        _request(app, {"binding_id": binding_id, "event": _event(source_event_id, conversation_id)}))


def _presence_app(tmp_path: pathlib.Path, runner, *, account_wide: bool = False):
    _seed_token(tmp_path, skill="telegram-bot", token=TOKEN, permissions=["presence"],
                manifest_permissions=["presence"])
    binding_id = _seed_presence_behavior(tmp_path, account_wide=account_wide)
    app = create_host_service_app(tmp_path, presence_runner=runner)
    from ouroboros.presence_carrier import set_presence_runner
    set_presence_runner(tmp_path, runner)  # the conversation-lane carrier's body is this test's runner
    return app, binding_id, app.state.host_service_context


def _answer(**kwargs):
    event_id = kwargs["event"].source_event_id
    return SimpleNamespace(outcome="message", text=f"answer {event_id}", task_id=event_id, work_ref="")


def _resolve_preparation_once(monkeypatch, ctx, binding_id: str) -> None:
    """Answer the app's token, ``presence`` grant and admission from one real resolution each.

    The executor pins are about WHERE preparation waits, not how fast a runner reads disk. One
    real resolution walks the skill tree, parses manifests, hashes payloads, takes the settings
    lock and builds a tool registry (the first also imports every tool module); a loaded Windows
    runner spent the 5 s and 10 s windows on a dozen of them while every occupancy assertion held.
    Each read still runs as bounded executor work; only its body is
    constant-time, and it returns what the real resolution returned.
    """
    identity = ctx.authenticate_token_payload(TOKEN)
    ctx.require_permission(*identity, "presence")
    event = _event("fixture")
    admission = host_service._admit_presence(
        ctx, identity[0], binding_id, persist_import=False,
        provider=event["provider"], account_id=event["account_id"],
        conversation_id=event["conversation_id"], thread_id=event["thread_id"])
    authenticate, require = ctx.authenticate_token_payload, ctx.require_permission
    monkeypatch.setattr(ctx, "authenticate_token_payload",
                        lambda raw: identity if raw == TOKEN else authenticate(raw))
    monkeypatch.setattr(ctx, "require_permission", lambda skill, payload, permission: (
        None if (skill, permission) == (identity[0], "presence") else require(skill, payload, permission)))
    monkeypatch.setattr(host_service, "_admit_presence", lambda *_args, **_kw: admission)


async def _until(predicate, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "condition not reached"
        await asyncio.sleep(0.01)


def _turn_threads() -> list[threading.Thread]:
    """The disclosed degraded executors of this Host-only process: one thread per live turn body."""
    return [thread for thread in threading.enumerate() if thread.name.startswith("inline_degraded-")]


def test_queued_and_executing_turns_leave_the_default_executor_free(tmp_path, monkeypatch):
    """Four live turns, two gate slots, ONE default-executor worker: the worker stays free.

    Before, each turn waited inside ``asyncio.to_thread`` — the first parked turn was that
    worker, and the owner's reads (and every Host authentication) queued behind a model.
    """
    entered, release = [], threading.Event()

    def runner(**kwargs):
        entered.append(kwargs["event"].source_event_id)
        assert release.wait(30)
        return _answer(**kwargs)

    app, binding_id, ctx = _presence_app(tmp_path, runner, account_wide=True)
    _resolve_preparation_once(monkeypatch, ctx, binding_id)

    async def scenario():
        shared = ThreadPoolExecutor(max_workers=1, thread_name_prefix="shared-default")
        asyncio.get_running_loop().set_default_executor(shared)
        turns = [asyncio.create_task(_turn(app, binding_id, f"e-{index}", f"room-{index}")) for index in range(4)]
        try:
            await _until(lambda: len(entered) == 2 and ctx._inflight[BUDGET] == 4)
            await asyncio.sleep(0.2)
            assert len(entered) == 2, "the gate admits two turns; two stay queued"
            assert len(ctx.presence_turns.live()) == 4
            assert len(_turn_threads()) == 4, "every live turn holds its own carrier; a queued one waits in it"
            assert await asyncio.wait_for(asyncio.to_thread(lambda: "free"), 2) == "free"
            identity = await asyncio.wait_for(host_service._api_identity(_request(app)), 5)
            assert identity.status_code == 200
        finally:
            release.set()
        responses = await asyncio.wait_for(asyncio.gather(*turns), 10)
        assert sorted(json.loads(response.body)["text"] for response in responses) == [
            f"answer e-{index}" for index in range(4)]
        shared.shutdown(wait=True)

    asyncio.run(scenario())
    assert ctx.presence_turns.live() == [] and not any(ctx._inflight.values())


def test_retries_join_turns_whose_waiters_were_cancelled_even_at_full_budget(tmp_path, monkeypatch):
    """Cancelled waiters (one executing turn, one queued) leave both turns running with their
    capacity; retries join them although the in-flight budget is full, and each event runs once."""
    calls, entered, release = [], threading.Event(), threading.Event()

    def runner(**kwargs):
        calls.append(kwargs["event"].source_event_id)
        entered.set()
        assert release.wait(30)
        return _answer(**kwargs)

    app, binding_id, ctx = _presence_app(tmp_path, runner)
    _resolve_preparation_once(monkeypatch, ctx, binding_id)
    # A retry joins only while its turn is live, and this runner leaves no durable row for a late
    # retry to replay. The turns are released once both retries have joined, never after a fixed
    # sleep a loaded runner's preparation reads outlast (a late retry would run its event again).
    outcomes = _recorded_turns(monkeypatch, ctx.presence_turns)

    async def scenario():
        # One conversation: e-0 executes, e-1..e-4 queue behind it; five turns fill the budget.
        waiters = {}
        for index in range(5):
            waiters[f"e-{index}"] = asyncio.create_task(_turn(app, binding_id, f"e-{index}"))
            await _until(lambda: ctx._inflight[BUDGET] == index + 1)
            if index == 0:
                await _until(entered.is_set)
        for event_id in ("e-0", "e-2"):
            waiters[event_id].cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiters.pop(event_id)
        await asyncio.sleep(0.1)
        assert calls == ["e-0"]
        assert ctx._inflight[BUDGET] == 5, "a cancelled wait does not return its turn's capacity"
        assert len(ctx.presence_turns.live()) == 5

        refused = await _turn(app, binding_id, "e-5")
        assert refused.status_code == 429, "a NEW event still meets the budget"
        retries = {event_id: asyncio.create_task(_turn(app, binding_id, event_id)) for event_id in ("e-0", "e-2")}
        await _until(lambda: len(outcomes) == 8)  # five starts, the refused e-5, then both retries
        live = {turn_id: execution for turn_id, execution, _began in outcomes[:5]}
        assert [(execution is live.get(turn_id), began) for turn_id, execution, began in outcomes[6:]] == [
            (True, False)] * 2, "a retry joins its live turn; it is never refused and never starts another"
        assert not any(retry.done() for retry in retries.values())
        assert calls == ["e-0"] and ctx._inflight[BUDGET] == 5

        release.set()
        for event_id, retry in retries.items():
            response = await asyncio.wait_for(retry, 10)
            assert response.status_code == 200
            assert json.loads(response.body)["text"] == f"answer {event_id}"
        for response in await asyncio.wait_for(asyncio.gather(*waiters.values()), 10):
            assert response.status_code == 200

    asyncio.run(scenario())
    assert sorted(calls) == [f"e-{index}" for index in range(5)], "every event ran exactly once"
    assert ctx.presence_turns.live() == [] and not any(ctx._inflight.values())


def _recorded_turns(monkeypatch, registry) -> list[tuple]:
    """``(turn id, execution, started)`` of every start, refusal and join in ``registry``, as each happens."""
    outcomes, start_or_dispatch, join = [], registry.start_or_dispatch, registry.join

    def starting(turn_id, **kwargs):
        outcome = start_or_dispatch(turn_id, **kwargs)
        outcomes.append((turn_id, *outcome))
        return outcome

    def joining(turn_id, identity):
        if (execution := join(turn_id, identity)) is not None:
            outcomes.append((turn_id, execution, False))
        return execution

    monkeypatch.setattr(registry, "start_or_dispatch", starting)
    monkeypatch.setattr(registry, "join", joining)
    return outcomes


def _direct_message(tmp_path, runner, *facts):
    """One direct message for a place that wakes only on a mention, captured for a version 2 connector."""
    from ouroboros import places
    from ouroboros.presence_events import parse_event_wire

    _app, binding, ctx = _presence_app(tmp_path, runner, account_wide=True)
    place, = places.load_places(tmp_path)
    places.edit_place(tmp_path, place.place_id, "set_wakes", author="owner", wakes=["mention"])
    wire = {**_event("twice"), "thread_id": "", "facts": ["direct_message", *facts]}
    event = parse_event_wire(wire, continuing=2)
    admission = host_service._admit_presence(
        ctx, "telegram-bot", binding, provider=event.provider, account_id=event.account_id,
        conversation_id=event.conversation_id, thread_id=event.thread_id)
    return ctx, place, wire, event, admission, presence_runner.capture_presence_event(
        admission, event, drive_root=tmp_path)


@pytest.mark.parametrize("seen", ["before_money", "after_money"])
def test_a_retry_that_saw_a_live_turn_joins_it_and_never_starts_another_unadmitted(tmp_path, monkeypatch, seen):
    """Two copies of one direct message, no wake, left to the mind while its author is preparing. The first registers,
    then meets that author's busy conversation; the second sees it live, before or after its own money question. The
    first is refused before the second could reserve: the second shares that typed refusal. It starts nothing without
    an admission of its own, which would record the message as heard, so a resend still starts it, once."""
    from ouroboros import place_arrivals, place_intake, presence_carrier, usage_admission
    from ouroboros.gateway import host_service_places as intake

    routes, refusals, here = [], [], threading.current_thread()
    registered, refuse = threading.Event(), threading.Event()

    def runner(**kwargs):
        routes.append((kwargs["admission"].allowance or {}).get(place_intake.ROUTE_TO_MIND))
        return _answer(**kwargs)

    ctx, _place, wire, event, admission, captured = _direct_message(tmp_path, runner)
    gate = presence_carrier._configured_gate(tmp_path)
    lease = gate.acquire(event.conversation_key)
    lease.bind_author("abcdef0123456789")
    try_admit, rate = gate.try_admit, intake._rate

    def probe(key):
        admitted, busy = try_admit(key)
        if admitted is None:
            registered.set()  # the first copy is live, and its refusal is on its way
            assert refuse.wait(20)
        return admitted, busy

    def first_copy():
        try:
            intake.presence_intake(ctx, "telegram-bot", admission, event, wire, captured, continuing=2)
        except PresenceTurnError as exc:
            refusals.append(exc.code)

    first = threading.Thread(target=first_copy)

    def register_first():
        first.start()
        assert registered.wait(20)

    def money(*_args, **_kwargs):
        if threading.current_thread() is here and first.ident is None:
            register_first()
        return False

    def refused_before_a_reservation(*args):
        if threading.current_thread() is here:
            refuse.set()
            first.join(20)
            lease.release()
        return rate(*args)

    monkeypatch.setattr(gate, "try_admit", probe)
    monkeypatch.setattr(usage_admission, "global_limit_refuses", money)
    monkeypatch.setattr(intake, "_rate", refused_before_a_reservation)
    try:
        result, execution, heard, *facts = intake.presence_hearing(
            ctx, "telegram-bot", admission, event, captured, continuing=2)
        assert result is None and execution is None and facts[-1] is True  # left to the mind
        if seen == "before_money":
            register_first()
        _, second = intake.presence_wake(ctx, "telegram-bot", heard, event, wire, captured, continuing=2, routed=True)
        refusal = second.initial.exception(timeout=20)
        assert getattr(refusal, "code", "") == "presence_capacity_full" and refusal.disposition == "retry"
        assert routes == [] and place_arrivals.heard_replay(tmp_path, captured["id"]) is None
        _, second = intake.presence_intake(ctx, "telegram-bot", admission, event, wire, captured, continuing=2)
        assert second.result.result(timeout=20).text == "answer twice" and routes == [True]
        assert refusals == ["presence_capacity_full"]
    finally:
        refuse.set()
        if first.ident is not None:
            first.join(20)
        lease.release()


@pytest.mark.parametrize("look", ["hearing", "after_money"])
@pytest.mark.parametrize("ended", ["answered", "refused"])
def test_a_turn_that_ends_while_its_retry_reads_the_row_answers_that_retry(tmp_path, monkeypatch, look, ended):
    """A retry reads no row; before it goes on, the turn writes one and leaves the live set. That turn's own outcome
    still answers the retry. An answered message is not handed to the author that reads the conversation by then, and
    an attempt whose outcome is unknown is not certified silent because its place was paused meanwhile."""
    from ouroboros import owner_mailbox, place_arrivals, places, usage_admission
    from ouroboros.gateway import host_service_places as intake
    from ouroboros.presence_runner import PresenceTurnResult
    from ouroboros.task_results import write_task_result

    reader = "abcdef0123456789"
    ctx, place, wire, event, admission, captured = _direct_message(
        tmp_path, lambda **_kwargs: pytest.fail("a second run"), "mention")
    turn_id, stored_turn, leases, turns = captured["id"], presence_runner._stored_turn, [], []

    def register():
        turns.append(ctx.presence_turns.start_or_dispatch(
            turn_id, identity=presence_runner.presence_event_identity(admission.binding_id, event),
            reserve=lambda: True, release=lambda: None, dispatch=lambda _execution: None)[0])

    def end():
        metadata = {"presence_event_identity": turns[0].identity}
        if ended == "refused":
            places.edit_place(tmp_path, place.place_id, "set_state", author="owner", state="paused")
            write_task_result(tmp_path, turn_id, "failed", chat_id=1, metadata=metadata | {
                "presence_unknown_outcome": {"source": "provider_outcome_unknown_no_resend", "error_kind": "timeout",
                                             "operation_id": "op-1"}})
            ctx.presence_turns.settle_from_frame(turns[0], error=PresenceTurnError(
                "presence_attempt_outcome_unknown", "source_event_id", turn_ref=turn_id, disposition="retained"))
            return
        write_task_result(tmp_path, turn_id, "completed", chat_id=1, result="first answer", metadata=metadata)
        ctx.presence_turns.settle_from_frame(turns[0], result=PresenceTurnResult("message", "first answer", turn_id))
        leases.append(PresenceTurnGate(state_root=tmp_path / "state").acquire(event.conversation_key))
        leases[0].bind_author(reader)
        leases[0].intake_agent = SimpleNamespace(_owner_message_admission_lock=threading.RLock(), _busy=True,
                                                 _accepting_owner_messages=True, _current_task_id=reader)

    def read(*args):
        row = stored_turn(*args)
        if turns and turn_id in ctx.presence_turns.live():
            assert not row
            end()
        return row

    def money(*_args, **_kwargs):
        register()
        return False

    monkeypatch.setattr(presence_runner, "_stored_turn", read)
    monkeypatch.setattr(usage_admission, "global_limit_refuses", money)
    try:
        if look == "hearing":
            register()
        result, execution = intake.presence_intake(ctx, "telegram-bot", admission, event, wire, captured, continuing=2)
        assert result is None and execution is turns[0] and not ctx.presence_turns.live()
        if ended == "refused":
            assert execution.initial.exception(timeout=0).code == "presence_attempt_outcome_unknown"
        else:
            assert execution.initial.result(timeout=0).text == "first answer"
        assert not owner_mailbox._mailbox_path(tmp_path, reader).exists()
        assert (place_arrivals.arrival_recipient(tmp_path, turn_id) or {}).get("to", "mind") == "mind"
    finally:
        for lease in leases:
            lease.release()


@pytest.mark.parametrize("quiet", ["paused", "no_wake", None])
def test_the_retry_of_a_turn_a_stop_ended_before_its_first_write_goes_through_the_door_as_new(tmp_path, monkeypatch, quiet):
    """#5860: the stop's empty mark is no admitted work. Its retry is heard like a first delivery: a place paused
    since, or a message no wake names, settles as heard with its reason, and otherwise one turn starts. An owner's
    Stop, a letter's repeat and hearing meet no row either, so none of them takes the mark for a turn."""
    from ouroboros import place_arrivals, places
    from ouroboros.gateway import host_service_places as intake
    from ouroboros.task_results import load_task_result, write_task_result

    ctx, place, wire, event, admission, captured = _direct_message(
        tmp_path, lambda **_kwargs: pytest.fail("the dispatch is recorded, not run"), *(() if quiet == "no_wake" else ("mention",)))
    turn_id, dispatched = captured["id"], []
    write_task_result(tmp_path, turn_id, "interrupted", result="Task interrupted by an owner-requested managed update.")
    if quiet == "paused":
        places.edit_place(tmp_path, place.place_id, "set_state", author="owner", state="paused")
    monkeypatch.setattr("ouroboros.presence_carrier.dispatch_presence_turn", lambda execution, **_kwargs: dispatched.append(execution))
    result, execution = intake.presence_intake(ctx, "telegram-bot", admission, event, wire, captured, continuing=2)
    assert load_task_result(tmp_path, turn_id) is None
    if quiet is None:
        assert result is None and dispatched == [execution]
        return
    assert result.outcome == "silent" and execution is None and not dispatched
    assert place_arrivals.heard_replay(tmp_path, turn_id, presence_runner.presence_event_identity(
        admission.binding_id, event), 2).outcome == "silent"  # recorded, so the same event stays heard


def test_two_wakes_held_in_their_money_question_hold_no_hearing_outbox_join_or_shared_worker(tmp_path, monkeypatch):
    """#5597 over HTTP, on the smallest default executor a loop has (``min(32, cpus + 4)``: five workers). Two waking
    events whose total-budget question (the real ``global_limit_refuses``) is held in its ledger read occupy only the
    wake's own two permits and threads. Meanwhile an event that wakes nothing is heard, ``GET /presence/place`` answers,
    a retry of a live turn joins it and, with every intake and Host-read permit taken too, one shared worker still
    serves the owner. A third wake, already in its room, is not asked about money before a permit returns, and a
    cancelled waiter's permit returns only with its worker. Every event starts once."""
    import httpx

    from ouroboros import dialogue_store, place_arrivals, places, usage_admission

    started, finish = [], threading.Event()

    def runner(**kwargs):
        started.append(kwargs["event"].source_event_id)
        assert finish.wait(30)
        return _answer(**kwargs)

    app, binding_id, ctx = _presence_app(tmp_path, runner, account_wide=True)
    place, = places.load_places(tmp_path)  # the migrated place: Active, waking on its legacy addressed fact
    assert place.state == "active"
    holding, ledger, asked = threading.Event(), threading.Event(), []
    room = usage_admission._limit_may_be_reached

    def held_ledger(root):  # the question's first ledger read, as a loaded store holds it
        if holding.is_set():
            asked.append((threading.current_thread().name, time.monotonic()))
            assert ledger.wait(30)
        return room(root)

    monkeypatch.setattr(usage_admission, "_limit_may_be_reached", held_ledger)
    offered, bounded_wake = [], host_service._bounded_wake

    async def offering(context, operation):  # a heard wake reached its permit, taken or not
        offered.append(operation)
        return await bounded_wake(context, operation)

    monkeypatch.setattr(host_service, "_bounded_wake", offering)
    outcomes = _recorded_turns(monkeypatch, ctx.presence_turns)
    quiet = {**_event("quiet", "room-3"), "thread_id": "", "facts": ["any_message"]}  # no wake, no follow-up

    def held():  # both money questions still wait in their ledger read, each on a wake permit
        return len(asked) == 2 and not ledger.is_set() and ctx._wake_capacity._value == 0

    def attention(event_id):  # of each room row this arrival has committed: its settled decision, "" while none
        rows = [found.seq for found in dialogue_store.rows_by_client_id(tmp_path, event_id)
                if found.row["direction"] == "in"]
        settled = place_arrivals.heard_attention(tmp_path, rows)
        return [(settled.get(seq) or {}).get("decision", "") for seq in rows]

    async def scenario():
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(5, thread_name_prefix="shared-default"))
        requests = []
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1",
                                     headers={"x-skill-token": TOKEN}) as client:
            def post(event):
                requests.append(asyncio.ensure_future(
                    client.post("/presence/turn", json={"binding_id": binding_id, "event": event})))
                return requests[-1]

            try:
                live = post(_event("live", "room-0"))
                await _until(lambda: started == ["live"])
                holding.set()
                wakes = [post(_event(f"wake-{n}", f"room-{n}")) for n in (1, 2)]
                await _until(lambda: len(asked) == 2)
                assert held() and ctx._auth_capacity._value == 2
                began = time.monotonic()
                third = post(_event("wake-3", "room-4"))
                await _until(lambda: attention("wake-3"))
                recorded_s = time.monotonic() - began
                await _until(lambda: len(offered) == 4)  # live, wake-1 and wake-2 before it
                began = time.monotonic()
                heard = await asyncio.wait_for(post(quiet), 10)
                heard_s = time.monotonic() - began
                began = time.monotonic()
                outbox = await asyncio.wait_for(client.get("/presence/place", params={
                    "provider": "telegram", "account_id": "bot-1", "conversation_id": "room-3", "thread_id": ""}), 10)
                outbox_s = time.monotonic() - began
                # A permit returns only when its worker ends, so both were held while these two answered.
                assert held() and not any(wake.done() for wake in (*wakes, third)), "both money questions stayed held"
                assert heard.status_code == 200 and heard.json()["outcome"] == "silent", heard.text
                assert outbox.status_code == 200 and outbox.json()["state"] == "active", outbox.text
                assert (attention("quiet"), attention("wake-3")) == (["heard"], [""]), "both are on disk already"
                retry = post(_event("live", "room-0"))
                await _until(lambda: len(outcomes) == 2)
                (turn_id, execution, began_turn), joined = outcomes
                assert joined == (turn_id, execution, False) and began_turn, "the retry joined its live turn"
                finish.set()
                for response in await asyncio.wait_for(asyncio.gather(live, retry), 10):
                    assert response.status_code == 200 and response.json()["text"] == "answer live"
                requests += [asyncio.ensure_future(permit(ctx, lambda: ledger.wait(30)))
                             for permit in (host_service._bounded_intake, host_service._bounded_host_read) * 2]
                await _until(lambda: ctx._intake_capacity._value == ctx._auth_capacity._value == 0)
                began = time.monotonic()
                assert await asyncio.wait_for(asyncio.to_thread(lambda: "owner"), 5) == "owner"
                owner_s = time.monotonic() - began
                wakes[0].cancel()
                with pytest.raises(asyncio.CancelledError):
                    await wakes[0]
                await asyncio.sleep(0.1)
                assert held() and not third.done(), "a cancelled waiter's worker keeps its permit while it runs"
                released = time.monotonic()
                ledger.set()
                for number, wake in ((2, wakes[1]), (3, third)):
                    answered = await asyncio.wait_for(wake, 10)
                    assert (answered.status_code, answered.json().get("text")) == (200, f"answer wake-{number}")
                await _until(lambda: len(started) == 4 and not ctx.presence_turns.live())
                await _until(lambda: (ctx._wake_capacity._value, ctx._intake_capacity._value,
                                      ctx._auth_capacity._value) == (2, 2, 2))
                assert asked[1][1] < released <= asked[2][1], "the third wake's money waited for a returned permit"
                print(f"#5597 two money questions held: no-wake POST {heard_s:.3f} s, "
                      f"GET /presence/place {outbox_s:.3f} s, third wake recorded in {recorded_s:.3f} s and asked "
                      f"{asked[2][1] - released:.3f} s after the release; to_thread beside six held operations, "
                      f"five shared workers: {owner_s:.3f} s")
            finally:  # a failed step releases the held workers at once and settles its requests in this loop
                ledger.set()
                finish.set()
                await asyncio.wait_for(asyncio.gather(*requests, return_exceptions=True), 15)

    asyncio.run(scenario())
    assert sorted(started) == ["live", "wake-1", "wake-2", "wake-3"] and len(asked) == 3, "each event started once"
    assert all(name.startswith("presence-wake") for name, _at in asked) and not any(ctx._inflight.values())


def test_a_closing_loop_waits_for_a_started_wake_and_never_starts_a_queued_one():
    """A wake's own thread keeps what the loop's shared executor gave it (#5597): the closing loop ends only after the
    started operation (a restart's store handoff relies on that), whose permit returns then, not with its waiter."""
    ctx = SimpleNamespace(_wake_capacity=threading.BoundedSemaphore(1))
    entered, closing, ran = threading.Event(), threading.Event(), []

    def wake():
        entered.set()
        assert closing.wait(10)
        time.sleep(0.1)  # still running once every waiter is cancelled
        ran.append((threading.current_thread().name, ctx._wake_capacity._value))

    async def scenario():
        requests = [asyncio.ensure_future(host_service._bounded_wake(ctx, operation))
                    for operation in (wake, lambda: ran.append("queued"))]
        requests[1].add_done_callback(lambda _cancelled: closing.set())
        await _until(entered.is_set)
        return requests  # ``asyncio.run`` cancels both and closes the loop

    assert all(request.cancelled() for request in asyncio.run(scenario()))
    (name, held), = ran
    assert name.startswith("presence-wake") and (held, ctx._wake_capacity._value) == (0, 1)


@pytest.mark.parametrize("left", [True, False])
def test_a_failure_whose_caller_left_is_not_reported_as_unretrieved(left):
    """The permit's owner reads the failure of work nobody waits for any more; a waiting caller still gets it."""
    import gc

    permits, entered, release, reported = threading.BoundedSemaphore(1), threading.Event(), threading.Event(), []

    def fail():
        entered.set()
        assert release.wait(10)
        raise ValueError("late")

    async def scenario():
        asyncio.get_running_loop().set_exception_handler(lambda _loop, context: reported.append(context["message"]))
        request = asyncio.ensure_future(host_service._bounded(permits, fail))
        await _until(entered.is_set)
        request.cancel() if left else release.set()
        with pytest.raises(asyncio.CancelledError if left else ValueError):
            await request
        release.set()
        await _until(lambda: permits._value == 1)
        gc.collect()  # an unretrieved exception is reported when its future goes
        await asyncio.sleep(0)

    asyncio.run(scenario())
    assert reported == []


def test_a_new_event_reads_its_row_once_and_the_live_set_around_it(tmp_path, monkeypatch):
    """Each pass of the intake reads its facts fresh (#5597); a new event's cost one strict row read. An execution
    reserved during that read has no row yet, so the live set asked after it gives that execution to join: never
    ``started``, which lets a retry reserve again, as its validated link does while its successor is unclaimed."""
    from ouroboros.gateway import host_service_places
    from ouroboros.presence_events import parse_event_wire
    from ouroboros.task_results import write_task_result

    ctx = SimpleNamespace(data_dir=tmp_path, presence_turns=presence_runner.PresenceTurnExecutions())
    event, stored_turn, reads, meanwhile = parse_event_wire(_event("e-1")), presence_runner._stored_turn, [], []

    def read(root, task_id, identity=""):
        reads.append(task_id)
        row = stored_turn(root, task_id, identity)
        while meanwhile:
            meanwhile.pop()()
        return row

    monkeypatch.setattr(presence_runner, "_stored_turn", read)

    def facts():
        reads.clear()
        return host_service_places._intake_facts(ctx, SimpleNamespace(binding_id="b"), event, 2)

    turn_id, identity, replayed, live, started = facts()
    assert (replayed, live, started, reads) == (None, None, False, [turn_id])
    meanwhile.append(lambda: ctx.presence_turns.start_or_dispatch(
        turn_id, identity=identity, reserve=lambda: True, release=lambda: None, dispatch=lambda _execution: None))
    joined = facts()
    assert joined == (turn_id, identity, None, ctx.presence_turns.find(turn_id), False) and reads == [turn_id]
    assert joined[3] is not None
    ctx.presence_turns = presence_runner.PresenceTurnExecutions()
    write_task_result(tmp_path, turn_id, "failed", chat_id=1, reason_code="resource_refusal_no_resend",
                      metadata={"presence_event_identity": identity},
                      presence_retry_next=presence_runner._successor_id(turn_id))
    assert facts() == (turn_id, identity, None, None, True)


def test_a_strictly_empty_v2_envelope_never_waits_behind_a_capture(tmp_path, monkeypatch):
    """#5597: a turn's body reads its row off the loop (``turn_response``). That read cannot change a version-2
    author's strictly empty early envelope (an empty text holds nothing): it answers the read's own body without it
    or, asked for attention, with that one fresh fact on a short Host read's permit, both intake permits taken. A word,
    work, output, another reference, an older version or a settled answer keeps the intake's read."""
    from dataclasses import replace

    from ouroboros.gateway import host_service_places
    from ouroboros.presence_continuation import turn_response
    from ouroboros.presence_runner import PresenceTurnResult
    from ouroboros.task_results import write_task_result

    ctx = SimpleNamespace(data_dir=tmp_path, _auth_capacity=threading.BoundedSemaphore(2),
                          _intake_capacity=threading.Semaphore(0))  # both held by captures
    early = PresenceTurnResult(outcome="deferred", text="", task_id="t1", status="continuing",
                               continuation_ref="t1", continuation_version=2)
    threads = []

    def reading(*args):
        threads.append(threading.get_ident())
        return turn_response(*args)

    monkeypatch.setattr("ouroboros.presence_continuation.turn_response", reading)

    def answer(result, continuing, attending):
        threads.clear()
        return asyncio.run(asyncio.wait_for(host_service_places._turn_body(ctx, result, continuing, attending), 5))

    assert answer(early, 2, 0) == turn_response(early, 2, tmp_path) and threads == [threading.get_ident()]
    assert answer(early, 2, 1)["attention"] == {"decision": "unknown"}
    write_task_result(tmp_path, "t1", "running", chat_id=1, execution_owner={"kind": "presence"})
    assert answer(early, 2, 1) == turn_response(early, 2, tmp_path, 1) | {"attention": {"decision": "focus_started"}}
    assert len(threads) == 1 and threads[0] != threading.get_ident(), "one fresh read, off the loop"

    permits = []

    async def intake(_ctx, operation):
        permits.append("intake")
        return operation()

    monkeypatch.setattr(host_service, "_bounded_intake", intake)
    for result, continuing, attending in (
            (early, 1, 0), (early, 1, 1), (replace(early, text="Hello"), 2, 1), (replace(early, work_ref="w1"), 2, 0),
            (replace(early, output_ref="o1"), 2, 0), (replace(early, continuation_ref="t0"), 2, 1),
            (replace(early, status="completed"), 2, 0), (replace(early, outcome="message"), 2, 0)):
        permits.clear()
        assert answer(result, continuing, attending) == turn_response(result, continuing, tmp_path, attending), result
        assert permits == ["intake"], result


def test_the_turn_body_runs_on_its_carrier_outside_the_requests_context(tmp_path):
    """The body is the carrier's (here the disclosed degraded executor's thread): it re-admits from the
    task's durable facts and never sees the admitting request's context variables."""
    probe = contextvars.ContextVar("tz3_probe", default="lost")
    seen = {}

    def runner(**kwargs):
        seen.update(probe=probe.get(), thread=threading.current_thread().name)
        return _answer(**kwargs)

    app, binding_id, _ctx = _presence_app(tmp_path, runner)

    async def scenario():
        probe.set("carried")
        return await _turn(app, binding_id, "e-ctx")

    assert asyncio.run(scenario()).status_code == 200
    assert seen["thread"].startswith("inline_degraded-")
    assert seen["probe"] == "lost"


def test_a_thread_that_cannot_start_returns_capacity_gate_and_identity(tmp_path, monkeypatch):
    from supervisor import workers

    calls = []
    app, binding_id, ctx = _presence_app(tmp_path, lambda **kwargs: calls.append(1) or _answer(**kwargs))
    start = threading.Thread.start

    def refuse_turn_threads(thread):
        if thread.name.startswith("inline_degraded-"):
            raise RuntimeError("can't start new thread")
        return start(thread)

    monkeypatch.setattr(threading.Thread, "start", refuse_turn_threads)
    refused = asyncio.run(_turn(app, binding_id, "e-1"))
    assert refused.status_code == 503
    assert json.loads(refused.body)["error"] == "presence turn thread could not start"
    assert calls == [] and ctx.presence_turns.live() == [] and not any(ctx._inflight.values())
    assert workers.RUNNING == {} and workers.WORKERS == {}, "nothing ran: no lane row and no pseudo-slot remain"

    monkeypatch.setattr(threading.Thread, "start", start)
    # The gate lease went back too: the same conversation admits at once.
    retried = asyncio.run(asyncio.wait_for(_turn(app, binding_id, "e-1"), 5))
    assert retried.status_code == 200 and calls == [1]


def test_an_unarmed_server_returns_a_typed_retry_without_starting_the_host_turn(tmp_path, monkeypatch):
    """The server's boot/whole-table-stop window is distinct from the standalone Host fixture."""
    import os

    from supervisor import conversation_lane, queue, workers

    calls = []
    app, binding_id, ctx = _presence_app(tmp_path, lambda **kwargs: calls.append(1) or _answer(**kwargs))
    monkeypatch.setattr(queue, "INITIALIZED", True)
    monkeypatch.setattr(queue, "OWNER_PID", os.getpid())
    assert queue.owns_live_queue(tmp_path) and not conversation_lane.armed()
    saved = {"pending": [{"id": "saved-work", "task": {"id": "saved-work"}}], "running": []}
    queue.QUEUE_SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    queue.QUEUE_SNAPSHOT_PATH.write_text(json.dumps(saved), encoding="utf-8")
    before = queue.QUEUE_SNAPSHOT_PATH.read_bytes()

    for _ in range(2):  # an unchanged retry remains unstarted, with no retained in-flight reservation
        refused = asyncio.run(_turn(app, binding_id, "boot-event"))
        payload = json.loads(refused.body)
        assert refused.status_code == 503
        assert payload["code"] == "presence_turn_not_started" and payload["disposition"] == "retry"
        assert calls == [] and ctx.presence_turns.live() == [] and not any(ctx._inflight.values())
        assert workers.RUNNING == {} and workers.WORKERS == {}
        assert queue.QUEUE_SNAPSHOT_PATH.read_bytes() == before


@pytest.mark.parametrize("outcome", ["answered", "refused"])
def test_a_turn_retires_from_the_live_set_before_its_outcome_is_published(outcome):
    """The live set is custody the Host reads the moment a waiter sees the terminal.

    Settlement runs on the turn's own thread while the waiter wakes on the loop, so an id
    retired only after the outcome is set can outlive a response already on the wire (CI saw
    a settled turn still live right after its 409 and after twelve 200s). Capacity returns
    first, the id retires, and only then does the shared future publish — for a result and
    for a refusal alike; the probe reads the live set at the exact publication call.
    """
    from contextlib import ExitStack
    from ouroboros.presence_runner import PresenceTurnExecutions, PresenceTurnLease

    executions, capacity, published = PresenceTurnExecutions(), [], []

    async def admit():
        return PresenceTurnLease("room", ExitStack())

    def run(_lease):
        if outcome == "refused":
            raise PresenceTurnError("presence_start_unwritable", "source_event_id", turn_ref="turn-1")
        return outcome

    async def scenario():
        execution, started = executions.start_or_join(
            "turn-1", reserve=lambda: capacity.append("held") or True, release=lambda: capacity.remove("held"),
            admit=admit, run=run)
        assert started
        for name in ("set_result", "set_exception"):
            original = getattr(execution.result, name)

            def publish(*args, _original=original):
                published.append((executions.live(), list(capacity)))
                return _original(*args)

            setattr(execution.result, name, publish)
        waiter = asyncio.wait_for(asyncio.wrap_future(execution.result), 5)
        if outcome == "refused":
            with pytest.raises(PresenceTurnError):
                await waiter
        else:
            assert await waiter == "answered"
        # No quiescence wait: the waiter observes the outcome, so the id is already gone.
        assert executions.live() == [] and capacity == []

    asyncio.run(scenario())
    assert published == [([], [])]


@pytest.mark.parametrize("failure_at", ["context", "constructor"])
def test_thread_preparation_failure_releases_admitted_work(failure_at, monkeypatch):
    from contextlib import ExitStack
    from ouroboros.presence_runner import (
        PresenceTurnExecutions, PresenceTurnLease, PresenceTurnNotStarted,
    )

    executions, capacity, gate = PresenceTurnExecutions(), [], []

    async def admit():
        resources = ExitStack()
        gate.append("held")
        resources.callback(gate.remove, "held")
        return PresenceTurnLease("room", resources)

    def fail(*args, **kwargs):
        raise RuntimeError("thread preparation refused")

    async def scenario():
        # Install faults after asyncio's own Context preparation. Only the
        # admitted execution's thread preparation is under test.
        execution, _ = executions.start_or_join(
            "turn-preparation", reserve=lambda: capacity.append("held") or True,
            release=lambda: capacity.remove("held"), admit=admit,
            run=lambda lease: pytest.fail("no work may start"),
        )
        with monkeypatch.context() as patch:
            patch.setattr(contextvars if failure_at == "context" else threading,
                          "copy_context" if failure_at == "context" else "Thread", fail)
            await execution.admission
        with pytest.raises(PresenceTurnNotStarted):
            execution.result.result()

    asyncio.run(scenario())
    assert capacity == [] and gate == [] and executions.live() == []


@pytest.mark.parametrize("admission_started", [False, True])
def test_an_interrupted_admission_settles_waiters_and_capacity(admission_started):
    """A loop that cancels a queued turn (shutdown) must not strand its waiters or its slot,
    including a cancel that lands before the admission coroutine ever ran."""
    from ouroboros.presence_runner import PresenceTurnExecutions, PresenceTurnNotStarted

    executions, capacity = PresenceTurnExecutions(), []

    async def never_admitted():
        await asyncio.Event().wait()

    async def scenario():
        execution, started = executions.start_or_join(
            "turn-1", reserve=lambda: capacity.append("held") or True, release=lambda: capacity.remove("held"),
            admit=never_admitted, run=lambda _lease: pytest.fail("must not run"))
        assert started and capacity == ["held"]
        if admission_started:
            await asyncio.sleep(0.05)
        execution.admission.cancel()
        with pytest.raises(PresenceTurnNotStarted):
            await asyncio.wait_for(asyncio.wrap_future(execution.result), 2)

    asyncio.run(scenario())
    assert capacity == [] and executions.live() == []


def test_blocking_checks_run_off_the_event_loop(tmp_path, monkeypatch):
    """The loop can release each real blocking check before that check returns."""
    import ouroboros.presence_admission as presence_admission

    app, binding_id, ctx = _presence_app(tmp_path, _answer)
    authenticate, admit = ctx.authenticate_token_payload, presence_admission.admit_presence_turn
    calls = []

    async def scenario():
        loop, loop_thread = asyncio.get_running_loop(), threading.get_ident()

        def checked(name, function, *args, **kwargs):
            assert threading.get_ident() != loop_thread, name + " ran on the event loop"
            released = threading.Event()
            loop.call_soon_threadsafe(released.set)
            assert released.wait(5), name + " prevented the loop from releasing it"
            calls.append(name)
            return function(*args, **kwargs)

        monkeypatch.setattr(ctx, "authenticate_token_payload", lambda token: checked("auth", authenticate, token))
        monkeypatch.setattr(presence_admission, "admit_presence_turn", lambda **kw: checked("admit", admit, **kw))
        identity = await host_service._api_identity(_request(app))
        turn = await _turn(app, binding_id, "e-1")
        return identity.status_code, turn.status_code

    assert asyncio.run(scenario()) == (200, 200)
    assert calls == ["auth", "auth", "admit", "admit"], "the Host's admission, then the carrier's re-admission"


def test_coroutine_admission_keeps_the_cross_process_gate_contract(tmp_path):
    """``admit`` takes the same file locks ``run`` takes: another gate instance (another process
    in production) waits for the conversation and the slot cap, and cancellation leaks nothing."""
    host = PresenceTurnGate(1, state_root=tmp_path)
    other = PresenceTurnGate(1, state_root=tmp_path)
    entered = threading.Event()

    async def scenario():
        lease = await host.admit("conversation-a")
        waiting = asyncio.create_task(host.admit("conversation-a"))
        await asyncio.sleep(0.1)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        blocked = threading.Thread(target=other.run, args=("conversation-b", entered.set))
        blocked.start()
        try:
            await asyncio.sleep(0.3)
            assert not entered.is_set(), "the one cross-process slot is held by the lease"
        finally:
            lease.release()
        await asyncio.to_thread(blocked.join, 5)
        assert entered.is_set()
        # Nothing the cancelled admission took stayed held: the conversation admits at once.
        again = await asyncio.wait_for(host.admit("conversation-a"), 2)
        again.release()
        again.release()  # idempotent

    asyncio.run(scenario())


def test_an_admitted_turn_runs_only_under_its_own_conversation(tmp_path):
    from ouroboros.presence_runner import PresenceTurnEvent, run_presence_turn

    lease = asyncio.run(PresenceTurnGate(1).admit("telegram:bot-1:room-2:topic-1"))
    event = PresenceTurnEvent(
        source_event_id="e-1", provider="telegram", account_id="bot-1", conversation_id="room-1",
        thread_id="topic-1", conversation_key="telegram:bot-1:room-1:topic-1", actor={"id": "u"},
        conversation={}, message={}, text="Hello",
    )
    try:
        with pytest.raises(PresenceTurnError) as refused:
            run_presence_turn(admission=SimpleNamespace(binding_id="b"), event=event, repo_dir=tmp_path,
                              drive_root=tmp_path, admitted=lease,
                              agent_factory=lambda **_kwargs: pytest.fail("must not run"))
        assert refused.value.code == "presence_admission_conversation_mismatch"
    finally:
        lease.release()


def test_same_source_id_with_different_room_or_text_never_joins_or_replays(tmp_path):
    entered, release = threading.Event(), threading.Event()
    calls = []

    def runner(**kwargs):
        from ouroboros.presence_runner import presence_event_identity, presence_turn_task_id
        from ouroboros.task_results import write_task_result

        calls.append(kwargs["event"].text)
        entered.set()
        assert release.wait(30)
        event = kwargs["event"]
        answer = _answer(**kwargs)
        write_task_result(tmp_path, presence_turn_task_id(binding, event.source_event_id), "completed",
                          metadata={"source": "presence", "presence": {"binding_id": binding},
                                    "presence_event_identity": presence_event_identity(binding, event),
                                    "presence_result_text": answer.text},
                          terminal_origin="model_final", result=answer.text)
        return answer

    app, binding, ctx = _presence_app(tmp_path, runner, account_wide=True)

    async def scenario():
        first = asyncio.create_task(_turn(app, binding, "same-id"))
        await _until(entered.is_set)
        other_room = await _turn(app, binding, "same-id", "room-2")
        different = _event("same-id")
        different["text"] = "changed message"
        other_text = await host_service._api_presence_turn(_request(app, {"binding_id": binding, "event": different}))
        for response in (other_room, other_text):
            body = json.loads(response.body)
            assert response.status_code == 409 and body["code"] == "presence_event_identity_conflict"
            assert body["disposition"] == "rejected" and not body.get("text")
        assert calls == ["Hello"]
        release.set()
        assert (await first).status_code == 200
        # The durable result is also bound, even though the original worker retired.
        again = await _turn(app, binding, "same-id", "room-2")
        assert again.status_code == 409 and json.loads(again.body)["code"] == "presence_event_identity_conflict"
        assert ctx.presence_turns.live() == []

    asyncio.run(scenario())


def test_many_slow_auth_probes_do_not_fill_the_default_executor(tmp_path, monkeypatch):
    app, _binding, ctx = _presence_app(tmp_path, _answer)
    entered, release = threading.Event(), threading.Event()
    lock, active, peak = threading.Lock(), [0], [0]
    original = ctx.authenticate_token_payload

    def slow_auth(token):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
            if active[0] == 2:
                entered.set()
        try:
            assert release.wait(30)
            return original(token)
        finally:
            with lock:
                active[0] -= 1

    monkeypatch.setattr(ctx, "authenticate_token_payload", slow_auth)

    async def scenario():
        shared = ThreadPoolExecutor(max_workers=3, thread_name_prefix="auth-saturation")
        asyncio.get_running_loop().set_default_executor(shared)
        probes = [asyncio.create_task(host_service._api_identity(_request(app))) for _ in range(12)]
        try:
            await _until(entered.is_set)
            assert await asyncio.wait_for(asyncio.to_thread(lambda: "admin-free"), 2) == "admin-free"
            assert peak[0] == 2 and not any(probe.done() for probe in probes)
        finally:
            release.set()
        assert all(response.status_code == 200 for response in await asyncio.wait_for(asyncio.gather(*probes), 10))
        shared.shutdown(wait=True)

    asyncio.run(scenario())


def test_slow_presence_preparation_cannot_block_the_outbox(tmp_path, monkeypatch):
    """Two held incoming reads leave owner and live /presence/place checks on the same executor serviceable."""
    import httpx

    app, binding, ctx = _presence_app(tmp_path, _answer)
    _resolve_preparation_once(monkeypatch, ctx, binding)
    _seed_token(tmp_path, skill="without-presence", token="without-grant", permissions=["inject_chat"],
                manifest_permissions=["inject_chat"])
    entered, release = threading.Event(), threading.Event()
    lock, active, peak = threading.Lock(), [0], [0]
    original = host_service._admit_presence

    def slow_admission(*args, **kwargs):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
            if active[0] == 2:
                entered.set()
        try:
            assert release.wait(30)
            return original(*args, **kwargs)
        finally:
            with lock:
                active[0] -= 1

    monkeypatch.setattr(host_service, "_admit_presence", slow_admission)

    async def scenario():
        shared = ThreadPoolExecutor(max_workers=3, thread_name_prefix="admission-saturation")
        asyncio.get_running_loop().set_default_executor(shared)
        # One more request than workers, so unbounded preparation would fill them all, and fewer
        # than the five-turn in-flight budget, so every request is answered whatever the timing.
        requests = [asyncio.create_task(_turn(app, binding, f"admission-{i}")) for i in range(4)]
        try:
            await _until(entered.is_set)
            assert await asyncio.wait_for(asyncio.to_thread(lambda: "owner-free"), 2) == "owner-free"
            assert peak[0] == 2 and not any(request.done() for request in requests)
            target = dict(provider="telegram", account_id="bot-1", conversation_id="room-1", thread_id="topic-1")
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://host.test",
                                         trust_env=False, headers={"x-skill-token": TOKEN}) as client:
                legacy = await asyncio.wait_for(client.get("/presence/place", params=target), 5)
                assert legacy.status_code == 200 and legacy.json()["state"] == "active"
                bound = await asyncio.wait_for(client.get("/presence/place", params={
                    **target, "operation": "bind", "require_place": "true"}), 5)
                assert bound.status_code == 200 and bound.json()["allowed"] is True
                params = {**target, "operation": "check", "binding": json.dumps(bound.json()["binding"])}
                checked = await asyncio.wait_for(client.get("/presence/place", params=params), 5)
                assert checked.status_code == 200 and checked.json()["allowed"] is True
                denied = await asyncio.wait_for(client.get("/presence/place", params=params,
                                            headers={"x-skill-token": "without-grant"}), 5)
                assert (denied.status_code, denied.json()["code"]) == (403, "presence_auth_blocked")
                refused_dm = await asyncio.wait_for(client.post("/presence/place", json={
                    "operation": "check_owner_dm", "binding": target}), 5)
                assert refused_dm.status_code == 400 and refused_dm.json()["allowed"] is False
                assert not release.is_set() and not any(request.done() for request in requests)
        finally:
            release.set()
        assert all(response.status_code == 200 for response in await asyncio.wait_for(asyncio.gather(*requests), 10))
        assert ctx.presence_turns.live() == []
        shared.shutdown(wait=True)

    asyncio.run(scenario())


@pytest.mark.parametrize("change", ["unchanged", "paused", "off", "disconnected", "reconnected", "no_wake_match"])
def test_a_late_author_hears_only_under_current_attention(tmp_path, monkeypatch, change):
    from ouroboros import owner_mailbox, place_arrivals, places, presence_admission, usage_admission
    from ouroboros.conversation_lease import PresenceTurnGate

    app, binding, ctx = _presence_app(tmp_path, lambda **_kwargs: pytest.fail("late case must not start a focus"),
                                      account_wide=True)
    place, = places.load_places(tmp_path)
    event = {**_event("late"), "thread_id": "", "facts": ["mention"]}
    turn_id = presence_runner.presence_turn_task_id(binding, "late")
    holder = "abcdef0123456789"
    entered, release, enabled = threading.Event(), threading.Event(), threading.Event()
    enabled.set()

    def money(*_args, **_kwargs):
        entered.set()
        assert release.wait(20)
        return False

    monkeypatch.setattr(usage_admission, "global_limit_refuses", money)
    monkeypatch.setattr(presence_admission, "focus_enabled", lambda _root: enabled.is_set())
    places.edit_place(tmp_path, place.place_id, "set_wakes", author="owner", wakes=["mention"])

    async def scenario():
        body = {"binding_id": binding, "event": event, "continuation_version": 2, "attention_version": 1}
        post = asyncio.create_task(host_service._api_presence_turn(_request(app, body)))
        lease = None
        try:
            await _until(entered.is_set)
            assert not place_arrivals.arrival_recipient(tmp_path, turn_id)
            lease = PresenceTurnGate(state_root=tmp_path / "state").acquire("telegram:bot-1:room-1:0")
            lease.bind_author(holder)
            lease.intake_agent = SimpleNamespace(_owner_message_admission_lock=threading.RLock(),
                                                 _accepting_owner_messages=True, _busy=True, _current_task_id=holder)
            if change == "paused":
                places.edit_place(tmp_path, place.place_id, "set_state", author="owner", state="paused")
            elif change == "off":
                enabled.clear()
            elif change in {"disconnected", "reconnected"}:
                places.edit_place(tmp_path, place.place_id, "disconnect", author="owner")
                if change == "reconnected":
                    current = places.connect_place(tmp_path, connector=place.connector, provider=place.provider,
                                                   account_id=place.account_id, conversation_id=place.conversation_id,
                                                   place_id=place.place_id, scope=place.scope, wakes=["mention"])
                    assert current.connected_revision != place.connected_revision
            elif change == "no_wake_match":
                places.edit_place(tmp_path, place.place_id, "set_wakes", author="owner", wakes=[])
            release.set()
            response = await asyncio.wait_for(post, 10)
            assert response.status_code == 200 and json.loads(response.body)["outcome"] == "silent"
            if change != "disconnected":
                repeat = await host_service._api_presence_turn(_request(app, body))
                assert repeat.status_code == 200 and repeat.body == response.body
        finally:
            release.set()
            await asyncio.gather(post, return_exceptions=True)
            if lease is not None:
                lease.release()

    asyncio.run(scenario())
    mailbox = owner_mailbox._mailbox_path(tmp_path, holder)
    replay = place_arrivals.heard_replay(tmp_path, turn_id)
    assert not ctx.presence_turns.live()
    if change == "unchanged":
        assert replay.attention["reason"] == "current_author"
        row, = [json.loads(line) for line in mailbox.read_text().splitlines()]
        assert row["place_arrival"]["wake"] is True
    elif change == "no_wake_match":
        # Optional room chatter can still reach its live author, but cannot wake it or start a focus.
        assert replay.attention["reason"] == "current_author"
        row, = [json.loads(line) for line in mailbox.read_text().splitlines()]
        assert row["place_arrival"]["wake"] is False
    else:
        assert replay.attention["reason"] == ("disconnected" if change == "reconnected" else change)
        assert not mailbox.exists() and not place_arrivals.arrival_recipient(tmp_path, turn_id)


@pytest.mark.parametrize("resent", [False, True])
@pytest.mark.parametrize("spent", [False, True])
def test_a_follow_up_left_to_the_mind_still_reaches_an_author_that_reads_before_the_money_answers(
        tmp_path, monkeypatch, spent, resent):
    """No wake matches this direct message and its author is still preparing, so hearing leaves it to the mind. That
    author reads while the ledger is read: it hears the message once, whatever the budget answers, and no focus starts
    beside it, also when a resend delivered it meanwhile, has not settled it yet and the author ended since."""
    from ouroboros import owner_mailbox, place_arrivals, places, usage_admission
    from ouroboros.conversation_lease import PresenceTurnGate

    started, holder = [], "abcdef0123456789"

    def runner(**kwargs):
        started.append(kwargs["event"].source_event_id)
        return _answer(**kwargs)

    app, binding, _ctx = _presence_app(tmp_path, runner, account_wide=True)
    place, = places.load_places(tmp_path)
    places.edit_place(tmp_path, place.place_id, "set_wakes", author="owner", wakes=["mention"])
    body = {"binding_id": binding, "event": {**_event("follow-up"), "thread_id": "", "facts": ["direct_message"]},
            "continuation_version": 2, "attention_version": 1}
    turn_id = presence_runner.presence_turn_task_id(binding, "follow-up")
    asked, answer, delivered, settle = (threading.Event() for _ in range(4))
    record_heard = place_arrivals.record_heard

    def money(*_args, **_kwargs):
        asked.set()
        assert answer.wait(20)
        return spent

    def held_settlement(root, task, event, reason, **kwargs):
        if resent and not delivered.is_set():
            delivered.set()
            assert settle.wait(20)
        return record_heard(root, task, event, reason, **kwargs)

    monkeypatch.setattr(usage_admission, "global_limit_refuses", money)
    monkeypatch.setattr(place_arrivals, "record_heard", held_settlement)
    lease = PresenceTurnGate(state_root=tmp_path / "state").acquire("telegram:bot-1:room-1:0")
    lease.bind_author(holder)
    author = lease.intake_agent = SimpleNamespace(_owner_message_admission_lock=threading.RLock(), _busy=True,
                                                  _accepting_owner_messages=False, _current_task_id=holder)

    async def scenario():
        posts = [asyncio.create_task(host_service._api_presence_turn(_request(app, body)))]
        try:
            await _until(asked.is_set)
            assert place_arrivals.arrival_recipient(tmp_path, turn_id)["to"] == "mind"
            author._accepting_owner_messages = True
            if resent:
                posts.append(asyncio.create_task(host_service._api_presence_turn(_request(app, body))))
                await _until(delivered.is_set)
                lease.release()
            answer.set()
            responses = [await asyncio.wait_for(posts[0], 15)]
            settle.set()
            return responses + [await asyncio.wait_for(post, 15) for post in posts[1:]]
        finally:
            answer.set()
            settle.set()
            await asyncio.gather(*posts, return_exceptions=True)

    try:
        responses = asyncio.run(scenario())
    finally:
        lease.release()
    assert not started
    for response in responses:
        assert response.status_code == 200, response.body
        assert json.loads(response.body)["attention"] == {"decision": "handed_off"}
    row, = [json.loads(line) for line in owner_mailbox._mailbox_path(tmp_path, holder).read_text().splitlines()]
    assert row["place_arrival"]["source_event_id"] == "follow-up" and row["place_arrival"]["wake"] is True
    assert place_arrivals.heard_replay(tmp_path, turn_id).attention["reason"] == "current_author"


@pytest.fixture(autouse=True)
def _focus_authority_available(monkeypatch):
    monkeypatch.setattr("ouroboros.presence_admission.focus_enabled", lambda _root: True)
    monkeypatch.setattr("ouroboros.presence_admission.focus_allowance", lambda _root: {"status": "available", "remaining_usd": 10})

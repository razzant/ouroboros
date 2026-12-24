"""Shared capacity, live-ticket fairness and physical sender ownership; no providers."""
from __future__ import annotations

import asyncio
import contextlib
import multiprocessing
import os
import queue
import socket
import threading
import time

import pytest

from ouroboros import model_concurrency as mc
from tests._platform_locks import refuse_creates, refuse_evictions

# Spawned processes race real file locks inside CI's parallel xdist pass: owned children under a private root take no
# `serial` mark (DEVELOPMENT "Parallel CI and the `serial` marker"). Host load may delay a child: bounds stay generous.

ROUTE = {"provider": "test", "base_url": "https://provider.invalid/v1", "api_key": "fake-secret"}


@pytest.fixture(autouse=True)
def isolated_queue(monkeypatch, tmp_path):
    from ouroboros import config
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "3")
    mc.reset_for_tests()
    yield tmp_path
    mc.reset_for_tests()


def _records(root, suffix):
    return list((root / "state" / "model_concurrency").glob(f"*/*.{suffix}"))


def _until(predicate, timeout=30):
    until = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < until, "bounded condition did not become true"
        time.sleep(0.01)


def _worker(root, cap, name, entered, release, cancel=None, counts=None, route=ROUTE):
    from ouroboros import config
    config.SETTINGS_PATH = root / "settings.json"
    os.environ["OUROBOROS_DATA_DIR"] = str(root)
    os.environ["OUROBOROS_MODEL_MAX_CONCURRENCY"] = str(cap)
    try:
        with mc.model_call_slot(route.get("usage_model", "model"), route=route, cancel_event=cancel):
            if counts is not None:
                with counts.get_lock():
                    counts[0] += 1
                    counts[1] = max(counts[0], counts[1])
            entered.put((name, "entered"))
            assert release.wait(60), "parent did not release owned child"
            if counts is not None:
                with counts.get_lock():
                    counts[0] -= 1
    except mc.ModelSlotCancelled:
        entered.put((name, "cancelled"))


@pytest.fixture
def processes():
    ctx = multiprocessing.get_context("spawn")
    owned = []

    def start(*args):
        process = ctx.Process(target=_worker, args=args)
        owned.append(process)
        process.start()
        return process

    yield ctx, start
    for process in owned:
        process.join(0.2)
        if process.is_alive():
            process.kill()
        process.join(5)
        assert not process.is_alive()
        process.close()


def test_processes_share_default_three_slots(isolated_queue, processes):
    ctx, start = processes
    entered, release = ctx.Queue(), ctx.Event()
    counts = ctx.Array("i", [0, 0])
    direct, alias = _coding_routes()
    assert direct["usage_model"] != alias["usage_model"]
    children = [start(isolated_queue, 3, i, entered, release, None, counts, target)
                for i, target in enumerate((direct, alias) * 3)]
    first = [entered.get(timeout=30) for _ in range(3)]
    assert all(state == "entered" for _, state in first)
    _until(lambda: len(_records(isolated_queue, "ticket")) == 3)
    with pytest.raises(queue.Empty):
        entered.get(timeout=0.15)
    assert len(_records(isolated_queue, "slot")) == 3
    release.set()
    assert all(entered.get(timeout=30)[1] == "entered" for _ in range(3))
    for child in children:
        child.join(5)
        assert child.exitcode == 0
    assert counts[:] == [0, 3]
    assert not _records(isolated_queue, "ticket") + _records(isolated_queue, "slot")


def _all_running(children):
    """True while every child the test still needs runs; one that ended fails here, with the exit codes."""
    ended = {number: child.exitcode for number, child in children.items() if child.exitcode is not None}
    assert not ended, f"children ended early, exit codes {ended}"
    return True


def _next_report(entered, owing, timeout=30):
    """The next child's report. A child may end only after its report and release, so one that ended earlier failed."""
    until = time.monotonic() + timeout
    while True:
        try:
            return entered.get(timeout=0.1)
        except queue.Empty:
            assert _all_running(owing) and time.monotonic() < until, "no child reported in time"


def test_fifo_across_processes_and_dead_waiter(isolated_queue, processes):
    ctx, start = processes
    entered = ctx.Queue()
    releases = [ctx.Event() for _ in range(5)]
    children = {0: start(isolated_queue, 1, 0, entered, releases[0])}
    assert _next_report(entered, children) == (0, "entered")
    for index in range(1, 5):
        children[index] = start(isolated_queue, 1, index, entered, releases[index])
        _until(lambda: _all_running(children) and len(_records(isolated_queue, "ticket")) == index)
    # Kill a waiter that has its ticket and, while this process holds the queue's lock, no lock file of its own: one
    # killed between creating that file and stamping it leaves it empty, which nobody may evict for 90 s.
    ticket, = [path for path in _records(isolated_queue, "ticket") if f"-{children[2].pid}-" in path.name]
    lock = ticket.with_name("queue.lock")
    held = mc.platform_layer.acquire_exclusive_file_lock(lock, timeout_sec=30, owner_aware_stale=True)
    try:
        assert held is not None and _all_running(children)  # the waiter to be killed included
        killed = children.pop(2)
        killed.kill()
        killed.join(5)
        assert not killed.is_alive() and killed.exitcode < 0  # ended, and by the kill: its own exit is never negative
        assert ticket.exists()  # the dead waiter still stands in line; only the living can pass it over
    finally:
        mc.platform_layer.release_exclusive_file_lock(lock, held)
    releases[0].set()
    for index in [1, 3, 4]:
        owing = {number: child for number, child in children.items() if number >= index}
        assert _next_report(entered, owing) == (index, "entered")
        releases[index].set()
    for child in children.values():  # the first holder included
        child.join(5)
        assert child.exitcode == 0
    assert not _records(isolated_queue, "ticket") + _records(isolated_queue, "slot")


def test_killed_holder_reclaimed_but_live_holder_never_expires(isolated_queue, processes):
    ctx, start = processes
    entered, release = ctx.Queue(), ctx.Event()
    # A killed process may leave a multiprocessing.Condition wait unacknowledged;
    # do not later notify its test-only Event, shared with no surviving child.
    holder_release = ctx.Event()
    holder = start(isolated_queue, 1, "holder", entered, holder_release)
    assert entered.get(timeout=30) == ("holder", "entered")
    slot = _records(isolated_queue, "slot")[0]
    os.utime(slot, (1, 1))
    waiter = start(isolated_queue, 1, "waiter", entered, release)
    _until(lambda: len(_records(isolated_queue, "ticket")) == 1)
    with pytest.raises(queue.Empty):
        entered.get(timeout=0.15)
    holder.kill()
    holder.join(5)
    assert entered.get(timeout=30) == ("waiter", "entered")
    assert len(_records(isolated_queue, "slot")) == 1
    release.set()
    waiter.join(5)
    assert waiter.exitcode == 0
    assert not _records(isolated_queue, "slot")


def test_waiter_cancellation_releases_its_ticket(isolated_queue, processes):
    ctx, start = processes
    entered, release, cancel = ctx.Queue(), ctx.Event(), ctx.Event()
    holder = start(isolated_queue, 1, "holder", entered, release)
    assert entered.get(timeout=30) == ("holder", "entered")
    waiter = start(isolated_queue, 1, "waiter", entered, release, cancel)
    _until(lambda: len(_records(isolated_queue, "ticket")) == 1)
    cancel.set()
    assert entered.get(timeout=30) == ("waiter", "cancelled")
    waiter.join(5)
    assert waiter.exitcode == 0
    assert not _records(isolated_queue, "ticket")
    assert len(_records(isolated_queue, "slot")) == 1
    release.set()
    holder.join(5)
    with mc.model_call_slot("model", route=ROUTE):
        assert len(_records(isolated_queue, "slot")) == 1


@pytest.mark.parametrize("deadline", ["expired", "soon"])
def test_a_passed_deadline_never_runs_body_and_retry_can_enter(monkeypatch, isolated_queue, deadline):
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "1")
    with mc.model_call_slot("model", route=ROUTE):
        bound = time.time() - 1 if deadline == "expired" else time.time() + 0.3
        with pytest.raises(mc.ModelSlotTimeout) as refused:
            with mc.model_call_slot("model", deadline_ts=bound, route=ROUTE):
                pytest.fail("a passed deadline bypassed capacity")
        # The refusal names the install's own slot wait (never a provider), the model, the measured wait
        # and the only bound a wait has: its caller's deadline.
        text = str(refused.value)
        assert not refused.value.slot_acquired
        assert text.startswith("Model slot wait expired before dispatch: model model; no slot was acquired within "), text
        assert text.endswith(" s (the caller's deadline); the request was not sent") and "Provider" not in text, text
        assert not _records(isolated_queue, "ticket")
        assert len(_records(isolated_queue, "slot")) == 1
    with mc.model_call_slot("model", route=ROUTE):
        assert len(_records(isolated_queue, "slot")) == 1


def test_a_waiter_without_a_deadline_keeps_its_place_until_a_slot_frees(monkeypatch, isolated_queue):
    """The waiter has no clock of its own (owner, 13 Nov 2026: a work waits in its own queue and keeps its place; it
    is not sent elsewhere for waiting). A send behind a full queue says so once through its work's bound note, keeps
    one ticket however long the holder takes, enters when the slot frees and then notes how long it stood in line. A
    send that finds a free slot notes nothing."""
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "1")
    notes, entered = [], threading.Event()

    def waiting_send():
        with mc.slot_wait_notes(lambda waited, admitted: notes.append((waited, admitted))), \
                mc.model_call_slot("model", route=ROUTE):
            entered.set()

    thread = threading.Thread(target=waiting_send)
    with mc.model_call_slot("model", route=ROUTE):
        thread.start()
        _until(lambda: notes)
        time.sleep(0.3)  # many polls later: still one ticket, one note, no refusal
        assert not entered.is_set() and thread.is_alive()
        assert len(_records(isolated_queue, "ticket")) == 1 and len(notes) == 1
        assert notes[0][0] >= 0 and notes[0][1] is False
    thread.join(10)
    assert entered.is_set() and not thread.is_alive() and not _records(isolated_queue, "ticket")
    assert len(notes) == 2 and notes[1][1] is True and notes[1][0] >= 0.3  # the whole time in line, once
    quiet = []
    with mc.slot_wait_notes(lambda *note: quiet.append(note)), mc.model_call_slot("model", route=ROUTE):
        assert len(_records(isolated_queue, "slot")) == 1
    assert quiet == []


def test_slot_released_on_exception(isolated_queue, monkeypatch):
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "1")
    with pytest.raises(ValueError):
        with mc.model_call_slot("model", route=ROUTE):
            raise ValueError("fake provider failure")
    with mc.model_call_slot("model", route=ROUTE):
        assert len(_records(isolated_queue, "slot")) == 1
    assert not _records(isolated_queue, "slot")


def test_disabled_is_passthrough(monkeypatch, isolated_queue):
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "0")
    assert not mc.enabled()
    with mc.model_call_slot("model", route=ROUTE, deadline_ts=0):
        assert not (isolated_queue / "state").exists()
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "1")
    assert mc.enabled()
    with mc.model_call_slot("model", route=ROUTE):
        assert len(_records(isolated_queue, "slot")) == 1


def test_one_model_shares_its_route_and_every_other_identity_separates(monkeypatch, isolated_queue):
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "1")
    with mc.model_call_slot("main", route=ROUTE):
        with pytest.raises(mc.ModelSlotTimeout):
            with mc.model_call_slot("main", route={**ROUTE, "base_url": ROUTE["base_url"] + "/"}, deadline_ts=time.time() + 0.3):
                pytest.fail("the same model on the same route escaped by an endpoint spelling")
        for model, key, value in [("checker", "provider", "test"), ("main", "api_key", "other-fake"),
                                  ("main", "base_url", "https://other.invalid/v1"), ("main", "provider", "other")]:
            with mc.model_call_slot(model, route={**ROUTE, key: value}):
                assert len(_records(isolated_queue, "slot")) == 2
    for path in (isolated_queue / "state").rglob("*"):
        assert "fake-secret" not in str(path)
        if path.is_file():
            assert b"fake-secret" not in path.read_bytes()


def test_managed_engine_routes_are_not_queued_by_the_host(monkeypatch, isolated_queue):
    """Claudexor's one daemon arbitrates its accounts: the host cap never shrinks that parallel work."""
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "1")
    managed = {"provider": "claudexor", "source": "managed", "credential_profile_id": ""}
    with mc.model_call_slot("main", route=managed):
        with mc.model_call_slot("main", route=managed):
            assert _records(isolated_queue, "slot") == []
    # A direct route at the same cap still queues (the guard is not off).
    with mc.model_call_slot("main", route=ROUTE):
        with pytest.raises(mc.ModelSlotTimeout):
            with mc.model_call_slot("main", route=ROUTE, deadline_ts=time.time() + 0.3):
                pytest.fail("a direct route escaped its cap")


def test_unreadable_settings_fall_back_to_the_process_cap(monkeypatch, isolated_queue):
    from ouroboros import settings_integrity
    monkeypatch.setattr(settings_integrity, "read_settings_json_verified",
                        lambda path: (_ for _ in ()).throw(ValueError("unverified")))
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "2")
    assert mc._cap() == 2
    with mc.model_call_slot("main", route=ROUTE):
        assert len(_records(isolated_queue, "slot")) == 1


def test_cap_changes_drain_existing_holders_and_wake_old_waiters(isolated_queue, processes):
    from ouroboros.utils import atomic_write_json
    ctx, start = processes
    entered = ctx.Queue()
    releases = [ctx.Event() for _ in range(4)]
    children = [start(isolated_queue, 3, i, entered, releases[i]) for i in range(3)]
    assert {entered.get(timeout=30)[0] for _ in range(3)} == {0, 1, 2}
    settings = isolated_queue / "settings.json"
    atomic_write_json(settings, {"OUROBOROS_MODEL_MAX_CONCURRENCY": 1})
    # This process inherited cap=3, so only the shared setting can narrow it.
    children.append(start(isolated_queue, 3, 3, entered, releases[3]))
    _until(lambda: len(_records(isolated_queue, "ticket")) == 1)
    releases[0].set()
    children[0].join(5)
    releases[1].set()
    children[1].join(5)
    with pytest.raises(queue.Empty):
        entered.get(timeout=0.15)
    atomic_write_json(settings, {"OUROBOROS_MODEL_MAX_CONCURRENCY": 2})
    assert entered.get(timeout=30) == (3, "entered")
    releases[2].set()
    releases[3].set()
    for child in children:
        child.join(5)
        assert child.exitcode == 0


def test_threads_keep_fifo_and_capacity(monkeypatch, isolated_queue):
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "1")
    order = []
    errors = []

    def run(number):
        try:
            with mc.model_call_slot("model", route=ROUTE):
                order.append(number)
        except BaseException as error:
            errors.append(error)

    threads = []
    with mc.model_call_slot("model", route=ROUTE):
        for number in range(4):
            thread = threading.Thread(target=run, args=(number,))
            threads.append(thread)
            thread.start()
            _until(lambda: len(_records(isolated_queue, "ticket")) == number + 1)
        assert not order
    for thread in threads:
        thread.join(35)
        assert not thread.is_alive()
    assert not errors
    assert order == [0, 1, 2, 3]


def test_a_turn_the_owner_awaits_goes_ahead_of_background_calls_not_yet_started(monkeypatch, isolated_queue):
    """A call of a turn the owner awaits takes the next free slot before background calls still waiting; the call
    holding the slot keeps it, and awaited and background calls each keep their arrival order."""
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "1")
    monkeypatch.setattr(mc, "_owner_awaits", lambda: threading.current_thread().name.startswith("owner"))
    order, errors = [], []

    def run():
        try:
            with mc.model_call_slot("model", route=ROUTE):
                order.append(threading.current_thread().name)
        except BaseException as error:
            errors.append(error)

    threads = []
    with mc.model_call_slot("model", route=ROUTE):  # a background call already holds the one slot
        for count, name in enumerate(("background-1", "owner-1", "background-2", "owner-2"), start=1):
            thread = threading.Thread(target=run, name=name)
            threads.append(thread)
            thread.start()
            _until(lambda: len(_records(isolated_queue, "ticket")) == count)
        assert not order
    for thread in threads:
        thread.join(35)
        assert not thread.is_alive()
    assert not errors
    assert order == ["owner-1", "owner-2", "background-1", "background-2"]


def test_only_a_direct_turn_the_owner_awaits_counts_as_awaited():
    """The queue's predicate is the turn receipt's: a direct turn the owner's door stamped; a wake, a Presence
    correspondent's turn and a promoted root task the owner also awaits all queue as background calls."""
    from types import SimpleNamespace

    from ouroboros import model_wait

    ref = {"chat_id": 1, "client_message_id": "c1", "ts": "2026-10-26T12:00:00+00:00"}
    cases = [({"_is_direct_chat": True, "metadata": {"origin_message_ref": ref}}, True),
             ({"_is_direct_chat": True, "metadata": {"source": "consciousness"}}, False),
             ({"_is_direct_chat": True, "metadata": {"origin_message_ref": ref, "presence": {"room": "r"}}}, False),
             ({"type": "task", "metadata": {"origin_message_ref": ref}}, False)]
    for task, awaited in cases:
        token = model_wait._CURRENT.set(SimpleNamespace(task=task))
        try:
            assert model_wait.owner_awaits_current_call() is awaited, task
            assert mc._owner_awaits() is awaited
        finally:
            model_wait._CURRENT.reset(token)
    assert model_wait.owner_awaits_current_call() is False  # no bound task: a background call


def test_the_same_turn_s_work_after_its_answer_queues_as_background(tmp_path):
    """After the answer, the turn's post-task worker (synthesis, memory drafts, scratchpad consolidation) keeps the
    turn's wait owner but no longer prepares a reply: a new owner turn must not wait behind it."""
    from types import SimpleNamespace

    from ouroboros import model_wait
    from ouroboros.usage_accounting import UsageScope, usage_scope

    ref = {"chat_id": 1, "client_message_id": "c1", "ts": "2026-10-26T12:00:00+00:00"}
    token = model_wait._CURRENT.set(SimpleNamespace(task={"_is_direct_chat": True, "metadata": {"origin_message_ref": ref}}))
    try:
        for category, awaited in (("task", True), ("post_task", False), ("consolidation", False), ("web_search", True)):
            with usage_scope(UsageScope(drive_root=tmp_path, category=category, source="probe")):
                assert model_wait.owner_awaits_current_call() is awaited, category
    finally:
        model_wait._CURRENT.reset(token)


def test_async_cancellation_has_no_orphan_ticket(monkeypatch, isolated_queue):
    """An async waiter cancelled in line leaves no ticket; an async sender in line (``limit_physical_send``) does not
    begin its send before its slot and the checks after it, and sends once admitted."""
    from ouroboros import llm_attempt

    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "1")
    monkeypatch.setattr(llm_attempt, "require_physical_dispatch_window", lambda: None)
    started = []

    async def send():
        started.append(len(_records(isolated_queue, "slot")))

    async def run():
        async def wait():
            async with mc.model_call_slot_async("model", route=ROUTE):
                pytest.fail("cancelled waiter sent")
        with mc.model_call_slot("model", route=ROUTE):
            task = asyncio.create_task(wait())
            for _ in range(100):
                if _records(isolated_queue, "ticket"):
                    break
                await asyncio.sleep(0.01)
            assert _records(isolated_queue, "ticket")
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not _records(isolated_queue, "ticket")
            queued = asyncio.ensure_future(mc.limit_physical_send({**ROUTE, "usage_model": "model"}, send)())
            for _ in range(100):
                if _records(isolated_queue, "ticket"):
                    break
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.2)  # several of the waiter's polls
            assert _records(isolated_queue, "ticket") and not started, "the send began before its slot"
        await queued
        assert started == [1]  # sent once, holding the slot it waited for
        async with mc.model_call_slot_async("model", route=ROUTE):
            assert len(_records(isolated_queue, "slot")) == 1
    asyncio.run(run())


@pytest.mark.parametrize("unsent", [True, False], ids=["accounted sender", "other caller"])
def test_only_the_accounted_sender_turns_a_cancellation_in_line_into_unsent(monkeypatch, isolated_queue, unsent):
    """A cancellation while the async queue waits proves only that the send after the wait never began. The attempt
    its context last dispatched is that send's own for the accounted sender alone (``unsent``: ``limit_physical_send``,
    whose attempt is dispatched just before its send), which rises as ``_usage_wait.PresendReadCancelled`` naming it,
    for accounting to release. Any other caller keeps the plain cancellation: inside a sender whose bytes already left,
    the dispatched attempt is that sent one (Astra, hf-fu1b), and it must not be recorded as unsent."""
    from ouroboros import usage_accounting as ua
    from ouroboros._usage_wait import PresendReadCancelled

    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "1")
    seen = []

    async def run():
        async def wait():
            ua.adopt_physical_attempt_capture(
                ua.PhysicalAttemptCapture("dispatched-attempt", "model", "test", "dispatched", "opaque"))
            try:
                async with mc.model_call_slot_async("model", route=ROUTE, unsent=unsent):
                    pytest.fail("a cancelled waiter entered its slot")
            except asyncio.CancelledError as error:
                seen.append(error)
                raise

        with mc.model_call_slot("model", route=ROUTE):  # another call holds the model's one slot
            task = asyncio.create_task(wait())
            for _ in range(500):
                if _records(isolated_queue, "ticket"):
                    break
                await asyncio.sleep(0.01)
            assert _records(isolated_queue, "ticket")
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert not _records(isolated_queue, "ticket")

    asyncio.run(run())
    [error] = seen
    if unsent:
        assert isinstance(error, PresendReadCancelled) and error.attempt_id == "dispatched-attempt"
    else:
        assert type(error) is asyncio.CancelledError


def test_scope_and_backoff_hold_no_slot_and_each_physical_attempt_does(monkeypatch, isolated_queue):
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "1")
    from ouroboros import llm_attempt
    monkeypatch.setattr(llm_attempt, "require_physical_dispatch_window", lambda: None)
    observed = []

    def send():
        observed.append(len(_records(isolated_queue, "slot")))
        if len(observed) == 1:
            raise ValueError("fake 429")
        return "response"

    with mc.model_call_scope("model", deadline_ts=time.time() + 3):
        assert not _records(isolated_queue, "slot")
        wrapped = mc.limit_physical_send(ROUTE, send)
        with pytest.raises(ValueError):
            wrapped()
        assert not _records(isolated_queue, "slot")  # retry/backoff/nested check
        assert wrapped() == "response"
    assert observed == [1, 1]
    assert not _records(isolated_queue, "slot")


@pytest.mark.parametrize(("facts", "told"), [
    ({"reason": "permission", "errno": 13}, ("permission", "errno 13")),
    ({}, ("unknown", "errno None")),
], ids=["reason and errno", "no facts"])
def test_queue_lock_failure_refuses_but_recovery_runs(monkeypatch, isolated_queue, facts, told):
    acquire = mc.platform_layer.acquire_exclusive_file_lock
    monkeypatch.setattr(mc.platform_layer, "acquire_exclusive_file_lock",
                        lambda *a, outcome, **k: outcome.update(facts))
    with pytest.raises(mc.ModelSlotUnavailable) as refused:
        with mc.model_call_slot("model", route=ROUTE):
            pytest.fail("unlocked queue sent")
    assert all(fact in str(refused.value) for fact in told), refused.value
    monkeypatch.setattr(mc.platform_layer, "acquire_exclusive_file_lock", acquire)
    with mc.model_call_slot("model", route=ROUTE):
        assert len(_records(isolated_queue, "slot")) == 1


@pytest.mark.parametrize("left", [None, b""], ids=["deleted", "next holder"])
def test_a_waiter_keeps_its_place_when_its_lock_create_meets_a_deletion(monkeypatch, isolated_queue, left):
    """#5385: Windows refuses a waiter's lock create while the previous holder's name is being deleted; by the probe
    the name is gone, or the next holder's and still empty. The waiter asks again at once and never gives up its
    ticket over it."""
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "1")
    holder, waiter = [mc._Waiter("model", False, None, ROUTE, None, None) for _ in range(2)]
    try:
        assert holder.step() and not waiter.step()
        ticket, lock = waiter.path, waiter.directory / "queue.lock"
        holder.close()
        with monkeypatch.context() as patch:
            seen = refuse_creates(patch, lock, 1, left)
            assert waiter.step() is (left is None) and seen.count("create") == 2
            if left is not None:  # the lock is held, so the wait goes on with the same ticket
                assert waiter.path == ticket and ticket.exists()
                lock.unlink()
                assert waiter.step()
    finally:
        holder.close()
        waiter.close()
    assert not _records(isolated_queue, "ticket") + _records(isolated_queue, "slot")


@pytest.mark.parametrize("refusal", [(13, 32), (2, 2)], ids=["open elsewhere", "deleted first"])
def test_a_waiter_keeps_its_place_when_another_evicts_a_dead_owners_lock(monkeypatch, isolated_queue, refusal):
    """#5385: two waiters judge the dead owner of the queue's lock at once. The other still has the file open, so
    Windows refuses to delete it, or has deleted it first. The waiter asks again at its next poll, with the same
    ticket."""
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "1")
    holder, waiter = [mc._Waiter("model", False, None, ROUTE, None, None) for _ in range(2)]
    try:
        assert holder.step() and not waiter.step()
        ticket, lock = waiter.path, waiter.directory / "queue.lock"
        holder.close()
        lock.write_bytes(b"pid=424242\n")
        with monkeypatch.context() as patch:
            refuse_creates(patch, lock, 0)
            refuse_evictions(patch, lock, [refusal])
            assert not waiter.step() and waiter.path == ticket and ticket.exists()
            assert waiter.step()
    finally:
        holder.close()
        waiter.close()
    assert not _records(isolated_queue, "ticket") + _records(isolated_queue, "slot")


def test_a_saved_cap_reaches_work_started_under_the_old_one_and_the_save_says_so(isolated_queue):
    """The Settings field's contract: the 0 / 3 / 7 an owner saves is what the NEXT physical call of a task
    that started under 3 admits under (the cap is read from the settings document at each call), the save
    reports that as an immediate effect, a saved 0 means no queue at all, and a positive cap still waits
    in line. A cap of 0 OR LESS (a hand-saved -1 included) has always meant no queue and is read
    exactly as saved. The shipped value is blank (not chosen); a document of this release carries the format marker,
    so the 3 it holds is the owner's."""
    from ouroboros import config
    from ouroboros.gateway.settings import _effect_buckets
    from ouroboros.settings_integrity import task_settings_scope, task_settings_snapshot
    from ouroboros.utils import atomic_write_json

    from ouroboros.settings_scales import MODEL_CAP_FORMAT_KEY

    key = "OUROBOROS_MODEL_MAX_CONCURRENCY"
    assert config.SETTINGS_DEFAULTS[key] == ""
    snapshot = task_settings_snapshot({key: 3}, {key: "3"})
    settings = isolated_queue / "settings.json"
    with task_settings_scope(snapshot):
        assert mc._cap() == 3, "no saved document: the task's own admitted value"
        for saved in (0, -1, 7, -5, 3):
            atomic_write_json(settings, {key: saved, MODEL_CAP_FORMAT_KEY: 1})
            assert mc._cap() == saved and mc.enabled() is (saved > 0)
            assert _effect_buckets([key]) == ([key], []), "saved as an immediate effect, not 'from the next task'"
        for saved in (0, -1, -5):  # no queue at all, whatever 0-or-less number the document holds
            atomic_write_json(settings, {key: saved})
            with mc.model_call_slot("model", route=ROUTE):
                assert not _records(isolated_queue, "slot") and not _records(isolated_queue, "ticket")
        atomic_write_json(settings, {key: 2})
        with mc.model_call_slot("model", route=ROUTE), mc.model_call_slot("model", route=ROUTE):
            assert len(_records(isolated_queue, "slot")) == 2
            with pytest.raises(mc.ModelSlotTimeout):  # its caller's deadline ends the wait; the queue has no clock
                with mc.model_call_slot("model", route=ROUTE, deadline_ts=time.time() + 0.3):
                    pytest.fail("a request over the cap was sent anyway")


KEY, LOCAL_ROUTE = "OUROBOROS_MODEL_MAX_CONCURRENCY", {"provider": "local", "base_url": "http://127.0.0.1:8766/v1"}


@pytest.mark.parametrize("document,api,local", [
    ({}, 0, 1),                             # a fresh install, or a document without the key: not chosen
    ({KEY: ""}, 0, 1),                      # the shipped blank
    ({KEY: 3}, 0, 1),                       # saved while every shipped default was saved: read once as not chosen
    ({KEY: "3"}, 0, 1),
    ({KEY: 3, "_model_cap_format": 1}, 3, 3),          # after the format marker a 3 is the owner's
    ({KEY: 5, "_model_cap_format": 1}, 5, 5),
    ({KEY: 0, "_model_cap_format": 1}, 0, 0),
    ({KEY: 5}, 5, 5),                       # any other number was always a choice
    ({KEY: 1, "_model_cap_format": 1}, 1, 1),
    ({KEY: 0}, 0, 0),                       # zero or less: no limit for either, as before
    ({KEY: -1, "_model_cap_format": 1}, -1, -1),
    ({KEY: "unlimited", "_model_cap_format": 1}, 0, 1),
    ({KEY: "three", "_model_cap_format": 1}, 3, 3),    # a typo reads finite, never "no limit"
    ({KEY: 2.5, "_model_cap_format": 1}, 3, 3),
])
def test_ordinary_api_and_builtin_defaults(monkeypatch, isolated_queue, document, api, local):
    """With no number of the owner's, an ordinary API route has no limit of the
    host's and the built-in server admits one; a number limits both; zero or less neither. The 3 every
    earlier install saved by itself is not a choice: a document without the format marker reads it as blank, once."""
    from ouroboros.utils import atomic_write_json

    monkeypatch.delenv(KEY)
    atomic_write_json(isolated_queue / "settings.json", document)
    assert (mc._cap(False), mc._cap(True)) == (api, local)
    assert (mc.enabled(False), mc.enabled(True)) == (api > 0, local > 0)
    with mc.model_call_slot("model", route=ROUTE):  # an API route: queued exactly when a limit stands
        assert len(_records(isolated_queue, "slot")) == (1 if api > 0 else 0)
    with mc.model_call_slot("model", use_local=True, route=LOCAL_ROUTE):
        assert len(_records(isolated_queue, "slot")) == (1 if local > 0 else 0)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_an_immediate_slot_scan_cannot_cross_the_send_deadline(monkeypatch, isolated_queue, no_controls, asynchronous):
    from types import SimpleNamespace

    from ouroboros.utils import atomic_write_json

    atomic_write_json(isolated_queue / "settings.json", {KEY: 1})
    clock = [42.0]
    monkeypatch.setattr(mc, "time", SimpleNamespace(time=lambda: clock[0], monotonic=lambda: clock[0]))
    live_files = mc._Waiter._live_files

    def slow_scan(waiter):
        rows = live_files(waiter)
        clock[0] = 44.0
        return rows

    monkeypatch.setattr(mc._Waiter, "_live_files", slow_scan)

    def send():
        pytest.fail("the slot scan outlasted the admission deadline, but the sender began")

    async def send_async():
        send()

    dispatch = mc.limit_physical_send(ROUTE, send_async if asynchronous else send)
    with mc.model_call_scope("test", deadline_ts=43.0), pytest.raises(mc.ModelSlotTimeout) as expired:
        if asynchronous:
            asyncio.run(dispatch())
        else:
            dispatch()
    assert expired.value.slot_acquired
    assert not _records(isolated_queue, "ticket") and not _records(isolated_queue, "slot")


def _coding_routes():
    from ouroboros.llm_routing import resolve_target
    from ouroboros.provider_models import CONNECTIONS_KEY

    settings = {"ZAI_API_KEY": "fixture", "ZAI_PLAN": "coding", CONNECTIONS_KEY: [
        {"kind": "zai", "name": "second", "plan": "coding", "api_key": "fixture"}]}
    return resolve_target("zai::glm-5.4", settings), resolve_target("zai@second::glm-5.4", settings)


def test_api_connections_only_queue_with_a_chosen_cap(isolated_queue, no_controls):
    from ouroboros.provider_models import resolve_zai_base_url
    from ouroboros.utils import atomic_write_json

    direct, alias = _coding_routes()
    path = isolated_queue / "settings.json"

    def slots():
        return len(_records(isolated_queue, "slot"))

    for blank in ("", 3):  # earlier release, no marker: 3 also reads as unchosen
        atomic_write_json(path, {KEY: blank})
        assert mc.limit_physical_send(direct, slots)() == 0
        assert mc.limit_physical_send({**alias, "provider": "openrouter"}, slots)() == 0
    atomic_write_json(path, {KEY: 2})
    with mc.model_call_slot(direct["usage_model"], route=direct), mc.model_call_slot(alias["usage_model"], route=alias):
        assert slots() == 2
        with mc.model_call_scope("test", deadline_ts=time.time() + 5):
            for other in ({"base_url": resolve_zai_base_url("payg")}, {"provider": "openai-compatible"},
                          {"resolved_model": "glm-5.3"}, {"api_key": "another"}):
                assert mc.limit_physical_send({**alias, **other}, slots)() == 3
            with mc.slot_wait_notes(lambda *_: atomic_write_json(path, {KEY: 3, "_model_cap_format": 1})):
                assert mc.limit_physical_send(alias, slots)() == 3  # waiting call sees the owner's live change
        assert mc._cap(False) == 3
    for cap in (1, 0, -1):
        atomic_write_json(path, {KEY: cap})
        assert mc._cap(False) == cap
        assert mc.limit_physical_send(alias, slots)() == int(cap > 0)


@pytest.mark.parametrize("provider, options, variant", [
    ("openrouter", {"provider_routing": "repro"}, {"provider_routing": {"allow_fallbacks": False}}),
    ("openai", {"api_surface": "responses"}, {"api_surface": "chat_completions"}),
    ("openai-compatible", {}, {"base_url": "https://SAVED.example:443/v1/"}),
    ("openai-compatible", {"base_url": "https://saved.example/café/v1"},
     {"base_url": "https://saved.example/caf%C3%A9/v1/"}),
])
def test_one_api_destination_shares_capacity_despite_alias_and_request_options(
        isolated_queue, no_controls, provider, options, variant):
    from ouroboros.utils import atomic_write_json

    direct = {**ROUTE, "provider": provider, "base_url": "https://saved.example/v1",
              "resolved_model": "fixture", "usage_model": f"{provider}::fixture", **options}
    alias = {**direct, "usage_model": f"{provider}@alias::fixture", **variant}
    settings = isolated_queue / "settings.json"
    atomic_write_json(settings, {KEY: 1})
    waits = []

    def allow_one_more(waited, admitted):
        waits.append(admitted)
        if not admitted:
            atomic_write_json(settings, {KEY: 2})

    with mc.model_call_slot(direct["usage_model"], route=direct):
        with mc.model_call_scope("test", deadline_ts=time.time() + 5):
            for endpoint in ("https://saved.example:8443/v1", "https://saved.example/other/v1",
                             "https://saved.example/v1?tenant=other", "https://saved.example/v1?"):
                with mc.model_call_slot(alias["usage_model"], route={**alias, "base_url": endpoint}):
                    assert len(_records(isolated_queue, "slot")) == 2
            with mc.slot_wait_notes(allow_one_more), mc.model_call_slot(alias["usage_model"], route=alias):
                assert waits == [False, True]


@pytest.mark.parametrize("route, equivalent, separate", [
    pytest.param({"provider": "openai-compatible", "base_url": "http://127.0.0.1:11434",
                  "resolved_model": "gpt-oss:120b-cloud",
                  "ollama_record": {"protocol": "ollama", "local_model": False}},
                 {"base_url": "http://127.0.0.1:11434/v1"},
                 ({"base_url": "http://127.0.0.1:11435/v1"}, {"base_url": "http://127.0.0.1:11434/other/v1"}),
                 id="native-ollama-chat-path"),
    pytest.param({"provider": "openai-compatible", "base_url": "http://127.0.0.1:8080/v1?tenant=a"},
                 {"base_url": "http://127.0.0.1:8080/v1/?tenant=a"},
                 ({"base_url": "http://127.0.0.1:8080/v1/?tenant=b"},
                  {"base_url": "http://127.0.0.1:8081/v1/?tenant=a"}), id="private-sdk-query-path"),
    pytest.param({"provider": "gigachat", "base_url": "https://gigachat.invalid/api/v1?tenant=a"},
                 {"base_url": "https://gigachat.invalid/api/v1?tenant=a/"},
                 ({"base_url": "https://gigachat.invalid/api/v1?tenant=b"},), id="gigachat-httpx-query"),
    pytest.param({"provider": "gigachat", "base_url": "https://gigachat.invalid/api/v1",
                  "api_key": "oauth-key", "scope": "GIGACHAT_API_PERS", "user": "stale", "password": "stale"},
                 {"user": "", "password": ""},
                 ({"scope": "GIGACHAT_API_CORP"}, {"api_key": "different"}, {"access_token": "different"}),
                 id="gigachat-active-oauth"),
])
def test_api_slots_follow_the_adapter_destination_and_active_account(isolated_queue, no_controls, route,
                                                                    equivalent, separate):
    from ouroboros.utils import atomic_write_json

    direct = {**ROUTE, "resolved_model": "fixture", "connection": "one", **route}
    alias = {**direct, "connection": "two", **equivalent}
    atomic_write_json(isolated_queue / "settings.json", {KEY: 1})
    with mc.model_call_slot("one", route=direct):
        with mc.model_call_scope("test", deadline_ts=time.time() + 5):
            for other in separate:
                with mc.model_call_slot("two", route={**alias, **other}):
                    assert len(_records(isolated_queue, "slot")) == 2
            with pytest.raises(mc.ModelSlotTimeout), mc.model_call_slot("two", route=alias, deadline_ts=time.time() + 0.3):
                pytest.fail("a second alias entered while its only slot was held")
        assert not _records(isolated_queue, "ticket")
    with mc.model_call_slot("two", route=alias, deadline_ts=time.time() + 5):
        assert len(_records(isolated_queue, "slot")) == 1


@pytest.mark.parametrize('first, same, other', [
    ('http://gateway.lan?tenant=a', 'http://gateway.lan/?tenant=a', 'http://gateway.lan/?tenant=a/'),
    ('https://gateway.example/v1?tenant=a', 'https://gateway.example/v1?tenant=a/', 'https://gateway.example/v1?tenant=b'),
])
def test_capacity_matches_the_sdk_query_destination(isolated_queue, no_controls, first, same, other):
    import httpx

    from ouroboros.net_transport import openai_client_class

    def target(url):
        return dict(provider='openai-compatible', base_url=url, api_key='fixture', resolved_model='wire')

    requests = []

    def capture(request):
        requests.append(request.url.raw_path)
        return httpx.Response(200, json={'choices': []})

    for endpoint in (first, same, other):
        with httpx.Client(transport=httpx.MockTransport(capture)) as http:
            client = openai_client_class(target(endpoint))(base_url=endpoint, api_key='fixture', http_client=http)
            client.chat.completions.create(model='wire', messages=[])
    assert len(requests) == 3 and requests[0] == requests[1] != requests[2]
    from ouroboros.utils import atomic_write_json
    settings = isolated_queue / 'settings.json'
    atomic_write_json(settings, {KEY: 1})
    waits = []

    def release(waited, admitted):
        waits.append(admitted)
        if not admitted:
            atomic_write_json(settings, {KEY: 2})

    with mc.model_call_slot('a', route=target(first)), mc.model_call_scope('guard', deadline_ts=time.time() + 10):
        with mc.model_call_slot('other', route=target(other)):
            assert len(_records(isolated_queue, 'slot')) == 2
        with mc.slot_wait_notes(release), mc.model_call_slot('b', route=target(same)):
            assert waits == [False, True]


def test_unset_local_limit_keeps_the_second_request_outside_the_server(monkeypatch, isolated_queue):
    from ouroboros.utils import atomic_write_json

    monkeypatch.delenv(KEY)
    atomic_write_json(isolated_queue / "settings.json", {})
    with mc.model_call_slot("model", use_local=True, route=LOCAL_ROUTE):
        with pytest.raises(mc.ModelSlotTimeout):
            with mc.model_call_slot("model", use_local=True, route=LOCAL_ROUTE, deadline_ts=time.time() + 0.3):
                pytest.fail("second request reached the server while the first held its slot")


@pytest.mark.parametrize("asynchronous", [False, True])
def test_local_and_ordinary_api_senders_with_no_chosen_limit(monkeypatch, isolated_queue, asynchronous):
    """Every physical send goes through ``limit_physical_send``, which learns from the route alone whether the model
    runs on this computer: with no number chosen the local server's sender holds a slot (one at a time) and an API
    route's sender holds none. An OpenAI-compatible endpoint that happens to be on localhost is an API route."""
    import asyncio
    from ouroboros import llm_attempt
    from ouroboros.utils import atomic_write_json

    monkeypatch.delenv(KEY)
    monkeypatch.setattr(llm_attempt, "require_physical_dispatch_window", lambda: None)
    atomic_write_json(isolated_queue / "settings.json", {})
    seen = {}
    for name, route in (("local", {**LOCAL_ROUTE, "usage_model": "local-model"}), ("api", {**ROUTE, "usage_model": "model"}),
                        ("compatible", {"provider": "openai-compatible", "base_url": "http://127.0.0.1:1234/v1",
                                        "usage_model": "served"})):
        if asynchronous:
            async def send(name=name):
                seen[name] = len(_records(isolated_queue, "slot"))
            asyncio.run(mc.limit_physical_send(route, send)())
        else:
            mc.limit_physical_send(route, lambda name=name: seen.__setitem__(name, len(_records(isolated_queue, "slot"))))()
    assert seen == {"local": 1, "api": 0, "compatible": 0}


BUILTIN = {"provider": "local", "resolved_model": "local-model", "usage_model": "local-model"}  # the lane's own target


def test_the_built_in_route_is_the_queue_of_the_lanes_generation_and_the_servers_count(monkeypatch, isolated_queue,
                                                                                      no_controls):
    """One identity for the built-in server's one model: the lane's target (``llm_local._build_local_candidate``,
    which spells no endpoint) and ``built_in_route`` stand in the same line, so the Settings Test's probe — which
    names that identity — waits where the lane generates and the server's own count declines while it holds the
    slot. A local route that spells its endpoint is a different identity, never this queue."""
    from ouroboros.utils import atomic_write_json

    monkeypatch.delenv(KEY)
    atomic_write_json(isolated_queue / "settings.json", {})
    lane = {**BUILTIN, "processing_preference": "standard", "context_window_tokens": 4096,
            "context_window_confirmed": True, "window_instance_id": "42"}  # the shape the lane sends
    with mc.model_call_slot("local-model", True, route=mc.built_in_route()):
        with pytest.raises(mc.ModelSlotTimeout):
            with mc.model_call_slot("local-model", True, route=lane, deadline_ts=time.time() + 0.3):
                pytest.fail("the lane's generation entered beside the probe on the server's one slot")
        with mc.measurement_slot(BUILTIN, wait=False) as admitted:
            assert admitted is False  # the server's own count declines beside a generation
        assert len(_records(isolated_queue, "slot")) == 1
    assert not _records(isolated_queue, "slot") and not _records(isolated_queue, "ticket")
    assert (mc._route_digest("local-model", True, mc.built_in_route())
            == mc._route_digest("local-model", True, lane))
    # Another server's port is another queue; the shape a lane target carries beside that identity never splits it.
    assert (mc._route_digest("local-model", True, {**lane, "base_url": "http://127.0.0.1:9999/v1"})
            != mc._route_digest("local-model", True, lane))
    # The queue is an address, and the one that counts is the port the caller's own client reaches: a probe names
    # the server it sends to, another server's port is another queue, and a setting that send does not follow
    # (a task's snapshot, a deployment policy) never moves the lane off the port it connects to.
    assert (mc._route_digest("local-model", True, mc.built_in_route(8766))
            == mc._route_digest("local-model", True, lane)), "the same port is the same queue"
    assert (mc._route_digest("local-model", True, mc.built_in_route(9001))
            != mc._route_digest("local-model", True, lane)), "another server is another queue"
    monkeypatch.setattr(mc, "runtime_setting", lambda key, default=None: 9001)
    assert (mc._route_digest("local-model", True, mc.built_in_route())
            == mc._route_digest("local-model", True, lane)), "the lane's queue follows the port its client uses"


@pytest.fixture
def no_controls(monkeypatch):
    """No Stop, Pause or deadline is bound: ``llm_attempt.require_physical_dispatch_window`` (read at call time) passes."""
    from ouroboros import llm_attempt

    monkeypatch.setattr(llm_attempt, "require_physical_dispatch_window", lambda: None)


@pytest.mark.parametrize("document,route,held", [
    ({}, BUILTIN, 1),                                                  # no number chosen: the count takes the one slot
    ({KEY: "", "_model_cap_format": 1}, BUILTIN, 1),
    ({KEY: 3}, BUILTIN, 1),                                            # the 3 an earlier release saved by itself is no choice
    ({KEY: 1, "_model_cap_format": 1}, BUILTIN, 1),                    # the owner's one: the same one request at a time
    ({KEY: 2, "_model_cap_format": 1}, BUILTIN, 0),                    # another number keeps the count outside the queue
    ({KEY: 0, "_model_cap_format": 1}, BUILTIN, 0),                    # zero or less: no queue at all
    ({KEY: -1, "_model_cap_format": 1}, BUILTIN, 0),
    ({}, {"provider": "openai-compatible", "base_url": "http://127.0.0.1:11434/v1", "usage_model": "served"}, 0),  # Ollama
    ({}, {"provider": "openrouter", "base_url": "https://provider.invalid/v1", "usage_model": "model"}, 0),       # cloud API
    ({}, {"provider": "claudexor", "source": "managed", "usage_model": "model"}, 0),                              # the engine's
], ids=["blank", "blank-marked", "shipped-3", "number-1", "number-2", "zero", "negative", "external-ollama", "cloud-api",
        "managed-engine"])
def test_one_request_at_a_time_queues_the_built_in_servers_count(monkeypatch, isolated_queue, no_controls, document,
                                                                 route, held):
    """The count (``/extras/measure_chat``) waits on the server's inference lock like a generation. While the server
    computes one request at a time (no number of the owner's, or the owner's one) it takes that one slot, in its waiting
    and its once-only form alike, so it never stands on the lock unseen behind a background generation; any other
    number (zero or less included) and every other route keep it outside the queue, and no slot or ticket outlives
    it."""
    from ouroboros.utils import atomic_write_json

    monkeypatch.delenv(KEY)
    atomic_write_json(isolated_queue / "settings.json", document)
    for wait in (True, False):  # the sender's own count and a count whose answer is only advice, on a free slot
        with mc.measurement_slot(route, wait=wait) as admitted:
            assert admitted and len(_records(isolated_queue, "slot")) == held
    assert not _records(isolated_queue, "slot") and not _records(isolated_queue, "ticket")


def test_a_best_effort_count_declines_a_busy_slot_and_opens_nothing(monkeypatch, isolated_queue, no_controls):
    """A count whose answer is advice tries the server's one slot once: a generation holding it declines the count
    at once, with no ticket left behind and no wait, so its caller's own estimate or unavailable fact stands instead
    of a connection standing behind that generation. The freed slot admits the next count."""
    from ouroboros.utils import atomic_write_json

    monkeypatch.delenv(KEY)
    atomic_write_json(isolated_queue / "settings.json", {})
    with mc.model_call_slot("local-model", True, route=BUILTIN):  # another call generates on the server's one slot
        with mc.measurement_slot(BUILTIN, wait=False) as admitted:
            assert admitted is False
        assert len(_records(isolated_queue, "slot")) == 1 and not _records(isolated_queue, "ticket")
    with mc.measurement_slot(BUILTIN, wait=False) as admitted:
        assert admitted is True and len(_records(isolated_queue, "slot")) == 1
    assert not _records(isolated_queue, "slot") and not _records(isolated_queue, "ticket")


@pytest.mark.parametrize("document", [{}, {KEY: 1, "_model_cap_format": 1}], ids=["blank", "number-1"])
@pytest.mark.parametrize("confirmed", [False, True, "at the admission", "while sealing"],
                         ids=["unconfirmed", "confirmed", "confirmed-after-the-build", "confirmed-while-sealing"])
def test_the_built_in_senders_count_takes_the_slot_only_when_it_is_sent(monkeypatch, isolated_queue, no_controls,
                                                                        document, confirmed):
    """The built-in sender's own count (``llm_local._prepared_local_candidate``) opens its connection only to a server
    whose window is confirmed on the endpoint it names (``local_model.measure_prepared_input``). With none, no count is
    sent and it takes no ticket or slot, so a background holder of the built-in model is not asked to give way for it:
    the live run's second yield came from a count slot left with no request, which a waiting background call took
    before the send. Confirmed, on a blank limit and on the owner's one, the count queues as before: it waits for the
    slot the background holder gives up for the owner's call and counts holding it. A server that publishes its window
    after the request's build read it (a start or restart the request crossed) is confirmed at the admission, read there
    again: its count takes the slot and is sent as on a server confirmed all along (Astra, hf-fu1b). One that publishes
    it while the request is sealed with no count (``llm_local._finalize_local_candidate``, tens of ms on a long history)
    is read once more after that sealing, where a count reads it: the request takes the slot and is sealed again, its
    count sent once (Astra, hf-fu2)."""
    from types import SimpleNamespace

    from ouroboros import llm_local, local_model
    from ouroboros.llm import LLMClient
    from ouroboros.utils import atomic_write_json

    monkeypatch.delenv(KEY)
    atomic_write_json(isolated_queue / "settings.json", document)
    port, counted, waiters, reads, sealing = 8766, [], [], [], []
    window = {"context_window": 16384, "confirmed": True, "process_id": 123, "source": "published_server_arguments",
              "port": port}

    def evidence(**_kwargs):  # the server's serving evidence; "at the admission": published after the build's read
        reads.append(1)
        if confirmed is True or (confirmed == "at the admission" and len(reads) > 1) or sealing:
            return window
        return {"context_window": None, "confirmed": False, "source": "serving_window_unobserved", "process_id": None}

    if confirmed == "while sealing":  # published once the request's sealing began, after the admission read it
        seal = llm_local._finalized_physical_candidate
        monkeypatch.setattr(llm_local, "_finalized_physical_candidate",
                            lambda *args, **kwargs: sealing.append(1) or seal(*args, **kwargs))

    def measure(payload, **_kwargs):  # the count's request: the slots held while it opens its connection
        counted.append(len(_records(isolated_queue, "slot")))
        return {"supported": False, "input_is_exact": False, "reason": "measurement_unavailable"}

    monkeypatch.setattr(local_model, "get_manager", lambda **_kw: SimpleNamespace(
        serving_context_evidence=evidence, measure_prepared_input=measure))
    route = mc.built_in_route(port)

    class Cut:  # ``net_transport.SendCut`` as the queue sees it: the holder's send ends once it is cut
        def __init__(self):
            self.asked, self.done = threading.Event(), threading.Event()

        def cut(self):
            self.asked.set()
            self.done.set()

    cut, holding = Cut(), threading.Event()

    def background():  # a background generation holding the built-in model's one slot, its send cuttable
        with mc.model_call_slot("local-model", True, route=route, cut=cut):
            holding.set()
            cut.done.wait(30)

    holder = threading.Thread(target=background, name="background")
    holder.start()
    try:
        assert holding.wait(30)
        waiter = mc._Waiter
        monkeypatch.setattr(mc, "_Waiter", lambda *args, **kwargs: waiters.append(args[0]) or waiter(*args, **kwargs))
        with mc.owner_action_calls():  # a call the owner awaits prepares its send
            target, _candidate = LLMClient.__new__(LLMClient)._prepared_local_candidate(
                [{"role": "user", "content": "How many days are in a week?"}], None, 64, "auto", None, "auto",
                queued=True, base_url=route["base_url"])
        assert target["context_window_confirmed"] is (confirmed is True)  # the build's read
        if confirmed:
            assert waiters == ["local-model"] and counted == [1] and cut.asked.is_set()
        else:
            time.sleep(0.3)  # several polls of the holder's watch
            assert waiters == [] and counted == [] and not cut.asked.is_set()
            assert len(_records(isolated_queue, "slot")) == 1 and not _records(isolated_queue, "ticket")
    finally:
        cut.done.set()
        holder.join(30)
    assert not _records(isolated_queue, "slot") and not _records(isolated_queue, "ticket")


def test_a_count_try_that_holds_no_slot_answers_none(monkeypatch, isolated_queue, no_controls):
    """A try answers only a slot it holds: a limit saved as zero or less after its caller read none admits it without
    one (``_Waiter.step``), and that try is ``None`` with no record left, never a waiter holding nothing."""
    from ouroboros.utils import atomic_write_json

    monkeypatch.delenv(KEY)
    atomic_write_json(isolated_queue / "settings.json", {})
    held = mc._attempt_measurement_slot("local-model", BUILTIN)  # no number chosen: the try holds the one slot
    assert held is not None and held.acquired and len(_records(isolated_queue, "slot")) == 1
    held.close()
    monkeypatch.setattr(mc, "_chosen_cap", lambda: 0)  # the owner's zero, saved between that read and the try
    assert mc._attempt_measurement_slot("local-model", BUILTIN) is None
    assert not _records(isolated_queue, "slot") and not _records(isolated_queue, "ticket")


def test_a_count_waiting_for_the_built_in_servers_slot_ends_at_its_callers_deadline(monkeypatch, isolated_queue,
                                                                                    no_controls):
    from ouroboros.utils import atomic_write_json

    monkeypatch.delenv(KEY)
    atomic_write_json(isolated_queue / "settings.json", {})
    with mc.model_call_slot("local-model", True, route=BUILTIN):  # another call generates on the server's one slot
        with pytest.raises(mc.ModelSlotTimeout, match="the request was not sent"):
            with mc.model_call_scope("local-model", True, deadline_ts=time.time() + 0.3), mc.measurement_slot(BUILTIN):
                pytest.fail("the count reached the server while another request held its slot")
        assert not _records(isolated_queue, "ticket")
    with mc.measurement_slot(BUILTIN):  # the refusal left the queue usable
        assert len(_records(isolated_queue, "slot")) == 1


def test_a_count_waiting_in_line_polls_the_dispatch_controls_and_gives_its_place_up(monkeypatch, isolated_queue):
    """Stop, Pause and the dispatch window are the checks a send's own wait polls; here they end a count that has not
    opened its connection, as not started, and leave no ticket behind."""
    from ouroboros import llm_attempt
    from ouroboros.utils import atomic_write_json

    monkeypatch.delenv(KEY)
    atomic_write_json(isolated_queue / "settings.json", {})

    def controls():
        if _records(isolated_queue, "ticket"):  # the owner stopped this work once it stood in line
            raise llm_attempt._PhysicalSendNotStarted("owner_stop")

    monkeypatch.setattr(llm_attempt, "require_physical_dispatch_window", controls)
    with mc.model_call_slot("local-model", True, route=BUILTIN):
        with pytest.raises(llm_attempt._PhysicalSendNotStarted) as stopped:
            with mc.measurement_slot(BUILTIN):
                pytest.fail("the count reached the server after the owner stopped the work")
        assert stopped.value.control_reason == "owner_stop"
        assert not _records(isolated_queue, "ticket")


def _behind_a_holder(isolated_queue, route, local, work):
    """``work`` runs in its own thread behind a holder of the route's one slot, which leaves once that thread stands
    in line; ``(what work returned, what it raised)``."""
    outcome = {}

    def run():
        try:
            outcome["value"] = work()
        except BaseException as exc:  # surfaced to the test
            outcome["error"] = exc

    thread = threading.Thread(target=run)
    with mc.model_call_slot(str(route.get("usage_model") or ""), local, route=route):
        thread.start()
        _until(lambda: _records(isolated_queue, "ticket"))
    thread.join(10)
    assert not thread.is_alive() and not _records(isolated_queue, "ticket")
    return outcome.get("value"), outcome.get("error")


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("reader", ["after_wait", "prepare_send"])
def test_a_send_that_waited_is_admitted_before_its_own_reread_and_again_after_it(monkeypatch, isolated_queue, no_controls,
                                                                                 reader, asynchronous):
    """After a wait that actually waited, a sender's own read of its server (native Ollama's ``after_wait``, a private
    compatible ``prepare_send``) stands between two queue-wait admissions of the prepared request by its caller: a
    consent gone while the send stood in line leaves that server unasked, one that goes during the read sends nothing
    either. A free slot asks for no admission."""
    from types import SimpleNamespace

    from ouroboros.physical_attempt_context import LinkedRowsWithheld, with_queue_wait_admission

    monkeypatch.setenv(KEY, "1")
    order, sends, consent = [], [], SimpleNamespace(gone=False, goes=False)

    def admission():
        order.append("admission")
        if consent.gone:
            raise LinkedRowsWithheld("withheld")

    def send():
        sends.append(True)

    async def send_async():
        send()

    def reread(*_waited):
        order.append("reread")
        consent.gone = consent.gone or consent.goes
        return send_async if asynchronous else send

    async def reread_async(waited):
        return reread(waited)

    own = {reader: reread_async if asynchronous and reader == "prepare_send" else reread}

    def call():
        sender = mc.limit_physical_send(ROUTE, send_async if asynchronous else send, **own)
        with with_queue_wait_admission(admission):
            asyncio.run(sender()) if asynchronous else sender()

    def behind_a_holder(gone=False, goes=False):
        order.clear()
        consent.gone, consent.goes = gone, goes
        _value, error = _behind_a_holder(isolated_queue, ROUTE, False, call)
        return order[:], type(error), len(sends)

    assert behind_a_holder(gone=True) == (["admission"], LinkedRowsWithheld, 0)
    assert behind_a_holder(goes=True) == (["admission", "reread", "admission"], LinkedRowsWithheld, 0)
    assert behind_a_holder() == (["admission", "reread", "admission"], type(None), 1), "what was approved still stands"
    order.clear()
    consent.gone = True
    call()
    assert order == (["reread"] if reader == "prepare_send" else []) and len(sends) == 2, "it waited for nothing"


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("waited_on", ["slot", "accounting", "count"])
def test_a_wait_of_one_call_counts_for_the_sender_it_prepares_next(monkeypatch, isolated_queue, no_controls, waited_on,
                                                                   asynchronous):
    """A call may go on after its wait with a sender made later: another protocol once its server named another program,
    its request sealed again by the catalogue its reservation read, the generation after the built-in server's count.
    That sender finds its slot free while the consent may have gone since: it is admitted before its own read and
    before it leaves. Another call starts unwaited."""
    from ouroboros import _usage_wait
    from ouroboros.physical_attempt_context import LinkedRowsWithheld, with_queue_wait_admission

    class Rerouted(Exception):
        """The first sender's own read found another program (``llm_ollama.OllamaProgramChanged``)."""

    monkeypatch.setenv(KEY, "1")
    route = BUILTIN if waited_on == "count" else ROUTE
    order, sends, gone = [], [], []

    def admission():
        order.append("admission")
        if gone:
            raise LinkedRowsWithheld("withheld")

    def send():
        sends.append(True)

    async def send_async():
        send()

    def reread(_waited):
        order.append("reread")
        return send

    async def reread_async(waited):
        reread(waited)
        return send_async

    def leave(**own):
        sender = mc.limit_physical_send(route, send_async if asynchronous else send, **own)
        asyncio.run(sender()) if asynchronous else sender()

    def reroute():
        raise Rerouted

    def wait():
        if waited_on == "accounting":
            _usage_wait._note_presend_wait()  # as on contention, without a competing writer
        elif waited_on == "count":
            with mc.measurement_slot(route):
                pass
        else:
            with pytest.raises(Rerouted):
                leave(after_wait=reroute)

    def call(*, waits=True, goes=False):
        with with_queue_wait_admission(admission):
            if waits:
                wait()
            gone.extend([True] * goes)
            order.clear()
            leave(prepare_send=reread_async if asynchronous else reread)

    def delayed(**options):
        if waited_on == "accounting":
            return call(**options)
        _value, error = _behind_a_holder(isolated_queue, route, waited_on == "count", lambda: call(**options))
        if error is not None:
            raise error

    delayed()
    assert order == ["admission", "reread", "admission"] and sends == [True], "what was approved still stands"
    with pytest.raises(LinkedRowsWithheld):
        delayed(goes=True)
    assert order == ["admission"] and sends == [True], "nothing is read and nothing leaves"
    call(waits=False)
    assert order == ["reread"] and sends == [True, True], "another call waited for nothing"


@pytest.mark.parametrize("cap", ["1", "0"], ids=["free-slot", "no-queue"])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_a_send_whose_accounting_waited_is_admitted_again_though_its_slot_was_free(monkeypatch, no_controls,
                                                                                   asynchronous, cap):
    """Ledger contention between a request's preparation and its sender is a wait of that request too: its caller's
    admission runs again with the slot free at once, or with no queue, while the adapter's re-read stays a slot
    wait's own. A wait that ended before the request was prepared, and a send that waited for nothing, ask nothing."""
    from ouroboros import _usage_wait
    from ouroboros.physical_attempt_context import LinkedRowsWithheld, with_queue_wait_admission

    monkeypatch.setenv(KEY, cap)
    asked, sends, refuse = [], [], []

    def admission():
        asked.append(True)
        if refuse:
            raise LinkedRowsWithheld("withheld")

    def prepared():
        def send():
            sends.append(True)

        async def send_async():
            send()

        return mc.limit_physical_send(ROUTE, send_async if asynchronous else send,
                                      after_wait=lambda: pytest.fail("no slot was waited for"))

    def dispatch(sender, admit=admission):
        with with_queue_wait_admission(admit):
            return asyncio.run(sender()) if asynchronous else sender()

    _usage_wait._note_presend_wait()
    dispatch(prepared())
    assert asked == [] and sends == [True], "an earlier wait is not this request's"
    delayed = prepared()
    _usage_wait._note_presend_wait()
    dispatch(delayed)
    assert asked == [True] and sends == [True, True], "what was approved still stands"
    refuse.append(True)
    withdrawn = prepared()
    _usage_wait._note_presend_wait()
    with pytest.raises(LinkedRowsWithheld):
        dispatch(withdrawn)
    assert asked == [True, True] and sends == [True, True], "nothing was sent"
    dispatch(withdrawn, None)
    assert len(asked) == 2 and len(sends) == 3, "a caller that bound no admission is asked nothing"


def test_a_count_that_waited_is_admitted_then_meets_the_controls_before_its_connection(monkeypatch, isolated_queue):
    """The built-in server's count (``measurement_slot``, waiting) opens a connection with no check of its own
    (``local_model.measure_prepared_input``): after its wait the caller's admission runs, then the Pause, Stop and
    deadline that read may have outlasted, before the count is let through. A count that never waited asks nothing."""
    from ouroboros import llm_attempt
    from ouroboros.physical_attempt_context import LinkedRowsWithheld, with_queue_wait_admission
    from ouroboros.utils import atomic_write_json

    monkeypatch.delenv(KEY)
    atomic_write_json(isolated_queue / "settings.json", {})
    asked, opened, refuse = [], [], []

    def admission():
        asked.append(True)
        if refuse:
            raise LinkedRowsWithheld("withheld")

    def controls():
        if asked and not refuse:  # the owner paused the work while its admission read
            raise llm_attempt._PhysicalSendNotStarted("owner_pause")

    monkeypatch.setattr(llm_attempt, "require_physical_dispatch_window", controls)

    def count():
        with with_queue_wait_admission(admission), mc.measurement_slot(BUILTIN, wait=True):
            opened.append(True)

    _value, error = _behind_a_holder(isolated_queue, BUILTIN, True, count)
    assert error.control_reason == "owner_pause" and asked == [True] and opened == []
    refuse.append(True)
    _value, error = _behind_a_holder(isolated_queue, BUILTIN, True, count)
    assert isinstance(error, LinkedRowsWithheld) and asked == [True, True] and opened == []
    asked.clear(), refuse.clear()
    count()  # a free slot: the count goes asking nothing
    assert asked == [] and opened == [True]
    assert not _records(isolated_queue, "slot")


@pytest.mark.parametrize("saved,marked,read", [(3, False, ""), ("3", False, ""), (3, True, 3), (5, False, 5), (0, False, 0)])
def test_a_saved_shipped_three_reads_blank_once_and_the_next_save_ends_it(tmp_path, monkeypatch, saved, marked, read):
    """The settings seam's side of 6A: the view carries the format marker, a read stays a read, the first whole save
    writes the blank and the marker, and a 3 typed after that stays 3. An environment that still carries the earlier
    projection of 3 does not undo it (a saved choice, blank included, is the owner's)."""
    import json
    from ouroboros import config
    from ouroboros.settings_scales import MODEL_CAP_FORMAT_KEY

    path = tmp_path / "saved.json"
    path.write_text(json.dumps({KEY: saved, **({MODEL_CAP_FORMAT_KEY: 1} if marked else {})}), encoding="utf-8")
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)  # a save writes its migration receipts beside the document
    inherited = {}
    config.apply_settings_to_env({**config.SETTINGS_DEFAULTS, KEY: 3}, environ=inherited)
    monkeypatch.setenv(KEY, inherited[KEY])  # what a worker started by the earlier release still carries
    loaded = config.load_settings()
    assert loaded[KEY] == read and loaded[MODEL_CAP_FORMAT_KEY] == 1
    assert json.loads(path.read_text(encoding="utf-8")) == {KEY: saved, **({MODEL_CAP_FORMAT_KEY: 1} if marked else {})}
    assert mc._cap(False) == (read or 0) and mc._cap(True) == (1 if read == "" else read)
    config.save_settings(loaded)
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored[KEY] == read and stored[MODEL_CAP_FORMAT_KEY] == 1
    config.save_settings({**config.load_settings(), KEY: 3})  # the owner types 3: from now on it is a choice
    assert config.load_settings()[KEY] == 3 and mc._cap(False) == 3


# A background call on a local engine gives its slot to a turn the owner awaits (``_YieldWatch``).

ENGINE = {"provider": "local", "usage_model": "local-model", "base_url": "http://127.0.0.1:8766/v1"}


class _FakeCut:
    """``net_transport.SendCut`` as the queue sees it: ``cut()`` once, remembered."""

    def __init__(self):
        self.cut_at, self.done = None, threading.Event()

    def cut(self):
        self.cut_at = self.cut_at or time.monotonic()
        self.done.set()


def _hold(name, cut, entered, release, errors, route=ENGINE):
    try:
        with mc.model_call_slot("model", route=route, cut=cut):
            entered.put(name)
            release.wait(30)
    except BaseException as error:  # pragma: no cover - reported to the test
        errors.append(error)


def test_a_background_holder_gives_its_slot_to_a_turn_the_owner_awaits(monkeypatch, isolated_queue):
    """One slot: a background call holds it with a cut; a call of a turn the owner awaits arrives and waits; the
    holder's watch cuts its send (the event), and the awaited call takes the slot once the holder lets go."""
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "1")
    monkeypatch.setattr(mc, "_owner_awaits", lambda: threading.current_thread().name.startswith("owner"))
    cut, entered, release, errors = _FakeCut(), queue.Queue(), threading.Event(), []
    holder = threading.Thread(target=_hold, args=("background", cut, entered, release, errors), name="background")
    holder.start()
    assert entered.get(timeout=30) == "background"
    assert not cut.done.wait(0.3)  # alone, the holder keeps its slot
    owner = threading.Thread(target=_hold, args=("owner", None, entered, release, errors), name="owner-1")
    owner.start()
    assert cut.done.wait(10), "the background holder was not cut"
    assert entered.empty()  # the owner's call waits until the holder lets go of the slot
    release.set()
    assert entered.get(timeout=30) == "owner"
    for thread in (holder, owner):
        thread.join(30)
    assert not errors


def test_an_awaited_holder_and_a_free_slot_take_no_cut(monkeypatch, isolated_queue):
    """An awaited holder never yields; with a free slot the owner's call takes it and nothing is cut."""
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "2")
    monkeypatch.setattr(mc, "_owner_awaits", lambda: threading.current_thread().name.startswith("owner"))
    cuts, entered, release, errors = [_FakeCut(), _FakeCut()], queue.Queue(), threading.Event(), []
    threads = [threading.Thread(target=_hold, args=(name, cut, entered, release, errors), name=name)
               for name, cut in (("owner-holder", cuts[0]), ("background", cuts[1]))]
    for thread in threads:
        thread.start()
        entered.get(timeout=30)
    late = threading.Thread(target=_hold, args=("owner-late", None, entered, release, errors), name="owner-late")
    late.start()
    _until(lambda: len(_records(isolated_queue, "ticket")) == 1)  # both slots are held: it waits
    assert cuts[1].done.wait(10) and not cuts[0].done.is_set()  # the background holder yields, the owner's never
    release.set()
    assert entered.get(timeout=30) == "owner-late"
    for thread in (*threads, late):
        thread.join(30)
    assert not errors
    release.clear()
    cut = _FakeCut()
    holder = threading.Thread(target=_hold, args=("background", cut, entered, release, errors), name="background")
    holder.start()
    entered.get(timeout=30)
    owner = threading.Thread(target=_hold, args=("owner-free", None, entered, release, errors), name="owner-free")
    owner.start()
    assert entered.get(timeout=30) == "owner-free" and not cut.done.wait(0.3)  # a slot was free
    release.set()
    for thread in (holder, owner):
        thread.join(30)
    assert not errors


def test_with_every_slot_held_only_the_latest_started_background_holders_yield(monkeypatch, isolated_queue):
    """Two slots held by background calls, one owner's call waiting: the one that started last yields."""
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "2")
    monkeypatch.setattr(mc, "_owner_awaits", lambda: threading.current_thread().name.startswith("owner"))
    first, second, entered, release, errors = _FakeCut(), _FakeCut(), queue.Queue(), threading.Event(), []
    threads = []
    for name, cut in (("background-1", first), ("background-2", second)):
        threads.append(threading.Thread(target=_hold, args=(name, cut, entered, release, errors), name=name))
        threads[-1].start()
        assert entered.get(timeout=30) == name
    threads.append(threading.Thread(target=_hold, args=("owner", None, entered, release, errors), name="owner"))
    threads[-1].start()
    assert second.done.wait(10) and not first.done.wait(0.3)
    release.set()
    for thread in threads:
        thread.join(30)
    assert not errors


def test_only_a_holder_that_can_give_way_is_asked_to(monkeypatch, isolated_queue):
    """Two background holders at a limit of two: an earlier one whose send can be cut, and a later one under one strict
    send (``transport_custody.single_physical_send``), which is never cut and holds ``.held``. A call of a turn the
    owner awaits arrives: the one that can give way yields, never the held one, which admission still counts as a
    holder (the owner's call waits until a slot frees). A ``.held`` left by a process that ended is swept by the next
    admission as a slot is."""
    from ouroboros.transport_custody import single_physical_send

    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "2")
    monkeypatch.setattr(mc, "_owner_awaits", lambda: threading.current_thread().name.startswith("owner"))
    armed, entered, release, errors = _FakeCut(), queue.Queue(), threading.Event(), []

    def strict(name):
        with single_physical_send(lambda _reservation: None):
            _hold(name, None, entered, release, errors)  # as ``limit_physical_send``: no cut under one strict send

    threads = [threading.Thread(target=_hold, args=("background-armed", armed, entered, release, errors),
                                name="background-armed"),
               threading.Thread(target=strict, args=("background-strict",), name="background-strict")]
    for thread in threads:
        thread.start()
        entered.get(timeout=30)
    threads.append(threading.Thread(target=_hold, args=("owner", None, entered, release, errors), name="owner"))
    threads[-1].start()
    assert armed.done.wait(10), "the holder that can give way was not asked to"
    assert entered.empty() and len(_records(isolated_queue, "ticket")) == 1  # the held slot still counts
    assert len(_records(isolated_queue, "slot")) == len(_records(isolated_queue, "held")) == 1
    release.set()
    for thread in threads:
        thread.join(30)
    assert not errors and not _records(isolated_queue, "held")
    [directory] = (isolated_queue / "state" / "model_concurrency").iterdir()
    gone = directory / f"{mc._BACKGROUND + 1:020d}-999999-left.held"
    gone.touch()
    monkeypatch.setattr(mc.platform_layer, "pid_is_alive", lambda pid: pid != 999999)
    with mc.model_call_slot("model", route=ENGINE):
        assert not gone.exists()


@pytest.fixture(params=["native", "windows"])
def cut_path(request, monkeypatch):
    """Both ways a cut wakes a send's read: ``native`` as this platform does it (on macOS and Linux the shutdown wakes
    the read), ``windows`` as Windows does it, taken on any platform (``net_transport._WINDOWS_CUT``: a sync read
    checks its cut between slices, an async connection is closed on its loop) with a shutdown that sends its FIN but
    wakes no read, as there (``SHUT_WR``). On Windows both are its own path; only Windows CI shows its sockets and its
    Proactor loop behave so."""
    from ouroboros import net_transport

    if request.param == "windows":
        monkeypatch.setattr(net_transport, "_WINDOWS_CUT", True)
        monkeypatch.setattr(net_transport, "_SHUT_HOW", socket.SHUT_WR)
    return request.param


@contextlib.contextmanager
def _deaf_server(tls=None):
    """A loopback server that takes each request (answering one whose path starts ``/answer``, after a pause longer
    than a read slice, ``net_transport._READ_SLICE_SEC``) and then holds its connection without reading it again until
    released: its client leaving (a FIN, a close) changes nothing here, so a send it holds ends only by a wake-up on the
    client's own side, never by the server closing. Yields its base URL and a queue of the paths it holds; on exit it
    lets them go and stops."""
    import http.server

    held, release = queue.Queue(), threading.Event()

    class Deaf(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length") or 0))
            if self.path.startswith("/answer"):
                time.sleep(0.2)  # a model's pause before its first token: a slice that times out never ends the read
                self.send_response(200)
                self.send_header("content-length", "11")
                self.end_headers()
                self.wfile.write(b'{"ok":true}')
            held.put(self.path)
            release.wait(60)
            self.close_connection = True

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Deaf)
    if tls is not None:
        server.socket = tls.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, name="deaf-server", daemon=True)
    thread.start()
    try:
        yield f"{'https' if tls else 'http'}://127.0.0.1:{server.server_address[1]}", held
    finally:
        release.set()
        server.shutdown()
        server.server_close()  # joins every handler
        thread.join(30)


async def _held(held, bound=30):
    """The next path ``_deaf_server`` holds, awaited without blocking the loop."""
    until = time.monotonic() + bound
    while held.empty():
        assert time.monotonic() < until, "the server never held the request"
        await asyncio.sleep(0.01)
    return held.get_nowait()


async def _no_task_left(bound=10):
    """Every other task of this loop has ended, a cut's close on it among them (``net_transport._LOOP_CLOSES``)."""
    from ouroboros import net_transport

    until = time.monotonic() + bound
    while asyncio.all_tasks() - {asyncio.current_task()} or net_transport._LOOP_CLOSES:
        assert time.monotonic() < until, "a task outlived its send"
        await asyncio.sleep(0.01)


def _the_cut_woke(error, cut_path):
    """``error`` is that of a read its cut woke on this side, a connection closed, never the client's own 30 s
    timeout a read the cut did not wake would end in; as Windows does it, the cut's own ``httpcore.ReadError``
    (``net_transport._RecordedStream.read``, or the connection closed on its loop)."""
    import httpx

    if cut_path == "windows":
        return type(error) is httpx.ReadError
    return isinstance(error, (httpx.ReadError, httpx.RemoteProtocolError))


def _cut_background(monkeypatch, after_cut, cut_path, route=ENGINE):
    """A background send on ``route`` blocked waiting for its answer from a loopback server that never notices its
    client leave (``_deaf_server``), and a send of a turn the owner awaits on the same queue: the holder's cut wakes
    its read on this side (``net_transport.cuttable_transport``), and ``after_cut`` takes the error that read raised
    and ends the send. Returns both outcomes (an error as itself) and that error (``woken``)."""
    import httpx

    from ouroboros import llm_attempt, net_transport

    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "1")
    monkeypatch.setattr(llm_attempt, "require_physical_dispatch_window", lambda: None)
    monkeypatch.setattr(mc, "_owner_awaits", lambda: threading.current_thread().name.startswith("owner"))
    results = {}
    with _deaf_server() as (base, held):
        def blocked_send():
            with httpx.Client(transport=net_transport.cuttable_transport(), timeout=30) as client:
                try:
                    return client.post(base + "/background", json={})
                except httpx.TransportError as error:  # the read the cut woke
                    results["woken"] = error
                    return after_cut(error)

        def run(name, send):
            try:
                results[name] = mc.limit_physical_send(route, send)()
            except BaseException as error:
                results[name] = error

        threads = [threading.Thread(target=run, args=("background", blocked_send), name="background")]
        threads[0].start()
        try:
            assert held.get(timeout=30) == "/background"
            threads.append(threading.Thread(target=run, args=("owner", lambda: "answer"), name="owner"))
            threads[1].start()
        finally:
            for thread in threads:
                thread.join(60)
    assert _the_cut_woke(results.get("woken"), cut_path), results
    return results


def _as_it_is(error):
    raise error


def test_a_cut_send_raises_yielded_and_an_awaited_send_is_never_cut(monkeypatch, isolated_queue, cut_path):
    """Through the physical sender: a background send to the built-in model carries a cut; cut, its error is the typed
    yield, raised without a cause and naming the connection's error; a send of a turn the owner awaits answers."""
    from ouroboros.transport_custody import YieldedToOwnerTurn

    results = _cut_background(monkeypatch, _as_it_is, cut_path)
    assert results["owner"] == "answer"
    assert isinstance(results["background"], YieldedToOwnerTurn)
    assert results["background"].__cause__ is None
    assert results["background"].cut_error == type(results["woken"]).__name__


def _cut_where_the_server_ignores_it(base, held, cut_path):
    """Against ``_deaf_server`` at ``base``, sync and async: a send blocked on its answer ends by its cut with its own
    error (``_the_cut_woke``: never the client's own 30 s timeout, the server never closing), no task left behind; a
    send whose cut came before its connection opened ends there, the server holding no request of it (as Windows does
    it, an async one closed before its request is written: ``httpx.ConnectError``); an answer the server gave and its
    client read whole stays the answer, and a cut after it severs nothing (its client closed the connection)."""
    import httpx

    from ouroboros import net_transport

    def post(cut, path, outcome):
        with net_transport.send_cut_scope(cut):
            try:
                with httpx.Client(transport=net_transport.cuttable_transport(), timeout=30) as client:
                    outcome.append(client.post(base + path, json={}))
            except httpx.TransportError as error:
                outcome.append(error)

    cut, outcome = net_transport.SendCut(), []
    thread = threading.Thread(target=post, args=(cut, "/deaf", outcome), name="deaf-send")
    thread.start()
    try:
        assert held.get(timeout=30) == "/deaf"
        cut.cut()
    finally:
        thread.join(60)
    assert _the_cut_woke(outcome[0], cut_path) and cut.severed, outcome
    early, outcome = net_transport.SendCut(), []
    early.cut()
    post(early, "/early", outcome)
    assert isinstance(outcome[0], httpx.TransportError) and early.severed, outcome
    answered, outcome = net_transport.SendCut(), []
    post(answered, "/answer", outcome)
    assert held.get(timeout=30) == "/answer"
    answered.cut()
    assert outcome[0].json() == {"ok": True} and not answered.severed, outcome

    async def post_async(cut, path):
        with net_transport.send_cut_scope(cut):
            async with httpx.AsyncClient(transport=net_transport.cuttable_transport(True), timeout=30) as client:
                return await client.post(base + path, json={})

    async def cut_async():
        cut = net_transport.SendCut()
        task = asyncio.ensure_future(post_async(cut, "/deaf-async"))
        assert await _held(held) == "/deaf-async"
        cut.cut()
        with pytest.raises(httpx.TransportError) as woken:
            await asyncio.wait_for(task, 60)
        early = net_transport.SendCut()
        early.cut()
        with pytest.raises(httpx.TransportError) as stopped:
            await post_async(early, "/early-async")
        answered = net_transport.SendCut()
        reply = await post_async(answered, "/answer-async")
        assert await _held(held) == "/answer-async"
        answered.cut()
        await asyncio.sleep(0)  # a close the cut asked of this loop has run
        await _no_task_left()
        return cut, woken.value, early, stopped.value, answered, reply

    cut, woken, early, stopped, answered, reply = asyncio.run(cut_async())
    assert _the_cut_woke(woken, cut_path) and cut.severed, woken
    assert early.severed and held.empty(), stopped
    assert cut_path != "windows" or type(stopped) is httpx.ConnectError, stopped
    assert reply.json() == {"ok": True} and not answered.severed


def test_the_cut_reaches_a_send_blocked_on_its_socket_and_one_that_has_not_connected(cut_path):
    """``net_transport.cuttable_transport``: a request blocked waiting for its answer on a loopback server is cut at
    once and the server sees its client leave; a cut made before the connection opens stops it there; with no cut
    bound the request answers. Sync and async alike. The cut comes once the server holds the request: one made
    between the connection opening and the request being written ends it before the server reads a request line, and
    ``http.server`` closes such a connection without a handler (a loaded machine can pause the sender just there).
    A server that never notices its client leave changes nothing: the cut wakes the read on this side
    (``_cut_where_the_server_ignores_it``), both as this platform cuts and as Windows does (``cut_path``)."""
    import http.server
    import json as _json
    import socket as _socket

    import httpx

    from ouroboros import net_transport

    seen, holding = [], threading.Event()

    class Holding(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length") or 0))
            if self.path != "/quick":
                holding.set()  # the request is in: its client waits for the answer
            started, gone = time.monotonic(), None
            self.connection.settimeout(0.05)
            while time.monotonic() - started < (0.0 if self.path == "/quick" else 10.0):
                try:
                    if self.connection.recv(1, _socket.MSG_PEEK) == b"":
                        gone = time.monotonic() - started
                        break
                except _socket.timeout:
                    pass
                except OSError:
                    gone = time.monotonic() - started
                    break
            seen.append((self.path, gone))
            if gone is None:
                body = _json.dumps({"ok": True}).encode()
                self.send_response(200)
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Holding)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        def post(path, cut, outcome):
            with net_transport.send_cut_scope(cut):
                try:
                    with httpx.Client(transport=net_transport.cuttable_transport(), timeout=30) as client:
                        outcome.append(client.post(base + path, json={}).json())
                except httpx.TransportError as error:
                    outcome.append(error)

        cut, outcome = net_transport.SendCut(), []
        thread = threading.Thread(target=post, args=("/hold", cut, outcome))
        thread.start()
        assert holding.wait(30)
        assert len(cut._sockets) == 1  # its one connection, recorded where it opened
        cut.cut()
        thread.join(10)
        assert isinstance(outcome[0], httpx.TransportError)
        _until(lambda: any(path == "/hold" for path, _ in seen))
        assert [gone for path, gone in seen if path == "/hold"][0] is not None
        early, outcome = net_transport.SendCut(), []
        early.cut()
        post("/early", early, outcome)
        assert isinstance(outcome[0], httpx.TransportError)
        outcome = []
        post("/quick", None, outcome)
        assert outcome == [{"ok": True}]

        async def async_post(cut):
            with net_transport.send_cut_scope(cut):
                async with httpx.AsyncClient(transport=net_transport.cuttable_transport(True), timeout=30) as client:
                    return await client.post(base + "/async", json={})

        async def cut_later(cut):
            task = asyncio.ensure_future(async_post(cut))
            until = time.monotonic() + 30
            while not holding.is_set() and time.monotonic() < until:
                await asyncio.sleep(0.01)
            assert holding.is_set() and len(cut._sockets) == 1
            cut.cut()
            with pytest.raises(httpx.TransportError):
                await asyncio.wait_for(task, 10)

        holding.clear()
        asyncio.run(cut_later(net_transport.SendCut()))
        _until(lambda: any(path == "/async" for path, _ in seen))
        assert [gone for path, gone in seen if path == "/async"][0] is not None
    finally:
        server.shutdown()
    with _deaf_server() as (deaf, held):
        _cut_where_the_server_ignores_it(deaf, held, cut_path)


def test_the_cut_reaches_a_send_over_tls(monkeypatch, tmp_path, cut_path):
    """An own server on HTTPS: TLS moves the connection's descriptor into a new socket object, so the socket recorded
    where the connection opened shuts nothing; the one the TLS stream reads is recorded too (``net_transport.
    _RecordedStream``), and a request blocked on its answer is cut at once, the server seeing its client leave. Sync and
    async alike, on a throwaway certificate the client trusts for this test only; against a server that never notices
    its client leave too (``_cut_where_the_server_ignores_it``), as this platform cuts and as Windows does."""
    import http.server
    import socket as _socket
    import ssl

    import httpx

    from ouroboros import net_transport
    from tests._throwaway_ca import throwaway_ca

    ca_pem, cert_pem, key_pem = throwaway_ca(tmp_path)
    monkeypatch.setattr(net_transport, "verify_kwargs", lambda: {"verify": ssl.create_default_context(cafile=str(ca_pem))})
    holding, seen = threading.Event(), []

    class Holding(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length") or 0))
            holding.set()
            started, gone = time.monotonic(), None
            self.connection.settimeout(0.05)
            while gone is None and time.monotonic() - started < 10:
                try:
                    if self.connection.recv(1) == b"":
                        gone = time.monotonic() - started
                except _socket.timeout:
                    continue
                except OSError:  # an SSL read of a connection its client shut
                    gone = time.monotonic() - started
            seen.append(gone)

        def log_message(self, *args):
            pass

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(str(cert_pem), str(key_pem))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Holding)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"https://127.0.0.1:{server.server_address[1]}/hold"
    try:
        def post(cut, outcome):
            with net_transport.send_cut_scope(cut):
                try:
                    with httpx.Client(transport=net_transport.cuttable_transport(), timeout=30) as client:
                        outcome.append(client.post(url, json={}))
                except httpx.TransportError as error:
                    outcome.append(error)

        cut, outcome = net_transport.SendCut(), []
        thread = threading.Thread(target=post, args=(cut, outcome))
        thread.start()
        assert holding.wait(10)
        cut.cut()
        thread.join(10)
        assert outcome and isinstance(outcome[0], httpx.TransportError) and cut.severed
        _until(lambda: seen, timeout=10)
        assert seen[0] is not None

        async def cut_later(cut):
            async def post_async():
                with net_transport.send_cut_scope(cut):
                    async with httpx.AsyncClient(transport=net_transport.cuttable_transport(True), timeout=30) as client:
                        return await client.post(url, json={})

            task = asyncio.ensure_future(post_async())
            while not holding.is_set():
                await asyncio.sleep(0.01)
            cut.cut()
            with pytest.raises(httpx.TransportError):
                await asyncio.wait_for(task, 10)

        holding.clear()
        asyncio.run(cut_later(net_transport.SendCut()))
        _until(lambda: len(seen) == 2, timeout=10)
        assert seen[1] is not None
    finally:
        server.shutdown()
        server.server_close()
    with _deaf_server(context) as (deaf, held):
        _cut_where_the_server_ignores_it(deaf, held, cut_path)


def test_a_reply_that_arrived_stays_and_only_an_exception_becomes_the_yield(monkeypatch, isolated_queue, cut_path):
    """A send whose reply came back while its connection was shut returns that reply, never a yield; a cut send
    ending with a cancellation or an exit (no ``Exception``) keeps it: those have their own paths."""
    from ouroboros.transport_custody import YieldedToOwnerTurn

    assert _cut_background(monkeypatch, lambda _error: "late answer", cut_path)["background"] == "late answer"
    for ending in (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
        def end(_error, ending=ending):
            raise ending()

        outcome = _cut_background(monkeypatch, end, cut_path)["background"]
        assert type(outcome) is ending and not isinstance(outcome, YieldedToOwnerTurn)


def test_a_stream_cut_after_its_first_token_yields_a_known_end(monkeypatch, isolated_queue, cut_path):
    """Main and consciousness stream from the person's own server too: a stream cut after its first token raises the
    stream's own unknown-outcome error. The yield carries none of it (no cause), so the chain reads no unknown
    outcome and a settled capture's end is known: the request may go again and its record is settled."""
    from types import SimpleNamespace

    from ouroboros.llm_stream import IncompleteProviderStream
    from ouroboros.transport_custody import (
        YieldedToOwnerTurn, attempt_end_known, outcome_unknown_on_chain, stream_incomplete_on_chain)

    def cut_stream(_error):
        error = IncompleteProviderStream("the stream ended after its first token")
        error.stream_receipt = {"model_output_received": True}
        raise error

    yielded = _cut_background(monkeypatch, cut_stream, cut_path)["background"]
    assert isinstance(yielded, YieldedToOwnerTurn) and yielded.cut_error == "IncompleteProviderStream"
    assert yielded.__cause__ is None and not stream_incomplete_on_chain(yielded)
    assert outcome_unknown_on_chain(yielded) is False
    assert attempt_end_known(SimpleNamespace(state="settled", provider_status_code=None), yielded) is True
    raised = IncompleteProviderStream("the same error as a cause")
    raised.stream_receipt = {"model_output_received": True}
    chained = YieldedToOwnerTurn("chained")
    chained.__cause__ = raised  # why ``from None``: as a cause it would read as an unknown outcome
    assert outcome_unknown_on_chain(chained) is True


def test_one_strict_send_is_never_cut_and_a_send_no_cut_reached_keeps_its_error(monkeypatch, isolated_queue):
    """Under one strict send (``single_physical_send``: Resume, a timeout repeat) no cut is armed, so nothing makes
    its send go twice. A send whose client recorded no connection (a client built without ``cuttable_transport``)
    is not reached by a cut, and its own error stays its own."""
    from ouroboros import llm_attempt, net_transport
    from ouroboros.transport_custody import single_physical_send

    monkeypatch.setattr(llm_attempt, "require_physical_dispatch_window", lambda: None)
    seen = {}

    def send():
        seen["cut"] = net_transport._SEND_CUT.get()
        return "answer"

    with single_physical_send(lambda reservation: None):
        assert mc.limit_physical_send(ENGINE, send)() == "answer"
    assert seen["cut"] is None
    cut = net_transport.SendCut()
    cut.cut()
    assert not cut.severed and mc._yielded(cut, ConnectionError("its own")).__class__ is ConnectionError
    near, far = __import__("socket").socketpair()
    try:
        cut.record(near)  # a connection opened after the cut is shut at once: the send's error is the cut's
        error = ConnectionError("cut")
        error._physical_timing = {"attempt_id": "a1", "duration_ms": 1234}  # its dispatch's own time, for the record
        yielded = mc._yielded(cut, error, time.monotonic() - 60)  # the sender's own time wins over its send's start
        assert cut.severed and type(yielded).__name__ == "YieldedToOwnerTurn"
        assert yielded._physical_timing is error._physical_timing and yielded.cut_error == "ConnectionError"
    finally:
        near.close()
        far.close()


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_a_yield_carries_the_time_since_its_send_began(monkeypatch, isolated_queue, asynchronous):
    """A cut send whose sender measures no time of its own (the built-in model's, native Ollama's) carries on its yield
    the time since its send began: ``limit_physical_send`` stamps the start, ``_yielded`` gives it to
    ``_usage_response.stamp_physical_timing``. On one clock both read, a send cut 250 ms after it began records 250. The
    real-path tests accept 0, which Windows' 15.6 ms clock can measure; a stamp that always wrote 0, or one that ignored
    the start, would pass them (Astra, hf-fu2), never this."""
    from ouroboros import _usage_response, llm_attempt, net_transport
    from ouroboros.transport_custody import YieldedToOwnerTurn

    class Clock:  # the monotonic clock of the start stamp and of the yield's timing, moved by hand; the rest is ``time``
        now = 500.0

        def monotonic(self):
            return self.now

        def __getattr__(self, name):
            return getattr(time, name)

    clock = Clock()
    for module in (mc, _usage_response):
        monkeypatch.setattr(module, "time", clock)
    monkeypatch.setattr(llm_attempt, "require_physical_dispatch_window", lambda: None)
    near, far = socket.socketpair()

    def send():  # a background send to the built-in model whose cut shuts its connection 250 ms after it began
        cut = net_transport._SEND_CUT.get()
        cut.record(near)
        clock.now += 0.25
        cut.cut()
        raise ConnectionError("the connection its cut shut")

    async def send_async():
        send()

    try:
        sender = mc.limit_physical_send(ENGINE, send_async if asynchronous else send)
        with pytest.raises(YieldedToOwnerTurn) as raised:
            asyncio.run(sender()) if asynchronous else sender()
    finally:
        near.close()
        far.close()
    timing = getattr(raised.value, "_physical_timing", None)
    assert timing is not None and timing["duration_ms"] == 250, timing


def test_a_cut_after_the_connection_closed_severs_nothing_and_an_answer_stays_its_own():
    """Review r6 (Б2): ``SendCut.severed`` says the cut shut a live connection of this send. One its client already
    closed (a refusal or an answer read whole) is no cut, recorded before the cut or after it, and the send's error
    stays its own. Whatever the cut reached, an answer the server gave (a status it sent back, a stream's error frame,
    complete wire judged unusable) is never rewritten as the yield; a broken connection is."""
    import socket

    import httpx
    import openai

    from ouroboros import net_transport
    from ouroboros.llm_stream import ProviderStreamError, RejectedProviderStream
    from ouroboros.transport_custody import YieldedToOwnerTurn

    request = httpx.Request("POST", "http://127.0.0.1:11434/api/chat")
    refusal = httpx.HTTPStatusError("400", request=request, response=httpx.Response(400, request=request))
    closed = net_transport.SendCut()
    for when in ("before", "after"):
        near, far = socket.socketpair()
        near.close()
        far.close()
        if when == "after":
            closed.cut()
        closed.record(near)
    closed.cut()
    assert not closed.severed and mc._yielded(closed, refusal) is refusal
    live, (near, far) = net_transport.SendCut(), socket.socketpair()
    try:
        live.record(near)
        live.cut()
        assert live.severed
        answers = (refusal, openai.BadRequestError("400", response=httpx.Response(400, request=request), body=None),
                   ProviderStreamError({"error": {"code": 400, "message": "too long"}}),
                   ProviderStreamError({"error": {"message": "overloaded"}}), RejectedProviderStream("no usable body"))
        assert [mc._yielded(live, answer) is answer for answer in answers] == [True] * len(answers)
        assert isinstance(mc._yielded(live, httpx.ReadError("shut", request=request)), YieldedToOwnerTurn)
    finally:
        near.close()
        far.close()


def test_a_windows_read_returns_what_arrives_and_only_a_slice_after_the_cut_ends_it(monkeypatch):
    """``net_transport._RecordedStream.read`` as Windows reads (``_WINDOWS_CUT``), in slices: what arrives returns as
    it is, after the cut too; slices that timed out before the cut never end the read, one after it ends it as the
    cut's ``ReadError``, and the caller's own timeout as ``ReadTimeout``; a read that does not wait, and every read
    elsewhere, is the stream's own. The async wrapper reads with its stream's own ``read`` (a sliced sync one would
    hand back a coroutine with one slice for its timeout)."""
    import httpcore

    from ouroboros import net_transport

    class Inner:
        def __init__(self, timeouts):
            self.timeouts, self.calls = timeouts, []

        def read(self, max_bytes, timeout=None):
            self.calls.append(timeout)
            if len(self.calls) > self.timeouts:
                return b"answer"
            time.sleep(timeout)
            raise httpcore.ReadTimeout("timed out")

    def read(inner, cut, timeout=30):
        return net_transport._RecordedStream(inner, cut).read(10, timeout=timeout)

    severed, (near, far) = net_transport.SendCut(), socket.socketpair()
    try:
        severed.record(near)
        severed.cut()
        assert severed.severed
        monkeypatch.setattr(net_transport, "_WINDOWS_CUT", True)
        waiting = Inner(3)
        assert read(waiting, net_transport.SendCut()) == b"answer" and len(waiting.calls) == 4
        assert max(waiting.calls) <= net_transport._READ_SLICE_SEC
        assert read(Inner(0), severed) == b"answer"
        with pytest.raises(httpcore.ReadError, match="connection cut"):
            read(Inner(10**6), severed)
        with pytest.raises(httpcore.ReadTimeout):
            read(Inner(10**6), net_transport.SendCut(), timeout=0.12)
        for timeout, windows in ((0, True), (30, False)):
            monkeypatch.setattr(net_transport, "_WINDOWS_CUT", windows)
            whole = Inner(0)
            assert read(whole, severed, timeout) == b"answer" and whole.calls == [timeout]
    finally:
        near.close()
        far.close()
    inner = Inner(0)
    assert net_transport._RecordedAsyncStream(inner, severed).read == inner.read


def test_a_cut_keeps_a_tls_record_that_arrived_readable(tmp_path, monkeypatch):
    """``net_transport._shut`` shuts an ``ssl.SSLSocket`` through ``socket.socket``: the shutdown ``SSLSocket`` adds
    drops its SSL object, after which its read takes the raw socket and returns TLS records as plain bytes. Shut as on
    Windows (its FIN only, ``SHUT_WR``, so what arrived stays in the socket), a reply that arrived before the cut still
    reads as the reply."""
    import select
    import ssl

    from ouroboros import net_transport
    from tests._throwaway_ca import throwaway_ca

    ca_pem, cert_pem, key_pem = throwaway_ca(tmp_path)
    serving = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    serving.load_cert_chain(str(cert_pem), str(key_pem))
    monkeypatch.setattr(net_transport, "_SHUT_HOW", socket.SHUT_WR)
    with socket.create_server(("127.0.0.1", 0)) as listener:
        accepted = []
        server = threading.Thread(target=lambda: accepted.append(
            serving.wrap_socket(listener.accept()[0], server_side=True)), name="tls-accept")
        server.start()
        client = ssl.create_default_context(cafile=str(ca_pem)).wrap_socket(
            socket.create_connection(listener.getsockname(), timeout=30), server_hostname="127.0.0.1")
        server.join(30)
        try:
            accepted[0].sendall(b"reply")
            assert select.select([client], [], [], 30)[0]
            cut = net_transport.SendCut()
            cut.record(client)
            cut.cut()
            assert cut.severed and client.recv(5) == b"reply"
        finally:
            client.close()
            for sock in accepted:
                sock.close()


def test_an_async_background_send_yields_and_an_outside_cancellation_stays_one(monkeypatch, isolated_queue, cut_path):
    """``dispatch_async``: the same cut, made from the holder's watch thread, wakes the event-loop read of a request a
    loopback server holds without ever noticing its client leave (``_deaf_server``), and the send raises the yield with
    no task left behind; a task cancelled from outside while it holds the slot ends cancelled, never as a yield."""
    import httpx

    from ouroboros import llm_attempt, net_transport
    from ouroboros.transport_custody import YieldedToOwnerTurn

    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "1")
    monkeypatch.setattr(llm_attempt, "require_physical_dispatch_window", lambda: None)
    monkeypatch.setattr(mc, "_owner_awaits", lambda: threading.current_thread().name.startswith("owner"))
    results = {}
    with _deaf_server() as (base, held):
        async def blocked_send():
            async with httpx.AsyncClient(transport=net_transport.cuttable_transport(True), timeout=30) as client:
                try:
                    return await client.post(base + "/background", json={})
                except httpx.TransportError as error:  # the read the cut woke
                    results["woken"] = error
                    raise

        async def background_send():
            try:
                return await mc.limit_physical_send(ENGINE, blocked_send)()
            finally:
                await _no_task_left()

        def background():
            try:
                results["background"] = asyncio.run(background_send())
            except BaseException as error:
                results["background"] = error

        threads = [threading.Thread(target=background, name="background")]
        threads[0].start()
        try:
            assert held.get(timeout=30) == "/background"
            threads.append(threading.Thread(
                target=lambda: results.setdefault("owner", mc.limit_physical_send(ENGINE, lambda: "answer")()),
                name="owner"))
            threads[1].start()
        finally:
            for thread in threads:
                thread.join(60)
        assert results["owner"] == "answer" and isinstance(results["background"], YieldedToOwnerTurn), results
        assert _the_cut_woke(results["woken"], cut_path), results

        async def cancelled():
            task = asyncio.ensure_future(mc.limit_physical_send(ENGINE, blocked_send)())
            assert await _held(held) == "/background"
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(cancelled())
    assert not _records(isolated_queue, "slot") + _records(isolated_queue, "ticket")


def test_after_the_cap_is_lowered_every_background_holder_the_owners_call_needs_yields(monkeypatch, isolated_queue):
    """Two background calls hold two slots, the owner lowers the limit to one, and a call of a turn the owner awaits
    arrives: it needs both slots given up (``live slots + waiting awaited calls - cap``), so both yield at once."""
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "2")
    monkeypatch.setattr(mc, "_owner_awaits", lambda: threading.current_thread().name.startswith("owner"))
    cuts, entered, release, errors = [_FakeCut(), _FakeCut()], queue.Queue(), threading.Event(), []
    threads = []
    for index, cut in enumerate(cuts):
        threads.append(threading.Thread(target=_hold, args=(f"background-{index}", cut, entered, release, errors),
                                        name=f"background-{index}"))
        threads[-1].start()
        assert entered.get(timeout=30) == f"background-{index}"
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "1")
    threads.append(threading.Thread(target=_hold, args=("owner", None, entered, release, errors), name="owner"))
    threads[-1].start()
    assert all(cut.done.wait(10) for cut in cuts)
    release.set()
    assert entered.get(timeout=30) == "owner"
    for thread in threads:
        thread.join(30)
    assert not errors


def test_an_awaited_ticket_whose_process_ended_cuts_no_one(monkeypatch, isolated_queue):
    """The ticket of an owner's call whose process died (a crashed worker) is no waiting call: the background holder
    keeps its slot, and the next admission sweeps the file."""
    import subprocess
    import sys

    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "1")
    cut, entered, release, errors = _FakeCut(), queue.Queue(), threading.Event(), []
    holder = threading.Thread(target=_hold, args=("background", cut, entered, release, errors), name="background")
    holder.start()
    assert entered.get(timeout=30) == "background"
    ended = subprocess.Popen([sys.executable, "-c", "pass"])
    ended.wait(30)
    directory = _records(isolated_queue, "slot")[0].parent
    (directory / f"{1:020d}-{ended.pid}-{'0' * 32}.ticket").touch()
    assert not cut.done.wait(0.5)
    release.set()
    holder.join(30)
    assert not errors


def _awaited_worker(root, entered, release):
    from ouroboros import config
    config.SETTINGS_PATH = root / "settings.json"
    os.environ["OUROBOROS_DATA_DIR"] = str(root)
    os.environ["OUROBOROS_MODEL_MAX_CONCURRENCY"] = ""
    mc._owner_awaits = lambda: True  # a call of a turn the owner awaits, in its own process
    with mc.model_call_slot("local-model", True, route=ENGINE):
        entered.put("owner")
        assert release.wait(60), "parent did not release owned child"


def test_a_call_the_owner_awaits_in_another_process_takes_the_slot_from_a_background_holder(isolated_queue,
                                                                                            monkeypatch, processes):
    """No number chosen: the built-in model computes one request at a time. A background call of this process holds
    its slot; a call of a turn the owner awaits from another process waits in the same queue (the server's address
    names it), the holder is cut, and the owner's call takes the slot once the holder lets go."""
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "")
    ctx, _start = processes
    cut, entered, release, errors = _FakeCut(), queue.Queue(), threading.Event(), []
    holder = threading.Thread(target=_hold, args=("background", cut, entered, release, errors), name="background")
    holder.start()
    assert entered.get(timeout=30) == "background"
    child_entered, child_release = ctx.Queue(), ctx.Event()
    child = ctx.Process(target=_awaited_worker, args=(isolated_queue, child_entered, child_release))
    child.start()
    try:
        assert cut.done.wait(30), "the background holder was not cut"
        with pytest.raises(queue.Empty):
            child_entered.get(timeout=0.3)  # it waits until the holder lets go
        release.set()
        holder.join(30)
        assert child_entered.get(timeout=30) == "owner"
    finally:
        child_release.set()
        child.join(30)
        if child.is_alive():
            child.kill()
            child.join(5)
    assert not errors and child.exitcode == 0


def _before(model, route):
    """Legacy queue name for targets that do not carry a resolved wire model."""
    import hashlib
    import json

    endpoint = str(route.get("base_url") or "").strip().rstrip("/")
    account = {key: str(route.get(key) or "") for key in ("api_key", "user", "password", "credential_profile_id")}
    identity = [str(route.get("provider") or "unknown"), str(route.get("source") or ""), endpoint, account, model]
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def test_a_local_engines_queue_is_its_servers_and_every_other_route_keeps_its_own():
    """A local engine's queue is named by its server alone: ``/v1`` and the native path, its loopback names, its
    models and credentials are one queue; another port is another. The built-in model's send and count meet there.
    The other fixtures have no resolved wire model; those keep their legacy name byte for byte."""
    def engine(base, model="qwen", key="k"):
        return mc._route_digest(model, False, {"provider": "openai-compatible", "base_url": base, "api_key": key}, True)

    one = engine("http://127.0.0.1:11434/v1")
    assert engine("http://Server.lan:80/v1?tenant=a") == engine("http://server.lan/v1/?tenant=a")
    assert engine("http://server.lan/v1?tenant=a") != engine("http://server.lan/v1?tenant=a/")
    assert one == engine("http://localhost:11434") == engine("http://[::1]:11434/v1/", model="other", key="other")
    assert one != engine("http://127.0.0.1:11435/v1") and one != engine("http://192.168.1.30:11434/v1")
    assert mc._route_digest("local-model", True, mc.built_in_route(8766)) == engine("http://localhost:8766/v1")
    assert mc._route_digest("local-model", True, None) == mc._route_digest("x", True, mc.built_in_route())
    for route in (ROUTE, {"provider": "openai-compatible", "base_url": "http://10.0.0.5:4000/v1", "api_key": "k"},
                  {"provider": "openrouter", "base_url": "https://openrouter.ai/api/v1", "api_key": "k"},
                  {"provider": "claudexor", "base_url": "", "credential_profile_id": "p"}):
        assert mc._route_digest("m", False, route) == _before("m", route)


def _stated_route(tmp_path, base, model="qwen", **more):
    route = {"provider": "openai-compatible", "base_url": base, "api_key": "k", "resolved_model": model,
             "usage_model": f"openai-compatible::{model}",
             "capability_route": {"provider": "openai-compatible", "model": f"openai-compatible::{model}",
                                  "base_url": base, "dispatch_base_url": base}}
    return {**route, **more}


def test_a_local_engine_is_one_that_stated_itself_and_native_ollama_by_its_own_record(monkeypatch, tmp_path):
    """``model_concurrency.stated_local_engine``, read from records alone: the built-in model; a private compatible server
    by its own window or by the program its last check named; native Ollama by its record of the model alone, so an
    unloaded model (no window) is one and a cloud model (with a window) is none. A gateway that stated nothing, a
    public API and an unreadable record are none."""
    from ouroboros import capability_evidence as ce, llm_ollama_guard
    from ouroboros.llm_ollama_policy import native_target_key
    from ouroboros.model_concurrency import stated_local_engine
    from tests._window_history import store_server_window

    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    assert stated_local_engine({"provider": "local"}) and not stated_local_engine(None)
    assert not stated_local_engine({"provider": "openai", "base_url": "https://api.openai.com/v1", "api_key": "k"})
    gateway = _stated_route(tmp_path, "http://192.168.1.30:4000/v1")
    assert not stated_local_engine(gateway)
    windowed = _stated_route(tmp_path, "http://192.168.1.31:8080/v1")
    store_server_window(tmp_path, windowed)
    assert stated_local_engine(windowed) and not stated_local_engine(gateway)
    named = _stated_route(tmp_path, "http://127.0.0.1:1234/v1", connection="studio")
    llm_ollama_guard.note_check(named, "LM Studio")  # its last check before a send named it: a first cold call
    assert stated_local_engine(named)
    llm_ollama_guard.note_check(named, llm_ollama_guard.UNIDENTIFIED)
    assert not stated_local_engine(named)
    unloaded = _stated_route(tmp_path, "http://127.0.0.1:11434", model="qwen3.5:9b")
    ce._store_evidence(tmp_path, "native_protocols", native_target_key(unloaded),
                       {"protocol": "ollama", "version": "0.40.16", "local_model": True})
    assert stated_local_engine(unloaded)  # no window: the model is not loaded now
    cloud = _stated_route(tmp_path, "http://127.0.0.1:11434", model="gpt-oss:120b-cloud")
    ce._store_evidence(tmp_path, "native_protocols", native_target_key(cloud),
                       {"protocol": "ollama", "version": "0.40.16", "local_model": False})
    store_server_window(tmp_path, cloud)
    assert not stated_local_engine(cloud)  # a window stated for a cloud model makes it no local engine
    older = _stated_route(tmp_path, "http://127.0.0.1:11434", model="llama3:8b")
    ce._store_evidence(tmp_path, "native_protocols", native_target_key(older), {"protocol": "ollama", "version": "0.40.16"})
    store_server_window(tmp_path, older)
    assert not stated_local_engine(older)  # a record kept before the fact: none until /api/show is read again
    assert stated_local_engine({**older, "ollama_record": {"protocol": "ollama", "local_model": True}})  # the send's own
    monkeypatch.setattr(ce, "_read", lambda root: (_ for _ in ()).throw(OSError("unreadable")))
    assert not stated_local_engine(unloaded)


def test_an_unloaded_native_ollama_model_queues_and_yields_and_a_cloud_one_does_not(monkeypatch, isolated_queue):
    """No number chosen. Native Ollama whose record says its model runs here, unloaded or not: one request at a time,
    and a background call yields to the owner's. A cloud model on the same server: no queue, nothing to yield."""
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "")
    monkeypatch.setattr(mc, "_owner_awaits", lambda: threading.current_thread().name.startswith("owner"))
    local = {"provider": "openai-compatible", "base_url": "http://127.0.0.1:11434", "api_key": "k",
             "resolved_model": "qwen3.5:9b", "ollama_record": {"protocol": "ollama", "local_model": True}}
    cloud = {**local, "resolved_model": "gpt-oss:120b-cloud", "ollama_record": {"protocol": "ollama", "local_model": False}}
    cut, entered, release, errors = _FakeCut(), queue.Queue(), threading.Event(), []
    holder = threading.Thread(target=_hold, args=("background", cut, entered, release, errors, local), name="background")
    holder.start()
    assert entered.get(timeout=30) == "background" and len(_records(isolated_queue, "slot")) == 1
    owner = threading.Thread(target=_hold, args=("owner", None, entered, release, errors, local), name="owner-1")
    owner.start()
    assert cut.done.wait(10), "the background holder was not cut"
    release.set()
    assert entered.get(timeout=30) == "owner"
    for thread in (holder, owner):
        thread.join(30)
    assert not errors
    other = _FakeCut()
    with mc.model_call_slot("gpt-oss", route=cloud, cut=other) as admission:
        assert admission == (False, None) and not _records(isolated_queue, "slot")  # outside any queue: as before
    assert not other.done.is_set()


def test_local_and_ordinary_api_defaults_unless_chosen(monkeypatch, isolated_queue):
    """Not chosen: one request at a time on a local engine, no limit on an ordinary API; the owner's number holds
    everywhere, 0 or less turning the queue (and with it every yield) off on the built-in model too."""
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "")
    assert (mc._cap(True), mc._cap(False), mc.enabled(True), mc.enabled(False)) == (1, 0, True, False)
    with mc.model_call_slot("model", route=ENGINE):
        assert len(_records(isolated_queue, "slot")) == 1
    with mc.model_call_slot("model", route=ROUTE):
        assert not _records(isolated_queue, "slot")
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "0")
    assert (mc._cap(True), mc._cap(False)) == (0, 0)
    with mc.model_call_slot("model", route=ENGINE) as admission:
        assert admission == (False, None) and not _records(isolated_queue, "slot")
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "2")
    assert (mc._cap(True), mc._cap(False)) == (2, 2)


def _two_sends(route, root):
    """Two background sends on ``route``, the first holding its send until the second has either answered or waits in
    line behind it. Returns whether the second was held there and the cut each send was bound to."""
    from ouroboros import net_transport

    holding, release, cuts = threading.Event(), threading.Event(), {}

    def send(name):
        def body():
            cuts[name] = net_transport._SEND_CUT.get()
            if name == "first":
                holding.set()
                release.wait(30)
            return name
        return body

    first = threading.Thread(target=mc.limit_physical_send(route, send("first")), name="background-first")
    first.start()
    second = None
    try:
        assert holding.wait(30)
        second = threading.Thread(target=mc.limit_physical_send(route, send("second")), name="background-second")
        second.start()
        _until(lambda: not second.is_alive() or _records(root, "ticket"))
        return second.is_alive(), cuts
    finally:
        release.set()
        for thread in (first, second):
            if thread is not None:
                thread.join(30)


@pytest.mark.parametrize("base_url, proxy_for, forked, engine", [
    ("http://192.168.1.50:8080/v1", "HTTP_PROXY", False, False),
    ("http://192.168.1.50:8080/v1", "HTTPS_PROXY", False, True),
    ("http://192.168.1.50:8080/v1", "", False, True),
    ("http://127.0.0.1:8080/v1", "HTTP_PROXY", False, True),
    ("http://192.168.1.50:8080/v1", "HTTP_PROXY", True, True),
], ids=["lan-proxied", "proxy-of-another-scheme", "no-proxy", "loopback-proxied", "forked-child"])
def test_a_stated_engine_queues_and_is_cut_only_where_this_process_reaches_it_directly(
        monkeypatch, isolated_queue, base_url, proxy_for, forked, engine):
    """Fable Н1: an own server that stated itself a local engine but that this process reaches only through a
    configured proxy gets the plain client, whose sends record no connection and cannot be cut; there a blank limit
    keeps no queue, as before the queue (a second send is not held, no cut is bound), and a chosen number queues it
    per model, uncut, as before. Reached directly (no proxy for its address, a loopback address, or a process that may
    not look a proxy up) it is queued and cut. The queue and every client choice read one fact
    (``net_transport.reaches_directly``); the built-in model stays an engine."""
    from ouroboros import llm_attempt, llm_ollama, net_transport, utils

    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "")
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    if proxy_for:
        monkeypatch.setenv(proxy_for, "http://proxy.invalid:3128")
    else:
        monkeypatch.setattr(net_transport, "env_proxies_configured", lambda: False)  # nor a system proxy of the host
    monkeypatch.setattr(utils, "transport_no_proxy", lambda: forked)
    monkeypatch.setattr(llm_attempt, "require_physical_dispatch_window", lambda: None)
    route = {"provider": "openai-compatible", "base_url": base_url, "api_key": "k",
             "usage_model": "openai-compatible::m",
             "ollama_record": {"protocol": "ollama", "local_model": True}}  # stated itself a local engine

    def recording(transport):
        return isinstance(getattr(getattr(transport, "_pool", None), "_network_backend", None),
                          net_transport._RecordingBackend)

    assert mc.stated_local_engine(route) and mc._local_engine(False, route) is engine
    assert mc._local_engine(False, {"provider": "local"}) and mc._local_engine(True, None)
    assert recording(llm_ollama._client_options(route, 2.0).get("transport")) is engine
    clients = [net_transport.make_no_proxy_client(route, 2.0)[1]]
    if not forked:  # a forked child sends by a client of one call only
        clients.append(net_transport.sdk_http_client(route))
    assert [recording(getattr(client, "_transport", None)) for client in clients] == [engine] * len(clients)
    held, cuts = _two_sends(route, isolated_queue)
    assert held is engine and all(isinstance(cut, net_transport.SendCut) is engine for cut in cuts.values()), cuts
    if not engine:
        monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "1")
        held, cuts = _two_sends(route, isolated_queue)
        assert held and all(cut is None for cut in cuts.values()), cuts


def test_a_yield_keeps_the_work_on_its_route():
    """``capacity_refusal`` reads a yielded attempt as the install's own queue: no failure of the model, so no
    fallback (``loop_transport.fallback_chain_allowed``). The code it reads is the one ``loop_llm_call`` stamps from the
    real classifier, which reads the yield's own ``code`` (review r6)."""
    from ouroboros.loop_llm_call import classify_llm_exception
    from ouroboros.transport_custody import YieldedToOwnerTurn

    stamped = classify_llm_exception(YieldedToOwnerTurn("gave way", cut_error="ReadError")).provider_code
    assert stamped == YieldedToOwnerTurn.code and mc.capacity_refusal({"_last_llm_provider_code": stamped})
    assert mc.capacity_refusal({"_last_llm_provider_code": YieldedToOwnerTurn.code})
    assert mc.capacity_refusal({"_last_llm_provider_code": mc.ModelSlotUnavailable.code})
    assert not mc.capacity_refusal({"_last_llm_provider_code": "rate_limited"})

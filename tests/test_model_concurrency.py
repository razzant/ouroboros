"""Shared capacity, live-ticket fairness and physical sender ownership; no providers."""
from __future__ import annotations

import asyncio
import multiprocessing
import os
import queue
import threading
import time

import pytest

from ouroboros import model_concurrency as mc

# Spawned processes race real file locks: run them outside xdist so host load cannot
# starve a child past its bounded wait.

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


def _worker(root, cap, name, entered, release, cancel=None, counts=None):
    from ouroboros import config
    config.SETTINGS_PATH = root / "settings.json"
    os.environ["OUROBOROS_DATA_DIR"] = str(root)
    os.environ["OUROBOROS_MODEL_MAX_CONCURRENCY"] = str(cap)
    try:
        with mc.model_call_slot("model", route=ROUTE, cancel_event=cancel):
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
    children = [start(isolated_queue, 3, i, entered, release, None, counts) for i in range(6)]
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


def test_fifo_across_processes_and_dead_waiter(isolated_queue, processes):
    ctx, start = processes
    entered = ctx.Queue()
    releases = [ctx.Event() for _ in range(5)]
    holder = start(isolated_queue, 1, 0, entered, releases[0])
    assert entered.get(timeout=30) == (0, "entered")
    waiting = []
    for index in range(1, 5):
        waiting.append(start(isolated_queue, 1, index, entered, releases[index]))
        _until(lambda: len(_records(isolated_queue, "ticket")) == index)
    waiting[1].kill()
    waiting[1].join(5)
    releases[0].set()
    for index in [1, 3, 4]:
        assert entered.get(timeout=30) == (index, "entered")
        releases[index].set()
    holder.join(5)
    for child in (waiting[0], waiting[2], waiting[3]):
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
        assert text.startswith("Local model slot wait expired before dispatch: model model; no slot was acquired within "), text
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
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "1")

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
        async with mc.model_call_slot_async("model", route=ROUTE):
            assert len(_records(isolated_queue, "slot")) == 1
    asyncio.run(run())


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


def test_queue_lock_failure_refuses_but_recovery_runs(monkeypatch, isolated_queue):
    acquire = mc.platform_layer.acquire_exclusive_file_lock
    monkeypatch.setattr(mc.platform_layer, "acquire_exclusive_file_lock", lambda *a, **k: None)
    with pytest.raises(mc.ModelSlotUnavailable):
        with mc.model_call_slot("model", route=ROUTE):
            pytest.fail("unlocked queue sent")
    monkeypatch.setattr(mc.platform_layer, "acquire_exclusive_file_lock", acquire)
    with mc.model_call_slot("model", route=ROUTE):
        assert len(_records(isolated_queue, "slot")) == 1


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
def test_a_limit_nobody_chose_leaves_api_routes_free_and_the_builtin_server_one(monkeypatch, isolated_queue, document,
                                                                             api, local):
    """With no number of the owner's, a route to a provider's API has no limit of the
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


def test_unset_local_limit_keeps_the_second_request_outside_the_server(monkeypatch, isolated_queue):
    from ouroboros.utils import atomic_write_json

    monkeypatch.delenv(KEY)
    atomic_write_json(isolated_queue / "settings.json", {})
    with mc.model_call_slot("model", use_local=True, route=LOCAL_ROUTE):
        with pytest.raises(mc.ModelSlotTimeout):
            with mc.model_call_slot("model", use_local=True, route=LOCAL_ROUTE, deadline_ts=time.time() + 0.3):
                pytest.fail("second request reached the server while the first held its slot")


@pytest.mark.parametrize("asynchronous", [False, True])
def test_the_real_sender_queues_a_local_model_and_no_api_route_while_no_limit_is_chosen(monkeypatch, isolated_queue,
                                                                                        asynchronous):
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
    ({KEY: 2, "_model_cap_format": 1}, BUILTIN, 0),                    # an owner's number keeps the count outside the queue
    ({KEY: 1, "_model_cap_format": 1}, BUILTIN, 0),
    ({KEY: 0, "_model_cap_format": 1}, BUILTIN, 0),                    # zero or less: no queue at all
    ({KEY: -1, "_model_cap_format": 1}, BUILTIN, 0),
    ({}, {"provider": "openai-compatible", "base_url": "http://127.0.0.1:11434/v1", "usage_model": "served"}, 0),  # Ollama
    ({}, {"provider": "openrouter", "base_url": "https://provider.invalid/v1", "usage_model": "model"}, 0),       # cloud API
    ({}, {"provider": "claudexor", "source": "managed", "usage_model": "model"}, 0),                              # the engine's
], ids=["blank", "blank-marked", "shipped-3", "number-2", "number-1", "zero", "negative", "external-ollama", "cloud-api",
        "managed-engine"])
def test_only_a_blank_limit_queues_the_built_in_servers_count(monkeypatch, isolated_queue, no_controls, document, route,
                                                              held):
    """The count (``/extras/measure_chat``) waits on the server's inference lock like a generation. With no number of
    the owner's it takes the one slot the server computes with, in its waiting and its once-only form alike; an
    owner's number (zero or less included) and every other route keep it outside the queue, and no slot or ticket
    outlives it."""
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


def test_a_send_that_waited_rereads_then_is_admitted_again_and_a_refusal_sends_nothing(monkeypatch, isolated_queue,
                                                                                       no_controls):
    """After a wait that actually waited, an adapter's own re-read (Ollama's ``after_wait``) keeps its place and its
    caller's queue-wait admission of the prepared request follows it; a refusal sends nothing. A free slot runs
    neither."""
    from ouroboros.physical_attempt_context import LinkedRowsWithheld, with_queue_wait_admission

    monkeypatch.setenv(KEY, "1")
    order, sends = [], []

    def admission():
        order.append("admission")
        raise LinkedRowsWithheld("withheld")

    send = mc.limit_physical_send(ROUTE, lambda: sends.append(True), after_wait=lambda: order.append("reread"))

    def admitted_send():
        with with_queue_wait_admission(admission):
            return send()

    _value, error = _behind_a_holder(isolated_queue, ROUTE, False, admitted_send)
    assert isinstance(error, LinkedRowsWithheld) and order == ["reread", "admission"] and sends == []
    admitted_send()
    assert order == ["reread", "admission"] and sends == [True]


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

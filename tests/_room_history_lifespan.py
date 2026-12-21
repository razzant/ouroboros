"""Custody of room-history generations created by a test's real server lifespan."""

import pytest


def wait_for_room_history_stop(generation):
    """Join a launched reader with a test bound before checking the product's handoff result."""
    with generation._lock:  # start publishes the Thread and starts it while holding this lock
        thread = generation._thread
    if thread is not None:
        if thread.ident is None:
            return "room history launch thread was not started"
        thread.join(timeout=60)  # never under the reader lock, and never on the Panic path
        if thread.is_alive():
            return "room history launch/reap did not finish within the test harness bound"
    return generation.wait_stopped()


def own_room_history_generations(monkeypatch, request):
    """Fence and reap only this test's generations, then restore the preceding publication."""
    from ouroboros.gateway import history_reader

    begin = history_reader.begin_generation
    if getattr(begin, "_test_history_owner", None) is request.node:
        return
    published, generations = history_reader.reader, []

    def owned_generation(root):
        generation = begin(root)
        generations.append(generation)
        return generation

    def stop_generations():
        failures = []
        try:
            # Fence every generation first; a late startup must not begin while we join another.
            for number, generation in enumerate(generations, 1):
                try:
                    generation.stop()
                except (Exception, pytest.fail.Exception) as exc:
                    failures.append(f"generation {number} stop: {type(exc).__name__}: {exc}")
            for number, generation in enumerate(generations, 1):
                try:
                    if failure := wait_for_room_history_stop(generation):
                        failures.append(f"generation {number}: {failure}")
                except (Exception, pytest.fail.Exception) as exc:
                    failures.append(f"generation {number} wait_stopped: {type(exc).__name__}: {exc}")
        finally:
            history_reader.reader = published
        if failures:
            pytest.fail("Room history reader cleanup failed: " + "; ".join(failures), pytrace=False)

    owned_generation._test_history_owner = request.node
    monkeypatch.setattr(history_reader, "begin_generation", owned_generation)
    request.addfinalizer(stop_generations)

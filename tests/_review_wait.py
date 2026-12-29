"""Event waits for real author calls and their held reviewers."""
import sys
import time
import traceback

# Guards against a hang, never measures: a wait returns with its fact, and one ordinary author call took over a minute
# on a busy disk (#6268). The test's own thread gives up just before the 300 s a test may run, so its message comes
# first. A worker the test holds must not give up at all: an expired hold answers in the test's place.
HANG_GUARD_SEC, HOLD_SEC = 240, 600


def until(predicate, timeout=60.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError("expected state did not arrive")


def join_author(thread, timeout=60):
    """Wait for completion, failing at the hang bound before reading the result; the failure shows where it stands."""
    thread.join(timeout)
    if thread.is_alive():
        frame = sys._current_frames().get(thread.ident)
        stack = "".join(traceback.format_stack(frame)) if frame is not None else "author stack unavailable"
        raise AssertionError(f"author call {thread.name} did not finish\n{stack}")

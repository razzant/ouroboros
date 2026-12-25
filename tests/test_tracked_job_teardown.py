"""Portable controls for the pytest worker's Windows Job recheck."""

from types import SimpleNamespace

import pytest

from tests import _store_journal_shared, _test_folders, conftest


class _Child:
    def __init__(self, *, rc=128, job=True, pending=True, settled=False, attempted=True):
        self.returncode = rc
        self._ouroboros_containment_attempted = attempted
        self._ouroboros_job = object() if job else None
        self._ouroboros_retirement_pending = pending
        self._ouroboros_tree_settled = settled

    def poll(self):
        return self.returncode


class _OtherChild(_Child):
    pass


@pytest.fixture
def tracked_jobs(monkeypatch):
    from ouroboros.tools import shell_process

    monkeypatch.setattr(shell_process, "_ContainedPopen", _Child)
    registry = shell_process._active_subprocesses
    owned = []

    def add(*, registered=True, cls=_Child, **attrs):
        child = cls(**attrs)
        owned.append(child)
        if registered:
            registry.add(child)
        return child

    try:
        yield shell_process, add
    finally:
        for child in owned:
            registry.discard(child)


def test_retry_only_eligible_births_in_fixture_slice(tracked_jobs, monkeypatch):
    shell, add = tracked_jobs
    before, eligible, after = add(), add(), add()
    unregistered = add(registered=False)
    ineligible = [
        add(job=False), add(rc=None), add(pending=False), add(settled=True),
        add(attempted=False), add(cls=_OtherChild), unregistered,
    ]
    children = [(child, False) for child in [before, eligible, *ineligible, after]]
    calls = []
    retire = shell.retire_tracked

    def record(child, *, killed):
        calls.append((child, killed))
        return retire(child, killed=killed)

    monkeypatch.setattr(shell, "retire_tracked", record)
    monkeypatch.setattr(shell, "job_has_running_member", lambda _job: False)
    _test_folders.retry_windows_jobs(children, slice(1, len(children) - 1))
    assert calls == [(eligible, False)]
    assert eligible not in shell._active_subprocesses
    assert {before, after, *ineligible[:-1]} <= shell._active_subprocesses
    assert unregistered not in shell._active_subprocesses


@pytest.mark.parametrize(
    "first,second",
    [(True, True), (None, None), (True, False), (None, False)],
    ids=["still-live", "still-unknown", "live-then-empty", "unknown-then-empty"],
)
def test_retry_needs_a_fresh_empty_job_sample(tracked_jobs, monkeypatch, first, second):
    shell, add = tracked_jobs
    child = add(pending=False)
    samples = iter((first, second))
    sampled = []

    def measure(job):
        sampled.append(job)
        return next(samples)

    monkeypatch.setattr(shell, "job_has_running_member", measure)
    assert not shell.retire_tracked(child, killed=False)
    assert child._ouroboros_retirement_pending
    assert child in shell._active_subprocesses
    _test_folders.retry_windows_jobs([(child, False)], slice(0, 1))
    assert sampled == [child._ouroboros_job] * 2
    assert (child in shell._active_subprocesses) is (second is not False)
    assert child._ouroboros_tree_settled is (second is False)


@pytest.mark.parametrize("failed_guard", ["resolver", "thread"])
def test_teardown_retries_pending_job_on_hygiene_failure(tracked_jobs, monkeypatch, failed_guard):
    shell, add = tracked_jobs
    child = add(pending=False)
    monkeypatch.setattr(shell, "job_has_running_member", lambda _job: None)
    assert not shell.retire_tracked(child, killed=False)
    item = SimpleNamespace(nodeid="tests/x.py::hygiene_failure", stash=pytest.Stash())
    calls = []

    def hygiene(name):
        calls.append(name)
        assert child in shell._active_subprocesses
        if name == failed_guard:
            pytest.fail(name, pytrace=False)

    def measure(job):
        assert job is child._ouroboros_job
        assert conftest._FUNCTION_JOB_BIRTHS not in item.stash
        calls.append("retry")
        return False

    with monkeypatch.context() as patch:
        patch.setattr(conftest, "asyncio", SimpleNamespace(set_event_loop=lambda _loop: None))
        patch.setattr(_store_journal_shared, "give_back_converted_journals", lambda: None)
        patch.setattr(conftest, "_fail_if_the_password_resolver_leaked", lambda _item: hygiene("resolver"))
        patch.setattr(conftest, "_fail_if_a_thread_leaked", lambda _item: hygiene("thread"))
        patch.setattr(shell, "job_has_running_member", measure)
        item.stash[conftest._PHASE_EVENT_LOOPS] = (None, SimpleNamespace(close=lambda: None))
        hook = conftest.pytest_runtest_teardown(item, None)
        next(hook)
        try:
            with patch.context() as fixture:
                fixture.setattr(conftest, "sys", SimpleNamespace(platform="win32"))
                fixture.setattr(conftest, "_PYTEST_POPEN_PATCHED", True)
                fixture.setattr(_test_folders.custody, "children", [])
                births = conftest._record_function_job_births.__wrapped__(SimpleNamespace(node=item))
                next(births)
                _test_folders.note_child(child, (), {})
                with pytest.raises(StopIteration):
                    next(births)
                assert conftest._FUNCTION_JOB_BIRTHS in item.stash
            with pytest.raises(pytest.fail.Exception, match=f"^{failed_guard}$"):
                hook.send(SimpleNamespace(excinfo=None))
        finally:
            hook.close()

    assert calls == (["resolver"] if failed_guard == "resolver" else ["resolver", "thread"]) + ["retry"]
    assert child not in shell._active_subprocesses
    assert child._ouroboros_tree_settled

"""Test-owned generation state and real Restart input for lifecycle tests."""
import threading

import pytest


@pytest.fixture
def owner_restart_generation(monkeypatch):
    """An in-process Restart can return to pytest, never into the worker's own stop state."""
    from ouroboros import server_restart
    from supervisor import workspace_preparation

    outer_stop = server_restart._OWNER_STOP_BEGAN
    outer_tx = server_restart._LAST_RETURN_TX
    outer_returning = server_restart._LAST_RETURNING
    outer_preparation = workspace_preparation._CURRENT
    before = outer_stop.is_set(), outer_tx.copy(), outer_returning.copy(), outer_preparation.copy()
    with monkeypatch.context() as generation:
        generation.setattr(server_restart, "_OWNER_STOP_BEGAN", threading.Event())
        generation.setattr(server_restart, "_LAST_RETURN_TX", {"id": ""})
        generation.setattr(server_restart, "_LAST_RETURNING", set())
        generation.setattr(workspace_preparation, "_CURRENT", [None])
        yield
    assert (outer_stop.is_set(), outer_tx, outer_returning, outer_preparation) == before, (
        "simulated Restart changed the worker's generation state"
    )


def live_restart(root, monkeypatch):
    from ouroboros import server_restart
    from ouroboros.delegate_recovery import prepare_owner_restart

    row = prepare_owner_restart(root)
    monkeypatch.setattr(server_restart, "DATA_DIR", root)
    monkeypatch.setattr(server_restart, "_OWNER_STOP_BEGAN", threading.Event())
    monkeypatch.setattr(server_restart, "_LAST_RETURNING", set())
    server_restart._OWNER_STOP_BEGAN.set()
    return row


def act_at(monkeypatch, module, name, act, *, after=False):
    """``act()`` once, just before (``after``: just after) the next call of ``module.name``, which is real again by
    then: a control landing at a chosen moment of a door."""
    real = getattr(module, name)

    def reached(*args, **kwargs):
        monkeypatch.setattr(module, name, real)
        if not after:
            act()
        answer = real(*args, **kwargs)
        if after:
            act()
        return answer

    monkeypatch.setattr(module, name, reached)


def live_panic(root, monkeypatch):
    from ouroboros import config, server_control

    monkeypatch.setattr(config, "DATA_DIR", root)
    monkeypatch.setattr(server_control, "_restart_stop_requested", True)

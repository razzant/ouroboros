"""The boot's speculative engine warm-up follows the boot verdict while a transition is pending (item 28, PR D).

With nothing pending the owned engine is warmed at once, as before. With a managed update's marker or a pending body
adoption, the warm-up waits for ``boot_managed_update`` and runs only on positive evidence that this boot was
accepted (no marker, no pending adoption): a rollback that keeps its marker, an unreadable transition, an exception or
an unconfirmed adoption warm nothing, so the host's own start never raises the engine's data floor for a version about
to be rolled back. Only that speculative start waits: a foreground caller is never held back.
"""
import json
import threading
from types import SimpleNamespace

import pytest

from ouroboros import claudexor_daemon, server_boot


@pytest.fixture
def boot(tmp_path, monkeypatch):
    from ouroboros import config
    from supervisor import update_merge

    scene = SimpleNamespace(root=tmp_path, marker={}, warmed=[], release=threading.Event(), finished=threading.Event())
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(update_merge, "active_update_tx", lambda: scene.marker)
    monkeypatch.setattr(claudexor_daemon, "warm_owned_daemon", lambda: scene.warmed.append(1) or True)
    monkeypatch.setattr("ouroboros.execution_domain.measure_generation_identity", lambda: None)
    monkeypatch.setattr("ouroboros.desktop_autostart.follow_moved_app", lambda: None)
    return scene


def _start(scene, verdict=lambda: None):
    """Start the services with a boot update that waits for ``scene.release``, then applies ``verdict``."""
    def boot_managed_update():
        scene.release.wait(10)
        try:
            verdict()
        finally:
            scene.finished.set()

    server_boot.start_background_services({}, local_model=False, boot_managed_update=boot_managed_update,
                                          warm_daemon=True)
    return next(thread for thread in threading.enumerate() if thread.name == "boot-managed-update")


def _finish(scene, thread):
    scene.release.set()
    thread.join(10)
    assert scene.finished.is_set() and not thread.is_alive()


def _adoption(root, phase):
    helper = root / "state" / "body_adoption"
    helper.mkdir(parents=True, exist_ok=True)
    (helper / "handoff.json").write_text(json.dumps({"schema": 1, "id": "a" * 12, "phase": phase}), encoding="utf-8")
    return helper


def test_with_nothing_pending_the_engine_is_warmed_at_once_and_once(boot):
    thread = _start(boot)
    assert boot.warmed == [1], "before the boot update returns"
    _finish(boot, thread)
    assert boot.warmed == [1]


@pytest.mark.parametrize("outcome,warmed", [("accepted", [1]), ("rolled_back", []), ("raised", [])])
def test_a_pending_update_warms_only_after_an_accepted_boot(boot, outcome, warmed):
    boot.marker = {"phase": "smoke_pending"}

    def verdict():
        if outcome == "accepted":
            boot.marker = {}  # the finalizer cleared the marker: this boot stays
        elif outcome == "raised":
            raise RuntimeError("finalization failed")
        # rolled back with a restart to follow: the marker stays

    thread = _start(boot, verdict)
    assert boot.warmed == [], "nothing before the verdict"
    _finish(boot, thread)
    assert boot.warmed == warmed


def test_a_corrupt_marker_or_an_unreadable_transition_warms_nothing(boot, monkeypatch):
    from supervisor import update_merge

    def unreadable():
        raise OSError("marker unreadable")

    monkeypatch.setattr(update_merge, "active_update_tx", unreadable)
    thread = _start(boot)
    _finish(boot, thread)
    assert boot.warmed == []


@pytest.mark.parametrize("settled,warmed", [("archived", [1]), ("unconfirmed", []), ("unreadable", [])])
def test_a_pending_adoption_warms_only_once_it_is_settled(boot, settled, warmed):
    """``settle_on_boot`` archives every settled adoption; an unconfirmed one keeps its handoff, and a handoff that
    exists but cannot be read is doubt."""
    import shutil

    helper = _adoption(boot.root, "switched")

    def verdict():
        if settled == "archived":
            shutil.rmtree(helper)
        elif settled == "unreadable":
            (helper / "handoff.json").write_text("{", encoding="utf-8")

    thread = _start(boot, verdict)
    assert boot.warmed == []
    _finish(boot, thread)
    assert boot.warmed == warmed


def test_a_returned_or_settled_adoption_found_at_boot_is_no_pending_transition(boot):
    _adoption(boot.root, "abandoned")
    thread = _start(boot)
    assert boot.warmed == [1]
    _finish(boot, thread)


def test_a_foreground_caller_is_not_held_back_while_the_warm_up_waits(boot, monkeypatch):
    from ouroboros.gateways import claudexor as wire

    boot.marker = {"phase": "smoke_pending"}
    thread = _start(boot)

    class Gateway:
        engine_version, engine_build_sha = "6.6.4", "d" * 40

        def __init__(self, _endpoint):
            pass

        def handshake(self, **_kw):
            return {"compatible": True, "protocolMajor": 3, "engine": {"version": "6.6.4", "sha": "d" * 40}}

        def close(self):
            pass

    daemon = SimpleNamespace(ensure_running=lambda **_kw: SimpleNamespace(host="127.0.0.1", port=1), _attach=None,
                             reconcile_rotation=lambda _gateway: None)
    monkeypatch.setattr(claudexor_daemon, "get_owned_daemon", lambda **_kw: daemon)
    monkeypatch.setattr(wire, "ClaudexorGateway", Gateway)
    monkeypatch.setattr("ouroboros.harness_program_facts.engine_ready", lambda _gateway: None)
    try:
        assert claudexor_daemon.ensure_owned_gateway(admission_wait_sec=0.0).engine_version == "6.6.4"
        assert boot.warmed == [] and not boot.finished.is_set(), "the task started its engine before the verdict"
    finally:
        _finish(boot, thread)

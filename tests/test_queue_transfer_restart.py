"""Cold queue checks against synthetic profiles only. No checkout, boot or worker."""
from __future__ import annotations

import os

import pytest

from ouroboros import platform_layer, store, store_switch
from ouroboros.budget_pause import exact_pause_marker
from ouroboros.install_identity import acting_as
from supervisor import queue
from supervisor import queue_transfer as transfer
from tests._queue_transfer import INTENT, _pause, _receipt, _results, _save, _task, _write
from tests._queue_transfer import hot as hot
from tests._queue_transfer import partial as partial
from tests._queue_transfer import profile as profile
from tests._queue_transfer import readers as readers
from tests._queue_transfer import root as root
from tests._store_shared import release_store_handles


def _paused(root, *, attempt=1):
    pause = {**_pause("job"), "auto_resume": False}
    _save(root, _task("job", _budget_pause=exact_pause_marker(pause)))
    _results(root, job={"task_attempt": attempt, "budget_pause": pause})


def _export(root, monkeypatch, mark, phase=store.EXPORTING):
    monkeypatch.setattr(store, "_HANDED_OFF", set())
    with store.open_store(root, write=True, service=True) as txn:
        txn.set_meta("phase", phase)
        txn.set_meta("export", mark)
    transfer._COLD.clear()  # process lost before the first queue file moved


@pytest.mark.parametrize("check_only", [False, True])
@pytest.mark.parametrize("status", ["exporting", "completed"])
def test_cold_freeze_rechecks_its_own_export(root, monkeypatch, check_only, status):
    _paused(root)
    before = transfer.observe_inputs(root)
    transfer.freeze(root, intent=INTENT, check_only=check_only)
    _export(root, monkeypatch, {"status": status, "queue_intent": dict(reversed(INTENT.items()))})
    with store.importing(root), store.service_thread():
        transfer.freeze(root, intent=INTENT, check_only=check_only)
    assert transfer.observe_inputs(root) == before
    step = transfer.isolate(root, intent=INTENT, check_only=check_only)
    assert transfer.packet_pending(root) is not check_only
    _receipt(root, step)
    transfer._COLD.clear()
    if not check_only:
        monkeypatch.setattr(transfer, "_sample", lambda *a, **kw: pytest.fail("originals already moved"))
    transfer.freeze(root, intent=INTENT, check_only=check_only)
    transfer.validate(root, intent=INTENT, step=step, check_only=check_only)
    transfer.abandon(root, intent=INTENT)
    assert transfer.observe_inputs(root) == before


@pytest.mark.parametrize("check_only", [False, True])
@pytest.mark.parametrize("fault", ["retired", "abandoned", "intent_type", "consumed", "attempt"])
def test_export_identity_never_replaces_the_other_freeze_checks(root, monkeypatch, check_only, fault):
    _paused(root, attempt=2 if fault == "attempt" else 1)
    state = root / "state"
    intent = {**INTENT, "extra": 1}
    _write(state / "switch_intent.json", intent)
    mark = {"status": "abandoned" if fault == "abandoned" else "completed",
            "queue_intent": {**intent, "extra": True} if fault == "intent_type" else intent}
    _export(root, monkeypatch, mark, store.RETIRED if fault == "retired" else store.EXPORTING)
    if fault == "consumed":
        (state / "switch_intent.json").unlink()
    before = transfer.observe_inputs(root)
    reason = {"attempt": "attempt", "consumed": "consumed"}.get(fault, "unconfirmed pause store authority")
    with pytest.raises(ValueError, match=reason):
        transfer.freeze(root, intent=intent, check_only=check_only)
    assert not transfer.packet_pending(root) and state not in transfer._COLD
    assert transfer.observe_inputs(root) == before


def test_ambiguous_export_cannot_use_the_last_intent(root, monkeypatch):
    _paused(root)
    _export(root, monkeypatch, {"status": "exporting", "queue_intent": INTENT})
    with store.open_store(root, write=True, service=True) as txn:
        txn.conn.execute("UPDATE meta SET value=? || substr(value, 2) WHERE key='export'", ('{"queue_intent":null,',))
    with pytest.raises(ValueError, match="invalid queue export mark"):
        transfer.freeze(root, intent=INTENT)
    assert not transfer._COLD and not transfer.packet_pending(root)


def test_export_owner_distinguishes_legacy_missing_and_mismatched(root, monkeypatch):
    _paused(root)
    _export(root, monkeypatch, {"status": "completed"})
    with store.open_store(root, write=True, service=True) as txn:
        assert transfer.check_export_owner(txn, INTENT) is False
        txn.set_meta("export", {"status": "completed", "queue_intent": INTENT})
        assert transfer.check_export_owner(txn, INTENT) is True
        with pytest.raises(ValueError, match="export"):
            transfer.check_export_owner(txn, {**INTENT, "attempt_id": "other"})
        txn.conn.execute("DELETE FROM meta WHERE key='export'")
        with pytest.raises(ValueError, match="export"):
            transfer.check_export_owner(txn, INTENT)


def test_matching_export_is_insufficient_for_hot_freeze_or_historical_check(hot, partial, monkeypatch):
    root, _ = hot
    _results(root, stored={})
    with acting_as(root):
        _export(root, monkeypatch, {"status": "exporting", "queue_intent": INTENT})
        with pytest.raises(ValueError, match="unconfirmed pause store authority"):
            transfer.check_saved_queue(root, files=partial)
        for check_only in (False, True):
            with pytest.raises(ValueError, match="unconfirmed pause store authority"):
                transfer.freeze(root, intent=INTENT, check_only=check_only)


@pytest.mark.parametrize("check_only", [False, True])
@pytest.mark.parametrize("other_export, bound", [(False, False), (True, False), (True, True)])
def test_receipt_rewritten_before_freeze_cannot_identify_the_export(root, monkeypatch, check_only, other_export, bound):
    _paused(root)
    intent = {**INTENT, "attempt_id": "first"}
    state = root / "state"
    _write(state / "switch_intent.json", intent)
    needs = dict(facts=True, queue=True, money=False, handles=False, dialogue=False, threads=False)
    receipt = {"intent": intent, "attempts": 1, "steps": {}, "export": {"needs": needs}}
    store_switch._write_receipt(root, receipt)
    transfer.freeze(root, intent=intent, check_only=check_only)
    before = transfer.observe_inputs(root)
    mark = {"status": "exporting", "started_at": "2026-01-01T00:00:01+00:00"}
    if bound:
        mark["queue_intent"] = intent
    _export(root, monkeypatch, mark)
    if other_export:
        # A different intent wrote its first receipt and stopped before freeze.
        intent = {**intent, "attempt_id": "second"}
        _write(state / "switch_intent.json", intent)
        store_switch._write_receipt(root, {**receipt, "intent": intent, "export": {}})
    with store.importing(root), store.service_thread():
        retry = store_switch._receipt(root, intent)
        retry["attempts"] += 1
        store_switch._write_receipt(root, retry)
        assert not store_switch._preflight(root, needs, retry, [root])
        retry["export"]["needs"] = needs
        store_switch._write_receipt(root, retry)
        with store.open_store(root, write=False) as txn:
            assert txn.meta("switch_receipt") == retry == {**receipt, "intent": intent, "attempts": 2}
            assert txn.meta("export") == mark
        with pytest.raises(ValueError, match="unconfirmed pause store authority"):
            transfer.freeze(root, intent=intent, check_only=check_only)
        assert not transfer.packet_pending(root) and state not in transfer._COLD
        assert transfer.observe_inputs(root) == before
        if other_export:
            return
        outcome = store_switch._refuse(root, intent, retry, "Could not freeze the saved queue")
        assert outcome["status"] == "refused" and outcome["restored"]["facts"] == [str(root)]
    assert store.published(root) and not (state / "switch_intent.json").exists()
    assert transfer.observe_inputs(root) == before
    # A new explicit request can now check the same pause from scratch.
    fresh = {**intent, "attempt_id": "fresh", "requested_at": "2026-01-01T00:01:00+00:00"}
    _write(state / "switch_intent.json", fresh)
    store_switch._write_receipt(root, {**receipt, "intent": fresh})
    release_store_handles(root)
    transfer.freeze(root, intent=fresh, check_only=check_only)


@pytest.fixture
def name_tier(root, monkeypatch):
    monkeypatch.setattr(platform_layer, "kernel_file_locks_enforced", lambda path, **kw: False)
    monkeypatch.setattr(platform_layer, "pid_provably_gone", lambda pid: False)
    return root


def _locked_files(root):
    with store.name_lock(root, store.LOCK_NAME, timeout_sec=0):
        return {path.name: store.read_file_bytes(path) for path in (root / "state").iterdir()
                if path.name != store.LOCK_NAME and path.is_file()}


@pytest.mark.parametrize("check_only", [False, True])
def test_name_tier_reads_under_its_lock_and_keeps_the_pause(name_tier, monkeypatch, check_only):
    root = name_tier
    _paused(root)
    assert store.probe(root) == ("present", store.TIER_NAME)
    before = _locked_files(root)
    opened = []
    connect = store.counted_connect
    lock = root / "state" / store.LOCK_NAME

    def checked(target, path, **kwargs):
        assert lock.is_file() and not queue._queue_lock._is_owned()
        assert kwargs["uri"] and "mode=ro" in target and "immutable" not in target and kwargs["timeout"] == 0
        assert ("vfs=win32-none" if os.name == "nt" else "vfs=unix-none") in target
        opened.append(path)
        return connect(target, path, **kwargs)

    monkeypatch.setattr(store, "counted_connect", checked)
    with store.name_lock(root, store.LOCK_NAME, timeout_sec=0):
        with pytest.raises(ValueError, match="could not read the pause store"):
            transfer.freeze(root, intent=INTENT, check_only=check_only)
    assert not opened and not transfer._COLD and _locked_files(root) == before
    with store.importing(root), store.service_thread():
        transfer.freeze(root, intent=INTENT, check_only=check_only)
    assert not lock.exists() and _locked_files(root) == before
    step = transfer.isolate(root, intent=INTENT, check_only=check_only)
    transfer.validate(root, intent=INTENT, step=step, check_only=check_only)
    transfer.abandon(root, intent=INTENT)
    assert opened == [store.store_path(root)] and _locked_files(root) == before


@pytest.mark.parametrize("check_only", [False, True])
@pytest.mark.parametrize("fault", ["attempt", "journal"])
def test_name_tier_rejects_another_attempt_or_unexpected_wal(name_tier, check_only, fault):
    root = name_tier
    _paused(root, attempt=2 if fault == "attempt" else 1)
    if fault == "journal":
        (root / "state/current.sqlite-wal").write_bytes(b"unexpected")
    before = _locked_files(root)
    with pytest.raises(ValueError, match=fault):
        transfer.freeze(root, intent=INTENT, check_only=check_only)
    assert not transfer._COLD and _locked_files(root) == before

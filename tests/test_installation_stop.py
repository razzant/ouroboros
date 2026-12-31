"""Installation inputs are received once; tasks keep their own current stops."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import delegate_recovery as dr
from ouroboros.delegate_restart_records import active_path
from ouroboros.installation_stop import installation_panic, panic_input, PANIC_RECEIPT
from ouroboros.work_stop import current_stop
from tests._budget_pause_exact_helpers import _install_queue
from tests._source_scan import parse


def test_received_panic_survives_failed_emptying_and_a_new_panic_is_new(tmp_path, monkeypatch):
    from ouroboros import installation_stop
    from ouroboros.control_actor import owner_door
    from supervisor import worker_chat_lane
    from ouroboros.launcher_bootstrap import automatic_launch_allowed
    from tests.test_model_sleep import _cold_park
    from tests.test_state_authority import _prior

    q, state, workers = _install_queue(tmp_path, monkeypatch)
    state.save_state(_prior())
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **kw: 5.0)
    _cold_park(tmp_path, monkeypatch, workers, wake_after_sec=3600)
    assert q.persist_queue_snapshot(reason="before_panic")
    flag = tmp_path / "state/panic_stop.flag"
    flag.write_text("panic", encoding="utf-8")
    first = panic_input(tmp_path)
    assert installation_panic(tmp_path)
    workers.PENDING.clear()
    assert q.restore_pending_from_snapshot() == 1
    assert current_stop(workers.PENDING[0])["release"] == "owner"
    real_extinguish = installation_stop.extinguish_input

    def failed_extinguish(*_args):
        raise PermissionError("injected emptying failure")

    monkeypatch.setattr(installation_stop, "extinguish_input", failed_extinguish)
    worker_chat_lane.auto_resume_after_restart()
    assert state.load_state()[PANIC_RECEIPT] == first and flag.read_bytes() == b"panic"
    assert not installation_panic(tmp_path)
    assert automatic_launch_allowed("automatic", tmp_path, SimpleNamespace(info=lambda *a: None))
    assert q.resume_budget_paused_task("sleeper")["error"] == "panic_requires_owner_resume"
    assert current_stop(workers.PENDING[0])["release"] == "owner"
    with owner_door("fixture"):
        assert q.resume_budget_paused_task("sleeper")["ok"]
    state.update_state(lambda live: live.update(bg_consciousness_enabled=True))
    assert q.persist_queue_snapshot(reason="resumed")
    workers.PENDING.clear()
    assert q.restore_pending_from_snapshot() == 1
    worker_chat_lane.auto_resume_after_restart()
    assert state.load_state()["bg_consciousness_enabled"] is True
    assert current_stop(workers.PENDING[0]).get("release") != "owner"
    assert flag.read_bytes() == b"panic", "the failed emptying waits for the next start's receipt step"
    monkeypatch.setattr(installation_stop, "extinguish_input", real_extinguish)
    worker_chat_lane.auto_resume_after_restart()
    assert flag.read_bytes() == b"" and not installation_panic(tmp_path)
    flag.unlink()
    flag.write_text("panic", encoding="utf-8")
    assert panic_input(tmp_path) != first and installation_panic(tmp_path)
    assert q.persist_queue_snapshot(reason="before_new_panic")
    workers.PENDING.clear()
    assert q.restore_pending_from_snapshot() == 1
    assert current_stop(workers.PENDING[0])["release"] == "owner"
    worker_chat_lane.auto_resume_after_restart()
    assert flag.read_bytes() == b"" and state.load_state()["bg_consciousness_enabled"] is False


@pytest.mark.parametrize("newer", [
    "before_open",
    pytest.param("after_open", marks=pytest.mark.skipif(
        os.name == "nt", reason="a POSIX interleave: Windows refuses to replace a file open without delete sharing")),
    pytest.param("after_check", marks=pytest.mark.skipif(
        os.name == "nt", reason="a POSIX interleave: Windows refuses to replace a file open without delete sharing")),
    "sharing",
])
def test_emptying_never_touches_a_newer_input(tmp_path, monkeypatch, newer):
    """Another process's Panic may replace the name around boot's emptying; no lock (#5015). ``after_check``: between
    the descriptor's check and its emptying, so the old file is emptied and the name is looked at again: it holds
    another file, and the answer is never "emptied" (F3). ``sharing`` is the Windows shape on every platform: the other
    writer, on its own thread, is refused while the emptying's descriptor is open (a sharing violation), and its
    bounded retry lands once that descriptor closed, after the answer."""
    import threading

    from ouroboros import installation_stop, utils
    from ouroboros.utils import write_bytes_atomic

    installation_stop.write_panic_input(tmp_path)
    flag = tmp_path / "state/panic_stop.flag"
    received = panic_input(tmp_path)
    held, refused = threading.Event(), threading.Event()  # the emptying's descriptor is open; the writer was refused

    class _SharingOs:
        def __getattr__(self, name):
            return getattr(os, name)

        @staticmethod
        def replace(src, dst):
            if held.is_set():
                refused.set()
                raise PermissionError(13, "fixture: sharing violation", str(dst))
            os.replace(src, dst)

    writer = threading.Thread(target=write_bytes_atomic, args=(flag, b"panic"), name="other-panic", daemon=True)

    def racing_open(path, flags):
        if newer == "before_open":
            write_bytes_atomic(flag, b"panic")
        fd = os.open(path, flags)
        if newer == "after_open":
            write_bytes_atomic(flag, b"panic")
        if newer == "sharing":
            held.set()
            writer.start()
            assert refused.wait(5)
        return fd

    def checking(fd):
        checked = os.fstat(fd)
        if newer == "after_check":
            write_bytes_atomic(flag, b"panic")
        return checked

    def closing(fd):
        os.close(fd)
        held.clear()

    with monkeypatch.context() as m:
        m.setattr(installation_stop, "os", SimpleNamespace(
            lstat=os.lstat, open=racing_open, fstat=checking, ftruncate=os.ftruncate, close=closing, O_RDWR=os.O_RDWR))
        m.setattr(utils, "os", _SharingOs())
        assert installation_stop.extinguish_input(tmp_path, received) is (newer == "sharing")
        if newer == "sharing":
            writer.join(5)
            assert not writer.is_alive()
    assert flag.read_bytes() == b"panic"
    assert panic_input(tmp_path) not in ({}, received) and installation_panic(tmp_path)


def test_emptying_never_writes_through_a_link(tmp_path):
    """A link at the input's name is never followed: its target is not this input's, as the old removal never touched
    it. Its receipt stays logical only: receipt-aware readers see it received, raw readers (the Android shell's
    fallback, older launchers, a rolled-back body) still read Panic there (#5015)."""
    from ouroboros import installation_stop

    target = tmp_path / "foreign.txt"
    target.write_text("panic", encoding="utf-8")
    flag = tmp_path / "state/panic_stop.flag"
    flag.parent.mkdir(parents=True)
    try:
        flag.symlink_to(target)
    except OSError:
        pytest.skip("this account cannot create a symbolic link")
    received = panic_input(tmp_path)
    assert received and installation_panic(tmp_path)
    installation_stop.extinguish_input(tmp_path, received)
    assert target.read_text(encoding="utf-8") == "panic" and flag.is_symlink()


@pytest.mark.parametrize("met", ["after_restore", "already_pending", "failed_restore", "own_panic",
                                 "corrupt_snapshot", "unreadable_snapshot"])
def test_only_the_input_a_restore_held_work_by_is_received(tmp_path, monkeypatch, met):
    """Receipt pairs with the one boot look that held work by the input; any other waits for the next start. A
    snapshot the restore could not read holds no work by it (#5015 R4): its input stays for a later start. A damaged
    one stays as it is under that input, its bytes kept for the person, until it is moved aside (#5136)."""
    from ouroboros import queue_observation, server_control
    from ouroboros.consciousness import panic_blocks_wake
    from ouroboros.installation_stop import write_panic_input
    from supervisor import evolution_lifecycle, queue_snapshot, worker_chat_lane
    from supervisor.evolution_lifecycle import evolution_stop_reason
    from tests.test_model_sleep import _cold_park
    from tests.test_saved_queue_custody import _unreadable
    from tests.test_state_authority import _prior

    q, state, workers = _install_queue(tmp_path, monkeypatch)
    state.save_state(_prior())
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **kw: 5.0)
    monkeypatch.setattr(queue_observation, "_DAMAGE_RECHECK_SEC", 0)
    _cold_park(tmp_path, monkeypatch, workers, wake_after_sec=3600)
    assert q.persist_queue_snapshot(reason="before_panic")
    saved = q.QUEUE_SNAPSHOT_PATH.read_bytes()
    flag = tmp_path / "state/panic_stop.flag"
    late = met in {"after_restore", "own_panic"}
    if not late:
        write_panic_input(tmp_path)
    if met != "already_pending":
        workers.PENDING.clear()
    assert bool(workers.PENDING) is (met == "already_pending")  # a restore that finds work pending restores none
    monkeypatch.setattr(q, "QUEUE_PUBLICATION", None)  # the next start: the saved queue is the previous process's
    with monkeypatch.context() as m:
        if met == "failed_restore":
            m.setattr(queue_snapshot, "_retain_snapshot_pending", lambda *a, **kw: 1 / 0)
        if met == "corrupt_snapshot":
            saved = b"{"  # no reader parses it: its rows are gone for every start
            q.QUEUE_SNAPSHOT_PATH.write_bytes(saved)
        if met == "unreadable_snapshot":  # a transient read error at the restore alone
            _unreadable(m, q.QUEUE_SNAPSHOT_PATH)
        assert q.restore_pending_from_snapshot() == 0 or met not in {"corrupt_snapshot", "unreadable_snapshot"}
    if late:  # written once the restore looked: by another process, or by this one's own Panic
        write_panic_input(tmp_path)
    identity = panic_input(tmp_path)
    with monkeypatch.context() as m:
        m.setattr(server_control, "_restart_stop_requested", met == "own_panic")
        worker_chat_lane.auto_resume_after_restart()
    after = state.load_state()
    assert PANIC_RECEIPT not in after and flag.read_bytes() == b"panic" and installation_panic(tmp_path)
    # Any unreceived input still turns the controls Off; an own Panic's stop saves them. A restore that kept the
    # saved queue (it failed, could not read it, or found it damaged) makes the holds barrier stop before that write,
    # so the stored control stays on. It is no gate then: every boot gate reads the unreceived input as Panic (#5015, Opus).
    assert after["bg_consciousness_enabled"] is (met in {"own_panic", "failed_restore", "unreadable_snapshot",
                                                         "corrupt_snapshot"})
    monkeypatch.setitem(evolution_lifecycle._STOP_LATCH, "stopped", False)
    assert panic_blocks_wake(tmp_path) and evolution_stop_reason({}) == "panic_flag"
    if met in {"corrupt_snapshot", "failed_restore", "unreadable_snapshot"}:  # kept by every publication
        assert q.persist_queue_snapshot(reason="next_start") is None and q.QUEUE_SNAPSHOT_PATH.read_bytes() == saved
    assert q.persist_queue_snapshot(reason="next_start") is not False
    workers.PENDING.clear()
    if met == "corrupt_snapshot":  # still damaged, still under the input: the person moves it aside
        assert q.restore_pending_from_snapshot() == 0 and not list(q.QUEUE_SNAPSHOT_PATH.parent.glob("*.corrupt-*"))
        q.QUEUE_SNAPSHOT_PATH.rename(q.QUEUE_SNAPSHOT_PATH.with_name("queue_snapshot.moved.json"))
    assert q.restore_pending_from_snapshot() == (0 if met == "corrupt_snapshot" else 1)
    if met != "corrupt_snapshot":
        assert current_stop(workers.PENDING[0])["release"] == "owner"
    worker_chat_lane.auto_resume_after_restart()
    assert state.load_state()[PANIC_RECEIPT] == identity and flag.read_bytes() == b""
    assert not installation_panic(tmp_path) and state.load_state()["bg_consciousness_enabled"] is False


def test_a_received_input_that_cannot_be_emptied_lets_later_starts_resume(tmp_path, monkeypatch, caplog):
    """#5015 R2: an input the receipt names stays when it cannot be emptied (here a second link). The start that
    took the receipt made its holds durable, so every later start goes on as with none: its recovery step and its
    restart auto-resume run, no gate reads the file as Panic, and one error per start names the file to remove."""
    import logging

    from ouroboros.consciousness import panic_blocks_wake
    from ouroboros.installation_stop import write_panic_input
    from supervisor import worker_chat_lane
    from tests.test_state_authority import _prior

    _q, state, workers = _install_queue(tmp_path, monkeypatch)
    state.save_state(_prior())
    flag = tmp_path / "state/panic_stop.flag"
    write_panic_input(tmp_path)
    os.link(flag, tmp_path / "state/second-link")  # emptying refuses a file with another link
    identity = panic_input(tmp_path)
    state.update_state(lambda live: live.update({PANIC_RECEIPT: identity}), confirm=(PANIC_RECEIPT,))
    (tmp_path / "state/pending_restart_verify.json").write_text("{}", encoding="utf-8")
    admitted, recovered = [], []
    monkeypatch.setattr(workers, "load_state", lambda: {"owner_chat_id": 7})
    monkeypatch.setattr(worker_chat_lane, "handle_chat_direct",
                        lambda chat_id, *a, **kw: admitted.append(chat_id) or {})
    monkeypatch.setattr(worker_chat_lane, "conversation_turn_live", lambda: False)
    monkeypatch.setattr("ouroboros.server_process.core_loss_recovery_turn",
                        lambda root, chat_id, *a, **kw: recovered.append(chat_id) or False)
    with caplog.at_level(logging.ERROR):
        worker_chat_lane.auto_resume_after_restart()
    assert recovered == [7] and admitted == [7], "the recovery step and the restart's auto-resume both ran"
    assert flag.read_bytes() == b"panic" and not installation_panic(tmp_path) and not panic_blocks_wake(tmp_path)
    named = [record for record in caplog.records if str(flag) in record.getMessage()]
    assert [record.levelno for record in named] == [logging.ERROR]
    assert "This start goes on" in named[0].getMessage()


def _boot_stubs(monkeypatch, workers):
    """The owner chat a start resumes in and the two resumes it may admit, recorded instead of run."""
    from supervisor import worker_chat_lane

    admitted, recovered = [], []
    monkeypatch.setattr(workers, "load_state", lambda: {"owner_chat_id": 7})
    monkeypatch.setattr(worker_chat_lane, "handle_chat_direct",
                        lambda chat_id, *a, **kw: admitted.append(chat_id) or {})
    monkeypatch.setattr(worker_chat_lane, "conversation_turn_live", lambda: False)
    monkeypatch.setattr("ouroboros.server_process.core_loss_recovery_turn",
                        lambda root, chat_id, *a, **kw: recovered.append(chat_id) or False)
    return admitted, recovered


@pytest.mark.parametrize("after", ["new", "unreadable"])
def test_a_received_input_left_in_place_is_read_again_before_anything_resumes(tmp_path, monkeypatch, after):
    """#5015 X3: the received input could not be emptied, and its name now holds a different input (a new Panic
    written meanwhile) or an entry that cannot be read. The start reads the name again: the new input stands as
    Panic with the old receipt unchanged, and nothing resumes over a name it cannot read."""
    from ouroboros import installation_stop
    from ouroboros.installation_stop import write_panic_input
    from supervisor import worker_chat_lane
    from tests.test_state_authority import _prior

    _q, state, workers = _install_queue(tmp_path, monkeypatch)
    state.save_state(_prior())
    flag = tmp_path / "state/panic_stop.flag"
    write_panic_input(tmp_path)
    received = panic_input(tmp_path)
    state.update_state(lambda live: live.update({PANIC_RECEIPT: received}), confirm=(PANIC_RECEIPT,))
    (tmp_path / "state/pending_restart_verify.json").write_text("{}", encoding="utf-8")

    def failed_emptying(root, identity):
        if after == "new":
            write_panic_input(root)  # a new file takes the name: a new Panic
        else:
            flag.unlink()
            flag.mkdir()  # a folder at the name: unreadable on every system
        return False

    monkeypatch.setattr(installation_stop, "extinguish_input", failed_emptying)
    admitted, recovered = _boot_stubs(monkeypatch, workers)
    worker_chat_lane.auto_resume_after_restart()
    assert recovered == [] and admitted == [], "neither the recovery step nor the restart's auto-resume ran"
    assert state.load_state()[PANIC_RECEIPT] == received
    if after == "new":
        assert panic_input(tmp_path) not in ({}, received) and installation_panic(tmp_path)
    else:
        assert flag.is_dir()


@pytest.mark.parametrize("after", ["same", "new"])
def test_the_start_that_takes_the_receipt_names_an_input_it_cannot_empty(tmp_path, monkeypatch, caplog, after):
    """#5015 X3: the start that took the receipt reads the name again when the emptying fails, as later starts do:
    the same file is named once, as one to remove; a new input written since is named as a new Panic standing,
    never as one to remove. This start holds its work, so its message never says it goes on (Opus R4-5)."""
    import logging

    from ouroboros import installation_stop
    from ouroboros.installation_stop import write_panic_input
    from supervisor import worker_chat_lane
    from tests.test_model_sleep import _cold_park
    from tests.test_state_authority import _prior

    q, state, workers = _install_queue(tmp_path, monkeypatch)
    state.save_state(_prior())
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **kw: 5.0)
    _cold_park(tmp_path, monkeypatch, workers, wake_after_sec=3600)
    assert q.persist_queue_snapshot(reason="before_panic")
    flag = tmp_path / "state/panic_stop.flag"
    write_panic_input(tmp_path)
    first = panic_input(tmp_path)
    workers.PENDING.clear()
    assert q.restore_pending_from_snapshot() == 1  # this start's restore holds its work by the input

    def failed_emptying(root, identity):
        if after == "new":
            write_panic_input(root)  # a new file takes the name: a new Panic
        return False

    monkeypatch.setattr(installation_stop, "extinguish_input", failed_emptying)
    with caplog.at_level(logging.ERROR):
        worker_chat_lane.auto_resume_after_restart()
    assert state.load_state()[PANIC_RECEIPT] == first and flag.read_bytes() == b"panic"
    named = [record.getMessage() for record in caplog.records
             if record.levelno == logging.ERROR and str(flag) in record.getMessage()]
    assert len(named) == 1 and ("remove it" in named[0]) is (after == "same"), named
    assert "goes on" not in named[0]
    assert installation_panic(tmp_path) is (after == "new")


@pytest.mark.skipif(os.name == "nt", reason="Windows replaces and removes no file a handle holds open")
@pytest.mark.parametrize("during", ["replaced", "rewritten", "removed"])
def test_an_input_that_arrives_while_the_received_one_is_emptied_is_a_new_panic(tmp_path, monkeypatch, during):
    """#5015 F3 (Astra): a Panic took the name between boot's check of the received file (``fstat``) and its emptying
    (``ftruncate``), or an older launcher rewrote that very file right after it. The name is looked at again before
    anything resumes: the new input stands as Panic, its controls Off and the old receipt unchanged, and neither the
    recovery step nor ``pending_restart_verify.json`` starts work. A name only removed holds nothing (control)."""
    from ouroboros import installation_stop
    from ouroboros.utils import write_bytes_atomic
    from supervisor import worker_chat_lane
    from tests.test_state_authority import _prior

    _q, state, workers = _install_queue(tmp_path, monkeypatch)
    state.save_state(_prior())
    flag = tmp_path / "state/panic_stop.flag"
    installation_stop.write_panic_input(tmp_path)
    os.utime(flag, ns=(10**18, 10**18))  # received long ago: a rewrite shows even in a coarse file clock
    received = panic_input(tmp_path)
    state.update_state(lambda live: live.update({PANIC_RECEIPT: received}), confirm=(PANIC_RECEIPT,))
    (tmp_path / "state/pending_restart_verify.json").write_text("{}", encoding="utf-8")
    raced = []

    class _RacingOs:
        def __getattr__(self, name):
            return getattr(os, name)

        @staticmethod
        def ftruncate(fd, size):
            raced.append(size)
            if during == "replaced":
                write_bytes_atomic(flag, b"panic")
            if during == "removed":
                flag.unlink()
            os.ftruncate(fd, size)
            if during == "rewritten":
                flag.write_bytes(b"panic")

    monkeypatch.setattr(installation_stop, "os", _RacingOs())
    admitted, recovered = _boot_stubs(monkeypatch, workers)
    worker_chat_lane.auto_resume_after_restart()
    assert raced == [0] and state.load_state()[PANIC_RECEIPT] == received
    if during == "removed":
        assert recovered == [7] and admitted == [7] and not installation_panic(tmp_path)
        return
    assert recovered == [] and admitted == [], "neither the recovery step nor the restart's auto-resume ran"
    assert flag.read_bytes() == b"panic" and installation_panic(tmp_path)
    assert state.load_state()["bg_consciousness_enabled"] is False


def test_a_receipt_a_recovered_state_has_not_confirmed_names_no_input(tmp_path, monkeypatch):
    """#5015 X2: a receipt the controls store listed in ``_recovery.unconfirmed`` (copied from its backup, as
    ``supervisor.state.control_value`` reads it) proves nothing until written again. Every reader takes it as
    unknown, the one naming this input or another: the gates and the boot door keep the input as Panic, a strict
    reader raises and the launcher takes its limited close, no full sweep. Another key awaiting confirmation leaves a
    receipt naming its input."""
    import logging

    from ouroboros import installation_stop, launcher_bootstrap

    (tmp_path / "state").mkdir()
    (tmp_path / "state/panic_stop.flag").write_bytes(b"panic")
    identity, log = panic_input(tmp_path), logging.getLogger(__name__)
    monkeypatch.setattr(launcher_bootstrap.time, "sleep", lambda _seconds: None)

    def recovered(receipt, *unconfirmed):
        state = {PANIC_RECEIPT: receipt, "_recovery": {"source": "backup", "unconfirmed": list(unconfirmed)}}
        (tmp_path / "state/state.json").write_text(json.dumps(state), encoding="utf-8")

    for receipt in (identity, {**identity, "inode": identity["inode"] + 1}):
        recovered(receipt, "owner_chat_id", PANIC_RECEIPT)
        assert not installation_stop.panic_received(tmp_path, identity)
        for strict_read in (lambda: installation_stop.panic_received(tmp_path, identity, strict=True),
                            lambda: installation_stop.receipt_names(tmp_path, identity),
                            lambda: installation_panic(tmp_path, strict_receipt=True)):
            with pytest.raises(ValueError):
                strict_read()
        assert installation_panic(tmp_path) and installation_stop.door_input(tmp_path) == identity
        assert launcher_bootstrap.standing_panic(tmp_path, {}, log) == "unreadable"
    recovered(identity, "owner_chat_id")
    assert installation_stop.receipt_names(tmp_path, identity) and not installation_panic(tmp_path, strict_receipt=True)
    assert installation_stop.door_input(tmp_path) == {} and launcher_bootstrap.standing_panic(tmp_path, {}, log) == ""


_NO_RECORD = object()  # an older state, written before any recovery: no ``_recovery`` key at all
_UNKNOWN_MARKS = [None, {}, {"source": "backup"}, True, False, 0, "", "backup", [], [PANIC_RECEIPT],
                  *({"unconfirmed": shape} for shape in (None, True, False, 0, 7, "", PANIC_RECEIPT, {},
                                                         {PANIC_RECEIPT: True}, [7], [[PANIC_RECEIPT]],
                                                         ["owner_chat_id", None]))]
_KNOWN_MARKS = [_NO_RECORD, {"unconfirmed": []}, {"unconfirmed": ["owner_chat_id"]}]


@pytest.mark.parametrize("mark", _UNKNOWN_MARKS + _KNOWN_MARKS,
                         ids=lambda mark: "no-record" if mark is _NO_RECORD else json.dumps(mark))
def test_a_recovery_mark_of_any_unexpected_shape_leaves_the_receipt_unknown(tmp_path, monkeypatch, mark):
    """#5015 F2 (Astra, rounds 4 and 5): the store's recovery writes an object whose ``unconfirmed`` is a list of
    names. A present mark of any other shape (null, an object without that list, an item that is no name) proves
    nothing about the receipt beside it, so it is unknown in every reader, and none raises anything but its own
    refusal: the gates and the boot door keep the input as Panic, the strict readers raise ``ValueError``, the launcher
    takes its limited close. No mark at all (an older state), or a list that does not name the receipt, leaves the
    receipt known."""
    import logging

    from ouroboros import installation_stop, launcher_bootstrap

    (tmp_path / "state").mkdir()
    (tmp_path / "state/panic_stop.flag").write_bytes(b"panic")
    identity, log = panic_input(tmp_path), logging.getLogger(__name__)
    monkeypatch.setattr(launcher_bootstrap.time, "sleep", lambda _seconds: None)
    state = {PANIC_RECEIPT: identity, **({} if mark is _NO_RECORD else {"_recovery": mark})}
    (tmp_path / "state/state.json").write_text(json.dumps(state), encoding="utf-8")
    known = any(mark is shape or mark == shape for shape in _KNOWN_MARKS)
    assert installation_stop.panic_received(tmp_path, identity) is known
    assert installation_panic(tmp_path) is not known
    assert installation_stop.door_input(tmp_path) == ({} if known else identity)
    assert launcher_bootstrap.standing_panic(tmp_path, {}, log) == ("" if known else "unreadable")
    for strict_read, answer in ((lambda: installation_stop.panic_received(tmp_path, identity, strict=True), True),
                                (lambda: installation_stop.receipt_names(tmp_path, identity), True),
                                (lambda: installation_panic(tmp_path, strict_receipt=True), False)):
        if known:
            assert strict_read() is answer
        else:
            with pytest.raises(ValueError):
                strict_read()


def test_a_start_after_a_state_recovery_takes_the_input_its_copied_receipt_names_as_panic(tmp_path, monkeypatch):
    """#5015 X2, end to end: a torn controls store recovered from its backup marks the receipt it copied
    unconfirmed. The next start neither empties that input nor resumes: no recovery step, no restart auto-resume,
    and the gates still read Panic."""
    from supervisor import worker_chat_lane
    from tests.test_state_authority import _prior

    _q, state, workers = _install_queue(tmp_path, monkeypatch)
    state.save_state(_prior())
    flag = tmp_path / "state/panic_stop.flag"
    flag.write_bytes(b"panic")
    identity = panic_input(tmp_path)
    state.update_state(lambda live: live.update({PANIC_RECEIPT: identity}), confirm=(PANIC_RECEIPT,))
    (tmp_path / "state/state.json").write_text("{", encoding="utf-8")  # torn: the next write recovers the backup
    state.update_state(lambda live: None)
    saved = json.loads((tmp_path / "state/state.json").read_text(encoding="utf-8"))
    assert saved[PANIC_RECEIPT] == identity and PANIC_RECEIPT in saved["_recovery"]["unconfirmed"]
    (tmp_path / "state/pending_restart_verify.json").write_text("{}", encoding="utf-8")
    admitted, recovered = _boot_stubs(monkeypatch, workers)
    worker_chat_lane.auto_resume_after_restart()
    assert recovered == [] and admitted == [], "neither the recovery step nor the restart's auto-resume ran"
    assert flag.read_bytes() == b"panic" and installation_panic(tmp_path)


@pytest.mark.parametrize("mark", [{"source": "backup"}, {"source": "backup", "unconfirmed": PANIC_RECEIPT}, "backup",
                                  None, {"source": "backup", "unconfirmed": []}], ids=json.dumps)
def test_a_start_proves_no_receipt_out_of_a_recovery_mark_that_lists_none(tmp_path, monkeypatch, mark):
    """#5015 F2 (Astra's re-read of round 5), through the real start: the saved controls carry a receipt naming the
    flag and a recovery mark, beside an owner's evolution stop. ``init_state`` writes that stop's controls over them.
    It used to write a mark listing nothing out of one that had no list, so the copied receipt read as known: the queue
    restore held nothing and boot emptied the flag and resumed. Only a real list that leaves the receipt out proves it
    (the last case): there the start goes on, as after any received Panic."""
    from supervisor import evolution_lifecycle, worker_chat_lane
    from tests.test_model_sleep import _cold_park
    from tests.test_state_authority import _prior

    q, state, workers = _install_queue(tmp_path, monkeypatch)
    state.save_state(_prior())
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **kw: 5.0)
    monkeypatch.setattr(state, "check_openrouter_ground_truth", lambda: None)
    monkeypatch.setitem(evolution_lifecycle._STOP_LATCH, "stopped", False)
    assert evolution_lifecycle.record_evolution_stop_intent("owner", "fixture stop")
    _cold_park(tmp_path, monkeypatch, workers, wake_after_sec=3600)
    assert q.persist_queue_snapshot(reason="before_panic")
    flag = tmp_path / "state/panic_stop.flag"
    flag.write_bytes(b"panic")
    identity = panic_input(tmp_path)
    saved = json.loads(state.STATE_PATH.read_text(encoding="utf-8"))
    state.STATE_PATH.write_text(json.dumps({**saved, PANIC_RECEIPT: identity, "_recovery": mark}), encoding="utf-8")
    known = mark == {"source": "backup", "unconfirmed": []}

    state.init_state()

    recovered_state = state.load_state()
    assert state.control_value(recovered_state, "evolution_owner_stopped") == (True, True), "the stop it does prove"
    assert state.control_value(recovered_state, PANIC_RECEIPT) == ((True, identity) if known else (False, None))
    assert installation_panic(tmp_path) is not known
    (tmp_path / "state/pending_restart_verify.json").write_text("{}", encoding="utf-8")
    admitted, recovered = _boot_stubs(monkeypatch, workers)
    workers.PENDING.clear()
    assert q.restore_pending_from_snapshot() == 1
    assert (current_stop(workers.PENDING[0]).get("release") == "owner") is not known
    worker_chat_lane.auto_resume_after_restart()
    assert (admitted, recovered) == (([7], [7]) if known else ([], []))
    assert flag.read_bytes() == b"", "received by this start, or by the one its receipt proves"


def test_the_name_holds_panic_before_its_flush(tmp_path, monkeypatch):
    """What the next start reads is in place before the slow flush an acknowledgement waits for (#5015)."""
    import os
    import threading

    from ouroboros import installation_stop

    entered, release, placed, errors = threading.Event(), threading.Event(), threading.Event(), []

    class _Os:
        def __getattr__(self, name):
            return getattr(os, name)

        @staticmethod
        def fsync(fd):
            entered.set()
            assert release.wait(5)
            os.fsync(fd)

    def write():
        try:
            installation_stop.write_panic_input(tmp_path, placed=placed.set)
        except Exception as exc:  # reported below
            errors.append(exc)

    with monkeypatch.context() as m:
        m.setattr(installation_stop, "os", _Os())
        writer = threading.Thread(target=write, name="fixture-panic-writer")
        writer.start()
        try:
            assert entered.wait(5) and placed.is_set()
            assert installation_panic(tmp_path) and (tmp_path / "state/panic_stop.flag").read_bytes() == b"panic"
        finally:
            release.set()
            writer.join(5)
    assert not errors and not writer.is_alive()


@pytest.mark.parametrize("ack", [False, True])
def test_boot_consumes_only_a_prior_generations_door_independent_of_ack(tmp_path, monkeypatch, ack):
    """Spent is only the door this start's restore held, once its holds are durable; the same door merely read
    by a start whose restore never held it lifts nothing (#5136)."""
    from supervisor import worker_chat_lane

    q, _state, _workers = _install_queue(tmp_path, monkeypatch)
    row = dr.prepare_owner_restart(tmp_path)
    assert not dr.pending_owner_restart(tmp_path)
    row.update(generation="previous", status="normal_exit_acknowledged" if ack else "prepared")
    dr._write_restart_transaction(tmp_path, row)
    assert dr.pending_owner_restart(tmp_path)["transaction_id"] == row["transaction_id"]
    worker_chat_lane.auto_resume_after_restart()
    assert not dr.active_restart_transaction(tmp_path)["door_applied_at"], "read, never held by a restore"
    assert q.restore_pending_from_snapshot() == 0
    assert dr.owner_restart_held(tmp_path)["transaction_id"] == row["transaction_id"]
    monkeypatch.setattr(q, "persist_queue_snapshot", lambda **kw: False)
    worker_chat_lane.auto_resume_after_restart()
    assert not dr.active_restart_transaction(tmp_path)["door_applied_at"]
    monkeypatch.setattr(q, "persist_queue_snapshot", lambda **kw: True)
    worker_chat_lane.auto_resume_after_restart()
    assert dr.active_restart_transaction(tmp_path)["door_applied_at"]
    assert not dr.pending_owner_restart(tmp_path) and not dr.owner_restart_held(tmp_path)


def _saved_sleep(tmp_path, monkeypatch):
    """A previous generation saved one cold sleep, a technical pause an owner Restart holds at its restore."""
    from tests.test_model_sleep import _cold_park
    from tests.test_state_authority import _prior

    q, state, workers = _install_queue(tmp_path, monkeypatch)
    state.save_state(_prior())
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **kw: 5.0)
    _cold_park(tmp_path, monkeypatch, workers, wake_after_sec=3600)
    assert q.persist_queue_snapshot(reason="before_restart")
    with monkeypatch.context() as previous:
        previous.setattr(dr, "_PROCESS_GENERATION", "previous-process")
        door = dr.prepare_owner_restart(tmp_path)
    workers.PENDING.clear()
    return q, workers, door


def test_an_owner_restart_record_the_restore_cannot_read_waits_and_only_its_held_door_is_spent(tmp_path, monkeypatch):
    """#5136 R3-11: an owner Restart record the restore cannot read is unknown, never none. The restore waits until it
    reads it and holds the restored sleep by that door, and the start spends exactly it. A door first read after that
    restore was applied to no work: it stays, and nothing resumes over it."""
    from supervisor import worker_chat_lane
    from tests.test_saved_queue_custody import _unreadable

    q, workers, door = _saved_sleep(tmp_path, monkeypatch)
    looks = []
    with monkeypatch.context() as fault:
        _unreadable(fault, dr._restart_transaction_path(tmp_path, door["transaction_id"]))

        def waiting(code, _detail):
            looks.append(code)
            fault.undo()  # readable from the next look
            return True

        assert q.restore_pending_from_snapshot(waiting=waiting) == 1
    assert looks == ["restart_record", "read"]
    stop = current_stop(workers.PENDING[0])
    assert (stop.get("release"), stop.get("door")) == ("resume", "owner_restart")
    assert dr.owner_restart_held(tmp_path)["transaction_id"] == door["transaction_id"]
    (tmp_path / "state/pending_restart_verify.json").write_text("{}", encoding="utf-8")
    admitted, recovered = _boot_stubs(monkeypatch, workers)
    worker_chat_lane.auto_resume_after_restart()
    assert dr._read_restart_transaction(tmp_path, door["transaction_id"])["door_applied_at"]
    with monkeypatch.context() as later:
        later.setattr(dr, "_PROCESS_GENERATION", "another-process")
        unapplied = dr.prepare_owner_restart(tmp_path)
    worker_chat_lane.auto_resume_after_restart()
    assert not dr._read_restart_transaction(tmp_path, unapplied["transaction_id"])["door_applied_at"]
    assert (admitted, recovered) == ([], [])


@pytest.mark.parametrize("malformed", ["pointer", "record", "status-list", "return-object"])
def test_a_malformed_restart_record_refuses_no_start_and_holds_the_restored_sleep_once(tmp_path, monkeypatch, malformed):
    """#5136 R3-01/R3-16: bytes no reader can parse prove no return and refuse no start. They may hide an owner
    Restart, so the restore holds the sleep it restores by a fresh legacy door naming no work; that start spends it,
    and the next start's restore meets no restriction."""
    from ouroboros import owner_wait, server_boot, server_entrypoint
    from ouroboros.control_actor import owner_door
    from ouroboros.task_results import STATUS_RUNNING, write_task_result
    from supervisor import worker_chat_lane
    from supervisor.events_budget import HOLD_SAVED_WORK, budget_hold_fact
    from tests._budget_pause_exact_helpers import _loop_ctx

    monkeypatch.setenv("OUROBOROS_RESTART_RECEIVER_GENERATION", "")
    monkeypatch.delenv(dr.PLANNED_RESTART_TRANSACTION_ENV, raising=False)
    q, workers, door = _saved_sleep(tmp_path, monkeypatch)
    assert dr.acknowledge_observed_restart_exit(tmp_path, supervisor_pid=os.getpid(), exit_code=42)
    prior = {**dr.active_restart_transaction(tmp_path), "transaction_id": "older-wait", "task_ids": ["question"]}
    dr._write_restart_transaction(tmp_path, prior)
    write_task_result(tmp_path, "question", STATUS_RUNNING, chat_id=1)
    ctx, loop = _loop_ctx(tmp_path, "question")
    wait = owner_wait.checkpoint_owner_wait(ctx, loop.messages, {}, {}, 1, [], set())
    owner_wait.set_owner_wait(tmp_path, "question", {**wait, "state": "waiting"})
    saved = json.loads(q.QUEUE_SNAPSHOT_PATH.read_bytes())
    saved["pending"].append({"id": "question", "attempt": 1, "task": {
        "id": "question", "type": "task", "chat_id": 1, "_attempt": 1,
        "_owner_wait_resume": {**wait, "restart_transaction_id": "older-wait"}}})
    saved["pending_count"] = len(saved["pending"])
    q.QUEUE_SNAPSHOT_PATH.write_text(json.dumps(saved), encoding="utf-8")
    if malformed == "pointer":
        active_path(tmp_path).write_bytes(b"")
    elif malformed == "record":
        dr._restart_transaction_path(tmp_path, door["transaction_id"]).write_bytes(b"{")
    else:
        active = dr.active_restart_transaction(tmp_path)
        active.update({"status": [active["status"]]} if malformed == "status-list" else
                      {"return_ids": {"sleeper": True}})
        dr._write_restart_transaction(tmp_path, active)
    server_entrypoint.release_admission_for_tests()
    try:
        assert server_entrypoint.admit_data_root(tmp_path, wait_sec=0)
        assert server_boot.restart_proof_refusal(tmp_path) == ""
    finally:
        server_entrypoint.release_admission_for_tests()
    assert dr.restart_queue_source(tmp_path) == {}
    assert q.restore_pending_from_snapshot() == 2
    by_id = {task["id"]: task for task in workers.PENDING}
    stop = current_stop(by_id["sleeper"])
    assert (stop.get("release"), stop.get("door")) == ("resume", "owner_restart")
    question = by_id["question"]
    assert budget_hold_fact(question)["reason"] == HOLD_SAVED_WORK and not question.get("_owner_wait_resume")
    assert question["_working_recovery"]["wait_id"] == wait["wait_id"]
    held = dr.owner_restart_held(tmp_path)
    assert held["generation"] == "legacy" and held["transaction_id"] != door["transaction_id"]
    assert not held["task_ids"] and not held.get("return_ids") and not held.get("carried_from")
    admitted, recovered = _boot_stubs(monkeypatch, workers)
    worker_chat_lane.auto_resume_after_restart()
    assert (admitted, recovered) == ([], []) and not dr.pending_owner_restart(tmp_path)
    assert dr.boot_door(tmp_path) == "", "spent once, it does not recur"
    with owner_door("fixture"):
        assert q.resume_budget_paused_task("question")["ok"], "Resume checks the saved wait, not the damaged grant"


@pytest.mark.parametrize("refused", [False, True])
def test_restore_after_a_received_owner_restart_keeps_the_older_body_its_restriction(tmp_path, monkeypatch, refused):
    """At the checkout boundary (or an interruption there), an older body reads the owner restriction but no grant.
    A reset proven not to touch the tree gives the original process its still-unspent receipt back."""
    from ouroboros import server_boot, server_entrypoint, store_switch
    from ouroboros.gateway import control
    from supervisor import git_ops
    from supervisor.git_ops_reset import IndexLockRefusal

    def parent_reader(root):  # 12ba7c64's pending_owner_restart, run by the older body's own generation
        row = dr.active_restart_transaction(root)
        return row if (row.get("door") == "owner_restart" and not row.get("door_applied_at")
                       and row.get("status") in {"prepared", "normal_exit_acknowledged"}
                       and (row.get("generation"), row.get("supervisor_pid")) != ("older-body", os.getpid())) else {}

    monkeypatch.setenv("OUROBOROS_RESTART_RECEIVER_GENERATION", "")
    monkeypatch.delenv(dr.PLANNED_RESTART_TRANSACTION_ENV, raising=False)
    with monkeypatch.context() as previous:
        previous.setattr(dr, "_PROCESS_GENERATION", "previous-process")
        door = dr.prepare_owner_restart(tmp_path)
    assert dr.acknowledge_observed_restart_exit(tmp_path, supervisor_pid=os.getpid(), exit_code=42)
    server_entrypoint.release_admission_for_tests()
    try:
        assert server_entrypoint.admit_data_root(tmp_path, wait_sec=0)
        assert server_boot.restart_proof_refusal(tmp_path) == ""
    finally:
        server_entrypoint.release_admission_for_tests()
    assert dr.active_restart_transaction(tmp_path)["status"] == "return_bound" and not parent_reader(tmp_path)
    before = active_path(tmp_path).read_bytes()
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(git_ops, "git_capture", lambda cmd: (0, "a" * 40, ""))
    monkeypatch.setattr(control, "_body_refusal", lambda: {})
    monkeypatch.setattr(control, "_index_lock_precondition", lambda: None)
    monkeypatch.setattr(control, "boot_checkout_refusal", lambda _repo: "")  # synthetic switch, not a checkout test
    monkeypatch.setattr("supervisor.git_ops_rescue.ignored_transition_refusal", lambda *_a, **_k: "")  # synthetic SHA, no real tree
    monkeypatch.setattr(control, "_acquire_repo_mutation_lock", lambda: (None, None))
    monkeypatch.setattr(control, "_quiesce_repo_writers", lambda reason: [])
    monkeypatch.setattr(control, "_respawn_workers_after_failed_update", lambda: None)
    restarted = []

    def switch(*args, **kwargs):
        restated = parent_reader(tmp_path)  # can be read before the checkout leaves the newer tree
        assert restated["generation"] == "legacy" and restated["transaction_id"] != door["transaction_id"]
        assert not restated["task_ids"] and not restated.get("return_ids") and not restated.get("carried_from")
        assert not dr.acknowledge_observed_restart_exit(tmp_path, supervisor_pid=os.getpid(), exit_code=42)
        with pytest.raises(OSError, match="Restore has not settled"):
            dr.restart_receipt(tmp_path)  # a concurrent queue restore waits; it doesn't apply this provisional hold
        if refused:
            fault = IndexLockRefusal(128, ["git", "reset"], stderr="index.lock")
            fault.before_tree_effects = True
            raise fault
        return True, "checkout completed", False

    from tests._workspace_git import stub_switch_target

    stub_switch_target(monkeypatch)
    monkeypatch.setattr(store_switch, "switch_or_reset", switch)
    status, payload = control.rollback_through_door("previous", door="ui_rollback",
                                                    request_restart=lambda: restarted.append(True) or True)
    if refused:
        assert (status, payload["reason"], restarted) == (409, "restore_not_applied", [])
        assert active_path(tmp_path).read_bytes() == before
        assert dr.restart_receipt(tmp_path)["returns"]["transaction_id"] == door["transaction_id"]
    else:
        assert status == 200 and payload["restarting"] and restarted == [True] and parent_reader(tmp_path)
    assert dr._read_restart_transaction(tmp_path, door["transaction_id"])["status"] == "return_bound"


def test_worker_reads_only_its_generation_and_cannot_ensure_a_daemon(tmp_path, monkeypatch):
    import multiprocessing
    from ouroboros import claudexor_daemon, config, budget_pause, model_wait
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.review_operation import operation_stop_state

    row = dr.prepare_owner_restart(tmp_path)
    monkeypatch.setattr(multiprocessing, "parent_process", lambda: SimpleNamespace(pid=row["supervisor_pid"]))
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(claudexor_daemon, "get_owned_daemon", lambda: pytest.fail("must not ensure a daemon"))
    assert dr.owner_restart_in_progress(tmp_path)
    with pytest.raises(ClaudexorUnavailable, match="restarting"):
        claudexor_daemon.ensure_owned_gateway()
    assert operation_stop_state(tmp_path, "task") == "owner_restart"
    monkeypatch.setattr(model_wait, "current_model_wait", lambda: None)
    assert budget_pause._hold_control_reason(SimpleNamespace(drive_root=tmp_path, task_id="task")) == ""
    monkeypatch.setattr(multiprocessing, "parent_process", lambda: SimpleNamespace(pid=row["supervisor_pid"] + 1))
    assert not dr.owner_restart_in_progress(tmp_path)


def _worker_restart_probe(root, output):
    from unittest.mock import patch
    from ouroboros import claudexor_daemon, config
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    config.DATA_DIR = root
    with patch.object(claudexor_daemon, "get_owned_daemon", side_effect=AssertionError("daemon reached")):
        try:
            claudexor_daemon.ensure_owned_gateway()
        except ClaudexorUnavailable as exc:
            output.put((dr.owner_restart_in_progress(root), exc.code))


@pytest.mark.parametrize("method", ["spawn", "forkserver"])
def test_a_real_worker_recognizes_its_parent_restart_before_daemon_access(tmp_path, method):
    import multiprocessing

    if method not in multiprocessing.get_all_start_methods():
        pytest.skip("start method is unavailable on this host")
    dr.prepare_owner_restart(tmp_path)
    ctx = multiprocessing.get_context(method)
    output = ctx.Queue()
    worker = ctx.Process(target=_worker_restart_probe, args=(tmp_path, output))
    worker.start()
    try:
        assert output.get(timeout=20) == (True, "owner_restart")
        worker.join(timeout=20)
        assert worker.exitcode == 0
    finally:
        if worker.is_alive():
            worker.kill()
            worker.join(timeout=20)
        output.close()
        output.join_thread()


@pytest.mark.parametrize("kind", ["flag", "byte", "panic_and_restart"])
def test_old_build_inputs_become_a_boot_door_never_panic(tmp_path, kind):
    from ouroboros.delegate_recovery import boot_door

    state = tmp_path / "state"
    state.mkdir()
    if kind != "byte":
        (state / "owner_restart_no_resume.flag").write_text("owner_restart", encoding="utf-8")
    if kind != "flag":
        (state / "panic_stop.flag").write_text(
            "panic" if kind == "panic_and_restart" else "owner_restart_no_resume", encoding="utf-8")
    assert boot_door(tmp_path) == ("panic" if kind == "panic_and_restart" else "owner_restart")
    assert installation_panic(tmp_path) is (kind == "panic_and_restart")
    assert dr.pending_owner_restart(tmp_path)["door"] == "owner_restart"
    assert not (state / "owner_restart_no_resume.flag").exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX shapes: a mode-000 file and a FIFO")
@pytest.mark.parametrize("shape", ["mode000", "folder", "fifo"])
def test_an_unreadable_input_at_boot_is_panic_and_its_restore_holds_the_work(tmp_path, monkeypatch, shape):
    """#5015 C-R5-1 (Carbon), N5-3 (Neon), round 5: an input the boot cannot read (no permission, a folder, a FIFO
    without a writer) is no legacy restart and no reason to abort the boot door. The door answers ``panic``, and the
    queue restore holds the saved work under Panic instead of failing and leaving it unrestored."""
    from tests.test_model_sleep import _cold_park
    from tests.test_state_authority import _prior

    q, state, workers = _install_queue(tmp_path, monkeypatch)
    state.save_state(_prior())
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **kw: 5.0)
    _cold_park(tmp_path, monkeypatch, workers, wake_after_sec=3600)
    assert q.persist_queue_snapshot(reason="before_panic")
    flag = tmp_path / "state/panic_stop.flag"
    if shape == "folder":
        flag.mkdir()
    elif shape == "fifo":
        os.mkfifo(flag)
    else:
        flag.write_bytes(b"panic")
        flag.chmod(0)
    try:
        if shape == "mode000" and os.access(flag, os.R_OK):
            pytest.skip("this account reads a mode-000 file")
        assert dr.boot_door(tmp_path) == "panic"
        workers.PENDING.clear()
        assert q.restore_pending_from_snapshot() == 1
        assert current_stop(workers.PENDING[0])["release"] == "owner"
    finally:
        if shape == "mode000":
            flag.chmod(0o600)


def _old_restart(root, monkeypatch, kind):
    """An old body's "restart without resuming", in its own flag (``flag``; ``link``: a link nothing can follow) or as
    the bytes of Panic's file (``byte``). The next look at a flag or at those bytes fails once (EIO), whatever call
    makes it; every later one is real, and so is every look at a ``readable`` flag."""
    import errno

    from ouroboros import installation_stop

    path = root / "state" / ("panic_stop.flag" if kind == "byte" else "owner_restart_no_resume.flag")
    if kind == "link":
        path.symlink_to(path)
        return path
    path.write_bytes(b"owner_restart_no_resume")
    failed = ["none"] if kind == "readable" else []

    def once(real):
        def look(target, *args, **kwargs):
            if not failed and Path(os.fspath(target)) == path:
                failed.append(real)
                raise OSError(errno.EIO, "fixture: one failed look", str(path))
            return real(target, *args, **kwargs)
        return look

    if kind == "byte":
        monkeypatch.setattr(installation_stop, "read_input", once(installation_stop.read_input))
    else:
        monkeypatch.setattr(os, "lstat", once(os.lstat))
        monkeypatch.setattr(Path, "stat", once(Path.stat))
    return path


@pytest.mark.parametrize("kind", ["byte", "flag", "readable", pytest.param(
    "link", marks=pytest.mark.skipif(os.name == "nt", reason="a POSIX link"))])
def test_an_old_restart_input_that_one_look_cannot_read_still_holds_the_restored_work(tmp_path, monkeypatch, kind):
    """#5015 X3 (Astra's re-read of round 5): unreadable is not absent, for either file. The door's first look at an old
    restart fails and its next one reads ordinary bytes: the restore used to go on with no door at all, or to fail and
    leave the saved work unrestored. Panic's own file holds as Panic, the old flag as a readable one does, by the
    owner's restart; the start's second look translates the input, and nothing resumes."""
    from supervisor import worker_chat_lane
    from tests.test_model_sleep import _cold_park
    from tests.test_state_authority import _prior

    q, state, workers = _install_queue(tmp_path, monkeypatch)
    state.save_state(_prior())
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **kw: 5.0)
    _cold_park(tmp_path, monkeypatch, workers, wake_after_sec=3600)
    assert q.persist_queue_snapshot(reason="before_restart")
    path = _old_restart(tmp_path, monkeypatch, kind)
    workers.PENDING.clear()
    assert q.restore_pending_from_snapshot() == 1
    stop = current_stop(workers.PENDING[0])
    assert (stop.get("release"), stop.get("door")) == (("owner", None) if kind == "byte" else ("resume", "owner_restart"))
    (tmp_path / "state/pending_restart_verify.json").write_text("{}", encoding="utf-8")
    admitted, recovered = _boot_stubs(monkeypatch, workers)
    worker_chat_lane.auto_resume_after_restart()
    assert (admitted, recovered) == ([], [])
    assert dr.active_restart_transaction(tmp_path)["door_applied_at"], "translated and received by this start"
    assert path.read_bytes() == b"" if kind == "byte" else not os.path.lexists(path)


@pytest.mark.parametrize("kind", ["byte", "flag"])
def test_a_start_resumes_nothing_over_an_old_restart_input_it_could_not_read(tmp_path, monkeypatch, kind):
    """#5015 X3: the same one failed look, in the start's resume step (its restore met no such input). It resumes
    nothing, and the input stays for the next start's look, which translates it. That door no restore held stays
    unapplied, nothing resuming over it, until a start's restore holds it and its resume step spends it (#5136)."""
    from supervisor import worker_chat_lane
    from tests.test_state_authority import _prior

    q, state, workers = _install_queue(tmp_path, monkeypatch)
    state.save_state(_prior())
    (tmp_path / "state/pending_restart_verify.json").write_text("{}", encoding="utf-8")
    admitted, recovered = _boot_stubs(monkeypatch, workers)
    path = _old_restart(tmp_path, monkeypatch, kind)
    for start in range(2):
        worker_chat_lane.auto_resume_after_restart()
        assert (admitted, recovered) == ([], []), start
        if start == 0:
            assert path.read_bytes() == b"owner_restart_no_resume" and not dr.active_restart_transaction(tmp_path)
    assert not dr.active_restart_transaction(tmp_path)["door_applied_at"], "translated, applied by no restore"
    assert q.restore_pending_from_snapshot() == 0
    worker_chat_lane.auto_resume_after_restart()
    assert (admitted, recovered) == ([], []) and dr.active_restart_transaction(tmp_path)["door_applied_at"]


@pytest.mark.parametrize("landed", [False, True], ids=["before-replace", "after-replace"])
def test_failed_skeleton_publication_restores_the_previous_pointer(tmp_path, monkeypatch, landed):
    from ouroboros import delegate_restart_records
    from ouroboros.delegate_state_sweep import sweep_settled_delegate_state

    dr.prepare_owner_restart(tmp_path, carried={"task_ids": ["saved"], "return_ids": ["saved"]})
    assert dr.acknowledge_observed_restart_exit(tmp_path, supervisor_pid=os.getpid(), exit_code=42)
    before = dr.active_restart_transaction(tmp_path)
    assert dr.restart_queue_source(tmp_path) == before  # a real selectable source to preserve
    pointer = active_path(tmp_path)
    previous_tx = dr._restart_transaction_path(tmp_path, before["transaction_id"])
    raw, previous_raw = pointer.read_bytes(), previous_tx.read_bytes()
    write = delegate_restart_records.atomic_write_json
    failed_ids = []

    def fail(path, value, **kwargs):
        if path == pointer and value["transaction_id"] != before["transaction_id"]:
            failed_ids.append(value["transaction_id"])
            if landed:
                write(path, value, **kwargs)  # the new pointer really took the name before the error
                assert pointer.read_bytes() != raw
            raise OSError("injected publication failure")
        return write(path, value, **kwargs)

    monkeypatch.setattr(delegate_restart_records, "atomic_write_json", fail)
    with pytest.raises(OSError, match="injected publication failure"):
        dr.prepare_owner_restart(tmp_path)
    assert pointer.read_bytes() == raw
    assert previous_tx.read_bytes() == previous_raw
    assert dr.active_restart_transaction(tmp_path) == before
    assert dr.restart_queue_source(tmp_path) == before
    failed_id, = failed_ids
    orphan = dr._restart_transaction_path(tmp_path, failed_id)
    assert set(pointer.parent.glob("*.json")) == {pointer, previous_tx, orphan}
    row = json.loads(orphan.read_bytes())
    assert (row["transaction_id"], row["status"], row["task_ids"]) == (failed_id, "prepared", [])
    assert not any(row.get(key) for key in ("exit_code", "return_ids", "carried_from", "carried_owner_restart"))
    assert not dr.restart_handoff_source(tmp_path, row)

    # The normal sweep may remove just the unreferenced record once it ages out, not during failure recovery.
    stamp = orphan.stat().st_mtime
    fresh = sweep_settled_delegate_state(tmp_path, retention_days=1, now=stamp)
    assert not fresh["removed"] and not fresh["errors"] and not fresh["skipped"] and orphan.exists()
    aged = sweep_settled_delegate_state(tmp_path, retention_days=1, now=stamp + 2 * 86400)
    assert aged["removed"] == [f"{orphan.parent.name}/{orphan.name}"] and not aged["errors"] and not aged["skipped"]
    assert set(pointer.parent.glob("*.json")) == {pointer, previous_tx}
    assert pointer.read_bytes() == raw and previous_tx.read_bytes() == previous_raw
    assert dr.restart_queue_source(tmp_path) == before


@pytest.mark.parametrize("status", ["prepared", "normal_exit_acknowledged"])
def test_legacy_flag_cannot_rename_an_unconsumed_update_transaction(tmp_path, status):
    from supervisor.restart_retention import prepare_restart_returns

    prepare_restart_returns(tmp_path, {}, [], transaction_id="update")
    transaction = dr.active_restart_transaction(tmp_path)
    transaction.update(status=status, return_ids=["saved"], task_ids=["saved"])
    dr._write_restart_transaction(tmp_path, transaction)
    path = dr._restart_transaction_path(tmp_path, "update")
    before = path.read_bytes()
    (tmp_path / "state/owner_restart_no_resume.flag").write_text("owner_restart", encoding="utf-8")
    assert dr.boot_door(tmp_path) == ""
    assert path.read_bytes() == before
    assert not (tmp_path / "state/owner_restart_no_resume.flag").exists()


def test_owner_update_keeps_sleep_readiness_and_returns_saved_work_after_ack(tmp_path, monkeypatch):
    import os
    import threading
    from ouroboros import server_process, server_restart
    from ouroboros.task_results import write_task_result
    from supervisor.restart_retention import prepare_restart_returns
    from supervisor.sleep_wake import wake_ready_sleepers
    from tests.test_model_sleep import _cold_park, _mail
    from tests.test_restart_saved_work import _working_run

    q, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **kw: 5.0)
    write_task_result(tmp_path, "peer", "running")
    _cold_park(tmp_path, monkeypatch, workers, senders=["peer"])
    _working_run(tmp_path, workers, "working")
    prepare_restart_returns(tmp_path, workers.RUNNING, workers.PENDING, transaction_id="update")
    monkeypatch.setattr(server_restart, "DATA_DIR", tmp_path)
    monkeypatch.setattr(server_restart, "_OWNER_STOP_BEGAN", threading.Event())
    owner = threading.Event()
    monkeypatch.setattr(server_restart, "_owner_restart_requested", owner)
    monkeypatch.setattr(server_process, "_owner_restart_requested", owner)
    monkeypatch.setattr(server_process, "_restart_requested", threading.Event())
    server_process._request_restart_exit(owner=True)
    assert owner.is_set()
    in_progress = dr.owner_restart_in_progress(tmp_path)
    assert workers.kill_workers(force=True, terminal_status="cancelled", result_reason="Managed update.",
                                stop_source="server_shutdown", retain_saved_work=True, preserve_pending=True,
                                archive_service_logs=False, reconcile_delegate_custody=False)
    assert dr.acknowledge_observed_restart_exit(tmp_path, supervisor_pid=os.getpid(), exit_code=42)
    owner.clear()  # the successor has fresh process latches; only durable stops survive
    workers.PENDING.clear()
    workers.RUNNING.clear()
    assert q.restore_pending_from_snapshot() == 2
    restored = {t["id"]: t for t in workers.PENDING}
    assert not current_stop(restored["working"])
    assert not current_stop(restored["sleeper"]), restored["sleeper"].get("_budget_pause_hold")
    _mail(tmp_path, "sleeper", "ready", sender="peer")
    assert wake_ready_sleepers(q)[0]["ok"]
    assert not in_progress


def _kept_once(source, name, literal):
    """Whether ``literal`` occurs once in ``source``, as a direct item of its one module-level tuple ``name``."""
    import ast

    tree = parse(source)
    [kept] = [node.value for node in tree.body if isinstance(node, ast.Assign)
              and [target.id for target in node.targets if isinstance(target, ast.Name)] == [name]]
    uses = [node for node in ast.walk(tree) if isinstance(node, ast.Constant) and node.value == literal]
    return isinstance(kept, ast.Tuple) and len(uses) == 1 and uses[0] in kept.elts


def test_restart_flag_names_exist_only_in_the_boot_compatibility_reader():
    import subprocess

    root = Path(__file__).resolve().parents[1]
    # Include launchers, Android and container/bootstrap scripts, not only Python owners.
    matches = subprocess.check_output([
        "git", "grep", "-l", "owner_restart_no_resume", "--", ":!tests", ":!docs", ":!*.md",
    ], cwd=root, text=True).splitlines()
    assert matches == ["ouroboros/delegate_recovery.py"]
    for directory in (root / "ouroboros", root / "supervisor"):
        for path in directory.rglob("*.py"):
            if path.name == "delegate_recovery.py":
                continue
            source = path.read_text(encoding="utf-8")
            assert "owner_restart_no_resume" not in source, path
            if path.relative_to(root).as_posix() == "supervisor/state_initialization.py":
                # Owner Reset keeps Panic's flag by name: its ``state/`` clearing skips ``_STATE_KEPT``, the one tuple
                # that holds the literal, once, and nothing else in the module names it.
                assert _kept_once(source, "_STATE_KEPT", "panic_stop.flag"), path
            elif path.name != "installation_stop.py":  # its one owner; server_control writes through it
                assert '"panic_stop.flag"' not in source, path
    assert "owner_restart_no_resume" not in (root / "server.py").read_text(encoding="utf-8")


def test_removed_history_fields_are_not_runtime_inputs_or_outputs():
    import ast

    removed = {"prior_hold", "released_reason", "stale_root_grant_id", "prior_hold_reason",
               "rebound_at", "replaced_fence_marker", "dispatchable"}
    root = Path(__file__).resolve().parents[1]
    for directory in (root / "ouroboros", root / "supervisor"):
        for path in directory.rglob("*.py"):
            names = {node.value for node in ast.walk(parse(path.read_text(encoding="utf-8")))
                     if isinstance(node, ast.Constant) and isinstance(node.value, str)}
            assert not names & removed, (path, names & removed)


def test_captured_switch_uses_the_same_panic_receipt(tmp_path):
    import runpy
    from ouroboros import body_switch, installation_stop

    state = tmp_path / "state"
    state.mkdir()
    (state / "panic_stop.flag").write_text("panic", encoding="utf-8")
    # The captured reader has only the stdlib, exactly as before product import.
    reader = runpy.run_path(installation_stop.__file__)
    assert reader["installation_panic"](tmp_path)
    (state / "state.json").write_text(json.dumps({PANIC_RECEIPT: panic_input(tmp_path)}), encoding="utf-8")
    assert not reader["installation_panic"](tmp_path)
    assert not body_switch.installation_panic(tmp_path)


@pytest.mark.parametrize("content", [b"panic", b" panic\r\n", b"\xff", b"\xef\xbb\xbfpanic", b"panic\x00", b""])
def test_one_byte_rule_and_only_a_read_error_keeps_the_installation_veto(tmp_path, monkeypatch, content):
    """Every reader: Panic exactly when the stripped bytes are ``panic``; bytes no text decoding accepts are no
    Panic and raise nothing. A read error other than absence keeps the gates' veto (#5015 R10)."""
    from supervisor import evolution_lifecycle, queue

    monkeypatch.setattr(queue, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(evolution_lifecycle, "_STOP_LATCH", {"stopped": False})
    flag = tmp_path / "state/panic_stop.flag"
    flag.parent.mkdir()
    flag.write_bytes(content)
    panic = content.strip() == b"panic"
    assert bool(panic_input(tmp_path)) is panic and installation_panic(tmp_path) is panic
    assert evolution_lifecycle.evolution_stop_reason({}) == ("panic_flag" if panic else "")
    flag.unlink()
    flag.mkdir()  # present, and no read gives its bytes
    with pytest.raises(OSError):
        panic_input(tmp_path)
    assert installation_panic(tmp_path)
    assert evolution_lifecycle.evolution_stop_reason({}) == "panic_flag_unknown"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no FIFO on this system")
@pytest.mark.parametrize("entry", ["fifo", "device", "link_to_fifo"])
@pytest.mark.parametrize("reader", ["panic_input", "installation_panic", "door_input", "import_legacy_restart"])
def test_an_input_that_is_no_regular_file_is_refused_before_it_is_read(tmp_path, reader, entry):
    """#5015 F6 (Astra): the type is checked before a byte is read, and nothing waits: a FIFO (no writer ever comes) or
    a device at the name, or behind a link there, is an input nobody can read. The gates keep it as Panic, as the shell
    beside them does; the readers that name the input raise, except the boot's legacy-restart import, which finds no
    old restart in it and answers that the Panic door stays shut (r5 C-R5-1, X3). Each read runs on its own thread, so
    one that waits fails this test instead of hanging it."""
    import threading

    from ouroboros import installation_stop

    flag = tmp_path / "state/panic_stop.flag"
    flag.parent.mkdir()
    pipe = flag if entry == "fifo" else tmp_path / "pipe"
    if entry == "device":
        flag.symlink_to(os.devnull)
    else:
        os.mkfifo(pipe)
        if entry == "link_to_fifo":
            flag.symlink_to(pipe)
    read = getattr(dr if reader == "import_legacy_restart" else installation_stop, reader)
    answers = []

    def look():
        try:
            answers.append(read(tmp_path))
        except OSError as exc:
            answers.append(type(exc))

    looking = threading.Thread(target=look, name="fixture-reader", daemon=True)
    looking.start()
    looking.join(5)
    waited = looking.is_alive()
    if waited:  # an older reader waits in its open: one writer that comes and goes ends it
        os.close(os.open(pipe, os.O_WRONLY | os.O_NONBLOCK))
        looking.join(5)
    assert not waited and not looking.is_alive()
    expected = {"installation_panic": True, "door_input": None, "import_legacy_restart": "panic"}.get(reader, OSError)
    assert answers == [expected]


@pytest.mark.parametrize("entry", [
    pytest.param("mode", marks=pytest.mark.skipif(os.name == "nt", reason="Windows reads a file of any mode")),
    "folder",  # unreadable on every system
])
def test_boot_neither_receives_nor_empties_an_input_it_cannot_read(tmp_path, monkeypatch, entry):
    """#5015 R10: boot's look at an input it cannot read ends its automatic resume there, with no receipt and no
    emptying: the input keeps holding the installation until it is read or removed."""
    from supervisor import worker_chat_lane
    from tests.test_state_authority import _prior

    _q, state, workers = _install_queue(tmp_path, monkeypatch)
    state.save_state(_prior())
    flag = tmp_path / "state/panic_stop.flag"
    (tmp_path / "state/pending_restart_verify.json").write_text("{}", encoding="utf-8")
    admitted, recovered = _boot_stubs(monkeypatch, workers)
    if entry == "folder":
        flag.mkdir()
    else:
        flag.write_bytes(b"panic")
        flag.chmod(0)
    try:
        worker_chat_lane.auto_resume_after_restart()
    finally:
        if entry == "mode":
            flag.chmod(0o644)
    assert PANIC_RECEIPT not in state.load_state() and recovered == [] and admitted == []
    assert flag.is_dir() if entry == "folder" else flag.read_bytes() == b"panic"


def test_boot_panic_keeps_sleep_and_saved_work_owner_only(tmp_path, monkeypatch):
    from ouroboros.control_actor import mind_control, owner_door
    from supervisor import worker_chat_lane
    from tests.test_model_sleep import _cold_park
    from tests.test_restart_saved_work import _working_run
    from tests.test_state_authority import _prior

    q, state, workers = _install_queue(tmp_path, monkeypatch)
    state.save_state(_prior())
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **kw: 5.0)
    _cold_park(tmp_path, monkeypatch, workers, wake_after_sec=3600)
    _working_run(tmp_path, workers, "working")
    assert q.persist_queue_snapshot(reason="before_panic")
    (tmp_path / "state/panic_stop.flag").write_text("panic", encoding="utf-8")
    workers.PENDING.clear()
    workers.RUNNING.clear()
    assert q.restore_pending_from_snapshot() == 2
    rows = {task["id"]: task for task in workers.PENDING}
    assert current_stop(rows["sleeper"])["release"] == "owner"
    assert current_stop(rows["working"])["release"] == "owner"
    assert current_stop(rows["working"])["cause"] == "panic"
    assert current_stop(rows["working"])["door"] == "panic"
    worker_chat_lane.auto_resume_after_restart()
    with mind_control("mind", "continue saved work"):
        assert q.resume_budget_paused_task("sleeper")["error"] == "panic_requires_owner_resume"
        assert q.resume_budget_paused_task("working")["error"] == "panic_requires_owner_resume"
    assert q.resume_budget_paused_task("sleeper")["error"] == "panic_requires_owner_resume"
    assert q.resume_budget_paused_task("working")["error"] == "panic_requires_owner_resume"
    assert current_stop(rows["sleeper"])["release"] == "owner"
    assert current_stop(rows["working"])["release"] == "owner"
    with owner_door("fixture"):
        assert q.resume_budget_paused_task("sleeper")["ok"]
        assert q.resume_budget_paused_task("working")["ok"]
    assert not current_stop(rows["sleeper"])
    assert not current_stop(rows["working"])


def test_android_reader_cli_recognizes_the_receipt_without_product_import(tmp_path):
    import subprocess
    import sys
    from ouroboros import installation_stop

    state = tmp_path / "state"
    state.mkdir()
    (state / "panic_stop.flag").write_text("panic", encoding="utf-8")
    command = [sys.executable, "-I", "-S", installation_stop.__file__, str(tmp_path)]

    def answer(*arguments):
        done = subprocess.run([*command, *arguments], check=False, capture_output=True, text=True)
        return done.returncode, done.stdout.strip()

    assert answer() == answer("--answer") == (0, "")
    (state / "state.json").write_text(json.dumps({PANIC_RECEIPT: panic_input(tmp_path)}), encoding="utf-8")
    assert answer("--answer") == (1, "no-panic")  # its own answer, never just exit 1 (#5015)
    assert answer() == (1, "")  # an older core-control passes this output on as its own: exit codes only (Opus R4-1)
    assert subprocess.run(command[:-1], check=False, capture_output=True).returncode == 2

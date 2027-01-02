"""Queue isolation with synthetic files and publisher state. No boot, checkout, worker or old code."""
from __future__ import annotations

import hashlib
import os
import stat
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros.utils import machine_json
from supervisor import queue, queue_return, queue_snapshot, queue_transfer_codec
from supervisor import queue_publication as publisher
from supervisor import queue_transfer as transfer
from tests._queue_transfer import (
    ALIVE,
    AWAIT_UPDATES,
    DISPATCH,
    INTENT,
    RETURN_WAIT,
    SNAP,
    _files,
    _land,
    _read,
    _receipt,
    _results,
    _verified_return,
    _wait_reader,
    _write,
)
from tests._queue_transfer import hot as hot
from tests._queue_transfer import partial as partial
from tests._queue_transfer import profile as profile
from tests._queue_transfer import readers as readers
from tests._queue_transfer import root as root

OLD = dict.fromkeys(transfer.READER_PATHS)
def test_reader_uses_the_observed_sources_and_accepts_either_home_for_the_schema(readers):
    snapshot, lane, migration, observation, exact, stops = transfer.READER_PATHS
    assert not transfer.needs_isolation(readers)
    before_update = RETURN_WAIT not in readers[snapshot] or AWAIT_UPDATES not in readers[snapshot]
    assert transfer.needs_queue_check(readers) == transfer.needs_update_check(readers) == before_update
    assert (exact, stops) == ("supervisor/exact_resume_publication.py", "ouroboros/work_stop.py")
    schema = b"QUEUE_SNAPSHOT_SCHEMA_VERSION = 2"
    relocated = {**readers, snapshot: readers[snapshot].replace(
        schema, b"from ouroboros.queue_observation import QUEUE_SNAPSHOT_SCHEMA_VERSION")}
    if schema not in readers[observation]:
        relocated[observation] += b"\n" + schema + b"\n"
    assert not transfer.needs_isolation(relocated)
    for path in readers:
        absent = {**readers, path: None}
        assert transfer.needs_isolation(absent) == (path not in (exact, stops))
        assert transfer.needs_queue_check(absent) == (path in (exact, stops))
        assert not transfer.needs_update_check(absent)
        for probe in (transfer.needs_isolation, transfer.needs_queue_check, transfer.needs_update_check):
            with pytest.raises(ValueError):
                probe({k: v for k, v in readers.items() if k != path})
    for path, phrase, replacement in ((migration, b"FORMAT_VERSION = 2", b"FORMAT_VERSION = 1"),
                                      (lane, b"consume_owner_restart(root, restart)", b"other()"),
                                      (snapshot, b"hold_stopped_queue(", b"other("),
                                      (observation, b"expand_shared(document)", b"other()")):
        changed = readers[path].replace(phrase, replacement)
        assert changed != readers[path]
        assert transfer.needs_isolation({**readers, path: changed + b"\n# " + phrase + b"\n"})
    assert transfer.needs_isolation({**OLD, snapshot: b"QUEUE_SNAPSHOT_SCHEMA_VERSION = 1",
                                     lane: b"def auto_resume_after_restart(): pass"})
    for path, token in ((exact, b"released_hold"), (stops, b"provisional_hold_id"),
                        (snapshot, b"door=sleep_hold_reason")):
        changed = readers[path].replace(token, b"other")
        assert changed != readers[path]
        files = {**readers, path: changed + b'\n"""' + token + b'"""\n'}
        assert not transfer.needs_isolation(files)
        assert transfer.needs_queue_check(files)
        assert not transfer.needs_update_check(files)


@pytest.mark.parametrize("returned,registered", [(False, False), (True, False), (False, True), (True, True)])
def test_update_reader_needs_both_operations_in_the_restore_path(readers, returned, registered):
    files = _wait_reader(readers, returned=returned, registered=registered)
    snapshot = transfer.READER_PATHS[0]
    files[snapshot] += b"\ndef elsewhere():\n    " + RETURN_WAIT + b"\n" + AWAIT_UPDATES
    if returned and registered:
        wrong = files[snapshot].replace(b"task, receipt)", b"task, task)")
        assert transfer.needs_isolation({**files, snapshot: wrong})
    assert not transfer.needs_isolation(files)
    assert transfer.needs_queue_check(files) == transfer.needs_update_check(files) == (not (returned and registered))


def _seed(root, form=1):
    state = root / "state"
    text = "Сохранённое задание. " * 80
    task = {"id": "held", "root_task_id": "held", "chat_id": 4, "_attempt": 1, "text": text,
            "admitted_dispatch": "none", "_budget_pause_hold": {"reason": "saved_work_hold", "release": "resume"},
            "metadata": {"original": text}}
    running = {"id": "started", "chat_id": 5, "_attempt": 2, "admitted_dispatch": "possible"}
    doc = {"pending": [{"id": "held", "attempt": 1, "task": task}],
           "running": [{"id": "started", "attempt": 2, "task": running}],
           "acceptance_fences": [], "budget_root_fences": [], "pending_count": 1, "running_count": 1}
    if form == 0:  # before generation, sidecars and selection
        doc["_schema_version"] = 1
        task.pop("_budget_pause_hold")
        task.pop("admitted_dispatch")
        running.pop("admitted_dispatch")
    else:
        doc.update(_schema_version=2, work_stop_format=form, generation="snapshot")
        fence = {"root_task_id": "held", "status": "paused", "fence_id": "budget"}
        doc["budget_root_fences"].append(fence)
        if form == 2:
            digest = hashlib.sha256(machine_json(text).encode("utf-8")).hexdigest()
            doc["$shared"] = {digest: text}
            task["metadata"]["original"] = task["text"] = {"$shared": digest}
        _write(state / ALIVE, {"generation": "snapshot", "heartbeats": {"started": 4}, "row_waits": {}})
        _write(state / DISPATCH, {"generation": "previous", "budget_root_fences": [fence],
                                  "members": {"held": {"id": "held", "_budget_pause_hold": task["_budget_pause_hold"]}}})
    _write(state / SNAP, doc)
    if os.name != "nt":
        (state / SNAP).chmod(0o640)
    return text


@pytest.mark.parametrize("form", [0, 1, 2])
@pytest.mark.parametrize("attempt", [False, True])
def test_round_trip_keeps_every_byte_and_mode_without_using_age_or_a_common_generation(profile, readers, form, attempt):
    state = profile / "state"
    intent = {**INTENT, **({"attempt_id": "request"} if attempt else {})}
    _write(state / "switch_intent.json", intent)
    text = _seed(profile, form)
    before = _files(profile)
    seen = transfer.observe_inputs(profile)
    assert seen == transfer.observe_inputs(profile)
    assert (seen["files"][DISPATCH] is None) == (form == 0)
    assert seen["files"][SNAP]["sha256"] == hashlib.sha256((state / SNAP).read_bytes()).hexdigest()
    transfer.check_saved_queue(profile, files=readers)
    with pytest.raises(ValueError):
        transfer.check_saved_queue(profile, files=OLD)
    assert _files(profile) == before
    step = transfer.isolate(profile, intent=intent)
    isolated = _files(profile)
    assert not any((state / name).exists() for name in (SNAP, ALIVE, DISPATCH))
    assert step == transfer.isolate(profile, intent=intent)
    transfer.validate(profile, intent=intent, step=step)
    packet = transfer.read_packet(profile, intent=intent, step=step)
    assert packet.inventory == seen["files"]
    assert packet.raw[SNAP] == before[Path(SNAP)][1]
    assert packet.snapshot["pending"][0]["task"]["text"] == text
    assert packet.snapshot["pending"][0]["task"]["metadata"]["original"] == text
    assert packet.snapshot["running"][0]["id"] == "started"
    assert _files(profile) == isolated
    transfer.abandon(profile, intent=intent)
    transfer.abandon(profile, intent=intent)
    assert _files(profile) == before
    assert transfer.observe_inputs(profile) == seen
    assert not (profile / transfer.PACKET_REL).exists()


def test_absence_is_explicit_and_cannot_hide_a_sidecar(profile):
    state = profile / "state"
    assert transfer.observe_inputs(profile)["files"] == {SNAP: None, DISPATCH: None, ALIVE: None}
    _write(state / ALIVE, {"generation": "alone"})
    before = _files(profile)
    with pytest.raises(ValueError):
        transfer.isolate(profile, intent=INTENT)
    assert _files(profile) == before


def test_empty_input_has_an_intent_bound_packet_instead_of_invented_rows(profile, readers):
    assert transfer.pending_inputs(profile, intent=INTENT) is None
    step = transfer.isolate(profile, intent=INTENT)
    assert transfer.packet_pending(profile)
    assert transfer.pending_inputs(profile, intent=INTENT) == transfer.read_packet(profile, intent=INTENT, step=step)
    assert transfer.read_packet(profile, intent=INTENT, step=step).snapshot is None
    with pytest.raises(ValueError):
        transfer.check_saved_queue(profile, files=readers)
    _seed(profile, 0)
    before = _files(profile)
    with pytest.raises(ValueError):
        transfer.abandon(profile, intent=INTENT)
    assert _files(profile) == before


@pytest.mark.parametrize("damage", ["id", "duplicate", "attempt", "chat", "format", "schema", "count",
                                    "table", "value", "reference", "alive", "pulse", "wait", "member",
                                    "member_type", "fence", "stop_root", "release", "duplicate_key",
                                    "missing_alive", "missing_dispatch"])
def test_unconfirmed_publication_never_becomes_an_empty_or_partially_moved_queue(profile, readers, damage):
    state = profile / "state"
    _seed(profile, 2)
    doc, alive, dispatch = (_read(state / name) for name in (SNAP, ALIVE, DISPATCH))
    pending = doc["pending"][0]
    if damage == "id":
        pending["id"] = "other"
    elif damage == "duplicate":
        doc["running"][0]["id"] = doc["running"][0]["task"]["id"] = "held"
        alive["heartbeats"] = {"held": 4}
    elif damage == "attempt":
        pending["task"]["_attempt"] = True
    elif damage == "chat":
        pending["task"].pop("chat_id")
    elif damage == "format":
        doc["work_stop_format"] = 2.0
    elif damage == "schema":
        doc["_schema_version"] = 3
    elif damage == "count":
        doc["pending_count"] = False
    elif damage == "table":
        del doc["$shared"]
    elif damage == "value":
        doc["$shared"][next(iter(doc["$shared"]))] = "different"
    elif damage == "reference":
        pending["task"]["text"]["$shared"] = "d" * 64
    elif damage == "alive":
        alive["generation"] = "unrelated"
    elif damage == "pulse":
        alive["heartbeats"] = {"other": 4}
    elif damage == "wait":
        alive["row_waits"]["started"] = {"awaits": [], "model_request": {}, "id": "other"}
    elif damage == "member":
        dispatch["members"]["held"]["_budget_pause_hold"]["release"] = "none"
    elif damage == "member_type":
        pending["task"]["_budget_pause"] = {"exact_continuation": True}
        dispatch["members"]["held"]["_budget_pause"] = {"exact_continuation": 1}
    elif damage == "fence":
        dispatch["budget_root_fences"][0]["fence_id"] = "earlier"
    elif damage == "stop_root":
        pending["task"]["_budget_pause_hold"]["root_task_id"] = "other"
    elif damage == "release":
        pending["task"]["_budget_pause_hold"]["release"] = "none"
        dispatch["members"]["held"]["_budget_pause_hold"]["release"] = "none"
    for name, data in ((SNAP, doc), (ALIVE, alive), (DISPATCH, dispatch)):
        _write(state / name, data)
    if damage == "duplicate_key":
        path = state / SNAP
        path.write_bytes(b'{"pending":[],' + path.read_bytes()[1:])
    if damage in ("missing_alive", "missing_dispatch"):
        (state / (ALIVE if damage == "missing_alive" else DISPATCH)).unlink()
    before = _files(profile)
    with pytest.raises(ValueError):
        transfer.check_saved_queue(profile, files=readers)
    with pytest.raises(ValueError):
        transfer.isolate(profile, intent=INTENT)
    assert _files(profile) == before


@pytest.mark.parametrize("name, broken", [
    (SNAP, b'{"pending":'),
    (SNAP, b'{"pending":[{"task":{"id":[],"chat_id":2}}],"running":[]}'),
    (SNAP, b'{"pending":[null],"running":[]}'),
    (SNAP, b'{"pending":[],"running":[],"work_stop_format":{}}'),
    (SNAP, b'{"pending":[],"running":[],"budget_root_fences":[{"status":[]}]}'),
    pytest.param(SNAP, b'{"pending":[],"running":[],"depth":' + b'[' * 5000 + b']' * 5000 + b'}', id="deep"),
    (ALIVE, b'\xff'),
    (ALIVE, b'{"generation":"snapshot","heartbeats":{"started":1e9999}}'),
    (DISPATCH, b'{"members":NaN}'),
    (DISPATCH, b'[]'),
])
def test_malformed_queue_documents_raise_value_error_before_preparation(profile, readers, name, broken):
    _seed(profile)
    (profile / "state" / name).write_bytes(broken)
    before = _files(profile)
    with pytest.raises(ValueError):
        transfer.read_inputs(profile)
    with pytest.raises(ValueError):
        transfer.check_saved_queue(profile, files=readers)
    with pytest.raises(ValueError):
        transfer.isolate(profile, intent=INTENT)
    assert _files(profile) == before and not transfer.packet_pending(profile)


def test_embedded_reference_shaped_data_is_literal(profile, readers):
    _seed(profile)
    path = profile / "state" / SNAP
    doc = _read(path)
    literal = {"$shared": "b" * 64}
    doc["pending"][0]["task"]["metadata"]["original"] = literal
    _write(path, doc)
    transfer.check_saved_queue(profile, files=readers)
    assert transfer.read_inputs(profile).snapshot["pending"][0]["task"]["metadata"]["original"] == literal


@pytest.mark.parametrize("phase", ["claim", "copy", "first_move", "last_move", "discard"])
@pytest.mark.parametrize("retry", [False, True])
def test_crash_without_a_receipt_step_is_reversible_or_resumable(profile, monkeypatch, phase, retry):
    _seed(profile, 2)
    before = _files(profile)
    point = {"claim": "_claim", "copy": "_copy", "first_move": "_move", "last_move": "_move",
             "discard": "_discard_copies"}[phase]
    original, calls = getattr(transfer, point), []

    def interrupted(*args, **kwargs):
        original(*args, **kwargs)
        calls.append(True)
        if len(calls) == (3 if phase == "last_move" else 1):
            raise OSError("interrupted")

    with monkeypatch.context() as fault:
        fault.setattr(transfer, point, interrupted)
        with pytest.raises(OSError, match="interrupted"):
            transfer.isolate(profile, intent=INTENT)
    if phase in ("claim", "copy"):
        assert all((profile / "state" / name).exists() for name in (SNAP, ALIVE, DISPATCH))
    if phase == "first_move":
        assert not (profile / "state" / SNAP).exists()
        for name in (SNAP, ALIVE, DISPATCH):
            assert (profile / transfer.PACKET_REL / (name + ".copy")).read_bytes() == before[Path(name)][1]
    if retry:
        step = transfer.isolate(profile, intent=INTENT)
        transfer.validate(profile, intent=INTENT, step=step)
    transfer.abandon(profile, intent=INTENT)
    assert _files(profile) == before


@pytest.mark.parametrize("change", ["content", "manifest", "profile", "attempt", "reason", "door", "consumed",
                                    "new_snapshot", "new_dispatch", "unrecognized", "mode"])
def test_an_unproven_reverse_move_preserves_both_sides(profile, change):
    _seed(profile)
    state, packet = profile / "state", profile / transfer.PACKET_REL
    step = transfer.isolate(profile, intent=INTENT)
    intent = dict(INTENT)
    if change == "content":
        (packet / ALIVE).write_bytes((packet / ALIVE).read_bytes() + b" ")
    elif change == "manifest":
        (packet / "manifest").write_bytes(b"{}")
    elif change == "profile":
        _write(state / "install.json", {"root": str(profile), "id": "another-install"})
    elif change in ("reason", "door", "attempt"):
        intent["attempt_id" if change == "attempt" else change] = "changed"
        _write(state / "switch_intent.json", intent)
    elif change == "consumed":
        (state / "switch_intent.json").unlink()
    elif change == "mode":
        if os.name == "nt":
            from ouroboros.platform_layer import restrict_to_owner

            original = queue_transfer_codec._read(packet / SNAP)[1]
            restrict_to_owner(str(packet / SNAP))
            changed = queue_transfer_codec._read(packet / SNAP)[1]
            assert changed["dacl"] != original["dacl"]
            assert changed == {**original, "dacl": changed["dacl"]}
        else:
            (packet / SNAP).chmod(0o600)
    elif change == "unrecognized":
        (packet / "unknown").write_bytes(b"preserve")
    else:
        _write(state / (SNAP if change == "new_snapshot" else DISPATCH), {"another": "writer"})
    before = _files(profile)
    with pytest.raises((ValueError, OSError)):
        transfer.validate(profile, intent=intent, step=step)
    with pytest.raises((ValueError, OSError)):
        transfer.abandon(profile, intent=intent)
    with pytest.raises((ValueError, OSError)):
        transfer.isolate(profile, intent=intent)
    assert _files(profile) == before
    if change == "mode" and os.name == "nt":
        assert queue_transfer_codec._read(packet / SNAP)[1] == changed


def test_only_exact_receipt_opens_the_packet_and_new_queue_stays_separate(root):
    _seed(root, 2)
    step = transfer.isolate(root, intent=INTENT)
    for wrong in (None, {}, {**step, "status": "started"}, {**step, "extra": 1}, {**step, "sha256": "0" * 64}):
        with pytest.raises(ValueError):
            transfer.validate(root, intent=INTENT, step=wrong)
    _land(root, step)
    _seed(root, 0)
    new = _files(root)
    with pytest.raises(ValueError, match="active queue"):
        transfer.validate_landed(root, intent=INTENT, step=step)
    assert transfer.read_packet(root, intent=INTENT, step=step).snapshot["_schema_version"] == 2
    assert transfer.read_inputs(root).snapshot["_schema_version"] == 1
    with pytest.raises(ValueError, match="conflicting queue attempts"):
        queue_return.before_restore(root)
    assert _files(root) == new


def test_recorded_step_binds_retries_even_after_a_partial_withdrawal(profile, monkeypatch):
    _seed(profile)
    before = _files(profile)
    step = transfer.isolate(profile, intent=INTENT)
    receipt = profile / "state/switch_receipt.json"
    _write(receipt, {"intent": INTENT, "steps": {transfer.STEP_KEY: {**step, "sha256": "b" * 64}}})
    isolated = _files(profile)
    with pytest.raises(ValueError):
        transfer.validate(profile, intent=INTENT, step=step)
    with pytest.raises(ValueError):
        transfer.abandon(profile, intent=INTENT)
    assert _files(profile) == isolated
    _write(receipt, {"intent": INTENT, "steps": {transfer.STEP_KEY: step}})
    assert transfer.isolate(profile, intent=INTENT) == step
    move = transfer._move

    def interrupted(*args):
        move(*args)
        raise OSError("interrupted")

    with monkeypatch.context() as fault:
        fault.setattr(transfer, "_move", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            transfer.abandon(profile, intent=INTENT)
    transfer.abandon(profile, intent=INTENT)
    transfer.abandon(profile, intent=INTENT)
    restored = _files(profile)
    restored.pop(Path("switch_receipt.json"))
    assert restored == before
    (profile / "state" / SNAP).unlink()
    with pytest.raises(ValueError):
        transfer.abandon(profile, intent=INTENT)
    with pytest.raises((ValueError, OSError)):
        transfer.isolate(profile, intent=INTENT)
    assert not transfer.packet_pending(profile)


@pytest.mark.skipif(os.name == "nt", reason="POSIX link fixture")
@pytest.mark.parametrize("link", ["dangling", "hard", "directory"])
def test_links_cannot_prove_an_input_or_its_absence(profile, link):
    path = profile / "state" / SNAP
    if link == "dangling":
        path.symlink_to("not-a-file")
    elif link == "hard":
        os.link(profile / "state/switch_intent.json", path)
    else:
        path.mkdir()
    with pytest.raises((OSError, ValueError)):
        transfer.observe_inputs(profile)
    with pytest.raises((OSError, ValueError)):
        transfer.isolate(profile, intent=INTENT)
    assert not transfer.packet_pending(profile)


def test_no_overwrite_even_if_a_new_row_arrives_at_the_reverse_rename(profile, monkeypatch):
    _seed(profile)
    transfer.isolate(profile, intent=INTENT)
    rename = transfer.rename_exclusive

    def return_race(source, target):
        target.write_bytes(b"new queue")
        rename(source, target)

    monkeypatch.setattr(transfer, "rename_exclusive", return_race)
    with pytest.raises(OSError):
        transfer.abandon(profile, intent=INTENT)
    assert (profile / "state" / DISPATCH).read_bytes() == b"new queue"
    assert all((profile / transfer.PACKET_REL / name).is_file() for name in (SNAP, ALIVE, DISPATCH))


def test_a_failed_read_is_not_absence_at_any_stage(profile, monkeypatch):
    _seed(profile)
    real = queue_transfer_codec.open_regular_file

    def unavailable(directory, name):
        if name == DISPATCH:
            raise PermissionError("unavailable")
        return real(directory, name)

    before = _files(profile)
    with monkeypatch.context() as fault:
        fault.setattr(queue_transfer_codec, "open_regular_file", unavailable)
        with pytest.raises(PermissionError):
            transfer.observe_inputs(profile)
        with pytest.raises(PermissionError):
            transfer.isolate(profile, intent=INTENT)
    assert _files(profile) == before
    step = transfer.isolate(profile, intent=INTENT)
    before = _files(profile)
    monkeypatch.setattr(queue_transfer_codec, "open_regular_file", unavailable)
    with pytest.raises(PermissionError):
        transfer.validate(profile, intent=INTENT, step=step)
    with pytest.raises(PermissionError):
        transfer.abandon(profile, intent=INTENT)
    assert _files(profile) == before


def test_name_and_handle_may_report_different_volume_widths(profile, monkeypatch):
    """Model Windows' different stat APIs without changing the directory's handle identity."""
    _seed(profile, 2)
    lstat = Path.lstat

    class NameStat:
        def __init__(self, info):
            self.info = info
            self.st_dev = info.st_dev ^ (1 << 32)

        def __getattr__(self, name):
            return getattr(self.info, name)

    def wide_stat(path):
        info = lstat(path)
        return NameStat(info) if path.is_relative_to(profile) and path.name in (SNAP, ALIVE, DISPATCH) else info

    monkeypatch.setattr(Path, "lstat", wide_stat)
    seen = transfer.observe_inputs(profile)
    step = transfer.isolate(profile, intent=INTENT)
    transfer.validate(profile, intent=INTENT, step=step)
    assert transfer.read_packet(profile, intent=INTENT, step=step).inventory == seen["files"]
    transfer.abandon(profile, intent=INTENT)
    assert transfer.observe_inputs(profile) == seen


def test_same_bytes_from_another_open_handle_do_not_identify_the_entry(profile, monkeypatch):
    _seed(profile)
    state = profile / "state"
    (state / "twin").write_bytes((state / SNAP).read_bytes())
    read = queue_transfer_codec.open_regular_file

    def different_handle(directory, name):
        return read(directory, "twin" if name == SNAP else name)

    monkeypatch.setattr(queue_transfer_codec, "open_regular_file", different_handle)
    with pytest.raises(ValueError, match="replaced"):
        transfer.observe_inputs(profile)


@pytest.mark.parametrize("operation", ["observe_inputs", "read_inputs", "validate", "read_packet", "abandon"])
def test_observation_refuses_an_earlier_input_replaced_during_a_later_read(profile, monkeypatch, operation):
    _seed(profile)
    kwargs, folder = {}, profile / "state"
    if operation in ("validate", "read_packet", "abandon"):
        step = transfer.isolate(profile, intent=INTENT)
        folder = profile / transfer.PACKET_REL
        kwargs["intent"] = INTENT
        if operation != "abandon":
            kwargs["step"] = step
    first = folder / SNAP
    replacement = profile / "replacement"
    replacement.write_bytes(first.read_bytes())
    original = first.stat()
    replacement.chmod(stat.S_IMODE(original.st_mode))
    os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
    read = queue_transfer_codec.open_regular_file

    def replace_first(directory, name):
        if directory == folder and name == DISPATCH:
            if os.name == "nt":  # move an open destination aside on Windows
                first.rename(profile / "previous")
            replacement.replace(first)
        return read(directory, name)

    before = _files(profile)
    monkeypatch.setattr(queue_transfer_codec, "open_regular_file", replace_first)
    with pytest.raises(ValueError, match="changed during observation"):
        getattr(transfer, operation)(profile, **kwargs)
    assert not replacement.exists() and _files(profile) == before


def test_discard_keeps_all_copies_if_an_earlier_original_changes_during_sync(profile, monkeypatch):
    _seed(profile)
    packet = profile / transfer.PACKET_REL
    discard, read = transfer._discard_copies, queue_transfer_codec.open_regular_file

    def replace_during_last_read(directory, name):
        if directory == packet and name == DISPATCH:
            (packet / SNAP).rename(profile / "previous")
            (packet / SNAP).write_bytes(b"changed")
        return read(directory, name)

    def race(directory, verified):
        with monkeypatch.context() as fault:
            fault.setattr(queue_transfer_codec, "open_regular_file", replace_during_last_read)
            discard(directory, verified)

    monkeypatch.setattr(transfer, "_discard_copies", race)
    with pytest.raises(ValueError, match="changed during observation"):
        transfer.isolate(profile, intent=INTENT)
    assert (packet / (SNAP + ".copy")).read_bytes() == (profile / "previous").read_bytes()
    assert all((packet / (name + ".copy")).exists() for name in (SNAP, ALIVE, DISPATCH))


def test_abandon_rechecks_absent_names_before_restoring_any_original(profile, monkeypatch):
    _seed(profile)
    transfer.isolate(profile, intent=INTENT)
    packet, state = profile / transfer.PACKET_REL, profile / "state"
    read = queue_transfer_codec.open_regular_file

    def reappeared(directory, name):
        if directory == packet and name == DISPATCH:
            (state / SNAP).write_bytes(b"new arrival")
        return read(directory, name)

    monkeypatch.setattr(queue_transfer_codec, "open_regular_file", reappeared)
    with pytest.raises(FileExistsError):
        transfer.abandon(profile, intent=INTENT)
    assert (state / SNAP).read_bytes() == b"new arrival"
    assert all((packet / name).exists() for name in (SNAP, ALIVE, DISPATCH))


def test_copy_must_read_back_before_the_first_move(profile, monkeypatch):
    _seed(profile)
    state = profile / "state"
    copy = transfer._copy
    before = _files(profile)

    def damaged(packet, name, raw):
        copy(packet, name, raw)
        if name == DISPATCH:
            (packet / (name + ".copy")).write_bytes(b"torn")

    monkeypatch.setattr(transfer, "_copy", damaged)
    with pytest.raises(ValueError, match="copy"):
        transfer.isolate(profile, intent=INTENT)
    assert all((state / name).read_bytes() == before[Path(name)][1] for name in (SNAP, ALIVE, DISPATCH))
    damaged_files = _files(profile)
    with pytest.raises(ValueError):
        transfer.abandon(profile, intent=INTENT)
    assert _files(profile) == damaged_files


@pytest.mark.parametrize("busy", ["lock", "writer", "closed_writer", "publisher", "unpublished", "write_failed",
                                  "capture", "admitting", "reserved", "receipt", "withdrawing", "held", "continue", "launch",
                                  "restoring", "pause_debt", "handover", "unmarked", "missing", "foreign"])
def test_freeze_never_waits_and_refuses_an_unfinished_publication(hot, monkeypatch, busy):
    root, _ = hot
    live = SimpleNamespace(is_alive=lambda: True)
    if busy == "lock":
        def acquire(blocking):
            assert blocking is False
            return False
        monkeypatch.setattr(publisher, "_PUBLISH_LOCK", SimpleNamespace(acquire=acquire))
    elif busy in ("writer", "closed_writer"):
        publisher._WRITER.thread = live
        publisher._WRITER.closed = busy == "closed_writer"
    elif busy == "publisher":
        monkeypatch.setattr(publisher, "_PUBLISHER", live)
    elif busy == "unpublished":
        publisher._STATE["revision"] += 1
    elif busy == "write_failed":
        publisher._STATE["write_failed"] = True
    elif busy == "capture":
        publisher._STATE["capture_seq"] += 1
    elif busy == "admitting":
        queue.DURABLE_ADMISSIONS["a"] = "writing"
    elif busy == "reserved":
        queue.ADMISSION_RESERVATIONS["id"] = "reservation"
    elif busy == "receipt":
        queue.UNREAD_RECEIPTS["receipt"] = "stored"
    elif busy == "withdrawing":
        queue.WITHDRAWING["id"] = "receipt"
    elif busy == "held":
        queue.PENDING[0][publisher.ADMISSION_RECEIPT_HOLD] = "unread"
    elif busy == "continue":
        publisher.CONTINUE_PUBLICATIONS["future"] = False
    elif busy == "launch":
        queue.PENDING[0]["_launch_claim"] = {"token": "unissued"}
    elif busy == "restoring":
        queue_snapshot._RESTORING[str(queue.QUEUE_SNAPSHOT_PATH)] = "owed"
    elif busy == "pause_debt":
        queue.PRIOR_DIRECT_ROOTS["retry_pausing_envelopes"] = {"door": "app_stop"}
    elif busy == "handover":
        queue.PRIOR_DIRECT_ROOTS[queue_snapshot.RESTORE_PUBLICATION] = ({}, None)
    elif busy == "unmarked":
        queue.PENDING[0]["chat_id"] = 6
    elif busy == "missing":
        queue.QUEUE_PUBLICATION = None
    elif busy == "foreign":
        doc = _read(queue.QUEUE_SNAPSHOT_PATH)
        doc["pending"][0]["task"]["chat_id"] = 6
        _write(queue.QUEUE_SNAPSHOT_PATH, doc)
    before = _files(root)
    with pytest.raises(ValueError):
        transfer.freeze(root, intent=INTENT)
    assert publisher._TRANSFER is None and _files(root) == before


def test_every_late_write_and_pulse_stops_until_proven_abandonment(hot, monkeypatch):
    root, earlier = hot
    before = _files(root)
    read = queue_transfer_codec.open_regular_file

    def read_outside_q(*args, **kwargs):
        assert not queue._queue_lock._is_owned()
        return read(*args, **kwargs)

    monkeypatch.setattr(queue_transfer_codec, "open_regular_file", read_outside_q)
    with pytest.raises(ValueError):
        transfer.isolate(root, intent=INTENT)
    transfer.freeze(root, intent=INTENT)
    transfer.freeze(root, intent=INTENT)
    assert _files(root) == before
    step = transfer.isolate(root, intent=INTENT)
    isolated = _files(root)
    assert publisher._publish(earlier) is False
    assert publisher.persist_queue_snapshot("ordinary_edit") is False
    assert publisher.publish_queue_snapshot("pre_restart_exit") is False
    assert publisher.publish_queue_changes() is False
    assert publisher._refresh_alive({}, publisher._STATE["published_seq"]) is False
    with pytest.raises(OSError):
        publisher._certify(root / "state", "wrong", {}, None)
    transfer.validate(root, intent=INTENT, step=step)
    assert _files(root) == isolated
    with pytest.raises(ValueError):
        transfer.abandon(root, intent={**INTENT, "attempt_id": "different"})
    assert publisher.publish_queue_snapshot("ordinary_edit") is False
    transfer.abandon(root, intent=INTENT)
    assert _files(root) == before
    assert publisher.publish_queue_snapshot("ordinary_edit") is True


def test_queue_rebind_cannot_revive_the_old_writer(hot):
    root, earlier = hot
    transfer.freeze(root, intent=INTENT)
    transfer.isolate(root, intent=INTENT)
    before = _files(root)
    publisher.reset()
    assert publisher.publish_queue_snapshot("ordinary_edit") is False
    assert publisher._publish(earlier) is False
    assert publisher._refresh_alive({}, 0) is False
    assert _files(root) == before


@pytest.mark.parametrize("late", ["snapshot", "pulse"])
def test_writer_that_started_before_freeze_rechecks_inside_the_publish_lock(hot, monkeypatch, late):
    root, earlier = hot
    before = _files(root)
    if late == "snapshot":
        documents = publisher._documents

        def pause_before_lock(capture):
            encoded = documents(capture)
            transfer.freeze(root, intent=INTENT)
            return encoded

        monkeypatch.setattr(publisher, "_documents", pause_before_lock)
        assert publisher._publish(earlier) is False
    else:
        def due(*_):
            transfer.freeze(root, intent=INTENT)
            return True

        monkeypatch.setattr(publisher, "_alive_due", due)
        assert publisher._refresh_alive({}, publisher._STATE["published_seq"]) is False
    assert publisher._TRANSFER is not None
    assert _files(root) == before


def test_a_new_revision_during_the_off_lock_read_prevents_freeze(hot, monkeypatch):
    root, _ = hot
    compare = transfer._matches_publication

    def move_revision(*args):
        compare(*args)
        with queue._queue_lock:
            publisher.mark_dirty_locked("later")

    monkeypatch.setattr(transfer, "_matches_publication", move_revision)
    before = _files(root)
    with pytest.raises(ValueError):
        transfer.freeze(root, intent=INTENT)
    assert publisher._TRANSFER is None and _files(root) == before


def test_replacement_after_freeze_is_no_authority_to_abandon_or_isolate(hot):
    root, _ = hot
    transfer.freeze(root, intent=INTENT)
    _seed(root, form=1)
    before = _files(root)
    with pytest.raises(ValueError):
        transfer.isolate(root, intent=INTENT)
    with pytest.raises(ValueError):
        transfer.abandon(root, intent=INTENT)
    assert publisher.publish_queue_snapshot("ordinary_edit") is False
    assert _files(root) == before


@pytest.mark.parametrize("form", [1, 2])
def test_cold_checked_switch_reads_store_before_handoff_and_files_only_after(profile, partial, monkeypatch, form):
    from ouroboros import store

    _seed(profile, form)
    _results(profile, held={}, started={"status": "running", "task_attempt": 2, "admitted_dispatch": "possible"})
    before = _files(profile)
    for name in ("supervisor.queue", "supervisor.queue_snapshot", "supervisor.queue_publication"):
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(ValueError):
        transfer.isolate(profile, intent=INTENT, check_only=True)
    transfer.check_saved_queue(profile, files=partial)
    transfer.freeze(profile, intent=INTENT, check_only=True)
    with pytest.raises(ValueError):
        transfer.isolate(profile, intent=INTENT)
    with monkeypatch.context() as closed:
        closed.setattr(store, "counted_connect", lambda *_a, **_k: pytest.fail("store reopened"))
        step = transfer.isolate(profile, intent=INTENT, check_only=True)
        assert step["mode"] == "checked" and not transfer.packet_pending(profile)
        assert _files(profile) == before
        _receipt(profile, step)
        transfer.validate(profile, intent=INTENT, step=step, check_only=True)
        for bad in ({**step, "extra": 1}, {**step, "pause_sha256": "0" * 64}):
            with pytest.raises(ValueError):
                transfer.validate(profile, intent=INTENT, step=bad, check_only=True)
        transfer.abandon(profile, intent=INTENT)
        transfer.abandon(profile, intent=INTENT)
    # A recorded no-op is evidence of those bytes, never a substitute for a new pre-export look.
    with pytest.raises(ValueError):
        transfer.isolate(profile, intent=INTENT, check_only=True)
    transfer.freeze(profile, intent=INTENT, check_only=True)
    assert transfer.isolate(profile, intent=INTENT, check_only=True) == step
    (profile / "state/switch_intent.json").unlink()
    transfer.validate_landed(profile, intent=INTENT, step=step, check_only=True)
    _seed(profile, 3 - form)
    changed = _files(profile)
    with pytest.raises(ValueError):
        transfer.validate_landed(profile, intent=INTENT, step=step, check_only=True)
    assert _files(profile) == changed


@pytest.mark.parametrize("lane", ["pending", "running"])
def test_update_wait_blocks_both_checks_even_without_a_pause(profile, readers, partial, lane):
    _seed(profile, 2)
    path = profile / "state" / SNAP
    doc = _read(path)
    wait = {"reason": "sleep", "awaits_update": "return-id"}
    doc[lane][0]["task"]["_owner_wait_resume"] = wait
    _write(path.parent / DISPATCH, {"generation": "independent", **publisher.dispatch_projection(doc)})
    digest = hashlib.sha256(machine_json(wait).encode("utf-8")).hexdigest()
    doc["$shared"][digest] = wait
    doc[lane][0]["task"]["_owner_wait_resume"] = {"$shared": digest}
    _write(path, doc)
    _results(profile, held={}, started={"status": "running", "task_attempt": 2, "admitted_dispatch": "possible"})
    before = _files(profile)
    transfer.check_saved_queue(profile, files=_wait_reader(readers, returned=True, registered=True))
    for files in (partial, _wait_reader(readers, returned=False, registered=False)):
        with pytest.raises(ValueError, match="Update wait"):
            transfer.check_saved_queue(profile, files=files)
        with pytest.raises(ValueError, match="Update wait"):
            transfer.freeze(profile, intent=INTENT, check_only=True, wait_only=transfer.needs_update_check(files))
    assert not transfer._COLD and _files(profile) == before


@pytest.mark.parametrize("resume", [{"_owner_wait_resume": {"wait_id": "ordinary"}},
                                    {"_budget_pause_resume": {"released_hold": {"reason": "saved_sleep_recovery"}}}])
def test_wait_only_keeps_ordinary_resume_and_binds_the_publication_after_handoff(profile, readers, monkeypatch, resume):
    from ouroboros import store

    _seed(profile, 1)
    path = profile / "state" / SNAP
    doc = _read(path)
    doc["running"][0]["task"].update(resume)
    _write(path, doc)
    monkeypatch.setattr(store, "counted_connect", lambda *a, **kw: pytest.fail("wait check opened the store"))
    transfer.check_saved_queue(profile, files=_wait_reader(readers, returned=False, registered=False))
    with pytest.raises(ValueError, match="check_only"):
        transfer.freeze(profile, intent=INTENT, wait_only=True)
    transfer.freeze(profile, intent=INTENT, check_only=True, wait_only=True)
    step = transfer.isolate(profile, intent=INTENT, check_only=True)
    _receipt(profile, step)
    transfer.validate(profile, intent=INTENT, step=step, check_only=True)
    transfer._COLD.clear()
    (path.parent / "switch_intent.json").unlink()
    transfer.validate_landed(profile, intent=INTENT, step=step, check_only=True)
    doc["running"][0]["task"]["_owner_wait_resume"] = {"awaits_update": "late"}
    _write(path, doc)
    with pytest.raises(ValueError):
        transfer.validate_landed(profile, intent=INTENT, step=step, check_only=True)


@pytest.mark.parametrize("wait_only", [False, True])
def test_empty_queue_cannot_swap_checks_on_retry(profile, wait_only):
    transfer.freeze(profile, intent=INTENT, check_only=True, wait_only=wait_only)
    with pytest.raises(ValueError):
        transfer.freeze(profile, intent=INTENT, check_only=True, wait_only=not wait_only)
    step = transfer.isolate(profile, intent=INTENT, check_only=True)
    _receipt(profile, step)
    transfer._COLD.clear()
    with pytest.raises(ValueError, match="receipt"):
        transfer.freeze(profile, intent=INTENT, check_only=True, wait_only=not wait_only)
    transfer.freeze(profile, intent=INTENT, check_only=True, wait_only=wait_only)
    assert transfer.isolate(profile, intent=INTENT, check_only=True) == step


@pytest.mark.parametrize("wait_only", [False, True])
def test_hot_compatibility_freezes_the_real_writer_and_rechecks_inputs(hot, monkeypatch, wait_only):
    from ouroboros import store

    root, _ = hot
    _results(root, stored={})
    connect = store.counted_connect

    def outside_q(*args, **kwargs):
        assert not queue._queue_lock._is_owned()
        return connect(*args, **kwargs)

    monkeypatch.setattr(store, "counted_connect", outside_q)
    transfer.freeze(root, intent=INTENT, check_only=True, wait_only=wait_only)
    with pytest.raises(ValueError, match="evidence"):
        transfer.freeze(root, intent=INTENT, check_only=True, wait_only=not wait_only)
    step = transfer.isolate(root, intent=INTENT, check_only=True)
    assert publisher.publish_queue_snapshot("ordinary_edit") is False
    transfer.abandon(root, intent=INTENT)
    assert publisher.publish_queue_snapshot("ordinary_edit") is True
    transfer.freeze(root, intent=INTENT, check_only=True, wait_only=wait_only)
    path = root / "state" / ALIVE
    path.write_bytes(path.read_bytes() + b" ")
    for operation, kwargs in ((transfer.validate, {"step": step}), (transfer.isolate, {})):
        with pytest.raises(ValueError):
            operation(root, intent=INTENT, check_only=True, **kwargs)
    assert not transfer.packet_pending(root)


def test_cold_pause_must_still_match_on_retry_even_when_queue_and_receipt_are_unchanged(profile):
    from ouroboros.budget_pause import exact_pause_marker

    _seed(profile)
    path = profile / "state" / SNAP
    doc = _read(path)
    pause = {"state": "paused", "task_attempt": 2, "pause_id": "cold", "pause_generation": 1,
             "exact_continuation": True, "reason": "sleep", "scope": "task", "rail": "model_sleep",
             "auto_resume": True, "source_ref": {"kind": "task_source", "task_id": "started"},
             "sleep": {"mode": "cold", "sleep_id": "first"}}
    doc["running"][0]["task"]["_budget_pause"] = exact_pause_marker(pause, default_root="started")
    _write(path, doc)
    _results(profile, held={}, started={"task_attempt": 2, "budget_pause": pause})
    transfer.freeze(profile, intent=INTENT, check_only=True)
    _receipt(profile, transfer.isolate(profile, intent=INTENT, check_only=True))
    transfer.abandon(profile, intent=INTENT)
    _results(profile, started={"task_attempt": 2, "budget_pause": {**pause, "task_attempt": 3}})
    before = _files(profile)
    with pytest.raises(ValueError):
        transfer.freeze(profile, intent=INTENT, check_only=True)
    assert _files(profile) == before


@pytest.mark.parametrize("damage", ["missing", "ahead", "warm", "provisional", "handoff", "payer", "attempt", "root"])
def test_partial_reader_cannot_take_an_unproved_pause_even_with_valid_publication(profile, partial, damage):
    from ouroboros.budget_pause import exact_pause_marker

    _seed(profile, 2)
    path = profile / "state" / SNAP
    doc = _read(path)
    task = doc["running"][0]["task"]
    pause = {"state": "paused", "task_attempt": 2, "pause_id": "park", "pause_generation": 1,
             "exact_continuation": True, "reason": "sleep", "scope": "task", "rail": "model_sleep",
             "auto_resume": False, "source_ref": {"kind": "task_source", "task_id": "started"},
             "sleep": {"mode": "warm", "sleep_id": "awake"}}
    if damage == "warm":
        task["_budget_pause"] = exact_pause_marker(pause, default_root="started")
    elif damage == "ahead":
        # Even a RUNNING snapshot without a marker can predate a later Resume of this attempt.
        pause.update(state="resume_granted", pause_generation=2, resume_generation=1, grant={
            "pause_id": "park", "pause_generation": 2, "grant_id": "second", "generation": 1,
            "authority": "explicit_resume", "released_hold": {
                "root_task_id": "started", "held_at": "earlier", "reason": "owner_restart_hold", "release": "resume"}})
    elif damage == "provisional":
        task["_budget_pause"] = {**exact_pause_marker(pause), "provisional_hold_id": "held",
                                 "provisional_grant": {"grant_id": "first"}}
    elif damage == "handoff":
        task["_budget_pause_resume"] = {"pause": exact_pause_marker(pause), "released_hold": {"reason": "saved_sleep_recovery"}}
    elif damage == "payer":
        task["metadata"] = {"budget_drive_root": str(profile / "another")}
    _write(path, doc)
    if damage != "missing":
        _results(profile, held={}, started={"status": "running", "task_attempt": 1 if damage == "attempt" else 2,
                 "root_task_id": "other" if damage == "root" else "started",
                 **({"budget_pause": pause} if damage in {"ahead", "warm"} else {})})
    before = _files(profile)
    transfer.read_inputs(profile)
    with pytest.raises(ValueError):
        transfer.check_saved_queue(profile, files=partial)
    with pytest.raises(ValueError):
        transfer.freeze(profile, intent=INTENT, check_only=True)
    assert _files(profile) == before and not transfer.packet_pending(profile)


def test_cold_recovery_recognizes_only_its_own_partial_moves(root, monkeypatch):
    _seed(root, 2)
    expected = transfer.read_inputs(root)
    move = transfer._move

    def interrupted(*args):
        move(*args)
        raise OSError("interrupted")

    with monkeypatch.context() as failure:
        failure.setattr(transfer, "_move", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            transfer.isolate(root, intent=INTENT)
    assert transfer.packet_pending(root) and not transfer.packet_pending(root, intent=INTENT)
    before = _files(root)
    assert transfer.pending_inputs(root, intent=INTENT) == expected
    for reader in (transfer.packet_pending, transfer.pending_inputs):
        with pytest.raises(ValueError, match="intent"):
            reader(root, intent={**INTENT, "reason": "another"})
    with monkeypatch.context() as closed:
        for name in ("supervisor.queue", "supervisor.queue_publication", "ouroboros.store"):
            closed.setitem(sys.modules, name, None)
        transfer.freeze(root, intent=INTENT)
        assert _files(root) == before
        step = transfer.isolate(root, intent=INTENT)
    _receipt(root, {**step, "sha256": "b" * 64})
    with pytest.raises(ValueError, match="step"):
        transfer.pending_inputs(root, intent=INTENT)
    _receipt(root, step)
    assert transfer.pending_inputs(root, intent=INTENT) == expected
    _land(root, step)
    for reader in (transfer.packet_pending, transfer.pending_inputs):
        with pytest.raises(ValueError, match="consumed"):
            reader(root, intent=INTENT)
    saved = _verified_return(root, step)
    assert saved["pending"][0]["id"] == "held" and saved["running"][0]["id"] == "started"

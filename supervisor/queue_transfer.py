"""Outgoing queue custody under the switching owner's exclusive, quiescent profile.

Freeze checks the final publication before export. After handoff use files alone.
The manifest binds the switch and all inputs, including absent ones. Verified copies
precede exclusive moves of the originals. Until consumption abandon can reverse them.
Afterwards only queue_return can retire the packet, after reconciling both queues.
"""
from __future__ import annotations

import ast
import os
import sys
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Mapping, NamedTuple

from ouroboros.contracts.schema_versions import SCHEMA_VERSION_KEY
from ouroboros.installation_stop import confirm_absent, door_input
from ouroboros.platform_file_rename import rename_exclusive
from ouroboros.temp_sweep import atomic_temp_path
from ouroboros.utils import assert_test_data_path, fsync_folder, write_owner_only_bytes
from supervisor.queue_transfer_check import (
    check_certificates, check_publication, check_unsettled_returns, expand_snapshot, verified_release,
)
from supervisor.queue_transfer_check import check_export_owner as check_export_owner
from supervisor.queue_transfer_codec import (
    _ALIVE, _DISPATCH, _INPUTS, _SNAPSHOT, _checked, _digest, _encoded, _object, _plain_dir, _read, _require,
    _sealed, _text,
)
from supervisor.work_stop_migration import FORMAT_KEY

READER_PATHS = ("supervisor/queue_snapshot.py", "supervisor/worker_chat_lane.py",
                "supervisor/work_stop_migration.py", "ouroboros/queue_observation.py",
                "supervisor/exact_resume_publication.py", "ouroboros/work_stop.py")
PACKET_REL = Path("state") / "queue_transfer"
STEP_KEY = "queue"
_MANIFEST = "manifest"


def _reader(source: bytes) -> dict[str, ast.AST]:
    """Keep top-level definitions. Never load a target module or run its declarations."""
    facts = {}
    for node in ast.parse(source.decode("utf-8-sig")).body:
        if isinstance(node, ast.FunctionDef):
            facts[node.name] = node
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            facts[node.targets[0].id] = node.value
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            facts[node.target.id] = node.value
    return facts


def _uses(function, *expressions: str, calls=(), guard="") -> bool:
    """Match small syntax trees in the named function. Strings and comments cannot stand in for code."""
    if not isinstance(function, ast.FunctionDef):
        return False
    nodes = list(ast.walk(function))
    # Keep argument identity: handoff['released_hold'] = handoff['released_hold'] proves nothing.
    wanted = ast.parse("\n".join(expressions)).body
    shapes = [node.value if isinstance(node, ast.Expr) else node for node in wanted]
    kinds = tuple({type(node) for node in shapes})
    first = guard and ast.dump(ast.parse(guard, mode="eval").body)
    return (set(calls) <= {n.func.id for n in nodes if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
            and (not first or any(isinstance(n, ast.BoolOp) and isinstance(n.op, ast.And)
                                  and ast.dump(n.values[0]) == first for n in nodes))
            and set(map(ast.dump, shapes)) <= {ast.dump(n) for n in nodes if isinstance(n, kinds)})


def _two_forms(queue, lane, stop, reader) -> bool:
    schema = "QUEUE_SNAPSHOT_SCHEMA_VERSION"
    versions = [part[schema] for part in (queue, reader) if schema in part] + [stop.get("FORMAT_VERSION")]
    fields = queue.get("_PENDING_FIELDS")
    formats = stop.get("_ACCEPTED_FORMATS")
    return (
        len(versions) >= 2 and all(isinstance(v, ast.Constant) and type(v.value) is int and v.value == 2
                                   for v in versions)
        and isinstance(stop.get("FORMAT_KEY"), ast.Constant) and stop["FORMAT_KEY"].value == FORMAT_KEY
        and isinstance(formats, ast.Call) and isinstance(formats.func, ast.Name) and formats.func.id == "frozenset"
        and not formats.keywords and len(formats.args) == 1 and isinstance(formats.args[0], ast.Set)
        and {ast.dump(item) for item in formats.args[0].elts} == {
            ast.dump(ast.Constant(value=1)), ast.dump(ast.Name(id="FORMAT_VERSION", ctx=ast.Load()))}
        and _uses(stop.get("reads_stop_format"), "return type(stamp) is int and stamp in _ACCEPTED_FORMATS",
                  "document.get(FORMAT_KEY)")
        and isinstance(fields, (ast.Tuple, ast.List))
        and {"_budget_pause_hold", "_resume_selection", "_budget_pause_resume", "_budget_pause", "_owner_wait_resume"} <= {
            node.value for node in fields.elts if isinstance(node, ast.Constant)}
        and _uses(queue.get("_look"), calls=("read_saved_queue", "normalize_for_restore"))
        and _uses(queue.get("_restore_pending"), "queue_stamp(snap, boot=True)",
                  "spend_queue_return(root, transaction, waiting)", calls=("_look", "_retain_snapshot_pending"))
        and _uses(queue.get("_retain_snapshot_pending"),
                  "return return_reader(waiting, task_id) if task_id in returning_queue else None",
                  "receipt.get('returns')", "transaction.get('queue_ids')", "transaction.get('return_ids')",
                  "receiver_revoked()", guard="read is not None",
                  calls=("hold_stopped_queue", "retained_pending", "never_started"))
        and _uses(lane.get("auto_resume_after_restart"),
                  "publish_queue_snapshot(reason='owner_restart_holds') is not True",
                  "consume_owner_restart(root, restart)", "pending_owner_restart(root)")
        and _uses(reader.get("queue_form"), "reads_stop_format(document)")
        and _uses(reader.get("read_saved_queue"), "_decoded(raw)")
        and _uses(reader.get("_decoded"), "queue_form(document)", "expand_shared(document)")
        and _uses(reader.get("queue_stamp"), "document['generation'] == stamp.get('generation')")
    )


def _warm_returns(queue, exact, stops) -> bool:
    return (
        _uses(queue.get("_retain_snapshot_pending"),
              "revoke_exact_budget_resume(task, 'restart_before_dispatch', door=sleep_hold_reason)")
        and _uses(exact.get("apply_handoff"), "handoff['released_hold'] = grant['released_hold']")
        and _uses(exact.get("restore_released_hold"), "grant.get('released_hold')", "handoff.get('released_hold')",
                  calls=("saved_warm_sleep", "_restore_hold"))
        and _uses(exact.get("_restore_hold"), calls=("declare_stop", "mark_provisional_warm_hold"))
        and _uses(exact.get("recover_unpublished_hold"), "row['grant'].get('released_hold', before)",
                  "_restore_hold(task, stop, result_root, verified_rollback=pending)",
                  calls=("provisional_warm_hold", "_current_pause", "refreshed_marker"))
        and _uses(exact.get("_current_pause"), "grant.get('released_hold')",
                  "row.get('task_attempt') == point.get('task_attempt') == (task.get('_attempt') or 1)")
        and _uses(stops.get("mark_provisional_warm_hold"), "pause['provisional_hold_id'] = _stop_identity(task, hold, None)")
        and _uses(stops.get("provisional_warm_hold"), "pause.get('provisional_hold_id')",
                  calls=("saved_warm_sleep", "_stop_identity"))
        and _uses(stops.get("declare_stop"), "pending and verified_rollback", "task['_budget_pause'].get('provisional_grant')",
                  calls=("provisional_warm_hold", "door_can_replace"))
        and _uses(stops.get("door_can_replace"), calls=("provisional_warm_hold",))
    )


@lru_cache(maxsize=1)
def _classify(sources: tuple) -> str:
    """One observation of the six files. Preserve the last proven capability on a partial read."""
    if not all(sources[:4]):
        return "isolate"
    kind = "isolate"
    try:
        queue, lane, migration, reader = map(_reader, sources[:4])
        retain = queue.get("_retain_snapshot_pending")
        updated = _uses(retain, "not panicked and returned_wait_allowed(_queue().DRIVE_ROOT, task, receipt)")
        if not _two_forms(queue, lane, migration, reader) or not (
                updated or _uses(retain, calls=("restore_owner_wait_allowed",))):
            return kind
        kind = "check"  # moving the queue alone cannot prevent a partial reader from restoring a pause
        if all(sources[4:]) and _warm_returns(queue, *map(_reader, sources[4:])):
            registered = _uses(queue.get("_restore_retained"), "await_updates(snapshot_pending)")
            settles = _uses(queue.get("_restore_pending"),
                            "receipt['returns'] = unselected(transaction, snap)",
                            "settle_return_holds(root, snap, snapshot_pending, door)")
            return "current" if updated and registered and settles else "update"
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        pass
    return kind


def _reader_kind(files: Mapping[str, bytes | None]) -> str:
    """An omitted observation is a failed probe. None is a proven absence."""
    _require(isinstance(files, Mapping) and all(path in files for path in READER_PATHS),
             "incomplete queue reader observation")
    sources = tuple(files[path] for path in READER_PATHS)
    _require(all(src is None or isinstance(src, bytes) for src in sources), "invalid queue reader observation")
    return _classify(sources)


def needs_isolation(files: Mapping[str, bytes | None]) -> bool:
    """Whether the target lacks the two-form reader or acknowledged-return path."""
    return _reader_kind(files) == "isolate"


def needs_queue_check(files: Mapping[str, bytes | None]) -> bool:
    """The target knows both forms but cannot settle every return."""
    return _reader_kind(files) in ("check", "update")


def needs_update_check(files: Mapping[str, bytes | None]) -> bool:
    """A reader with warm rollback needs only the publication check for outstanding returns."""
    return _reader_kind(files) == "update"


def _profile_path(root) -> Path:
    try:
        return Path(root).resolve(strict=True)
    except (TypeError, RuntimeError):
        raise ValueError("invalid queue profile") from None


def _state(root) -> Path:
    state = _profile_path(root) / "state"
    _plain_dir(state)
    return state


def _profile(state: Path, *, before_install=False) -> str:
    """Bind the real profile even for a cold, pre-identity installation. Never mint an identity here."""
    raw, _ = _read(state / "install.json")
    if raw is not None:
        identity = _object(raw)
        _require(_text(identity.get("id")) and identity.get("root") == str(state.parent)
                 and isinstance(identity.get("copied_from", []), list),
                 "queue transfer belongs to a different installation")
        if before_install:
            # Only an exact pre-identity receipt can match this alternative.
            # A copy or move is a new installation even if it inherited the packet.
            _require(not identity.get("copied_from"), "queue profile was copied")
            raw = None
    return _digest(_encoded([str(state.parent), state.parent.stat().st_ino, state.lstat().st_ino,
                             None if raw is None else _digest(raw)]))


def _binding(state: Path, intent: dict, *, pending: bool) -> dict:
    fields = ("target_sha", "target_ref", "requested_at", "reason", "door")
    _require(isinstance(intent, dict) and all(isinstance(intent.get(k), str) for k in fields)
             and all(_text(intent[k]) for k in ("target_sha", "requested_at", "door"))
             and ("attempt_id" not in intent or _text(intent["attempt_id"])), "invalid queue switch intent")
    encoded = _encoded(intent)
    if pending:
        raw, _ = _read(state / "switch_intent.json")
        _require(raw is not None and _encoded(_object(raw)) == encoded, "queue switch intent changed or consumed")
    return {"profile": _profile(state), "intent_sha256": _digest(encoded)}


class QueueInputs(NamedTuple):
    """A single observation. snapshot is expanded but unannotated. None is a proved absence."""
    inventory: dict
    raw: dict[str, bytes | None]
    snapshot: dict | None
    alive: dict | None
    dispatch: dict | None


def _inputs(state: Path, *, batch=None) -> tuple[dict, dict]:
    raw, inventory = {}, {}
    with ExitStack() as single:
        for name in _INPUTS:
            raw[name], inventory[name] = _read(state / name, batch=batch or single)
    return raw, inventory


def observe_inputs(root) -> dict:
    """Opaque, deterministic pre-import evidence. This proves neither custody nor absence of dispatch."""
    state = _state(root)
    return {"profile": _profile(state), "files": _inputs(state)[1]}


def _carriers(task: dict, *, stamped: bool) -> None:
    """Check only the address and wire form. A grant still needs its own independent owner on return."""
    root = task.get("root_task_id") or task["id"]
    for field in ("_budget_pause", "_budget_pause_resume", "_budget_pause_hold", "_resume_selection",
                  "_working_recovery", "_owner_wait_resume", "_seed_return"):
        carrier = task.get(field)
        if carrier is None:
            continue
        _require(isinstance(carrier, dict), "invalid queue stop or return")
        if field in ("_budget_pause", "_budget_pause_hold", "_resume_selection"):
            _require(carrier.get("root_task_id") in (None, "", root), "conflicting queue stop root")
        if field == "_budget_pause_hold" and stamped:
            _require(_text(carrier.get("reason")) and "selected" not in carrier and "release" in carrier,
                     "invalid queue hold")
            verified_release(carrier)  # leave the wire spelling intact for the dispatch certificate
        if field == "_seed_return":
            _require(carrier.get("source_task_id") == task["id"], "conflicting queue return source")


def _addresses(document: dict) -> set:
    ids, running = set(), set()
    for lane in ("pending", "running"):
        count = document.get(lane + "_count", len(document[lane]))
        _require(type(count) is int and count == len(document[lane]), "queue row count mismatch")
        for row in document[lane]:
            key, task = row.get("id"), row.get("task")
            _require(_text(key) and key not in ids and isinstance(task, dict) and task.get("id") == key,
                     "conflicting queue task addresses")
            ids.add(key)
            if lane == "running":
                running.add(key)
            attempt, inner = row.get("attempt"), task.get("_attempt")
            _require(all(v is None or type(v) is int and v > 0 for v in (attempt, inner))
                     and (attempt is None or inner is None or attempt == inner), "conflicting queue attempts")
            if "queue_return_selection" in row:
                history = row["queue_return_selection"]
                _require(lane == "running" and document.get("queue_return") and row.get("queue_return_door")
                         and (attempt or inner) and not task.get("_resume_selection")
                         and isinstance(history, dict) and _text(history.get("selected_by"))
                         and history.get("root_task_id") in (None, "", task.get("root_task_id") or key),
                         "conflicting interrupted queue selection")
            chat = task.get("chat_id")
            _require(type(chat) is int or (_text(chat) and chat.removeprefix("-").isdecimal())
                     or chat is None and isinstance(task.get("_terminalization_retry"), dict), "invalid queue room")
            for field in ("root_task_id", "parent_task_id"):
                if task.get(field) not in (None, ""):
                    _require(_text(task[field]), "invalid queue lineage")
            _carriers(task, stamped=FORMAT_KEY in document)
            _require(task.get("admitted_dispatch") in (None, "none", "possible"), "invalid dispatch evidence")
    return running


def _fences(document: dict) -> None:
    for field, statuses in (("acceptance_fences", ("active", "sealed")), ("budget_root_fences", ("active", "paused"))):
        rows = document.get(field, [])
        _require(isinstance(rows, list), "invalid queue fences")
        roots = set()
        for fence in rows:
            _require(isinstance(fence, dict) and fence.get("status") in statuses
                     and _text(root := fence.get("root_task_id")) and root not in roots, "invalid queue fence")
            roots.add(root)
            if field == "budget_root_fences":
                _require(_text(fence.get("fence_id")), "unidentified budget fence")


def _decode(raw: dict, inventory: dict) -> QueueInputs:
    """Accept a pre-generation writer's lone snapshot, or a complete certified publication."""
    try:
        return _publication(raw, inventory)
    except (AttributeError, LookupError, TypeError, RecursionError, OverflowError):
        # Even a parsed value can fail during expansion, re-encoding or projection.
        # Never copy offending task content into the switch report.
        raise ValueError("invalid queue publication shape") from None


def _publication(raw: dict, inventory: dict) -> QueueInputs:
    if raw[_SNAPSHOT] is None:
        _require(not any(v is not None for v in raw.values()), "queue publication lacks a snapshot")
        return QueueInputs(inventory, raw, None, None, None)
    doc = _object(raw[_SNAPSHOT])
    schema = doc.get(SCHEMA_VERSION_KEY, 1)
    _require(type(schema) is int and schema in (1, 2), "unknown queue schema")
    expand_snapshot(doc)
    running = _addresses(doc)
    _fences(doc)
    if schema == 1 and FORMAT_KEY not in doc and "generation" not in doc:
        _require(raw[_ALIVE] is raw[_DISPATCH] is None, "legacy queue has foreign certificates")
        return QueueInputs(inventory, raw, doc, None, None)
    _require(SCHEMA_VERSION_KEY in doc and "budget_root_fences" in doc and _text(doc.get("generation"))
             and raw[_ALIVE] is not None and raw[_DISPATCH] is not None, "uncertified queue publication")
    alive, dispatch = _object(raw[_ALIVE]), _object(raw[_DISPATCH])
    check_certificates(doc, running, alive, dispatch)
    return QueueInputs(inventory, raw, doc, alive, dispatch)


def read_inputs(root) -> QueueInputs:
    """Read the active side for reconciliation, without creating a queue or granting a start."""
    return _decode(*_inputs(_state(root)))


def _pending_directory(root, *, allow_missing_state: bool) -> Path | None:
    profile = _profile_path(root)
    owner, state = _plain_dir(profile), profile / "state"
    try:
        identity = _plain_dir(state)
    except FileNotFoundError:
        if not allow_missing_state:
            raise
        confirm_absent(state)  # first switch, before the door has written anything
        _require(owner == _plain_dir(profile), "queue profile changed")
        return None
    packet = state / PACKET_REL.name
    present = _present(packet)
    _require(identity == _plain_dir(state), "queue directory changed")
    return packet if present else None


def pending_inputs(root, *, intent) -> QueueInputs | None:
    """Read both sides of this live intent's moves, even if the step is not recorded yet."""
    packet = _pending_directory(root, allow_missing_state=False)
    if packet is None:
        return None
    state = packet.parent
    binding = _binding(state, intent, pending=True)
    current = _inspect(packet, binding, joined=True)
    recorded = _recorded_step(state, intent)
    _require(recorded is None or recorded == _step(binding, current.saved.inventory), "wrong queue receipt step")
    _require(_binding(state, intent, pending=True) == binding, "queue intent changed")
    return current.saved


def packet_pending(root, *, intent=None) -> bool:
    """Only the live intent can continue its own complete or interrupted set of moves."""
    if intent is None:
        return _pending_directory(root, allow_missing_state=True) is not None
    pending_inputs(root, intent=intent)
    return False


def _sample(state: Path, kind: str, *, preflight=True,
            cold_intent: dict | None = None) -> tuple[QueueInputs, str | None]:
    """Keep all three names stable across the pre-export observation."""
    _require(cold_intent is None or preflight, "queue export retry outside freeze")
    with ExitStack() as batch:
        saved = _decode(*_inputs(state, batch=batch))
        return saved, check_publication(state.parent, saved, kind, preflight=preflight, cold_intent=cold_intent)


def check_saved_queue(root, *, files) -> None:
    """Check an old rolling_back path. No receipt, probe or timestamp here proves an unissued task."""
    kind, state = _reader_kind(files), _state(root)
    profile = _profile(state)
    _require(not packet_pending(root), "an earlier queue transfer is open")
    saved, _ = _sample(state, kind)
    _require(saved.snapshot is None or kind != "isolate", "target needs queue isolation")
    _require(not packet_pending(root) and profile == _profile(state), "queue profile changed during check")


class _Freeze(NamedTuple):
    binding: dict
    inventory: dict
    proof: str | None
    publication: tuple | None = None
    seq: int = 0


# A cold switch has no publisher to hold its observation. The switch lock
# serializes it. A new process always has to prove compatibility for itself.
_COLD: dict[Path, _Freeze] = {}


@contextmanager
def _barrier(q, publisher):
    """Never queue behind a writer. A closed tick writer may still be writing its last offer."""
    _require(not q._queue_lock._is_owned(), "queue transfer called under Q")
    with ExitStack() as held:
        for lock in (q._queue_lock, q._DURABLE_SETTLED, publisher._WRITER.wake, publisher._PUBLISH_LOCK):
            _require(lock.acquire(False), "queue publisher busy")
            held.callback(lock.release)
        yield


def _writer_idle(publisher):
    writer = publisher._WRITER
    _require(not publisher.tick_publisher_alive() and not (writer.thread and writer.thread.is_alive())
             and writer.capture is None and writer.refresh is None, "queue writer is still live")


def _idle(q, publisher, snapshot, key: str) -> tuple:
    _writer_idle(publisher)
    # A worker's reserved launch is memory-only, even after its dispatch marks were written.
    assignment = sys.modules.get("supervisor.worker_assignment")
    unsent = getattr(assignment, "_COMMITTED_UNSENT", {})
    _require(not (q.DURABLE_ADMISSIONS or q.ADMISSION_RESERVATIONS or q.UNREAD_RECEIPTS or q.WITHDRAWING
                  or publisher.CONTINUE_PUBLICATIONS or any(
                      not isinstance(task, dict) or task.get(publisher.ADMISSION_RECEIPT_HOLD)
                      or task.get("_continuation_prepared") or task.get("_launch_claim")
                      or unsent.get(str(task.get("id")), {}).get("row") is task
                      for task in q.PENDING)), "unfinished queue admission")
    state, published = publisher._STATE, q.QUEUE_PUBLICATION
    _require(key not in snapshot._RESTORING and key not in snapshot._RESTORE_FAILED
             and not q.PRIOR_DIRECT_ROOTS.keys() & {"retry_pausing_envelopes", snapshot.RESTORE_PUBLICATION},
             "saved queue recovery is unfinished")
    _require(q.INITIALIZED and q.OWNER_PID == os.getpid() and q.QUEUE_SNAPSHOT_PATH.is_absolute()
             and str(q.QUEUE_SNAPSHOT_PATH) == key
             and isinstance(published, tuple) and len(published) == 3 and isinstance(published[1], dict)
             and published[0] == q.QUEUE_SNAPSHOT_PATH
             and not state["write_failed"] and state["revision"] == state["published"]
             and state["capture_seq"] == state["published_seq"] > 0, "queue publication unconfirmed")
    return published, state["published_seq"]


def _matches_publication(saved: QueueInputs, published: tuple) -> None:
    _require(saved.alive is not None and saved.alive["generation"] == published[2],
             "saved queue does not match this publisher")
    for name in (_SNAPSHOT, _DISPATCH):
        # _stamped appends the certificate fields to the immutable JSON already
        # held by the publisher. Compare its bytes without decoding a second queue.
        encoded = published[1].get(name)
        doc = saved.snapshot if name == _SNAPSHOT else saved.dispatch
        _require(list(doc)[-3:] == ["generation", "ts", "reason"]
                 and isinstance(encoded, str) and encoded.endswith("}")
                 and saved.raw[name].startswith(encoded[:-1].encode("utf-8") + b',"generation":'),
                 "saved queue content changed")


def _freeze_cold(state, intent, kind):
    binding = _binding(state, intent, pending=True)
    packet = state / PACKET_REL.name
    if _present(packet):
        _require(kind == "isolate", "isolation already started")
        saved, proof = _inspect(packet, binding, joined=True).saved, None
    else:
        saved, proof = _sample(state, kind, cold_intent=intent)
        _require(not _present(packet), "queue transfer appeared during freeze")
    frozen = _Freeze(binding, saved.inventory, proof)
    recorded = _recorded_step(state, intent)
    _require(recorded is None or recorded == _step(binding, saved.inventory, proof), "wrong queue receipt step")
    _require(_binding(state, intent, pending=True) == binding and not _hot(), "queue changed before freeze")
    _require(_COLD.get(state, frozen) == frozen, "different frozen queue transfer")
    _COLD[state] = frozen


def _hot() -> bool:
    if getattr(sys.modules.get("supervisor.queue"), "INITIALIZED", False):
        return True
    publisher = sys.modules.get("supervisor.queue_publication")
    if publisher is not None:
        _require(publisher._TRANSFER is None, "queue publisher changed")
        _writer_idle(publisher)
    return False


def freeze(root, *, intent, check_only=False, wait_only=False) -> None:
    """Before exporting stores. The last publication must already have succeeded.

    Sample the publication under the same locks that close it. Do the entire disk
    comparison off Q, then take the barrier only if that sample still stands.
    """
    _require(wait_only is False or wait_only is True and check_only is True, "wait_only requires check_only")
    kind = "update" if wait_only else "check" if check_only else "isolate"
    if not _hot():
        return _freeze_cold(_state(root), intent, kind)
    from supervisor import queue as q
    from supervisor import queue_publication as publisher
    from supervisor import queue_snapshot as snapshot

    _require(not q._queue_lock._is_owned(), "queue transfer called under Q")
    key = str(q.QUEUE_SNAPSHOT_PATH)
    with _barrier(q, publisher):
        published, seq = _idle(q, publisher, snapshot, key)
        armed = publisher._TRANSFER
    state = _state(root)
    _require(q.owns_live_queue(root) and q.QUEUE_SNAPSHOT_PATH == q.DRIVE_ROOT / "state" / _SNAPSHOT,
             "queue publisher belongs to another profile")
    binding = _binding(state, intent, pending=True)
    _require(state not in _COLD, "queue initialized during cold switch")
    if armed is not None:
        _require(armed.binding == binding and armed.publication is published and armed.seq == seq
                 and check_only is (armed.proof is not None), "another queue transfer is open")
        if not check_only:
            return
    _require(not _present(state / PACKET_REL.name), "another queue transfer is open")
    saved, proof = _sample(state, kind)
    _matches_publication(saved, published)
    recorded = _recorded_step(state, intent)
    _require(recorded is None or recorded == _step(binding, saved.inventory, proof), "wrong queue receipt step")
    _require(_binding(state, intent, pending=True) == binding, "queue intent changed")
    frozen = _Freeze(binding, saved.inventory, proof, published, seq)
    _require(armed is None or armed == frozen, "queue evidence changed")
    with _barrier(q, publisher):
        current, current_seq = _idle(q, publisher, snapshot, key)
        _require(current is published and seq == current_seq and publisher._TRANSFER is armed,
                 "queue changed before freeze")
        facts = publisher._STATE
        # A preparing admission can have appended a row before making its mark.
        # Compare only the in-memory containers. Do not capture, mark or publish.
        try:
            pending, running, _ = publisher._rows(q.PENDING, q.RUNNING.items(), facts["waits"])
        except (AttributeError, TypeError, KeyError, OverflowError, RecursionError):
            raise ValueError("unconfirmed live queue rows") from None
        doc = saved.snapshot
        _require(pending == doc["pending"] and running == doc["running"]
                 and list(q.ACCEPTANCE_FENCES.values()) == doc.get("acceptance_fences")
                 and list(q.BUDGET_ROOT_FENCES.values()) == doc["budget_root_fences"]
                 and list(facts["park_activity"].values()) == doc.get("park_activity", [])
                 and facts["alive_pool"] == saved.alive.get("pool")
                 and facts["alive_pulse"] == {k: v for k, v in saved.alive.items() if k not in ("generation", "ts", "pool")},
                 "live queue differs from the last publication")
        publisher._TRANSFER = frozen


def _frozen(state: Path, binding: dict, *, required: bool, withdrawing=False) -> _Freeze | None:
    """No queue imports on the cold/offline path. A hot process must have closed its writer."""
    publisher = sys.modules.get("supervisor.queue_publication")
    q = sys.modules.get("supervisor.queue")
    armed = getattr(publisher, "_TRANSFER", None)
    if state in _COLD:
        cold = _COLD[state]
        _require(not _hot() and armed is None and cold.binding == binding, "cold switch changed")
        return cold
    if armed is not None:
        _require(armed.binding == binding, "different queue switch in progress")
        _require(q is not None and q.QUEUE_PUBLICATION is armed.publication, "queue publisher changed")
        if not withdrawing:
            facts = publisher._STATE
            _require(facts["capture_seq"] == armed.seq and facts["revision"] == facts["published"]
                     and not facts["write_failed"], "queue changed during transfer")
    elif required:
        _require(not getattr(q, "INITIALIZED", False), "queue publisher was not frozen")
    return armed


def _present(path: Path) -> bool:
    try:
        path.lstat()
    except FileNotFoundError:
        confirm_absent(path)
        return False
    return True


def _manifest(binding: dict, inventory: dict) -> bytes:
    return _encoded({"format": 1, **binding, "files": inventory})


def _step(binding: dict, inventory: dict, proof: str | None = None) -> dict:
    if proof is not None:
        _require(isinstance(proof, str) and len(proof) == 64 and all(c in "0123456789abcdef" for c in proof),
                 "invalid queue check evidence")
        checked = {"mode": "checked", "pause_sha256": proof}
        return {"status": "completed", **checked, "sha256": _digest(_manifest({**binding, **checked}, inventory))}
    return {"status": "completed", "sha256": _digest(_manifest(binding, inventory))}


def _recorded_step(state: Path, intent: dict, *, landed=False) -> dict | None:
    """A crash can precede the step. Once recorded, its hash also binds every retry and withdrawal."""
    raw, _ = _read(state / "switch_receipt.json")
    if raw is None:
        return None
    receipt = _object(raw)
    _require(not landed or not receipt.get("abandonment"), "queue switch was abandoned")
    _require(_encoded(receipt.get("intent")) == _encoded(intent) and isinstance(receipt.get("steps"), dict),
             "queue switch receipt belongs to a different intent")
    steps = receipt["steps"]
    if STEP_KEY not in steps:
        return None
    _require(isinstance(steps[STEP_KEY], dict), "invalid queue switch step")
    return steps[STEP_KEY]


def _new_folder(path: Path) -> None:
    assert_test_data_path(path)
    path.mkdir(mode=0o700)
    if os.name == "nt":
        from ouroboros.platform_tcp_owner import verify_windows_owner_only_path
        verify_windows_owner_only_path(path)


@contextmanager
def _temporary(path: Path, raw: bytes):
    """Keep torn writes in ordinary disposable files in state, outside the packet."""
    stage = atomic_temp_path(path)
    write_owner_only_bytes(stage, raw)
    try:
        yield stage
    finally:
        if _present(stage) and _read(stage, private=True)[0] == raw:
            stage.unlink()


def _door(root):
    """Only restrictions cross the switch. Leave the installation inputs for their own consumer."""
    from ouroboros import delegate_recovery as recovery
    from ouroboros.delegate_restart_records import RestartLook
    from ouroboros.installation_stop import panic_input_path, read_input

    panic = door_input(root)
    _require(panic is not None, "unreadable queue stop input")
    if panic:
        return "panic"
    # The later boot_door call is the sole importer. A providerless boot can
    # commit the joined publication long before that call becomes possible.
    flag = recovery._legacy_look(root / "state" / recovery._LEGACY_RESTART_FLAG, Path.lstat)
    held = recovery._legacy_look(panic_input_path(root), read_input)
    _require(flag is not False and held is not False, "unreadable legacy restart input")
    if flag or (held and held[0] == recovery._LEGACY_RESTART_BYTE.encode()):
        return "owner_restart"
    look = RestartLook(root)
    active = look.decision()
    if active.get("door") == "owner_restart" and not active.get("door_applied_at"):
        return "owner_restart"
    return "owner_restart" if recovery._owner_restriction(look) else "app_stop"


def panic_receipt(root):
    """Identity of the last acknowledged input, including confirmed absence. No clock ordering.

    An older boot can consume the input while the packet is invisible. Its
    acknowledgement is in the primary controls, independent of the queue.
    """
    from ouroboros.installation_stop import PANIC_RECEIPT, unconfirmed_controls

    state = root / "state"
    raw = _read(state / "state.json")[0]
    if raw is None:
        confirm_absent(state / "state.last_good.json")
        return None
    controls = _object(raw)
    pending = unconfirmed_controls(controls)
    _require(pending is not None and PANIC_RECEIPT not in pending, "unconfirmed Panic receipt")
    if PANIC_RECEIPT not in controls:
        return None
    identity = controls[PANIC_RECEIPT]
    _require(isinstance(identity, dict) and all(type(identity.get(k)) is int
             for k in ("dev", "inode", "mtime_ns", "ctime_ns", "size")), "invalid Panic receipt")
    return _digest(_encoded(identity))


def seal_receipt(state, intent, step):
    """Only validate, with the matching recorded step and still-live intent, can leave this copy."""
    packet = state / PACKET_REL.name
    path = packet / "receipt"
    if not _present(path):
        evidence = _sealed(intent=intent, step=step, panic_receipt=panic_receipt(state.parent), door=_door(state.parent))
        with _temporary(packet, evidence) as stage:
            rename_exclusive(stage, path)
    fsync_folder(packet)
    receipt = _checked(_read(path, private=True)[0])
    _require(_encoded(receipt["intent"]) == _encoded(intent) and receipt["step"] == step,
             "different queue switch receipt")


def return_files(packet, binding, inventory, *, joined, batch):
    """Additional names allowed by _inspect, including on interrupted abandonment."""
    raw = _read(packet / "receipt", private=True, batch=batch)[0]
    if raw is None:
        return set()
    copy = _checked(raw)
    ack = copy.get("panic_receipt")
    _require("panic_receipt" in copy and (ack is None or isinstance(ack, str) and len(ack) == 64
             and all(c in "0123456789abcdef" for c in ack))
             and copy.get("door") in ("app_stop", "owner_restart", "panic")
             and _digest(_encoded(copy.get("intent"))) == binding["intent_sha256"]
             and _encoded(copy.get("step")) == _encoded(_step(binding, inventory)),
             "unverified queue switch receipt")
    names = {"receipt"}
    if not joined:
        for key in ("preparing", "returning", "applied"):
            if _present(packet / key):
                _plain_dir(packet / key, private=True)
                names.add(key)
        _require(len(names) <= 2, "conflicting queue return receipts")
    return names


def _claim(packet: Path, manifest: bytes) -> None:
    """An interruption leaves one private, empty or exactly reproducible claim."""
    stage = packet.with_suffix(".claim")
    if _present(stage):
        _plain_dir(stage, private=True)
        if not os.listdir(stage):
            stage.rmdir()  # a crash can precede Windows ACL setup
    if not _present(stage):
        _new_folder(stage)
        with _temporary(packet, manifest) as source:
            rename_exclusive(source, stage / _MANIFEST)
    _plain_dir(stage, private=True)
    _require(set(os.listdir(stage)) == {_MANIFEST} and _read(stage / _MANIFEST, private=True)[0] == manifest,
             "unverified queue claim")
    fsync_folder(stage)
    rename_exclusive(stage, packet)
    fsync_folder(packet.parent)


def _copy(packet: Path, name: str, raw: bytes) -> None:
    with _temporary(packet.parent / name, raw) as stage:
        rename_exclusive(stage, packet / (name + ".copy"))


class _Packet(NamedTuple):
    saved: QueueInputs
    moved: set[str]
    copies: set[str]
    binding: dict


def _inspect(packet: Path, binding: dict, *, joined: bool, sealed=False) -> _Packet:
    """Before consumption, each original has one of two addresses. Afterwards the packet stands alone."""
    _plain_dir(packet, private=True)
    moved, copies = set(), set()
    raw, inventory = {}, {}
    with ExitStack() as batch:
        manifest = _read(packet / _MANIFEST, private=True, batch=batch)[0]
        _require(manifest is not None, "queue packet lacks its manifest")
        for name in _INPUTS:
            raw[name], inventory[name] = _read(packet / name, batch=batch)
            if raw[name] is not None:
                moved.add(name)
            if joined:
                source, observed = _read(packet.parent / name, batch=batch)
                if source is not None:
                    _require(name not in moved, "a new queue file appeared")
                    raw[name], inventory[name] = source, observed
            copy = _read(packet / (name + ".copy"), private=True, batch=batch)[0]
            if copy is not None:
                _require(copy == raw[name], "queue copy no longer matches")
                copies.add(name)
        names = {_MANIFEST, *moved, *(name + ".copy" for name in copies)}
        if not joined and manifest != _manifest(binding, inventory):
            binding = {**binding, "profile": _profile(packet.parent, before_install=True)}
        names.update(return_files(packet, binding, inventory, joined=joined, batch=batch))
        _require(not sealed or "receipt" in names, "missing queue return receipt")
        _require(set(os.listdir(packet)) == names and manifest == _manifest(binding, inventory),
                 "queue packet, profile or switch intent changed")
        return _Packet(_decode(raw, inventory), moved, copies, binding)


def _move(source: Path, target: Path, expected: dict) -> None:
    """Keep the file itself (owner, permissions, timestamps) and never replace a new arrival."""
    _require(_read(source)[1] == expected, "queue original changed before move")
    rename_exclusive(source, target)
    fsync_folder(target.parent)
    fsync_folder(source.parent)
    _require(_read(target)[1] == expected, "queue original changed during move")


def _discard_copies(packet: Path, verified: _Packet) -> None:
    """The originals all read back in their final directory. Only redundant copies can leave."""
    assert_test_data_path(packet)
    # In particular, a publisher's pulse normally has no fsync. The moved
    # originals have to be durable too before retiring their synced copies.
    with ExitStack() as batch:
        for name in _INPUTS:
            if name not in verified.copies:
                continue
            directory = packet if name in verified.moved else packet.parent
            _require(_read(directory / name, batch=batch, sync=True)[1] == verified.saved.inventory[name],
                     "queue original changed")
            copy = packet / (name + ".copy")
            _require(_read(copy, private=True, batch=batch)[0] == verified.saved.raw[name], "queue copy changed")
    for name in verified.copies:
        (packet / (name + ".copy")).unlink()
    fsync_folder(packet)


def isolate(root, *, intent, check_only=False) -> dict:
    """After store handoff. Retry the same pending switch even if its step was never recorded."""
    state = _state(root)
    packet = state / PACKET_REL.name
    binding = _binding(state, intent, pending=True)
    armed = _frozen(state, binding, required=True)
    _require(check_only is (armed is not None and armed.proof is not None), "queue check was not frozen in this mode")
    if check_only:
        step = _step(binding, armed.inventory, armed.proof)
        validate(root, intent=intent, step=step, check_only=True)
        return step
    recorded = _recorded_step(state, intent)
    if recorded is not None:
        validate(root, intent=intent, step=recorded)
        return recorded
    if not _present(packet):
        # Without a freeze or a verified claim, even an absent snapshot
        # needs a first look at the independent admission sources.
        saved, _ = _sample(state, "isolate", preflight=armed is None, cold_intent=intent if armed is None else None)
        _require(armed is None or armed.inventory == saved.inventory, "queue inputs changed after freeze")
        _claim(packet, _manifest(binding, saved.inventory))
        del saved
    current = _inspect(packet, binding, joined=True)
    inventory = current.saved.inventory
    _require(armed is None or armed.inventory == inventory, "wrong frozen queue inputs")
    expected = {name for name, facts in inventory.items() if facts is not None}
    remaining = expected - current.moved
    if remaining:
        for name in _INPUTS:
            if name in expected - current.copies:
                _copy(packet, name, current.saved.raw[name])
    del current
    if remaining:
        fsync_folder(packet)
        fsync_folder(state)
        current = _inspect(packet, binding, joined=True)
        _require(current.copies == expected and current.saved.inventory == inventory
                 and expected - current.moved == remaining,
                 "queue preparation incomplete")
        del current
        for name in _INPUTS:
            if name in remaining:
                _require(_binding(state, intent, pending=True) == binding, "queue intent changed")
                _move(state / name, packet / name, inventory[name])
    verified = _inspect(packet, binding, joined=True)
    _require(verified.moved == expected and verified.saved.inventory == inventory, "queue isolation incomplete")
    fsync_folder(packet)
    fsync_folder(state)
    _discard_copies(packet, verified)
    del verified
    step = _step(binding, inventory)
    validate(root, intent=intent, step=step)
    return step


def read_packet(root, *, intent, step) -> QueueInputs:
    """The immutable side. Read the new writer independently with read_inputs."""
    state = _state(root)
    return _read_packet(state, _binding(state, intent, pending=False), step)


def _read_packet(state, binding, step, *, sealed=False):
    packet = _inspect(state / PACKET_REL.name, binding, joined=False, sealed=sealed)
    _require(not packet.copies and _encoded(step) == _encoded(_step(packet.binding, packet.saved.inventory)),
             "queue transfer step does not match")
    return packet.saved


def _check_active(state, binding, step, *, landed=False):
    """Match the exact unchanged publication. Never use this receipt to classify a different one."""
    _require(isinstance(step, dict) and step.get("pause_sha256") is not None, "missing queue check evidence")
    packet = state / PACKET_REL.name
    _require(not _present(packet), "unexpected isolated queue")
    saved = _decode(*_inputs(state))
    check_unsettled_returns(saved.snapshot)
    proof = step["pause_sha256"]
    if landed and step != _step(binding, saved.inventory, proof):
        binding = {**binding, "profile": _profile(state, before_install=True)}
    _require(not _present(packet) and step == _step(binding, saved.inventory, proof), "checked queue changed")
    return saved


def _validate(root, intent, step, *, check_only, landed):
    state = _state(root)
    if landed:
        confirm_absent(state / "switch_intent.json")
    binding = _binding(state, intent, pending=not landed)
    recorded = _recorded_step(state, intent, landed=landed)
    _require((not landed and recorded is None) or _encoded(step) == _encoded(recorded), "queue receipt step changed")
    armed = None if landed else _frozen(state, binding, required=False)
    if check_only:
        saved = _check_active(state, binding, step, landed=landed)
        _require(landed or armed is not None and armed.proof == step["pause_sha256"], "queue check not proven")
    else:
        saved = _read_packet(state, binding, step, sealed=landed)
        _require(not any(_present(state / name) for name in _INPUTS), "active queue appeared during transfer")
        if not landed and recorded is not None:
            seal_receipt(state, intent, recorded)
    if armed:
        _require(armed.inventory == saved.inventory and check_only is (armed.proof is not None),
                 "wrong frozen queue inputs")
    _require(_binding(state, intent, pending=not landed) == binding, "queue intent changed")
    _require(_recorded_step(state, intent, landed=landed) == recorded, "queue receipt step changed")
    if landed:
        confirm_absent(state / "switch_intent.json")


def validate(root, *, intent, step, check_only=False) -> None:
    """Recheck the files just before consumption. A checked switch needs this process's proof."""
    _validate(root, intent, step, check_only=check_only, landed=False)


def validate_landed(root, *, intent, step, check_only=False) -> None:
    """After consumption, before the target runs. After a new writer, reconcile via read_packet instead."""
    _validate(root, intent, step, check_only=check_only, landed=True)


def abandon(root, *, intent) -> None:
    """Before consumption only. Check both sides in full before the first reverse move."""
    state = _state(root)
    packet = state / PACKET_REL.name
    stage = packet.with_suffix(".claim")
    binding = _binding(state, intent, pending=True)
    present = _present(packet)
    armed = _frozen(state, binding, required=present, withdrawing=True)
    recorded = _recorded_step(state, intent)
    if present:
        _require(not _present(stage), "conflicting queue claims")
        _require(armed is None or armed.proof is None, "unexpected isolated queue")
        current = _inspect(packet, binding, joined=True)
        inventory = current.saved.inventory
        _require(armed is None or armed.inventory == inventory, "another queue was frozen")
        _require(recorded is None or recorded == _step(binding, inventory), "wrong queue receipt step")
        # Restore the monetary fence before placing the executable snapshot.
        for name in reversed(_INPUTS):
            if name in current.moved:
                _require(_binding(state, intent, pending=True) == binding, "queue intent changed")
                _move(packet / name, state / name, inventory[name])
        del current
        restored = _inspect(packet, binding, joined=True)
        _require(not restored.moved and restored.saved.inventory == inventory, "queue restoration incomplete")
        fsync_folder(state)
        _discard_copies(packet, restored)
        _require(_read(packet / _MANIFEST, private=True)[0] == _manifest(binding, inventory),
                 "queue manifest changed")
        # Retire the whole empty claim first. An interruption cannot leave an active
        # packet whose originals are restored but whose manifest has been removed.
        rename_exclusive(packet, stage)
        fsync_folder(state)
    elif recorded is not None and recorded.get("mode") == "checked":
        _check_active(state, binding, recorded)
    elif recorded is not None:
        # This can be an already completed withdrawal, or a lost packet.
        _require(recorded == _step(binding, _inputs(state)[1]), "queue packet and its originals are missing")
    if _present(stage):
        _plain_dir(stage, private=True)
        if os.listdir(stage):
            claim = _inspect(stage, binding, joined=True)
            _require(not claim.moved and not claim.copies, "queue claim contains original files")
            (stage / "receipt").unlink(missing_ok=True)
            (stage / _MANIFEST).unlink()
        stage.rmdir()
        fsync_folder(state)
    if armed is not None:
        _require(_binding(state, intent, pending=True) == armed.binding
                 and _inputs(state)[1] == armed.inventory, "queue not restored to its frozen publication")
        if armed.publication is None:
            del _COLD[state]
            return
        from supervisor import queue as q
        from supervisor import queue_publication as publisher

        with _barrier(q, publisher):
            _require(publisher._TRANSFER is armed and q.QUEUE_PUBLICATION is armed.publication,
                     "queue publisher changed during transfer")
            publisher._TRANSFER = None

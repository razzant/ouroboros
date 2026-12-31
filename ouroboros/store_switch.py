"""Writes the current facts in the older form before a return to code that cannot read state/current.sqlite.

A door that moves the checkout to a tree WITHOUT the store, or without the reader of a dialogue
row held by reference (UI Rollback, the automatic boot-smoke rollback, an Update replace to an
older official ref, the agent's rollback through the UI door), records an intent
(``record_switch_intent``, one decision for every door: ``switch_or_reset``) instead of
switching at once; the restart exit, after every worker is dead (``switch_at_restart`` from
``server._check_restart``), runs ``run_switch_seam``; a boot that finds a pending intent
resumes it first (``start`` -> ``resume_pending_switch``):

preflight (nothing moves on failure; a refusal is a normal restart on the current code
plus a reason for the owner) -> phase ``exporting`` in every store -> facts
(``store_import.export_facts`` per root) -> money (``usage_store.export_journal`` when the
target lacks ``usage_store.py``), idempotent through the switch receipt -> handles (the packing stage
restores every retained checkpoint prefix) -> threads, dialogue and wake transitions (each step only for a
target without that reader; ``wake_transitions`` writes the accepted wake chain in the form an older body
reads) -> fsync -> ``export.status=completed``
+ receipt -> the intent is CONSUMED -> the stores are retired -> the SAME switching owner
the door used to call runs (``switching_owner``, bound to the intent's target and reason;
HEAD is verified against the target after it returns) -> the caller exits 42 or re-execs. A
death after the consume and before the switch leaves the new code with a completed export:
the next boot finds no intent and a retired store, re-imports from the complete export and
tells the owner the switch did not happen. An unconfirmed stop of a writer refuses the
switch, never hangs. The switch receipt (``meta`` and ``state/switch_receipt.json``)
records every completed step and the files it wrote or retired; abandonment after a
partial export restores BOTH authorities.

Boot opens the import window on the calling thread before HTTP starts. One thread
resumes a pending switch, requesting restart if switched, otherwise imports in service
mode. Only publication closes the window; failures and switches keep writes migrating
and task reads at 503 for the process lifetime. Supervisor/recovery require publication;
providerless steps run after publication or are dropped. The restart door shares the
kill census that body_adoption.arm uses; it refuses any unconfirmed stop.
Failed outcomes remain in switch_progress.json until the supervisor's startup notice
can reach a bound owner after publication; each successful send durably marks reported.
"""

from __future__ import annotations

import logging
import os
import pathlib
import re
import shutil
import sqlite3
import subprocess
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from ouroboros import evidence_packs, store, store_bindings, store_import, task_source_export, task_source_store, usage_store
from ouroboros.git_observation import TargetReadError, host_git_env, local_git_objects, read_target_files
from ouroboros.git_selection import BootCheckoutUnverified, require_local_git_environment
from ouroboros.launch_roots import packaged_body, packaged_commit
from ouroboros.store import EXPORTING, GENERATION_KEY, PUBLISHED, RETIRED, supervisor_row, utc_stamp as _stamp
from ouroboros.usage_ledger import LEDGER_REL, UsageAccountingError
from ouroboros.utils import JsonDamaged, atomic_write_json, read_json_dict, read_json_strict, utc_now_iso

log = logging.getLogger(__name__)

INTENT_REL = pathlib.Path("state/switch_intent.json")
RECEIPT_REL = pathlib.Path("state/switch_receipt.json")
PROGRESS_REL = pathlib.Path("state/switch_progress.json")
DOORS = ("ui_rollback", "vcs_rollback", "boot_smoke_rollback", "update_replace")
_NOTICE_PHASES = ("refused", "switch_failed", "switch_not_performed")
Owner = Callable[[Dict[str, Any]], Tuple[bool, str]]


class UnappliedCheckout(NamedTuple):
    """An ordinary failed outcome with the producer's proof no checkout step took effect."""

    ok: bool
    message: str
    before_tree_effects = True


class SwitchIntentPending(RuntimeError):
    """``record_switch_intent`` refused before writing: the earlier intent stays its own door's."""

    before_tree_effects = True


class UnappliedSwitch(NamedTuple):
    """The same switch result shape, preserving proof of refusal before tree effects."""

    ok: bool
    message: str
    deferred: bool
    before_tree_effects = True


class UnreadableSwitch(UnappliedSwitch):
    """The message carries Git diagnostics for recovery and the caller's Details."""


class ResetRecordError(TargetReadError):
    """The current profile cannot say whether the target must finish a Reset."""


def _progress(root: pathlib.Path, phase: str, **facts: Any) -> None:
    outcomes = (read_json_dict(root / PROGRESS_REL) or {}).get("outcomes", [])
    current = {"phase": phase, "at": utc_now_iso(), **facts}
    if phase in _NOTICE_PHASES:
        outcomes.append({**current, "reported": False})
    atomic_write_json(root / PROGRESS_REL, {**current, "outcomes": outcomes}, fsync=True)
    supervisor_row(root, "storage_switch", {"phase": phase, **facts})


def startup_notice(root: Any) -> None:
    """After publication and owner binding, deliver every unreported failed switch outcome (never raises)."""
    try:
        from supervisor.state import load_state

        owner_chat = int(load_state().get("owner_chat_id") or 0)
        if owner_chat and store.store_ready(root):
            report_outcomes(pathlib.Path(root), owner_chat)
            notice, said = store_bindings.owed_notice_parts(root)
            if notice:
                from supervisor.message_bus import send_with_budget

                send_with_budget(owner_chat, notice, role="system", system_type="storage_switch_notice",
                                 require_write=True, progress_meta=said)
                store_bindings.notice_told(root)
    except Exception:
        log.warning("Storage switch notice remains owed", exc_info=True)


def report_outcomes(root: pathlib.Path, owner_chat_id: int) -> None:
    """Deliver retained failed outcomes once through the startup-notice seam, then fsync reported.

    The caller supplies a bound owner after publication. A failed send remains owed.
    Like other startup notices, a death between sending and marking may repeat a line.
    """
    from ouroboros.host_notice import VERSION_SWITCH_CAUSES, VERSION_SWITCH_DOORS, VERSION_SWITCH_NO_CAUSE, fields, version_switch_copy
    from supervisor.message_bus import send_with_budget

    progress = read_json_dict(root / PROGRESS_REL) or {}
    if "outcomes" not in progress and progress.get("phase") in _NOTICE_PHASES:
        # A failure recorded by the previous body also owes its first notice.
        intent = (read_json_dict(root / RECEIPT_REL) or {}).get("intent", {})
        progress["outcomes"] = [{**progress, "intent": intent, "reported": False}]
    for outcome in progress.get("outcomes", []):
        if outcome.get("reported"):
            continue
        intent = outcome.get("intent") or {}
        door = VERSION_SWITCH_DOORS.get(intent.get("door"), "Version switch")
        target = intent.get("target_ref") or intent.get("target_sha") or "the requested version"
        # A typed cause is said in words; no recorded cause at all is the host's own sentence; any other text (Git's
        # output) is the notice's detail, whole, beside the target.
        reason, message = str(outcome.get("reason") or ""), str(outcome.get("message") or "")
        cause = VERSION_SWITCH_CAUSES.get(reason) or ("" if reason or message else VERSION_SWITCH_NO_CAUSE)
        raw = message if reason in VERSION_SWITCH_CAUSES else "; ".join(part for part in (reason, message) if part)
        if len(lines := raw.splitlines()) > 1:  # Git's whole output stays in this outcome's own record, never overwritten
            raw = f"{' '.join(lines[0].split())} (whole message: {PROGRESS_REL}, outcome at {outcome.get('at') or 'unknown'})"
        retry = (intent.get("door") in ("ui_rollback", "update_replace")
                 and reason not in ("missing_constitution", "reset_record_unreadable"))
        send_with_budget(owner_chat_id, version_switch_copy(door, cause), role="system", system_type="storage_switch_notice", require_write=True,
                         progress_meta=fields("version_switch_refused", details=f"{door} to {target}" + (f": {raw}" if raw else ""),
                                              step="press_again" if retry else ""))
        outcome["reported"] = utc_now_iso()
        atomic_write_json(root / PROGRESS_REL, progress, fsync=True)



def record_switch_intent(root: Any, *, target_sha: str, target_ref: str, reason: str, door: str,
                         attempt_id: str = "") -> Dict[str, Any]:
    """The door's record of the switch it wants; write-once until consumed or refused. A door's ``attempt_id`` (an
    Update replace's) binds the seam's refusal record to that attempt (``refused_switch``)."""
    root = pathlib.Path(root)
    if door not in DOORS:
        raise ValueError(f"unknown switch door: {door}")
    if (root / INTENT_REL).exists():
        raise SwitchIntentPending(f"a switch intent is already recorded: {root / INTENT_REL}")
    intent = {"target_sha": str(target_sha), "target_ref": str(target_ref), "reason": str(reason), "door": door,
              "requested_at": utc_now_iso(), **({"attempt_id": str(attempt_id)} if attempt_id else {})}
    atomic_write_json(root / INTENT_REL, intent, fsync=True)
    return intent


def read_switch_intent(root: Any, *, strict: bool = False) -> Optional[Dict[str, Any]]:
    return (read_json_strict if strict else read_json_dict)(pathlib.Path(root) / INTENT_REL)


def _refused_intent_path(root: pathlib.Path, attempt_id: Any) -> Optional[pathlib.Path]:
    """The one name ``_refuse`` gives an intent naming ``attempt_id`` when it sets it aside unconsumed."""
    attempt = str(attempt_id or "")
    return root / INTENT_REL.with_name(f"{INTENT_REL.stem}.refused-{attempt}.json") if attempt.isalnum() else None


def refused_switch(root: Any, door: str, attempt_id: Any, target_sha: str | None = None) -> Optional[Dict[str, Any]]:
    """The intent ``door`` recorded for ``attempt_id`` as ``_refuse`` set it aside, or ``None``. That atomic rename,
    synced before any later write, happens only before an intent is consumed, so no switching owner ever received
    it. An unreadable or inconsistent record at this attempt's own address must hold recovery."""
    path = _refused_intent_path(pathlib.Path(root), attempt_id)
    intent = read_json_strict(path) if path is not None else None
    if intent is not None and (intent.get("door") != door or intent.get("attempt_id") != attempt_id
                               or not intent.get("target_sha")
                               or (target_sha is not None and intent["target_sha"] != target_sha)):
        raise JsonDamaged(f"{path} does not identify this switch")
    return intent


def _receipt(root: pathlib.Path, intent: Dict[str, Any]) -> Dict[str, Any]:
    """The receipt of THIS intent (by target and request time); a fresh one otherwise."""
    kept = read_json_dict(root / RECEIPT_REL) or {}
    same = {key: kept.get("intent", {}).get(key) for key in ("target_sha", "requested_at")} == {
        key: intent.get(key) for key in ("target_sha", "requested_at")}
    return kept if same else {"intent": intent, "attempts": 0, "steps": {}, "export": {}}


def _write_receipt(root: pathlib.Path, receipt: Dict[str, Any]) -> None:
    atomic_write_json(root / RECEIPT_REL, receipt, fsync=True)
    try:
        with store.open_store(root, write=True, service=True) as txn:
            txn.set_meta("switch_receipt", receipt)
    except store.StoreError:
        pass  # a retired or absent store: the file is the receipt


def target_file_bytes(repo_dir: Any, sha: str, rel: str) -> Optional[bytes]:
    """The commit's bytes, None for a proven absence, TargetReadError for an incomplete observation."""
    return read_target_files(repo_dir, sha, (rel,))[rel]


_STORE_FILES = (
    "ouroboros/store.py", "ouroboros/usage_store.py", "ouroboros/evidence_packs.py", "ouroboros/dialogue_store.py",
)
_BINDINGS_READER = "ouroboros/store_bindings.py"
_RESET_READER = "supervisor/state_initialization.py"
_RESTART_READER = "ouroboros/delegate_restart_records.py"


def _switch_needs(files: Mapping[str, bytes | None]) -> dict[str, bool]:
    """Only a proven absence, or a dialogue store without the current thread marker, calls for export."""
    from ouroboros.dialogue_store import THREAD_FORMAT

    dialogue = files["ouroboros/dialogue_store.py"]
    return {"facts": files["ouroboros/store.py"] is None,
            "money": files["ouroboros/usage_store.py"] is None,
            "handles": files["ouroboros/evidence_packs.py"] is None,
            "dialogue": dialogue is None, "threads": THREAD_FORMAT.encode("ascii") not in (dialogue or b"")}


def switch_needs(repo_dir: Any, target_sha: str) -> Dict[str, bool]:
    """Stores and formats the target cannot read. Bindings have their own handoff."""
    return _switch_needs(read_target_files(repo_dir, target_sha, _STORE_FILES))


def defers_switch(needs: Mapping[str, bool]) -> bool:
    """Only the restart exit can export these stores after the last writer stops."""
    return any(needs.get(name) for name in ("facts", "dialogue", "threads"))


def lacks_wake_chain_reader(repo_dir: Any, target_sha: str) -> Optional[bool]:
    """Whether the target tree lacks the reader of the accepted wake transition chain, so a door first writes the
    accepted transitions back in the form it reads (``_export_wake_transitions``). Not one of the ``switch_needs``:
    such a body reads every store, so this never defers or refuses a switch (the safe-restart fallback refuses a
    recovery point on any need, ``supervisor.git_ops_reset._recovery_checkout``)."""
    try:
        return target_file_bytes(repo_dir, target_sha, "ouroboros/consciousness_transitions.py") is None
    except TargetReadError as exc:
        log.warning("Skipping wake transition export for %s, reader unknown: %s", target_sha[:12], exc)
        return None


def container_target_kind(tree_file: Optional[bytes]) -> str:
    """What a body whose ``ouroboros/task_source_store.py`` is ``tree_file`` reads of the task containers: no such
    file, none (``BEFORE_CONTAINERS``); the file without ``OBSERVABILITY_BLOB_CATEGORY``, the public container but no
    private call container (``STEP_1``); the file naming it, every container this body writes (``CURRENT``)."""
    if tree_file is None:
        return task_source_export.BEFORE_CONTAINERS
    marker = task_source_store.OBSERVABILITY_BLOB_CATEGORY.encode("ascii")
    return task_source_export.CURRENT if marker in tree_file else task_source_export.STEP_1


def _target_kind(repo_dir: Any, target_sha: str) -> Optional[str]:
    """``container_target_kind`` of the target commit's own file; ``None`` when Git cannot read it (the export then
    reads the working tree after the checkout)."""
    try:
        return container_target_kind(target_file_bytes(repo_dir, target_sha, "ouroboros/task_source_store.py"))
    except (subprocess.TimeoutExpired, OSError):
        return None


def _working_tree_kind(repo_dir: Any) -> str:
    """``container_target_kind`` of the checked-out working tree."""
    try:
        return container_target_kind((pathlib.Path(repo_dir) / "ouroboros" / "task_source_store.py").read_bytes())
    except FileNotFoundError:
        return task_source_export.BEFORE_CONTAINERS


def _record_skipped(root: pathlib.Path, step: str, skipped: Sequence[Dict[str, str]]) -> None:
    """Containers passed over by an export or a seal: a loud log line and a ``supervisor_row``, never a refusal."""
    if skipped:
        log.critical("Source containers skipped by the %s for the older body (their bytes stay on disk): %s", step, skipped)
        supervisor_row(root, "source_containers_export_failed", {"step": step, "skipped_containers": list(skipped)})


def _export_drive_roots(root: pathlib.Path) -> List[pathlib.Path]:
    """The root and every own child drive (``store_import.descendant_drives``, the walk the hand-off uses)."""
    return [pathlib.Path(root), *store_import.descendant_drives(root)]


def _export_drive(drive: pathlib.Path, kind: str, report: Dict[str, Any]) -> None:
    """One drive's share of the export for an older body: its task containers' rows
    (``task_source_export.export_for_older_body``) and the bodies of its private call containers
    (``observability.export_call_bodies_for_older_body``), both for the same ``(drive, kind, report)``."""
    from ouroboros.observability import export_call_bodies_for_older_body

    task_source_export.export_for_older_body(drive, kind, report)
    export_call_bodies_for_older_body(drive, kind, report)


def export_sources_for_older_body(root: Any, kind: Optional[str], repo_dir: Any = None, *, head: str = "",
                                  blockers: Sequence[str] = ()) -> Dict[str, Any]:
    """The one export at a version switch, idempotent and best effort: for the body that runs next (``kind``, from
    ``container_target_kind``; ``None`` reads the working tree of ``repo_dir``), each drive under ``root`` gets back
    as loose files what that body cannot read in a container (``_export_drive``). A door that knows its target runs
    it before the reset, while this body still runs; otherwise it runs after the checkout. It never refuses and never
    raises: what it cannot read or write is skipped and recorded (a log line and a ``supervisor_row``), the switch
    proceeds, and those bytes stay in their containers for the next roll-forward. ``blockers`` still alive are logged
    beside it. No row is ever deleted."""
    root = pathlib.Path(root)
    report: Dict[str, Any] = {"packs": 0, "handles": 0, "bytes": 0}
    try:
        report["target"] = kind = kind or _working_tree_kind(repo_dir)
        if kind == task_source_export.CURRENT:
            return {"status": "nothing_to_export", **report}
        if blockers:
            log.warning("Source container export for the older tree %s runs while %s", head[:12], ", ".join(blockers))
        for drive in _export_drive_roots(root):
            _export_drive(drive, kind, report)
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        log.critical("Source containers not exported for the older tree %s; it starts without them", head[:12],
                     exc_info=True)
        supervisor_row(root, "source_containers_export_failed", {"head": head, "error": err, "blockers": list(blockers)})
        return {"status": "failed", "error": err, **report}
    _record_skipped(root, "export", report.get("skipped_containers") or ())
    log.info("Source containers for the older tree %s: %s", head[:12], report)
    return {"status": "restored", **report}


def _bindings_refused(door: str, exc: BaseException) -> UnappliedSwitch:
    restore = "; use Restore on the Updates page" if door in ("boot_smoke_rollback", "safe_restart_fallback") else ""
    return UnappliedSwitch(False, "switch refused: the task bindings could not be written for the older version "
                                  f"({type(exc).__name__}: {exc}){restore}", False)


def _abandon_bindings(root: pathlib.Path, exported: bool) -> None:
    """The switch did not happen: this body's own export goes and binds open again (never raises)."""
    try:
        if exported:
            store_bindings.abandon_export(root)
    except Exception:
        log.warning("The task bindings export of an unapplied switch was not withdrawn", exc_info=True)


class _TargetReaders(NamedTuple):
    """One call's mandatory observations of a commit. Only the Reset witness can change under the door."""

    sha: str
    needs: Dict[str, bool]
    bindings_out: bool
    reset_refusal: str | None  # None if no Reset required a probe
    legacy_reader: bool | None  # only Restore withdraws the earlier restart's promises
    constitution: bool | None = None  # Replace requires a nonempty regular BIBLE.md


def target_readers(root: Any, repo_dir: Any, target_sha: str, observed: _TargetReaders | None = None,
                   *, restore: bool = False, replace: bool = False) -> _TargetReaders:
    """Read every required file together. Once writers stop, recheck the live Reset witness.

    A newly pending Reset needs just its initializer from the same commit. A completed Reset
    has already set the old Project shelves aside under a name no body reads as a room.
    """
    from ouroboros.launch_roots import RESETTING, read_witness

    if observed is not None and observed.sha != target_sha:
        raise TargetReadError("The inspected commit differs from the switch target")
    state, _ = read_witness(root)
    if state in ("unreadable", "invalid"):
        raise ResetRecordError(f"Cannot verify pending Reset: the local initialization record is {state}. Check it before retrying.")
    resetting = state == RESETTING
    paths = [*_STORE_FILES, _BINDINGS_READER] if observed is None else []
    if resetting and (observed is None or observed.reset_refusal is None):
        paths.append(_RESET_READER)
    if restore and (observed is None or observed.legacy_reader is None):
        paths.append(_RESTART_READER)
    if replace and (observed is None or observed.constitution is None):
        paths.append("BIBLE.md")
    files = read_target_files(repo_dir, target_sha, paths) if paths else {}
    if observed is None:
        needs = _switch_needs(files)
        # A standalone bindings module cannot read rows from a missing store.
        bindings_out = files[_BINDINGS_READER] is None or needs["facts"]
        observed = _TargetReaders(target_sha, needs, bindings_out, None, None)
    refusal = observed.reset_refusal if resetting else None
    if _RESET_READER in paths:
        refusal = ("" if b"def accept_runtime_reset(" in (files[_RESET_READER] or b"")
                   else "The selected version cannot finish the pending Reset. Choose a newer version.")
    legacy = files[_RESTART_READER] is None if _RESTART_READER in paths else observed.legacy_reader
    constitution = bool(files["BIBLE.md"]) if "BIBLE.md" in paths else observed.constitution
    return observed._replace(reset_refusal=refusal, legacy_reader=legacy, constitution=constitution)


class HistoryHandoff:
    """The unchanged server may resume this transfer, not a same-door neighbour."""

    _continue = None
    _root = None
    checkout_confirmed = False

    def prepare(self, root: pathlib.Path) -> str:
        from ouroboros.gateway.history_reader import reader

        self._root = root
        token, refusal = reader.prepare_handoff(root.resolve())
        self._continue = (partial(reader.continue_inline, token) if token is not None else
                          lambda: no_switch_intent(root) and store.forget_handoffs())
        return refusal

    def resume_inline(self, *, restored=False) -> None:
        if restored and self._root is not None:  # the pre-switch body serves on (a rolled-back update included)
            _abandon_bindings(self._root, True)
        if self._continue is not None and (self.checkout_confirmed or restored):
            self._continue()


_HISTORY_HANDOFF = ContextVar("history_handoff", default=None)


@contextmanager
def capture_history_handoff():
    """Keep the attempt across synchronous restart wrappers with a two-value result."""
    handoff = HistoryHandoff()
    token = _HISTORY_HANDOFF.set(handoff)
    try:
        yield handoff
    except BaseException:
        # The checkout owner may have finished before a wrapper failed to arm exit.
        handoff.resume_inline()
        raise
    finally:
        _HISTORY_HANDOFF.reset(token)


def current_history_handoff() -> HistoryHandoff:
    return _HISTORY_HANDOFF.get() or HistoryHandoff()


def switch_or_reset(root: Any, repo_dir: Any, *, target_sha: str, target_ref: str, reason: str, door: str,
                    reset: Callable[[], Tuple[bool, str]], handoff: Optional[HistoryHandoff] = None,
                    attempt_id: str = "", readers: Optional[_TargetReaders] = None) -> Tuple[bool, str, bool]:
    """A door's one decision after its writers are stopped: a target WITHOUT the store, or one that cannot
    read a dialogue row held by reference, records the intent and moves nothing (the seam exports and
    switches at the restart exit the door requests next); any other runs the door's own reset now, after the
    accepted wake transitions are written in the form a target without their reader reads (best effort, its
    outcome logged: ``_export_wake_transitions``). Remote handoff follows a confirmed checkout, not the intent.
    Direct Replace keeps its restart check after smoke. Returns ``(ok, message, deferred)``."""
    try:
        readers = target_readers(root, repo_dir, target_sha, readers)
        if readers.reset_refusal:
            return UnappliedSwitch(False, readers.reset_refusal, False)
        deferred = defers_switch(readers.needs)
        if not deferred:
            wakes_out = lacks_wake_chain_reader(repo_dir, target_sha)
            bindings_out = readers.bindings_out
            kind = _target_kind(repo_dir, target_sha)
    except ResetRecordError as exc:
        return UnappliedSwitch(False, str(exc), False)
    except TargetReadError as exc:
        return UnreadableSwitch(False, f"Could not read the switch target {target_sha[:12]}: {exc}", False)
    except Exception as exc:
        exc.before_tree_effects = True  # only these probes precede both an intent publication and reset
        raise
    if deferred:
        record_switch_intent(root, target_sha=target_sha, target_ref=target_ref, reason=reason, door=door,
                             attempt_id=attempt_id)
        return True, (f"authority switch to {target_sha[:12]} recorded: the facts are exported and the checkout "
                      "moves at the restart exit"), True
    if wakes_out:
        exported = _export_wake_transitions(pathlib.Path(root))
        log.info("Accepted wake transitions before the %s door's reset to %s: %s", door, target_sha[:12],
                 exported.get("status"))
    root = pathlib.Path(root)
    if bindings_out:  # under the registry writer lock: the last admitted bind is in it, later binds wait (its fence)
        try:
            log.info("Task bindings for the %s door's reset to %s: %s", door, target_sha[:12],
                     store_bindings.export_for_older_body(root, door=door).get("status"))
        except Exception as exc:
            log.warning("Task bindings not exported; the %s switch is refused", door, exc_info=True)
            return _bindings_refused(door, exc)
    if kind is not None:  # before the reset, by the body that still runs: a kill after it leaves the export done
        export_sources_for_older_body(root, kind, head=target_sha)
    handoff = handoff if handoff is not None else current_history_handoff()
    if refusal := handoff.prepare(root) or _hand_off_stores(root):
        handoff.resume_inline(restored=True)  # the checkout never ran
        _abandon_bindings(root, bindings_out)
        return UnappliedSwitch(False, f"switch refused: a store could not be handed off ({refusal})", False)
    after_switch = None if door == "update_replace" else _prepare_remote_switch(root, repo_dir, target_sha, door)
    try:
        outcome = reset()
    except BaseException as exc:
        if getattr(exc, "before_tree_effects", False):
            handoff.resume_inline(restored=True)
            _abandon_bindings(root, bindings_out)
        raise
    ok, message = outcome
    handoff.checkout_confirmed = ok
    if ok and repo_dir and kind is None:  # the target's file could not be read: the working tree the reset left
        export_sources_for_older_body(root, None, repo_dir, head=target_sha)
    if not ok and getattr(outcome, "before_tree_effects", False):
        handoff.resume_inline(restored=True)
        _abandon_bindings(root, bindings_out)
        return UnappliedSwitch(False, message, False)
    if ok and after_switch is not None:
        try:
            if rev_parse(repo_dir, "HEAD") == target_sha:
                after_switch()
            else:
                log.warning("No remote handoff for %s: checkout of %s is unconfirmed", door, target_sha[:12])
        except Exception:
            log.warning("Remote handoff after %s could not be completed", door, exc_info=True)
    return ok, message, False


def no_switch_intent(root: pathlib.Path) -> bool:
    try:
        return not (root / INTENT_REL).exists()
    except OSError:
        return False


def inline_history_ready(root: pathlib.Path) -> bool:
    """A confirmed continuing owner may have to wait for publication or a busy store."""
    try:
        return no_switch_intent(root) and store.store_ready(root)
    except (OSError, sqlite3.OperationalError, store.StoreError):
        return False


def _prepare_remote_switch(root: Any, repo_dir: Any, target_sha: str, door: str) -> Optional[Callable[[], Any]]:
    """Bind the outgoing readers and current facts; the caller owns proof of checkout."""
    try:
        from functools import partial
        from ouroboros import config, remote_deadline, remote_engines
        from ouroboros.server_control import panic_termination_requested

        # Settings, existing gateways and tunnels are scoped to this installation, not an arbitrary store.
        if not target_sha or panic_termination_requested() or pathlib.Path(root).resolve() != pathlib.Path(config.DATA_DIR).resolve():
            return None
        kinds = remote_engines.target_kinds(repo_dir, target_sha)
        if kinds == frozenset(remote_engines.BINDING_KINDS):
            return None
        sessions = (remote_deadline.current_sessions(root, read_only=True)
                    if kinds is None or "remote_sessions" not in kinds else None)
        report = remote_engines.downgrade_report(kinds, drive_root=root, session_records=sessions)
        action = partial(remote_engines.before_next_generation, target_sha, kinds, door=door,
                         drive_root=root, session_records=sessions, prepared_report=report)
        return lambda: None if panic_termination_requested() else action()
    except Exception:
        log.warning("Could not prepare remote handoff for %s", door, exc_info=True)
        return None


def _export_wake_transitions(root: pathlib.Path) -> Dict[str, Any]:
    """The accepted wake transition chain written back as the wake source an older body reads
    (``consciousness_transitions.export_for_older_body``). Best effort: a failure is logged and returned as the
    outcome (the seam's step, the direct door's log line), and the switch goes on; a rollback outranks the
    precision of one observation window."""
    from ouroboros.consciousness_transitions import export_for_older_body

    try:
        return export_for_older_body(root)
    except Exception as exc:
        log.warning("The accepted wake transitions were not exported for the older body", exc_info=True)
        return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}


def _hand_off_stores(root: pathlib.Path) -> str:
    """Return the root and its retained drives to compatible journal and Project lock formats."""
    try:
        from ouroboros import dialogue_store, project_registry_recovery, store_journal

        for drive in (root, *store_import.descendant_drives(root)):
            project_registry_recovery.hand_off(drive)
            store.hand_off(drive)
            dialogue_store.hand_off(drive)
            store_journal.prepare_evidence_index(drive, handoff=True)  # a rebuildable cache: never refuses
        usage_store.hand_off(root)
    except (OSError, sqlite3.Error, store.StoreError, UsageAccountingError, ValueError) as exc:
        return f"{type(exc).__name__}: {exc}"
    return ""


def next_engine_pin(repo_dir: Any, target_sha: str):
    """The engine pin the next generation selects, read from the target as a bound candidate (none without a target:
    an empty revision would read the index); a live dialog reads it through ``update_impact._pin_at``, same parser."""
    from ouroboros.claudexor_runtime import _PIN_FILENAME, load_runtime_pin

    raw = target_file_bytes(repo_dir, target_sha, "ouroboros/" + _PIN_FILENAME) if target_sha else None
    return None if raw is None else load_runtime_pin(data=raw)


def switching_owner(door: str, *, readers: _TargetReaders | None = None) -> Owner:
    """The door's original owner, preserving rescue/verification/handoff and the intent's reason.
    Update doors refuse a managed record naming another target; the seam verifies HEAD."""
    if door in {"ui_rollback", "vcs_rollback"}:
        from supervisor.git_ops_reset import IndexLockRefusal, refusal_text
        from supervisor.update_recovery import rollback_to_version

        def restore(intent: Dict[str, Any]) -> Tuple[bool, str]:
            try:
                return rollback_to_version(intent["target_sha"], reason=intent["reason"])
            except IndexLockRefusal as exc:  # the door's typed refusal is this seam's failed switch
                return False, refusal_text(exc)

        return restore
    if door == "boot_smoke_rollback":
        from supervisor.update_merge import read_update_tx_strict, rollback_managed_update

        def rollback(intent: Dict[str, Any]) -> Tuple[bool, str]:
            recorded = str(read_update_tx_strict()[1].get("pre_update_sha") or "")
            return _unbound(recorded, intent, "the managed update transaction rolls back to") or rollback_managed_update(
                intent["reason"], reopen_writer_admission=False)

        return rollback
    if door == "update_replace":
        from supervisor import git_ops
        from supervisor.git_ops_reset import _checkout_outcome

        def replace(intent: Dict[str, Any]) -> Tuple[bool, str]:
            recorded = str((git_ops._read_update_intent() or {}).get("target_sha") or "")
            return _unbound(recorded, intent, "the managed update intent targets") or _checkout_outcome(
                git_ops.BRANCH_DEV, reason="ui_update_apply", unsynced_policy="rescue_and_reset",
                **({"verified_replace_sha": readers.sha} if readers and readers.constitution else {}))

        return replace
    raise ValueError(f"unknown switch door: {door}")


def _unbound(recorded: str, intent: Dict[str, Any], what: str) -> Optional[Tuple[bool, str]]:
    """The refusal when the owner's own record would move HEAD elsewhere than the intent."""
    if recorded.strip() == intent["target_sha"]:
        return None
    return False, (f"{what} {recorded.strip()[:12] or 'nothing'}, not the switch intent's {intent['target_sha'][:12]}; "
                   "checkout left unchanged")


def rev_parse(repo_dir: Any, ref: str) -> str:
    """The commit ``ref`` names in ``repo_dir``, ``""`` when it names none; an installed package names only its own."""
    if packaged_body(repo_dir):
        return packaged_commit(repo_dir) if ref == "HEAD" else ""
    if not repo_dir:
        return ""
    from ouroboros.tools.shell_process import CommandAdmissionClosed
    from supervisor.git_ops import _run_git_process_bounded

    try:
        with local_git_objects():
            env = host_git_env()
            require_local_git_environment(env)
            rc, output, _ = _run_git_process_bounded(
                ["git", "--git-dir=.git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"],
                cwd=pathlib.Path(repo_dir), env=env, timeout=30, raise_start_failure=True)
    except InterruptedError:
        raise
    except (BootCheckoutUnverified, CommandAdmissionClosed, OSError, subprocess.SubprocessError, UnicodeError):
        return ""
    sha = output.strip() if rc == 0 else ""
    return sha if re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", sha) else ""



def _roots(root: pathlib.Path) -> Tuple[list, str]:
    """The drives whose store is present, and the refusal when one is LOST (absent beside its
    completed stamp) or not inspectable: a retired drive has nothing left to export, a lost
    one is never «switched» past."""
    present = []
    for drive in (root, *store_import.descendant_drives(root)):
        try:
            state = store.probe(drive)[0]
        except store.StoreError as exc:
            return present, f"{type(exc).__name__}: {exc}"
        if state == "present":
            present.append(drive)
        elif store.generation_stamped(drive):
            return present, f"current store lost at {drive}: missing beside its completed stamp"
    return present, ""


def _largest_result_bytes(roots: Sequence[pathlib.Path]) -> int:
    """The largest single result file the facts export writes: the atomic rewrite of an existing
    result needs one temp file at a time, so the export's peak is one file, not the corpus."""
    largest = 0
    for drive in roots:
        with store.open_store(drive, write=False) as txn:
            largest = max(largest, int(txn.conn.execute(
                "SELECT COALESCE(MAX(LENGTH(CAST(body AS BLOB))), 0) FROM task_bodies").fetchone()[0]))
    return largest


def _money_refusal(root: pathlib.Path, receipt: Dict[str, Any]) -> str:
    """The money exporter's own refusals, checked before anything moves (``usage_store.export_refusal``):
    a completed step whose journal is intact needs nothing; an interrupted one resumes."""
    step = receipt["steps"].get("money") or {}
    if _money_done(root, step) or _nothing_to_export(root):
        return ""
    return usage_store.export_refusal(root, resume=step.get("status") in {"started", "completed"})


def _money_done(root: pathlib.Path, step: Dict[str, Any]) -> bool:
    return step.get("status") == "completed" and usage_store._sha256_file(root / LEDGER_REL) == step["journal"]["sha256"]


def _nothing_to_export(root: pathlib.Path) -> bool:
    """An install that never had money: neither a store nor a journal."""
    return not (root / usage_store.STORE_REL).exists() and not (root / LEDGER_REL).exists()


def _preflight(
    root: pathlib.Path, needs: Dict[str, bool], receipt: Dict[str, Any], roots: Sequence[pathlib.Path],
) -> str:
    """The exporters' own refusals, then the free space the export needs: the money journal (bounded by the store
    file) and the largest single result file (one atomic temp file at a time). A real ENOSPC still arrives as
    ``OSError``, the restore of packed handles' among them (``evidence_packs.restore_checkpoint_handles``)."""
    required = {"largest_result": _largest_result_bytes(roots) if needs["facts"] else 0, "money": 0}
    if needs["facts"]:
        # The custody chain the old body will read must hold every event the store reduced: the
        # outbox is appended and verified empty before any store is set aside.
        from ouroboros.delegate_custody_current import flush_outbox, outbox_depth

        for drive in roots:
            flush_outbox(drive)
            depth = outbox_depth(drive)
            if depth:
                return f"custody outbox under {drive} still holds {depth} unappended event(s)"
    if needs["money"]:
        refusal = _money_refusal(root, receipt)
        if refusal:
            return refusal
        money = root / usage_store.STORE_REL
        required["money"] = money.stat().st_size if money.exists() else 0
    free = shutil.disk_usage(root).free
    if free < sum(required.values()):
        return f"free space {free} below the {sum(required.values())} bytes the export needs ({required})"
    return ""


def _export_money(root: pathlib.Path, receipt: Dict[str, Any]) -> Dict[str, Any]:
    """``usage_store.export_journal`` under the receipt: a completed step with its journal intact
    is skipped; an interrupted step resumes through the store's own export mark (its journal
    recognised by the mark's digest, a landed rename completed from the retired copy)."""
    step = receipt["steps"].get("money") or {}
    if _money_done(root, step):
        return step
    if _nothing_to_export(root):
        return {"status": "nothing_to_export", "completed_at": utc_now_iso()}
    receipt["steps"]["money"] = {"status": "started", "started_at": step.get("started_at") or utc_now_iso()}
    _write_receipt(root, receipt)
    result = usage_store.export_journal(root, resume=True)
    return {"status": "completed", "completed_at": utc_now_iso(), "store_retired_as": result["store_retired_as"],
            "pre_export_as": result["pre_export_as"], "marker": result["marker"],
            "journal": {"path": str(root / LEDGER_REL), "size": result["journal"]["size"],
                        "sha256": result["journal"]["sha256"]}}


def _abandon(root: pathlib.Path, receipt: Dict[str, Any]) -> Dict[str, Any]:
    """Restore both authorities after a partial export, resumably: the receipt records the
    abandonment ``started`` first (a death inside resumes it at the next boot), the money
    store comes back through ``usage_store.abandon_export`` (store, journal, marker, mark),
    the facts stores back to published with their own partial writes absorbed."""
    receipt["abandonment"] = {"status": "started", "at": utc_now_iso()}
    _write_receipt(root, receipt)
    restored: Dict[str, Any] = {}
    money = receipt["steps"].get("money") or {}
    if money.get("status") in {"started", "completed"}:
        moved = usage_store.abandon_export(root, retired_as=money.get("store_retired_as"))
        if moved:
            restored["money"] = moved
    for drive in _roots(root)[0]:
        with store.open_store(drive, write=True, service=True) as txn:
            if txn.phase() != PUBLISHED:
                absorbed = store_import.absorb_own_export(drive, txn)  # its own partial writes join the baseline
                txn.set_meta("phase", PUBLISHED)
                txn.set_meta("export", {"status": "abandoned", "at": utc_now_iso(), **absorbed})
                restored.setdefault("facts", []).append(str(drive))
    _abandon_bindings(root, True)  # a no-op without this body's export
    if isinstance(receipt["steps"].get("bindings"), dict):  # withdrawn: no return of it is owed at the next boot
        receipt["steps"]["bindings"]["status"] = "abandoned"
    receipt["abandonment"] = {"status": "completed", "at": utc_now_iso(), **restored}
    _write_receipt(root, receipt)
    return restored


def _refuse(root: pathlib.Path, intent: Dict[str, Any], receipt: Dict[str, Any], reason: str, **facts: Any) -> Dict[str, Any]:
    """Nothing switches: the intent is set aside, both authorities stay (restored if a previous
    attempt moved them); progress retains the reason for the next startup owner notice."""
    restored = _abandon(root, receipt)
    store.forget_handoffs()  # this process keeps its stores
    refused = (_refused_intent_path(root, intent.get("attempt_id"))
               or root / INTENT_REL.with_name(f"{INTENT_REL.stem}.refused-{_stamp()}.json"))
    os.replace(root / INTENT_REL, refused)
    store.fsync_directory(root / "state")  # an attempt's set-aside intent is its refusal record (``refused_switch``)
    _progress(root, "refused", intent=intent, reason=reason, restored=restored, intent_moved_to=refused.name, **facts)
    return {"status": "refused", "reason": reason, "restored": restored, **facts}



def run_switch_seam(root: Any, *, repo_dir: Any, owner: Optional[Owner] = None, blockers: Sequence[str] = (),
                    readers: Optional[_TargetReaders] = None,
                    restore_handles: Optional[Callable[[pathlib.Path], Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Export then switch; order and durability: module docstring. Any unconfirmed blocker refuses.
    Owner defaults to the door; restore_handles provides A+ across retained descendant drives."""
    root = pathlib.Path(root)
    intent = read_switch_intent(root)
    if intent is None:
        return {"status": "no_intent"}
    receipt = _receipt(root, intent)
    if (receipt.get("abandonment") or {}).get("status") == "started":  # a death inside the abandonment: finish it
        return _refuse(root, intent, receipt, "abandonment_resumed")
    receipt["attempts"] = int(receipt.get("attempts") or 0) + 1
    _write_receipt(root, receipt)
    if receipt["attempts"] > 2:
        return _refuse(root, intent, receipt, "second_failure", attempts=receipt["attempts"])
    if blockers:
        return _refuse(root, intent, receipt, "quiescence_unconfirmed", blockers=list(blockers))
    replace = intent["door"] == "update_replace"
    try:
        readers = target_readers(root, repo_dir, intent["target_sha"], readers, replace=replace)
    except ResetRecordError as exc:
        return _refuse(root, intent, receipt, "reset_record_unreadable", message=str(exc))
    except TargetReadError as exc:
        return _refuse(root, intent, receipt, "target_unreadable", message=str(exc))
    if replace and not readers.constitution:
        return _refuse(root, intent, receipt, "missing_constitution", message=f"Missing or empty BIBLE.md at {readers.sha[:12]}")
    if readers.reset_refusal:
        return _refuse(root, intent, receipt, readers.reset_refusal)
    needs, wake = readers.needs, lacks_wake_chain_reader(repo_dir, intent["target_sha"])
    roots, refusal = _roots(root) if needs["facts"] else ([], "")
    _progress(root, "preflight", needs=needs, attempt=receipt["attempts"])
    try:
        refusal = refusal or _preflight(root, needs, receipt, roots)
    except (OSError, store.StoreError, UsageAccountingError, sqlite3.Error, ValueError, evidence_packs.EvidenceCorrupt) as exc:
        refusal = f"{type(exc).__name__}: {exc}"
    if refusal:
        return _refuse(root, intent, receipt, refusal)
    kind = _target_kind(repo_dir, intent["target_sha"])
    try:
        steps = receipt["steps"]
        if kind is not None:  # first, while every store is still published; it never fails the export
            steps["source_containers"] = export_sources_for_older_body(root, kind, head=intent["target_sha"])
            _write_receipt(root, receipt)
        if needs["facts"]:
            for drive in roots:
                with store.open_store(drive, write=True, service=True) as txn:
                    txn.set_meta("phase", EXPORTING)
                    txn.set_meta("export", {"status": "exporting", "started_at": utc_now_iso()})
            _progress(root, "exporting", roots=[str(drive) for drive in roots])
            steps["facts"] = {"status": "completed", "roots": {str(drive): store_import.export_facts(drive) for drive in roots},
                              "completed_at": utc_now_iso()}
            _write_receipt(root, receipt)
        if needs["money"]:
            _progress(root, "money")
            steps["money"] = _export_money(root, receipt)
            _write_receipt(root, receipt)
        if needs["handles"]:
            _progress(root, "handles")
            steps["handles"] = (restore_handles or evidence_packs.restore_checkpoint_handles)(root)
            _write_receipt(root, receipt)
        if needs.get("threads"):
            from ouroboros.dialogue_import import expand_for_older_body

            _progress(root, "threads")
            steps["threads"] = expand_for_older_body(root)  # every row held by reference, whole again in the store
            _write_receipt(root, receipt)
        if needs.get("dialogue"):
            from ouroboros.dialogue_import import export_for_older_body

            _progress(root, "dialogue")
            steps["dialogue"] = export_for_older_body(root)  # the post-cutover rows back into the chains
            _write_receipt(root, receipt)
        if wake:
            _progress(root, "wake_transitions")
            steps["wake_transitions"] = _export_wake_transitions(root)  # a failure is its record, never the switch's
            _write_receipt(root, receipt)
        if readers.bindings_out:  # before the store retires; a failure fails the export
            _progress(root, "bindings")
            steps["bindings"] = store_bindings.export_for_older_body(root, door=intent["door"])
            _write_receipt(root, receipt)
    except (OSError, store.StoreError, UsageAccountingError, sqlite3.Error, ValueError, evidence_packs.EvidenceCorrupt) as exc:
        receipt["export"] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}", "at": utc_now_iso()}
        _write_receipt(root, receipt)
        _progress(root, "failed", error=receipt["export"]["error"], attempt=receipt["attempts"])
        return {"status": "failed", "error": receipt["export"]["error"], "attempt": receipt["attempts"]}
    receipt["export"] = {"status": "completed", "completed_at": utc_now_iso(), "needs": needs}
    for drive in roots:
        with store.open_store(drive, write=True, service=True) as txn:
            txn.set_meta("export", receipt["export"])
    _write_receipt(root, receipt)
    refusal = _hand_off_stores(root)
    if refusal:
        return _refuse(root, intent, receipt, f"store hand-off: {refusal}")
    after_switch = _prepare_remote_switch(root, repo_dir, intent["target_sha"], intent["door"])
    os.unlink(root / INTENT_REL)  # consumed BEFORE the switch: the old body never sees an intent
    store.fsync_directory(root / "state")
    receipt["retired"] = {str(drive): _retire(drive) for drive in roots}
    _write_receipt(root, receipt)
    _progress(root, "switching", door=intent["door"], target_sha=intent["target_sha"])
    if owner is None:
        owner = switching_owner("update_replace", readers=readers) if replace else switching_owner(intent["door"])
    ok, message = owner(intent)
    head = rev_parse(repo_dir, "HEAD")
    if ok and head != (rev_parse(repo_dir, intent["target_sha"]) or intent["target_sha"]):  # the owner's word is not HEAD
        ok, message = False, f"the switching owner returned but HEAD is {head[:12] or 'unreadable'}, not the target " \
                             f"{intent['target_sha'][:12]}: {message}"
    if ok and kind is None:  # the target's file could not be read: the working tree the owner checked out
        receipt["steps"]["source_containers"] = export_sources_for_older_body(root, None, repo_dir, head=head)
    receipt["switched"] = {"ok": bool(ok), "message": str(message), "head": head, "at": utc_now_iso()}
    try:
        _write_receipt(root, receipt)
        _progress(root, "switched" if ok else "switch_failed", intent=intent, message=str(message))
    finally:
        if ok and head and after_switch is not None:
            after_switch()
    return {"status": "switched" if ok else "switch_failed", "message": str(message), "needs": needs, "exit": 42}


def _retire(drive: pathlib.Path) -> str:
    """The store LAST: phase retired inside, the stamp cleared, THEN renamed aside (a death
    between the two leaves a present, unstamped, retired store the next import rebuilds from;
    absent beside the stamp therefore always means LOST). Returns the retired name."""
    from ouroboros.startup_migrations import stamp

    with store.open_store(drive, write=True, service=True) as txn:
        txn.set_meta("phase", RETIRED)
    path = store.store_path(drive)
    retired = path.with_name(f"{path.name}.exported-{_stamp()}")
    stamp(drive, **{GENERATION_KEY: None})
    os.replace(path, retired)
    store.fsync_directory(path.parent)
    return retired.name


def resume_pending_switch(root: Any, *, repo_dir: Any, owner: Optional[Owner] = None, blockers: Sequence[str] = (),
                          restore_handles: Optional[Callable[[pathlib.Path], Dict[str, Any]]] = None) -> Dict[str, Any]:
    """The boot door: a pending intent resumes the seam; a completed export whose switch never
    ran is recorded for the startup owner notice (press the door again), never replayed."""
    root = pathlib.Path(root)
    if read_switch_intent(root) is not None:
        from ouroboros.deployment_policy import body_owner, body_replacement_refusal

        if refusal := body_replacement_refusal():  # recorded before this body had another owner: it waits, untouched
            return {"status": body_owner(), "message": refusal}
        from supervisor.git_ops_updates import boot_checkout_refusal

        if owner is None and (refusal := boot_checkout_refusal(pathlib.Path(repo_dir))):
            return {"status": "git_checkout_unverified", "message": refusal}
        return run_switch_seam(root, repo_dir=repo_dir, owner=owner, blockers=blockers,
                               restore_handles=restore_handles or evidence_packs.restore_checkpoint_handles)
    receipt = read_json_dict(root / RECEIPT_REL) or {}
    if (receipt.get("export") or {}).get("status") == "completed" and not receipt.get("switched"):
        receipt["switched"] = {"ok": False, "message": "the switch never ran after the export", "at": utc_now_iso()}
        atomic_write_json(root / RECEIPT_REL, receipt, fsync=True)
        _progress(root, "switch_not_performed", intent=receipt.get("intent", {}),
                  target_sha=receipt.get("intent", {}).get("target_sha"))
        return {"status": "switch_not_performed", "message": "the export completed but the switch did not run; "
                                                             "the current code stays, press the door again"}
    return {"status": "nothing_pending"}


_GUARD = threading.Lock()
_BOOTS: Dict[str, "_Boot"] = {}


class _Boot:
    def __init__(self) -> None:
        self.done = threading.Event()
        self.outcome: Dict[str, Any] = {"status": "importing"}
        self.steps: List[Callable[[], Any]] = []

    @property
    def published(self) -> bool:
        return self.outcome.get("status") == "published"


def start(root: Any, *, repo_dir: Any, request_restart: Callable[[], Any]) -> Dict[str, Any]:
    """Open the import window and hand ROOT to its one import owner (a thread): the pending
    switch, then the import, off the ready path. Returns ``{"status": "importing"}``; the
    outcome is ``wait_ready``'s."""
    from ouroboros import saved_state_retirement as _saved_state_retirement  # noqa: F401

    root = pathlib.Path(root)
    boot = _Boot()
    store.begin_import(root)  # before the thread exists: no door finds the root idle in between
    with _GUARD:
        _BOOTS[str(root)] = boot
    threading.Thread(target=_run, args=(root, repo_dir, boot, request_restart),
                     daemon=True, name="current-store-import").start()
    return {"status": "importing"}


def _run(root: pathlib.Path, repo_dir: Any, boot: _Boot, request_restart: Callable[[], Any]) -> None:
    from ouroboros.delegate_custody_current import flush_outbox
    from ouroboros.startup_migrations import prepare_startup_state

    outcome: Dict[str, Any] = {"status": "failed"}
    try:
        with store.service_thread():  # the owner's own writes pass the gate; every other thread's wait
            resumed = _resume(root, repo_dir)
            if resumed["status"] == "switched":
                outcome = resumed  # the window stays open: nothing is imported into a retired store
            else:
                try:
                    (root / "state/queue_transfer").lstat()  # queue_transfer.PACKET_REL, without loading the supervisor
                except FileNotFoundError:
                    returning = False
                else:
                    from ouroboros.installation_stop import confirm_absent
                    confirm_absent(root / INTENT_REL)  # an unconsumed transfer still belongs to the switch
                    returning = True
                report = prepare_startup_state(root, repo_dir=repo_dir, strict=False, initialize_journal=True)
                outcome = {"status": "published" if report.get("status") != "unavailable" and store.published(root)
                           else str(report.get("status") or "unavailable"),
                           "report": report}
                if outcome["status"] == "published":
                    flush_outbox(root)  # a custody event committed before a death reaches its chain at the next boot
                    if returning:
                        from supervisor.queue_return import before_restore
                        before_restore(root, importing=True)  # before providerless recovery or any serving writer
                    store.end_import(root)  # publication: the doors open, the waiting steps run
    except Exception as exc:
        log.critical("Boot import of the current-facts store raised; the doors answer migrating until the next boot",
                     exc_info=True)
        outcome = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    with _GUARD:
        boot.outcome = outcome
        boot.done.set()
        steps, boot.steps = boot.steps, []
    if resumed_switched := outcome["status"] == "switched":
        request_restart()  # the switched tree's own code runs next
    if not boot.published:
        log.critical("The current-facts store is not published after boot (%s); %d waiting step(s) dropped%s",
                     outcome["status"], len(steps), ": the restart was requested" if resumed_switched else "")
        return
    while True:
        for step in steps:
            _step(step)
        with _GUARD:
            steps, boot.steps = boot.steps, []
            if not steps:
                return


def _resume(root: pathlib.Path, repo_dir: Any) -> Dict[str, Any]:
    try:
        resumed = resume_pending_switch(
            root, repo_dir=repo_dir, restore_handles=evidence_packs.restore_checkpoint_handles)
    except Exception as exc:
        log.critical("Pending authority switch could not be resumed at boot; the intent waits", exc_info=True)
        resumed = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    if resumed["status"] != "nothing_pending":
        log.warning("Authority switch at boot: %s", resumed)
    return resumed


def _step(step: Callable[[], Any]) -> None:
    try:
        step()
    except Exception:
        log.critical("A step waiting on the store's publication failed", exc_info=True)


def wait_ready(root: Any, timeout: Optional[float] = None) -> Dict[str, Any]:
    """Join the boot import of ROOT (at once when none was started here); its outcome."""
    with _GUARD:
        boot = _BOOTS.get(str(pathlib.Path(root)))
    if boot is None:
        return {"status": "not_started"}
    boot.done.wait(timeout)
    return dict(boot.outcome)


def require_published(root: Any) -> Dict[str, Any]:
    """Join the boot import of ROOT and raise ``StoreMigrating`` unless it published (a root no
    boot imported here passes): the supervisor's startup phase and the startup recovery."""
    outcome = wait_ready(root)
    if outcome.get("status") not in ("published", "not_started"):
        raise store.StoreMigrating(f"current store not published at boot: {outcome.get('status')}")
    return outcome


def when_ready(root: Any, *steps: Callable[[], Any]) -> None:
    """Run ``steps`` in order once ROOT's boot import has published (on its thread), or at once
    on a thread of their own when it already published or none runs here (the providerless
    door's recovery and readiness): never on the caller's thread, whose next work a step may
    wait on (the lifespan starts the boot coordinator, and with it the extensions, after this
    call). A boot that did not publish drops them (the process stays not ready)."""
    with _GUARD:
        boot = _BOOTS.get(str(pathlib.Path(root)))
        if boot is not None and not boot.done.is_set():
            boot.steps.extend(steps)
            return
    if boot is not None and not boot.published:
        log.critical("%d step(s) dropped: the current-facts store is not published (%s)", len(steps), boot.outcome.get("status"))
        return
    threading.Thread(target=lambda: [_step(step) for step in steps], daemon=True, name="store-ready-steps").start()


def _checkout_readers(root: Any, repo_dir: Any, head: str, refusal: str = "") -> Optional[_TargetReaders]:
    """Missing evidence about an already landed checkout cannot authorize a conversion or hold a restart."""
    try:
        if not head:
            raise TargetReadError(refusal or "Could not resolve HEAD locally")
        return target_readers(root, repo_dir, head)
    except TargetReadError as exc:
        log.critical("Restart continues without a store switch. Could not verify readers at %s: %s", head or "HEAD", exc)
        supervisor_row(pathlib.Path(root), "target_unreadable", {"head": head, "error": str(exc)})
        return None


def restart_preflight(root: Any, repo_dir: Any) -> str:
    """At a restart REQUEST, while this body still serves and before any teardown (S10a): a checkout already moved
    outside the doors to a tree without the bindings reader gets the verified export (and its fence) now. A failure
    refuses the restart, the export having lifted its own fence: this body keeps serving, Restore stays reachable,
    and the returned refusal tells the owner why. The working tree then gets the export for the body it holds
    (``export_sources_for_older_body``, best effort: a failure is recorded loudly and the restart goes on; the older body
    starts without those sources, which stay in the containers for the next roll-forward). "" lets the restart go on
    (the exit branch reuses the export)."""
    if not repo_dir or packaged_body(repo_dir):  # a package starts the files in its folder again: no checkout moved
        return ""
    try:
        if read_switch_intent(root) is not None:
            return ""  # the seam qualifies a door's intent at exit
    except Exception:
        return ""  # unknown here: the restart exit's own branch decides and records it
    head = rev_parse(repo_dir, "HEAD")
    readers = _checkout_readers(root, repo_dir, head)
    if readers and readers.bindings_out:
        try:
            log.info("Task bindings for the checked-out older tree %s: %s", head[:12],
                     store_bindings.export_for_older_body(root, door="checkout").get("status"))
        except Exception as exc:
            log.critical("Task bindings not exported for the checked-out older tree %s; the restart is refused", head[:12],
                         exc_info=True)
            supervisor_row(root, "bindings_export_failed", {"head": head, "error": f"{type(exc).__name__}: {exc}"})
            return (f"Restart refused: the task bindings could not be written for the checked-out older version {head[:12]} "
                    f"({type(exc).__name__}: {exc}); this version keeps running; use Restore on the Updates page.")
    export_sources_for_older_body(root, None, repo_dir, head=head)
    return ""


def _export_for_checkout(root: pathlib.Path, repo_dir: Any, head: str, *, bindings_out: bool,
                         blockers: Sequence[str] = ()) -> Dict[str, Any]:
    """A checkout moved outside the doors to a tree without the bindings reader: this still-running body writes the
    file before the older one starts (unless the restart request's preflight already did, ``restart_preflight``). A
    failure here, the last line of defence, cannot hold that start (the exit is under way): it is recorded loudly,
    the bindings stay whole in this store, and the next return merges what the older body wrote. A working tree of an
    older kind gets the same best-effort export for the body it holds (``export_sources_for_older_body``); a current
    one gets nothing and waits for nothing."""
    out: Dict[str, Any] = {"status": "no_intent"}
    if bindings_out:
        if done := store_bindings.completed_export(root):
            out["bindings"] = done
        else:
            wait_ready(root)
            try:
                out["bindings"] = store_bindings.export_for_older_body(root, door="checkout")
            except Exception as exc:
                log.critical("Task bindings not exported for the checked-out older tree %s", head[:12], exc_info=True)
                supervisor_row(root, "bindings_export_failed", {"head": head, "error": f"{type(exc).__name__}: {exc}"})
                out["bindings_failed"] = f"{type(exc).__name__}: {exc}"
    try:
        kind: Optional[str] = _working_tree_kind(repo_dir)
    except OSError:  # unreadable now: the export reads it again under its own handler, which records the failure
        kind = None
    if kind != task_source_export.CURRENT:
        wait_ready(root)
        out["source_containers"] = export_sources_for_older_body(root, kind, repo_dir, head=head, blockers=blockers)
    return out


def switch_at_restart(root: Any, repo_dir: Any, cleanup: Any, *, restart_drained: bool = False) -> Dict[str, Any]:
    """The seam at the restart exit. ``cleanup`` is ``server._emergency_process_cleanup``'s
    census: ``worker_exits`` the pool's kill census (``supervisor.workers.last_worker_exit_census``),
    ``live_children`` the handles still alive after it, ``owned_stop`` ``stop_owned_work``'s
    outcome. Missing or unconfirmed stops and supervisor (including progress), delivery, display, telemetry or alarm passes still accessing the
    stores past their grace block handoff without another wait. The door owner's bounded Git runs as this
    exit's own finalization (``shell_process.exit_finalization``); Panic still ends it. Never raises."""
    root = pathlib.Path(root)
    owner = None
    facts = cleanup if isinstance(cleanup, dict) else {}
    stop = facts.get("owned_stop") if isinstance(facts.get("owned_stop"), dict) else {}
    census = facts.get("worker_exits") if isinstance(facts.get("worker_exits"), dict) else None
    blockers = [name for name, blocked in (
        ("worker_exits_unconfirmed", census is None or bool(census.get("unconfirmed"))),
        ("child_processes_alive", bool(facts.get("live_children"))),
        ("owned_work_unconfirmed", stop.get("state") != "completed" or bool(stop.get("unconfirmed"))),
        ("display_pass_alive", bool(facts.get("display_pass_alive"))),
        ("telemetry_pass_alive", bool(facts.get("telemetry_pass_alive"))),
        ("consciousness_pass_alive", bool(facts.get("consciousness_pass_alive"))),
        ("supervisor_alive", bool(facts.get("supervisor_alive"))),
        ("terminal_delivery_replay_alive", bool(facts.get("terminal_delivery_replay_alive"))),
    ) if blocked]
    from supervisor.state_initialization import hand_off_runtime_reset

    intent = read_switch_intent(root)
    reset_blockers = blockers.copy()
    if (not restart_drained or not isinstance(facts.get("live_children"), list) or census is None
            or not isinstance(census.get("unconfirmed"), list) or not isinstance(stop.get("unconfirmed"), list)):
        reset_blockers.append("shutdown_unconfirmed")
    if intent:
        reset_blockers.append("version_switch_pending")
    reset = hand_off_runtime_reset(root, reset_blockers)
    if reset and not intent:
        return {"status": reset}
    from supervisor.git_ops_updates import boot_checkout_refusal
    from ouroboros.tools.shell_process import exit_finalization

    with exit_finalization():
        git_refusal = boot_checkout_refusal(pathlib.Path(repo_dir)) if repo_dir else "No checkout was supplied"
    if intent is not None and git_refusal:  # leave even an empty record untouched, as at boot (resume_pending_switch)
        log.warning("Deferred store switch kept at restart: %s", git_refusal)
        return {"status": "git_checkout_unverified", "message": git_refusal}
    readers = None
    if intent is None:
        if not repo_dir or packaged_body(repo_dir):
            return {"status": "no_intent"}
        with exit_finalization():
            head = "" if git_refusal else rev_parse(repo_dir, "HEAD")
            readers = _checkout_readers(root, repo_dir, head, git_refusal)
        if readers is None or not defers_switch(readers.needs):
            # The working tree independently determines whether the source containers need exporting.
            out = _export_for_checkout(root, repo_dir, head, bindings_out=bool(readers and readers.bindings_out),
                                       blockers=blockers)
            if readers is None:
                out["status"] = "target_unreadable"
            return out
        # T2: the checked-out tree already lacks the store, the dialogue store or its reader of a
        # thread held by reference (the agent's vcs_revert, a manual checkout) and no door recorded
        # the switch: the export runs before this exit with HEAD as the target; nothing resets twice.
        record_switch_intent(root, target_sha=head, target_ref="HEAD", door="vcs_rollback",
                                          reason="the checked-out tree cannot read the current stores")
        owner = lambda intent: (True, "the checkout already is the target")  # noqa: E731
    wait_ready(root)  # a boot-smoke rollback can arrive while this process still imports: the export reads a published store
    try:
        with exit_finalization():
            outcome = run_switch_seam(root, repo_dir=repo_dir, owner=owner, blockers=blockers, readers=readers,
                                      restore_handles=evidence_packs.restore_checkpoint_handles)
    except Exception as exc:
        log.critical("Authority switch at the restart exit raised; the intent waits for the next boot", exc_info=True)
        outcome = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    log.warning("Authority switch at the restart exit: %s", outcome)
    return outcome

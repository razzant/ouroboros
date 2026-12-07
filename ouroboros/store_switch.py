"""The authority switch of the current-facts store.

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
import shutil
import sqlite3
import subprocess
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

from ouroboros import confined_files as cf, evidence_packs, store, store_bindings, store_import, task_source_export, task_source_store, usage_store  # noqa: F401
from ouroboros.git_selection import selected_git
from ouroboros.store import EXPORTING, GENERATION_KEY, PUBLISHED, RETIRED, supervisor_row, utc_stamp as _stamp
from ouroboros.task_custody import HEADLESS_TASKS_DIR, TASK_DRIVES_DIR, own_child_drives
from ouroboros.usage_ledger import LEDGER_REL, UsageAccountingError
from ouroboros.utils import atomic_write_json, read_json_dict, utc_now_iso

log = logging.getLogger(__name__)

INTENT_REL = pathlib.Path("state/switch_intent.json")
RECEIPT_REL = pathlib.Path("state/switch_receipt.json")
PROGRESS_REL = pathlib.Path("state/switch_progress.json")
DOORS = ("ui_rollback", "vcs_rollback", "boot_smoke_rollback", "update_replace")
_NOTICE_PHASES = ("refused", "switch_failed", "switch_not_performed")
_HANDOFF_STRICT_CONTAINERS: ContextVar[bool] = ContextVar("handoff_strict_containers", default=True)
Owner = Callable[[Dict[str, Any]], Tuple[bool, str]]


class UnappliedCheckout(NamedTuple):
    """An ordinary failed outcome with the producer's proof no checkout step took effect."""

    ok: bool
    message: str
    before_tree_effects = True


class SwitchIntentPending(RuntimeError):
    """``record_switch_intent`` refused before writing: the earlier intent stays its own door's."""


class UnappliedSwitch(NamedTuple):
    """The same switch result shape, preserving proof of refusal before tree effects."""

    ok: bool
    message: str
    deferred: bool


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
            if notice := store_bindings.owed_notice(root):  # bindings unreadable (a missing return, a failed import): once
                from ouroboros.host_notice import fields
                from supervisor.message_bus import send_with_budget

                send_with_budget(owner_chat, notice, role="system", system_type="storage_switch_notice",
                                 require_write=True, progress_meta=fields("task_bindings_unavailable"))
                store_bindings.notice_told(root)
    except Exception:
        log.warning("Storage switch notice remains owed", exc_info=True)


def report_outcomes(root: pathlib.Path, owner_chat_id: int) -> None:
    """Deliver retained failed outcomes once through the startup-notice seam, then fsync reported.

    The caller supplies a bound owner after publication. A failed send remains owed.
    Like other startup notices, a death between sending and marking may repeat a line.
    """
    from supervisor.message_bus import send_with_budget

    progress = read_json_dict(root / PROGRESS_REL) or {}
    if "outcomes" not in progress and progress.get("phase") in _NOTICE_PHASES:
        # A failure recorded by the previous body also owes its first notice.
        intent = (read_json_dict(root / RECEIPT_REL) or {}).get("intent", {})
        progress["outcomes"] = [{**progress, "intent": intent, "reported": False}]
    doors = dict(zip(DOORS, ("Rollback", "Agent rollback", "Automatic rollback", "Update")))
    reasons = {"quiescence_unconfirmed": "the app could not confirm that all running work had stopped",
               "second_failure": "the export failed twice and was abandoned",
               "abandonment_resumed": "an interrupted export was abandoned and the current data restored"}
    for outcome in progress.get("outcomes", []):
        if outcome.get("reported"):
            continue
        intent = outcome.get("intent") or {}
        door = doors.get(intent.get("door"), "Version switch")
        target = intent.get("target_ref") or intent.get("target_sha") or "the requested version"
        # A typed cause is said in words; no recorded cause at all is the host's own sentence; any other text (Git's
        # output) is the notice's detail, whole, beside the target.
        reason, message = str(outcome.get("reason") or ""), str(outcome.get("message") or "")
        cause = reasons.get(reason) or ("" if reason or message else "the app stopped before changing versions")
        raw = "" if reason in reasons else "; ".join(part for part in (reason, message) if part)
        if len(lines := raw.splitlines()) > 1:  # Git's whole output stays in this outcome's own record, never overwritten
            raw = f"{' '.join(lines[0].split())} (whole message: {PROGRESS_REL}, outcome at {outcome.get('at') or 'unknown'})"
        msg = f"{door} did not happen{': ' + cause if cause else ''}. The app is running the current version."
        from ouroboros.host_notice import fields

        send_with_budget(owner_chat_id, msg, role="system", system_type="storage_switch_notice", require_write=True,
                         progress_meta=fields("version_switch_refused", details=f"{door} to {target}" + (f": {raw}" if raw else ""),
                                              step="press_again" if intent.get("door") in ("ui_rollback", "update_replace") else ""))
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


def read_switch_intent(root: Any) -> Optional[Dict[str, Any]]:
    return read_json_dict(pathlib.Path(root) / INTENT_REL)


def _refused_intent_path(root: pathlib.Path, attempt_id: Any) -> Optional[pathlib.Path]:
    """The one name ``_refuse`` gives an intent naming ``attempt_id`` when it sets it aside unconsumed."""
    attempt = str(attempt_id or "")
    return root / INTENT_REL.with_name(f"{INTENT_REL.stem}.refused-{attempt}.json") if attempt.isalnum() else None


def refused_switch(root: Any, door: str, attempt_id: Any) -> Optional[Dict[str, Any]]:
    """The intent ``door`` recorded for ``attempt_id`` as ``_refuse`` set it aside, or ``None``. That atomic rename,
    synced before any later write, happens only before an intent is consumed, so no switching owner ever received
    it: the decisive record, whatever became of the progress row after it."""
    path = _refused_intent_path(pathlib.Path(root), attempt_id)
    intent = read_json_dict(path) if path is not None else None
    return intent if isinstance(intent, dict) and (intent.get("door"), intent.get("attempt_id")) == (door, attempt_id) else None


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


_MISSING_OBJ_MARKERS = (
    "does not exist in",
    "Not a valid object name",
    "exists on disk, but not in",
    "Invalid object name",
)


def _target_file_bytes_probe(repo_dir: Any, sha: str, rel: str) -> Tuple[str, Optional[bytes]]:
    """Return ``('present', bytes) | ('absent', None) | ('unknown', None)`` for ``sha:rel``."""
    try:
        result = subprocess.run([selected_git(), "cat-file", "-p", f"{sha}:{rel}"], cwd=str(repo_dir), capture_output=True,
                                env={**os.environ, "LC_ALL": "C", "LANG": "C"}, timeout=30)
    except (subprocess.TimeoutExpired, OSError):
        return "unknown", None
    if result.returncode == 0:
        return "present", result.stdout
    err = result.stderr.decode("utf-8", "replace")
    if any(marker in err for marker in _MISSING_OBJ_MARKERS):
        return "absent", None
    return "unknown", None


def target_file_bytes(repo_dir: Any, sha: str, rel: str) -> Optional[bytes]:
    """The bytes of ``rel`` in the target commit, ``None`` when the target lacks it."""
    return _target_file_bytes_probe(repo_dir, sha, rel)[1]


_DEFAULT_TARGET_FILE_BYTES = target_file_bytes


def switch_needs(repo_dir: Any, target_sha: str) -> Dict[str, bool]:
    """What the target tree cannot read, computed from the target before anything moves: a store module it
    lacks, or (``threads``) a dialogue store that does not name ``dialogue_store.THREAD_FORMAT``."""
    from ouroboros.dialogue_store import THREAD_FORMAT

    dialogue = target_file_bytes(repo_dir, target_sha, "ouroboros/dialogue_store.py")
    return {"facts": target_file_bytes(repo_dir, target_sha, "ouroboros/store.py") is None,
            "money": target_file_bytes(repo_dir, target_sha, "ouroboros/usage_store.py") is None,
            "handles": target_file_bytes(repo_dir, target_sha, "ouroboros/evidence_packs.py") is None,
            "dialogue": dialogue is None, "threads": THREAD_FORMAT.encode("ascii") not in (dialogue or b"")}


def lacks_wake_chain_reader(repo_dir: Any, target_sha: str) -> bool:
    """Whether the target tree lacks the reader of the accepted wake transition chain, so a door first writes the
    accepted transitions back in the form it reads (``_export_wake_transitions``). Not one of the ``switch_needs``:
    such a body reads every store, so this never defers or refuses a switch (the safe-restart fallback refuses a
    recovery point on any need, ``supervisor.git_ops_reset._recovery_checkout``)."""
    return target_file_bytes(repo_dir, target_sha, "ouroboros/consciousness_transitions.py") is None


def lacks_bindings_reader(repo_dir: Any, target_sha: str) -> bool:
    """Whether the target tree lacks the reader of the task bindings rows, so their file is written back first
    (``store_bindings.export_for_older_body``). Not one of the ``switch_needs`` (the safe-restart fallback would
    refuse every recovery point before it); a failed export of bindings refuses the switch at every door, as a
    store that cannot be handed off does, and an install that never had one writes nothing and proceeds."""
    return target_file_bytes(repo_dir, target_sha, "ouroboros/store_bindings.py") is None


def _source_container_reader_state(repo_dir: Any, target_sha: str) -> str:
    if target_file_bytes is not _DEFAULT_TARGET_FILE_BYTES:
        return "absent" if target_file_bytes(repo_dir, target_sha, "ouroboros/task_source_store.py") is None else "present"
    return _target_file_bytes_probe(repo_dir, target_sha, "ouroboros/task_source_store.py")[0]


def lacks_source_container_reader(repo_dir: Any, target_sha: str) -> bool:
    """Whether ``target_sha`` lacks ``task_source_store.py`` (false on git probe timeout/unknown)."""
    return _source_container_reader_state(repo_dir, target_sha) == "absent"


def _strict_export_drive_roots(root: pathlib.Path) -> List[pathlib.Path]:
    pending, roots, seen = [pathlib.Path(root)], [], set()
    while pending:
        cur = pending.pop(0)
        key = os.path.abspath(str(cur))
        if key in seen:
            continue
        seen.add(key)
        roots.append(cur)
        ids: set[str] = set()
        tr = cur / "task_results"
        if tr.is_symlink() or (tr.exists() and not tr.is_dir()):
            raise PermissionError(f"unsafe task_results entry: {tr}")
        if tr.exists():
            with os.scandir(tr) as listing:
                for entry in listing:
                    if entry.name.endswith(".json"):
                        if entry.is_symlink():
                            raise PermissionError(f"unsafe task result symlink: {entry.path}")
                        if entry.is_file(follow_symlinks=False):
                            ids.add(pathlib.Path(entry.name).stem)
        for base in (cur / HEADLESS_TASKS_DIR, cur / TASK_DRIVES_DIR):
            if base.is_symlink() or (base.exists() and not base.is_dir()):
                raise PermissionError(f"unsafe task drives entry: {base}")
            if base.exists():
                with os.scandir(base) as listing:
                    for entry in listing:
                        if entry.is_symlink():
                            raise PermissionError(f"unsafe child drive symlink: {entry.path}")
                        if entry.is_dir(follow_symlinks=False):
                            ids.add(entry.name)
        for task_id in sorted(ids):
            for candidate in (cur / HEADLESS_TASKS_DIR / task_id, cur / HEADLESS_TASKS_DIR / task_id / "data", cur / TASK_DRIVES_DIR / task_id):
                if candidate.is_symlink():
                    raise PermissionError(f"unsafe child drive symlink: {candidate}")
            try:
                pending.extend(own_child_drives(cur, task_id, strict=True))
            except ValueError:
                continue
    return roots


def _has_or_unreadable_containers(root: pathlib.Path) -> bool:
    try:
        return any(task_source_export._iter_task_containers(_strict_export_drive_roots(root), strict=True))
    except Exception:
        return True


def _export_source_containers(root: pathlib.Path, *, check_space: bool = False) -> Dict[str, Any]:
    drive_roots = _strict_export_drive_roots(root)
    if check_space:
        need_bytes = task_source_export.container_pending_restore_bytes(drive_roots)
        try:
            free = shutil.disk_usage(root).free
        except OSError:
            free = need_bytes
        if free < need_bytes:
            raise OSError(f"free space {free} below container restore {need_bytes} bytes")
    report = {"packs": 0, "handles": 0, "bytes": 0}
    task_source_export.materialize_containers_for_older_body(drive_roots, report)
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


_DEFERRING = ("facts", "dialogue", "threads")  # the needs only the seam meets, at the restart exit (every writer dead)


def reset_profile_refusal(root: Any, repo_dir: Any, target_sha: str) -> str:
    """Can the target finish a Reset that is still unfinished? A completed Reset set the old Project
    shelves aside under a dot name no body reads as a room, so it never restricts a rollback."""
    from ouroboros.launch_roots import RESETTING, read_witness

    if read_witness(root)[0] != RESETTING:
        return ""
    initializer = target_file_bytes(repo_dir, target_sha, "supervisor/state_initialization.py") or b""
    return ("" if b"def accept_runtime_reset(" in initializer
            else "The target version cannot preserve the unfinished Reset.")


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
                    attempt_id: str = "") -> Tuple[bool, str, bool]:
    """A door's one decision after its writers are stopped: a target WITHOUT the store, or one that cannot
    read a dialogue row held by reference, records the intent and moves nothing (the seam exports and
    switches at the restart exit the door requests next); any other runs the door's own reset now, after the
    accepted wake transitions are written in the form a target without their reader reads (best effort, its
    outcome logged: ``_export_wake_transitions``). Remote handoff follows a confirmed checkout, not the intent.
    Direct Replace keeps its restart check after smoke. Returns ``(ok, message, deferred)``."""
    if refusal := reset_profile_refusal(root, repo_dir, target_sha):
        return UnappliedSwitch(False, refusal, False)
    needs = switch_needs(repo_dir, target_sha)
    if any(needs.get(name) for name in _DEFERRING):
        record_switch_intent(root, target_sha=target_sha, target_ref=target_ref, reason=reason, door=door,
                             attempt_id=attempt_id)
        return True, (f"authority switch to {target_sha[:12]} recorded: the facts are exported and the checkout "
                      "moves at the restart exit"), True
    if lacks_wake_chain_reader(repo_dir, target_sha):
        exported = _export_wake_transitions(pathlib.Path(root))
        log.info("Accepted wake transitions before the %s door's reset to %s: %s", door, target_sha[:12],
                 exported.get("status"))
    root = pathlib.Path(root)
    bindings_out = lacks_bindings_reader(repo_dir, target_sha)
    if bindings_out:  # under the registry writer lock: the last admitted bind is in it, later binds wait (its fence)
        try:
            log.info("Task bindings for the %s door's reset to %s: %s", door, target_sha[:12],
                     store_bindings.export_for_older_body(root, door=door).get("status"))
        except Exception as exc:
            log.warning("Task bindings not exported; the %s switch is refused", door, exc_info=True)
            return _bindings_refused(door, exc)
    needs_container_export = lacks_source_container_reader(repo_dir, target_sha)
    if needs_container_export:
        try:
            _export_source_containers(root, check_space=True)
        except (OSError, sqlite3.Error, ValueError, evidence_packs.EvidenceCorrupt) as exc:
            _abandon_bindings(root, bindings_out)
            return UnappliedSwitch(False, f"switch refused: source containers could not be restored ({type(exc).__name__}: {exc})", False)
    handoff = handoff if handoff is not None else current_history_handoff()
    strict_tok = _HANDOFF_STRICT_CONTAINERS.set(needs_container_export)
    try:
        handoff_refusal = handoff.prepare(root) or _hand_off_stores(root)
    finally:
        _HANDOFF_STRICT_CONTAINERS.reset(strict_tok)
    if refusal := handoff_refusal:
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


def _hand_off_stores(root: pathlib.Path, *, strict_containers: Optional[bool] = None) -> str:
    """Return the root and its retained drives to compatible journal and Project lock formats."""
    try:
        from ouroboros import dialogue_store, evidence_packer, project_registry_recovery, store_journal

        strict = _HANDOFF_STRICT_CONTAINERS.get() if strict_containers is None else bool(strict_containers)
        for drive in (root, *store_import.descendant_drives(root)):
            project_registry_recovery.hand_off(drive)
            store.hand_off(drive)
            dialogue_store.hand_off(drive)
            task_source_export.seal_all_containers(drive, strict=strict, wal_only=not strict)
            store_journal.prepare_evidence_index(drive, handoff=True)  # a rebuildable cache: never refuses
            if drive != root:
                evidence_packer.enroll_observed_child(drive, canonical=root)
        usage_store.hand_off(root)
    except (OSError, sqlite3.Error, store.StoreError, UsageAccountingError, ValueError) as exc:
        return f"{type(exc).__name__}: {exc}"
    return ""


def checkout_needs_container_export(root: Any, repo_dir: Any) -> bool:
    """True when active/unreadable containers exist and the checked-out working tree lacks container readers."""
    if not repo_dir:
        return False
    if not _has_or_unreadable_containers(pathlib.Path(root)):
        return False
    try:
        return not (pathlib.Path(repo_dir) / "ouroboros" / "task_source_store.py").is_file()
    except OSError:
        return True


def next_engine_pin(repo_dir: Any, target_sha: str):
    """The engine pin the next generation selects, read from the target as a bound candidate."""
    from ouroboros.claudexor_runtime import _PIN_FILENAME, load_runtime_pin

    raw = target_file_bytes(repo_dir, target_sha, "ouroboros/" + _PIN_FILENAME)
    return None if raw is None else load_runtime_pin(data=raw)


def switching_owner(door: str) -> Owner:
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
                git_ops.BRANCH_DEV, reason="ui_update_apply", unsynced_policy="rescue_and_reset")

        return replace
    raise ValueError(f"unknown switch door: {door}")


def _unbound(recorded: str, intent: Dict[str, Any], what: str) -> Optional[Tuple[bool, str]]:
    """The refusal when the owner's own record would move HEAD elsewhere than the intent."""
    if recorded.strip() == intent["target_sha"]:
        return None
    return False, (f"{what} {recorded.strip()[:12] or 'nothing'}, not the switch intent's {intent['target_sha'][:12]}; "
                   "checkout left unchanged")


def rev_parse(repo_dir: Any, ref: str) -> str:
    """The commit ``ref`` names in ``repo_dir``, ``""`` when it names none."""
    try:
        result = subprocess.run([selected_git(), "rev-parse", "--verify", f"{ref}^{{commit}}"], cwd=str(repo_dir),
                                capture_output=True, text=True, env={**os.environ, "LC_ALL": "C", "LANG": "C"}, timeout=30)
    except subprocess.TimeoutExpired:
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""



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
    """The exporters' own refusals, then the free space the export needs: the handles' raw bytes
    the restore writes, the money journal (bounded by the store file) and the largest single
    result file (one atomic temp file at a time). A real ENOSPC still arrives as ``OSError``."""
    required = {"handles": evidence_packs.pending_restore_bytes(root) if needs["handles"] else 0,
                "largest_result": _largest_result_bytes(roots) if needs["facts"] else 0, "money": 0}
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


def _preflight_container_export(
    root: pathlib.Path, needs: Dict[str, bool], roots: Sequence[pathlib.Path], repo_dir: Any, target_sha: str,
) -> str:
    """Strict drive discovery and free-space check when switching below ``sources.sqlite`` support."""
    if not (repo_dir and target_sha and lacks_source_container_reader(repo_dir, target_sha)):
        return ""
    export_roots = _strict_export_drive_roots(root)
    from ouroboros import task_source_export as tse

    if needs["handles"]:
        base_keys = {os.path.abspath(str(p)) for p in (root, *store_import.descendant_drives(root))}
        extra = [p for p in export_roots if os.path.abspath(str(p)) not in base_keys]
        extra_bytes = tse.container_pending_restore_bytes(extra) if extra else 0
        if extra_bytes <= 0:
            return ""
        handles_bytes = evidence_packs.pending_restore_bytes(root) + extra_bytes
    else:
        handles_bytes = tse.container_pending_restore_bytes(export_roots)
        if handles_bytes <= 0:
            return ""
    money = root / usage_store.STORE_REL
    required = {
        "handles": handles_bytes,
        "largest_result": _largest_result_bytes(roots) if needs["facts"] else 0,
        "money": money.stat().st_size if needs["money"] and money.exists() else 0,
    }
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
    if refusal := reset_profile_refusal(root, repo_dir, intent["target_sha"]):
        return _refuse(root, intent, receipt, refusal)
    needs, wake = switch_needs(repo_dir, intent["target_sha"]), lacks_wake_chain_reader(repo_dir, intent["target_sha"])
    roots, refusal = _roots(root) if needs["facts"] else ([], "")
    _progress(root, "preflight", needs=needs, attempt=receipt["attempts"])
    try:
        refusal = refusal or _preflight(root, needs, receipt, roots)
        refusal = refusal or _preflight_container_export(root, needs, roots, repo_dir, intent["target_sha"])
    except (OSError, store.StoreError, UsageAccountingError, sqlite3.Error, ValueError, evidence_packs.EvidenceCorrupt) as exc:
        refusal = f"{type(exc).__name__}: {exc}"
    if refusal:
        return _refuse(root, intent, receipt, refusal)
    try:
        steps = receipt["steps"]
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
        if lacks_bindings_reader(repo_dir, intent["target_sha"]):  # before the store retires; a failure fails the export
            _progress(root, "bindings")
            steps["bindings"] = store_bindings.export_for_older_body(root, door=intent["door"])
            _write_receipt(root, receipt)
        needs_container_export = lacks_source_container_reader(repo_dir, intent["target_sha"])
        if needs_container_export:
            steps["source_containers"] = _export_source_containers(root)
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
    strict_tok = _HANDOFF_STRICT_CONTAINERS.set(needs_container_export)
    try:
        refusal = _hand_off_stores(root)  # the older body also gets no WAL file (``switch_or_reset``)
    finally:
        _HANDOFF_STRICT_CONTAINERS.reset(strict_tok)
    if refusal:
        return _refuse(root, intent, receipt, f"store hand-off: {refusal}")
    after_switch = _prepare_remote_switch(root, repo_dir, intent["target_sha"], intent["door"])
    os.unlink(root / INTENT_REL)  # consumed BEFORE the switch: the old body never sees an intent
    store.fsync_directory(root / "state")
    receipt["retired"] = {str(drive): _retire(drive) for drive in roots}
    _write_receipt(root, receipt)
    _progress(root, "switching", door=intent["door"], target_sha=intent["target_sha"])
    ok, message = (owner or switching_owner(intent["door"]))(intent)
    head = rev_parse(repo_dir, "HEAD")
    if ok and head != (rev_parse(repo_dir, intent["target_sha"]) or intent["target_sha"]):  # the owner's word is not HEAD
        ok, message = False, f"the switching owner returned but HEAD is {head[:12] or 'unreadable'}, not the target " \
                             f"{intent['target_sha'][:12]}: {message}"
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
        from ouroboros.deployment_policy import body_replacement_refusal

        if refusal := body_replacement_refusal():  # recorded before this deployment was managed: it waits, untouched
            return {"status": "managed_by_deployment", "message": refusal}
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
                report = prepare_startup_state(root, repo_dir=repo_dir, strict=False, initialize_journal=True)
                outcome = {"status": "published" if report.get("status") != "unavailable" and store.published(root)
                           else str(report.get("status") or "unavailable"),
                           "report": report}
                if outcome["status"] == "published":
                    flush_outbox(root)  # a custody event committed before a death reaches its chain at the next boot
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


def restart_preflight(root: Any, repo_dir: Any) -> str:
    """At a restart REQUEST, while this body still serves and before any teardown (S10a): a checkout already moved
    outside the doors to a tree without the bindings reader gets the verified export (and its fence) now. A failure
    refuses the restart, the export having lifted its own fence: this body keeps serving, Restore stays reachable,
    and the returned refusal tells the owner why. "" lets the restart go on (the exit branch reuses the export)."""
    try:
        head = "" if read_switch_intent(root) or not repo_dir else rev_parse(repo_dir, "HEAD")  # a door's intent: the seam
    except Exception:
        return ""  # unknown here: the restart exit's own branch decides and records it
    need_bindings = bool(head and lacks_bindings_reader(repo_dir, head))
    need_containers = bool(head and lacks_source_container_reader(repo_dir, head))
    if not need_bindings and not need_containers:
        return ""
    exported_bindings = False
    if need_bindings:
        try:
            log.info("Task bindings for the checked-out older tree %s: %s", head[:12],
                     store_bindings.export_for_older_body(root, door="checkout").get("status"))
            exported_bindings = True
        except Exception as exc:
            log.critical("Task bindings not exported for the checked-out older tree %s; the restart is refused", head[:12],
                         exc_info=True)
            supervisor_row(root, "bindings_export_failed", {"head": head, "error": f"{type(exc).__name__}: {exc}"})
            return (f"Restart refused: the task bindings could not be written for the checked-out older version {head[:12]} "
                    f"({type(exc).__name__}: {exc}); this version keeps running; use Restore on the Updates page.")
    if need_containers:
        try:
            _export_source_containers(root)
        except Exception as exc:
            if exported_bindings:
                try:
                    store_bindings.abandon_export(root)
                except Exception:
                    log.warning("Could not abandon bindings export after container export failure", exc_info=True)
            log.critical("Source containers not exported for the checked-out older tree %s; the restart is refused", head[:12], exc_info=True)
            return (f"Restart refused: the source containers could not be restored for the checked-out older version {head[:12]} "
                    f"({type(exc).__name__}: {exc}); this version keeps running; use Restore on the Updates page.")
    return ""


def _export_for_checkout(root: pathlib.Path, repo_dir: Any, head: str, *, blockers: Sequence[str] = ()) -> Dict[str, Any]:
    """A checkout moved outside the doors to a tree without the bindings or container reader: write back before older body starts."""
    need_bindings, need_containers = lacks_bindings_reader(repo_dir, head), lacks_source_container_reader(repo_dir, head)
    if not need_bindings and not need_containers:
        return {"status": "no_intent"}
    out: Dict[str, Any] = {"status": "no_intent"}
    waited = False
    if need_bindings:
        done = store_bindings.completed_export(root)
        if done:
            out["bindings"] = done
        else:
            wait_ready(root)
            waited = True
            try:
                out["bindings"] = store_bindings.export_for_older_body(root, door="checkout")
            except Exception as exc:
                log.critical("Task bindings not exported for the checked-out older tree %s", head[:12], exc_info=True)
                supervisor_row(root, "bindings_export_failed", {"head": head, "error": f"{type(exc).__name__}: {exc}"})
                out["bindings_failed"] = f"{type(exc).__name__}: {exc}"
    if need_containers:
        if not waited:
            wait_ready(root)
        if blockers:
            out["blockers"] = list(blockers)
        try:
            out["source_containers"] = _export_source_containers(root)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            log.critical("Source containers not exported for the checked-out older tree %s", head[:12], exc_info=True)
            supervisor_row(root, "source_containers_export_failed", {"head": head, "error": err})
            out["source_containers_failed"], out["status"] = err, "failed"
        if blockers and not out.get("source_containers_failed"):
            err = f"quiescence_unconfirmed: {', '.join(blockers)}"
            log.critical("Source container export for checked-out older tree %s held while writers remain active: %s", head[:12], err)
            supervisor_row(root, "source_containers_export_failed", {"head": head, "error": err, "blockers": list(blockers)})
            out["source_containers_failed"], out["status"] = err, "failed"
    return out


def switch_at_restart(root: Any, repo_dir: Any, cleanup: Any, *, restart_drained: Optional[bool] = None) -> Dict[str, Any]:
    """The seam at the restart exit. ``cleanup`` is ``server._emergency_process_cleanup``'s
    census: ``worker_exits`` the pool's kill census (``supervisor.workers.last_worker_exit_census``),
    ``live_children`` the handles still alive after it, ``owned_stop`` ``stop_owned_work``'s
    outcome; an unconfirmed stop in any of them (a missing census included), or ``display_pass_alive``
    (a display-projection pass, a reader of the stores and writer of ``state.json``, still running past
    its last pass's share of the grace: ``display_projections.drain``), is a blocker the
    seam refuses on, never a wait. After that stop the door owner's bounded Git runs as this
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
        ("shutdown_unconfirmed", restart_drained is False),
    ) if blocked]
    from supervisor.state_initialization import hand_off_runtime_reset

    intent = read_switch_intent(root)
    reset_blockers = blockers.copy()
    if (not restart_drained or not isinstance(facts.get("live_children"), list) or census is None
            or not isinstance(census.get("unconfirmed"), list) or not isinstance(stop.get("unconfirmed"), list)):
        if "shutdown_unconfirmed" not in reset_blockers:
            reset_blockers.append("shutdown_unconfirmed")
    if intent:
        reset_blockers.append("version_switch_pending")
    reset = hand_off_runtime_reset(root, reset_blockers)
    if reset and not intent:
        out: Dict[str, Any] = {"status": reset}
        if repo_dir and checkout_needs_container_export(root, repo_dir):
            out["source_containers_failed"] = f"{reset}: checked-out body lacks source container reader"
        return out
    head = ""
    try:
        if intent is None:
            head = rev_parse(repo_dir, "HEAD")
            if repo_dir and not head:
                if checkout_needs_container_export(root, repo_dir):
                    return {"status": "error", "source_containers_failed": "HEAD unreadable with active source containers"}
                return {"status": "no_intent"}
            needs = switch_needs(repo_dir, head) if head else {}
            if not any(needs.get(name) for name in _DEFERRING):
                return _export_for_checkout(root, repo_dir, head, blockers=blockers) if head else {"status": "no_intent"}
            # T2: the checked-out tree already lacks the store, the dialogue store or its reader of a
            # thread held by reference (the agent's vcs_revert, a manual checkout) and no door recorded
            # the switch: the export runs before this exit with HEAD as the target; nothing resets twice.
            record_switch_intent(root, target_sha=head, target_ref="HEAD", door="vcs_rollback",
                                              reason="the checked-out tree cannot read the current stores")
            owner = lambda intent: (True, "the checkout already is the target")  # noqa: E731
        wait_ready(root)  # a boot-smoke rollback can arrive while this process still imports: the export reads a published store
        from ouroboros.tools.shell_process import exit_finalization

        with exit_finalization():
            outcome = run_switch_seam(root, repo_dir=repo_dir, owner=owner, blockers=blockers,
                                      restore_handles=evidence_packs.restore_checkpoint_handles)
    except Exception as exc:
        log.critical("Authority switch at the restart exit raised; the intent waits for the next boot", exc_info=True)
        outcome = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    try:
        cur_head = rev_parse(repo_dir, "HEAD") if repo_dir else ""
    except Exception:
        cur_head = ""
    head = cur_head or head
    if repo_dir and outcome.get("status") != "switched" and not outcome.get("source_containers_failed"):
        if checkout_needs_container_export(root, repo_dir):
            outcome["source_containers_failed"] = str(
                outcome.get("error") or outcome.get("reason") or outcome.get("message") or outcome.get("status") or "switch_failed"
            )
    log.warning("Authority switch at the restart exit: %s", outcome)
    return outcome

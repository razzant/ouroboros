"""Git proofs for boot recovery, exact Restore/promotion and recovery projections.

Besides clean same-HEAD bootstrap, two boot operations may keep the history reader:
a rescued local reset at the same HEAD and stash restore at healthy Update finalization.
Only inert untracked root files may change: the child can import from the checkout.
On failed apply, record cleanup_pending and confirm retirement before reset/clean.
An interrupted apply or cleanup is preserved, never replayed on boot.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import unicodedata
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from importlib.machinery import all_suffixes
from pathlib import Path
import subprocess
from threading import Event
from time import monotonic
from typing import Any, Callable, Dict, Literal, Optional, Tuple

from ouroboros.confined_files import native_name
from ouroboros.git_observation import git_output_line, local_git_objects, merge_head_record, nul_git_rows
from ouroboros.git_selection import BOOT_CHECKOUT_TIMEOUT_SEC
from ouroboros.platform_layer import IS_WINDOWS
from supervisor.git_ignore_transition import path_preview


ABANDON_INTENT_CLEANUP = "replace_abandon_intent_cleanup_failed"
ASSISTED_AWAITS_DISPATCH = "assisted_awaits_dispatch"
_ASSISTED_AUTHORITY_FIELDS = (
    "task_id",
    "pre_update_sha",
    "pre_update_branch",
    "base_sha",
    "target_sha",
    "target_ref",
    "update_channel",
    "local_snapshot",
)


def assisted_authority_fingerprint(tx: Dict[str, Any]) -> str:
    """Bind resolver privilege to the immutable task metadata created by the host."""
    payload = {key: str(tx.get(key) or "") for key in _ASSISTED_AUTHORITY_FIELDS}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def assisted_hold_identity(tx: Dict[str, Any]) -> tuple[str, str, str]:
    from supervisor import git_ops as _g

    repo = str(_g.current_repo_dir())
    return (repo, str(tx.get("attempt_id") or ""), assisted_authority_fingerprint(tx)) if tx else (repo, "", "")


@dataclass
class AssistedAdmission:
    """Server-only proof, stored on its captured lifespan, never used by a worker."""

    body_stop: Event | None
    pid: int
    proof: tuple[str, str, str] | None = None
    quiz_wait: tuple[tuple[str, str, str], str] | None = None  # queue-only, not resolver admission


@dataclass
class AssistedBoot:
    """One detached finalizer's read of a waiting resolver, revalidated under the Update lock."""

    body_stop: Event
    stopping: Callable[[], bool]
    dispatch_ready: Callable[[], bool]
    expected: tuple[str, str, str] | None = None
    needs_slot: bool = False
    slot_deadline: float | None = None
    quiz_proof: tuple[AssistedAdmission, tuple[tuple[str, str, str], str]] | None = None

    def defer(self, tx: dict, *, needs_slot: bool = False, quiz_admission: AssistedAdmission | None = None) -> dict:
        self.expected, self.needs_slot = assisted_hold_identity(tx), needs_slot
        # Only the locked caller that verified MERGE_HEAD and owner control can supply this proof.
        if (quiz_admission is not None and quiz_admission.body_stop is self.body_stop
                and self.expected[1] and tx.get("task_id") and not self.stopping()):
            window = (self.expected, tx["phase"])
            self.quiz_proof = (quiz_admission, window)
            quiz_admission.quiz_wait = window
        else:
            self.clear_quiz_wait()  # a renewed wait after an unverified control read grants nothing
        return {"finalized": False, "reason": ASSISTED_AWAITS_DISPATCH}

    def clear_quiz_wait(self, *, suspend: bool = False) -> None:
        """Withdraw intake; only an inconclusive poll keeps the locked proof for revalidation."""
        if self.quiz_proof is not None:  # touch only the generation this finalizer published to
            self.quiz_proof[0].quiz_wait = None
            if not suspend:
                self.quiz_proof = None

    def matches(self, tx: dict) -> bool:
        from supervisor.update_merge import _ASSISTED_PHASES

        return tx.get("phase") in _ASSISTED_PHASES and assisted_hold_identity(tx) == self.expected

    def dispatch_status(self, needs_slot: bool) -> Literal["waiting", "ready", "slot_expired"]:
        """Wait without a clock for dispatch; only its missing project slot has a deadline."""
        if not self.dispatch_ready():
            return "waiting"
        if not needs_slot or resolver_slot_ready():
            return "ready"
        now = monotonic()
        if self.slot_deadline is None:
            from supervisor.worker_pool_lifecycle import WORKER_READY_CEILING_SEC

            self.slot_deadline = now + WORKER_READY_CEILING_SEC
        return "slot_expired" if now >= self.slot_deadline else "waiting"


assisted_boot: ContextVar[AssistedBoot | None] = ContextVar("assisted_boot", default=None)


def startup_provider_configured() -> bool | None:
    """Read the local startup prerequisite, not provider health. Unreadable settings stay unknown."""
    from ouroboros.config import load_settings
    from ouroboros.server_runtime import has_startup_ready_provider

    try:
        return has_startup_ready_provider(load_settings(strict=True))
    except (OSError, ValueError, RuntimeError):
        return None


def assisted_dispatch_refusal() -> str:
    """Say what is needed when Apply cannot hand a conflict to the resolver."""
    configured = startup_provider_configured()
    if configured is False:
        return "Set up a model provider in Settings, then try the update again. No merge was applied."
    if configured is None:
        return "Ouroboros could not read its model provider settings. No merge was applied."
    return ("Assisted update can start once Ouroboros has finished starting and restored its saved "
            "task queue; no merge was applied.")


def resolver_slot_ready() -> bool:
    from supervisor import workers
    from supervisor.worker_pool_lifecycle import is_project_slot, worker_ready

    return any(is_project_slot(slot) and worker_ready(slot) for slot in workers.WORKERS.copy().values())


def assisted_writer_gate_reason_from_metadata(
    task_metadata: Optional[Dict[str, Any]],
) -> str:
    managed = (
        task_metadata.get("managed_update")
        if isinstance(task_metadata, dict)
        else None
    )
    fingerprint = (
        str(managed.get("authority_fingerprint") or "")
        if isinstance(managed, dict)
        else ""
    )
    return f"managed_update:assisted:{fingerprint}" if fingerprint else ""


def deferred_resolver_changed(boot: AssistedBoot) -> bool:
    """Poll only the held transaction and its resolver's Stop; never run checkout recovery on a poll."""
    from supervisor import git_ops as _g, update_merge as recovery

    try:
        status, tx = recovery.read_update_tx_strict()
        changed = status == "absent" or (status == "valid" and (not boot.matches(tx)
                    or assisted_owner_control(_g.DRIVE_ROOT, str(tx.get("task_id") or "")) == "stop"))
    except (OSError, ValueError, RuntimeError):
        boot.clear_quiz_wait(suspend=True)
        return False  # unknown may not turn a wait into a new attempt or a rollback
    if changed:
        boot.clear_quiz_wait()
    elif status != "valid":
        boot.clear_quiz_wait(suspend=True)
    elif boot.quiz_proof is not None:
        admission, window = boot.quiz_proof
        if window != (boot.expected, tx["phase"]) or admission is not recovery._server_assisted_authority:
            boot.clear_quiz_wait()
        elif admission.quiz_wait is None and not boot.stopping():
            admission.quiz_wait = window  # resume only the locked proof, never create one from a poll
    return changed


class ProjectionInventoryUnavailable(ValueError):
    """Carrier projection could not observe conflicts; recovery must not roll back on this proof gap."""


def carrier_projection_inventory(git, cwd, *, recovering):
    """Keep the initial apply's result protocol, distinguish unknown only for recovery."""
    try:
        rc, paths, error = git(["git", "diff", "--name-only", "--diff-filter=U"], cwd=cwd)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        if not recovering:
            raise
        raise ProjectionInventoryUnavailable(str(exc)) from exc
    if rc and recovering:
        raise ProjectionInventoryUnavailable(error or f"Git exited {rc}")
    return rc, paths, error


def observed(tx: Dict[str, Any], outcome: str) -> Dict[str, Any]:
    """Name the transaction and commit boot processed; the observation never authorizes a checkout."""
    commit = tx.get("merge_commit") if outcome == "applied" else tx.get("pre_update_sha")
    return {"observed": {"outcome": outcome, "attempt_id": str(tx.get("attempt_id") or ""),
                         "commit": str(commit or "")}}


_OID = rb"[0-9a-f]{40}(?:[0-9a-f]{24})?"
_IMPORT_SUFFIXES = (*all_suffixes(), ".pyw", ".pth", ".so", ".pyd", ".dll", ".dylib",
                    ".exe", ".com", ".bat", ".cmd", ".egg-info")


def _reader_git(git, *args: str, input_data: bytes | None = None) -> bytes:
    rc, raw, error = git(["git", "-c", "core.fsmonitor=false", *args], text=False,
                         timeout=BOOT_CHECKOUT_TIMEOUT_SEC, require_settled=True, input_data=input_data)
    if rc or error or not isinstance(raw, bytes):
        raise ValueError("Git did not complete the reader's checkout observation")
    return raw


def _inert_root_names(paths: list[bytes]) -> list[str]:
    """Use the actual path for I/O; reject aliases rather than normalizing a name to use it."""
    names, spellings = [], set()
    for raw in paths:
        name = raw.decode("utf-8")  # An undecodable Git name cannot prove reader retention.
        spelling = unicodedata.normalize("NFC", name).casefold().rstrip(" .")
        if (not native_name(name) or os.fsencode(name) != raw or "\\" in name or ":" in name
                or not spelling or spelling.startswith(".") or spelling.endswith(_IMPORT_SUFFIXES)
                or re.search(r"~[0-9]+(?:\.|$)", spelling) or spelling in spellings):
            raise ValueError("the path is not a proven inert root name")
        names.append(name)
        spellings.add(spelling)
    return names


def _reader_untracked_paths(git) -> list[bytes]:
    # Hidden index changes and gitlinks can invalidate a reset proof.
    # A tracked symlink can make a restored note importable.
    for row in nul_git_rows(_reader_git(git, "ls-files", "--stage", "-v", "-z")):
        header, _, path = row.partition(b"\t")
        if not path or not re.fullmatch(rb"H 100(?:644|755) " + _OID + rb" 0", header):
            raise ValueError("the index has entries not proved ordinary")
    rows = nul_git_rows(_reader_git(
        git, "-c", "core.ignoreStat=false", "-c", "core.checkStat=default", "-c", "core.trustctime=true",
        "-c", f"core.filemode={'false' if IS_WINDOWS else 'true'}", "status", "--porcelain=v1", "-z",
        "--untracked-files=all", "--ignore-submodules=none", "--no-renames"))
    if any(not row.startswith(b"?? ") for row in rows):
        raise ValueError("the working tree has tracked changes")
    return [row[3:] for row in rows]


def _absent(path: Path) -> bool:
    try:
        path.lstat()  # A broken link or reparse point is still a collision.
    except FileNotFoundError:
        return True
    return False


def _reader_git_idle(git, repo: Path, *, own_marker: str = "") -> bool:
    from supervisor import git_ops as _g

    git_dir = Path(git_output_line(_reader_git(git, "rev-parse", "--absolute-git-dir")))
    if not git_dir.is_absolute() or any(not _absent(git_dir / name) for name in
                                       (*_g._bootstrap_git_markers(), "index.lock") if name != own_marker):
        return False
    # A locally configured hook can change files even when the Git tree itself would not.
    hooks = repo / git_output_line(_reader_git(git, "rev-parse", "--git-path", "hooks"))
    # Git for Windows can also resolve the .exe variant; check both spellings portably.
    return all(_absent(hooks / (name + suffix))
               for name in ("post-checkout", "post-index-change", "reference-transaction") for suffix in ("", ".exe"))


@local_git_objects()
def inert_bootstrap_checkout(git, repo: Path, branch: str, before_head: str) -> bool:
    """After rescue admission, the ordinary same-local-HEAD reset would remove only inert files."""
    from ouroboros.body_adoption import holds_checkout
    from supervisor import git_ops as _g

    try:
        if holds_checkout(_g.current_drive_root(), repo) or not _reader_git_idle(git, repo):
            return False
        paths = _reader_untracked_paths(git)
        # Unlike status, this inventory shows directory entries clean -fd could remove, even empty ones.
        cleanable = nul_git_rows(_reader_git(git, "ls-files", "--others", "--exclude-standard", "--directory", "-z"))
        if not paths or sorted(paths) != sorted(cleanable):
            return False
        for name in _inert_root_names(paths):
            info = (repo / name).lstat()
            if (not stat.S_ISREG(info.st_mode) or info.st_mode & 0o111
                    or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                return False
        local = _reader_git(git, "show-ref", "--verify", "--hash", f"refs/heads/{branch}")
        return git_output_line(local) == before_head == git_output_line(_reader_git(git, "rev-parse", "--verify", "HEAD"))
    except InterruptedError:
        raise
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        return False


@local_git_objects()
def inert_boot_stash(git, repo: Path, stash: str, landed: str | None) -> bool:
    """An exact healthy update's clean index/tree and the stash's immutable untracked additions."""
    from supervisor.git_ops_updates import UPDATE_TX_MARKER_NAME

    if not re.fullmatch(_OID, stash.encode("utf-8", "surrogatepass")) or not landed:
        return False
    try:
        # Equal worktree/base/index trees prove no tracked restore; ^@ also proves the parent count.
        rows = _reader_git(git, "rev-parse", f"{stash}^{{tree}}", f"{stash}^1^{{tree}}",
                           f"{stash}^2^{{tree}}", f"{stash}^@").splitlines()
        trees, parents = rows[:3], rows[3:]
        if len(parents) != 3 or len(set(trees)) != 1 or not all(re.fullmatch(_OID, oid) for oid in rows):
            return False
        paths, blobs = [], []
        for row in nul_git_rows(_reader_git(git, "ls-tree", "-z", f"{stash}^3")):
            header, _, path = row.partition(b"\t")
            match = re.fullmatch(rb"100644 blob (" + _OID + rb")", header)
            if not path or not match:
                return False
            paths.append(path)
            blobs.append(match[1])
        names = _inert_root_names(paths)
        if (not names or not _reader_git_idle(git, repo, own_marker=UPDATE_TX_MARKER_NAME)
                or _reader_untracked_paths(git) or not all(_absent(repo / name) for name in names)):
            return False
        # An explicit filter may be a smudge driver, even if its name reads "unspecified" or "unset".
        attrs = _reader_git(git, "check-attr", "--all", "-z", "--stdin",
                            input_data=b"\0".join(paths) + b"\0").split(b"\0")
        if attrs.pop() or len(attrs) % 3:
            return False
        requested = set(paths)
        for i in range(0, len(attrs), 3):
            path, attr, _ = attrs[i:i + 3]
            if path not in requested or attr in (b"", b"filter"):
                return False
        types = _reader_git(git, "cat-file", "--batch-check=%(objectname) %(objecttype)",
                            input_data=b"\n".join(blobs) + b"\n").splitlines()
        return (types == [blob + b" blob" for blob in blobs]
                and git_output_line(_reader_git(git, "rev-parse", "--verify", "HEAD")) == landed)
    except InterruptedError:
        raise
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        return False


@local_git_objects()
def present_stash_files(git, repo: Path, stash: str) -> frozenset[bytes] | None:
    """Exact names from the stash's untracked parent the checkout holds, ignored ones too; ``None`` is unknown."""
    present = set()
    try:
        if len(_reader_git(git, "rev-parse", f"{stash}^@").splitlines()) > 2:
            for raw in nul_git_rows(_reader_git(git, "ls-tree", "-r", "-z", "--name-only", f"{stash}^3")):
                with suppress(FileNotFoundError, NotADirectoryError):
                    (repo / os.fsdecode(raw)).lstat()
                    present.add(raw)
    except InterruptedError:
        raise
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        return None
    return frozenset(present)


def partial_apply_refusal(
    before: frozenset[bytes] | None, after: frozenset[bytes] | None,
) -> tuple[str, list[str] | None]:
    """Compare around cleanup: failed apply can return files skipped by ``clean -fd`` and ``status``.

    Keep the full Git path bytes as hex for JSON records; None means the inventory was unreadable.
    """
    if before is None or after is None:
        return "Could not verify which untracked files the failed apply put back.", None
    if not (left := sorted(after - before)):
        return "", []
    more = f" and {len(left) - 1} more" if len(left) > 1 else ""
    preview = path_preview(left[0])
    note = f"The failed apply put back files that cleanup did not remove: {preview}{more}."
    if more or preview.endswith("…"):
        note += (" For the exact Git paths see leftover_stash_paths_hex in this stash's "
                 "managed_update_stash_restore_failed event in logs/supervisor.jsonl.")
    return note, [path.hex() for path in left]


def stash_recovery_command(stash_sha: str) -> str:
    """The exact command that puts a kept update stash back (Q1=C): the owner's instruction."""
    return f"git stash apply {stash_sha}"


def _manual_stash_advice(stash_sha: str) -> str:
    return f" and current files should be inspected before recovering with `{stash_recovery_command(stash_sha)}`"


def stash_recovery_note(stash_sha: str, *, offer_apply: bool = False) -> str:
    return f"the local changes remain in stash {stash_sha}" + (_manual_stash_advice(stash_sha) if offer_apply else "")


def recorded_stash_note(stash_sha: str, note: str) -> str:
    """A saved note is past evidence; an earlier command is not advice for the current files."""
    if not stash_sha:
        return note
    advice = _manual_stash_advice(stash_sha)
    identity = "local changes remain in stash "  # The released prefix also has "original".
    return note.replace(f"{identity}{stash_sha[:12]}{advice}", identity + stash_sha).replace(advice, "")


@dataclass(frozen=True)
class StashRestoreResult:
    """Effect, not a success-shaped note: only complete outcomes may clear a tx."""

    status: Literal["not_needed", "restored", "preserved", "incomplete"]
    note: str = ""
    evidence: Dict[str, Any] = field(default_factory=dict)
    manual_apply_safe: bool = False  # current proof, never restored from the marker

    @property
    def complete(self) -> bool:
        return self.status != "incomplete"

    def as_recorded(self, stash_sha: str) -> "StashRestoreResult":
        """The same facts before their transaction completes: past evidence, no command even if just proved."""
        return replace(self, note=recorded_stash_note(stash_sha, self.note), manual_apply_safe=False)


def stash_recovery_details(tx: Dict[str, Any], note: str) -> str:
    """Name the existing archive in recovery details even when Git put work back."""
    if isinstance(path := tx.get("stash_rescue_path"), str) and path:
        # Tracked-only snapshots have no untracked directory.
        raw = Path(path) / "untracked"
        return (f"{note}\nRescue snapshot: {path}. Original copies of any rescued untracked files are under "
                f"{raw}; Git can normalize names or contents when applying a stash.").strip()
    return note


def stash_restore_disclosure(tx: Dict[str, Any], result: StashRestoreResult) -> Dict[str, Any]:
    note = stash_recovery_details(tx, result.note)
    disclosure = {"stash_note": note, "stash_restore_status": result.status} if note else {}
    if result.status == "preserved":
        if result.evidence.get("interrupted"):
            disclosure["stash_interrupted"] = True
        elif result.manual_apply_safe and tx.get("stash_sha"):
            disclosure.update(stash_command=stash_recovery_command(str(tx["stash_sha"])), stash_interrupted=False)
    return disclosure


boot_rollback_disclosure: ContextVar[Dict[str, Any]] = ContextVar("boot_rollback_disclosure")


def with_rollback_disclosure(finalize: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
    """Add a finished rollback's fresh stash facts to the boot result; its doors return only ``(ok, message)``."""
    token = boot_rollback_disclosure.set(facts := {})
    try:
        result = finalize()
    finally:
        boot_rollback_disclosure.reset(token)
    return {**result, **facts} if result.get("rolled_back") is True else result


def saved_rollback_disclosure(tx: Dict[str, Any]) -> Dict[str, Any]:
    """What a finished rollback left for the restored process: its status, never the command it once proved safe."""
    if tx.get("gate_blocked_reason") != "rollback_restart_pending":
        return {}
    note = recorded_stash_note(str(tx.get("stash_sha") or ""), str(tx.get("gate_blocked_detail") or ""))
    saved = {"stash_note": note, "stash_restore_status": str(tx.get("stash_restore_status") or "")}
    return {key: value for key, value in saved.items() if value}


def rollback_incomplete(tx: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    """Report an unfinished rollback without naming any checkout; recovery detail stays unchanged."""
    if result.get("rolled_back") is not False or "observed" in result:
        return result
    return {**result, "observed": {"outcome": "failed", "attempt_id": str(tx.get("attempt_id") or ""),
                                   "reason": "rollback_incomplete"}}


def cleanup_observed(tx: Dict[str, Any]) -> Dict[str, Any]:
    """Recover only meanings the completed branch already established before cleanup failed."""
    restore = tx.get("stash_restore") or {}
    context = restore.get("context")
    if context == "boot_restore_resume":
        # The restore owner preserves its one interrupted marker under this edge.
        context = ((restore.get("evidence") or {}).get("interrupted") or {}).get("context")
    if context == "boot_finalize":
        return observed(tx, "applied")
    if context == "boot_stash_recovery":
        return observed(tx, "not_applied")
    reason = tx.get("gate_blocked_reason")
    if reason == "rollback_restart_pending":
        return observed(tx, tx.get("rollback_outcome") or "rolled_back")
    if reason in ("replace_abandon_tx_cleanup_failed", ABANDON_INTENT_CLEANUP):
        return observed(tx, "not_applied")
    if reason == "stash_marker_cleanup_failed" and tx.get("gate_blocked_from_phase") == "pending_boot_smoke":
        return observed(tx, "applied")
    return {}


def assisted_owner_control(drive_root, task_id: str) -> str:
    """Read only this resolver's Stop and Pause before boot spends or discards its work."""
    from ouroboros.owner_pause import fence_closed, owner_stopped, read_fence
    from ouroboros.task_results import load_task_result
    from supervisor.ended_work_helpers import restore_custody_owns

    if not task_id:
        return ""
    if restore_custody_owns(drive_root, task_id) or owner_stopped(load_task_result(drive_root, task_id, strict=True)):
        return "stop"
    return "pause" if fence_closed(read_fence(drive_root, task_id)) else ""


def assisted_start_count(tx: Dict[str, Any], tree: str) -> int:
    """How many starts in a row have brought this merge nothing. A start that finds it further along than the last one
    left it, or its resolver waiting for money, is the first again; one that cannot read the merge is not counted."""
    from ouroboros.work_stop import current_stop
    from supervisor import workers

    parked = [{"_budget_pause": row.get("_budget_pause")} for row in list(workers.PENDING) if row.get("id") == tx.get("task_id")]
    waits = any(current_stop(row).get("cause") == "money" for row in parked)
    if waits or tree and tree != tx.get("resolution_tree", tree):
        tx["resolution_attempts"] = 0
    tx["resolution_tree"] = tree or tx.get("resolution_tree", "")
    return int(tx.get("resolution_attempts") or 0) + bool(tree)


@local_git_objects()
def assisted_head_state(tx: Dict[str, Any]) -> str:
    """Classify HEAD: known merge, original base, other descendant, or unknown."""
    from supervisor import git_ops as _g

    pre = str(tx.get("pre_update_sha") or "")
    target_sha = str(tx.get("target_sha") or "")
    merge_commit = str(tx.get("merge_commit") or "")
    rc_h, head, _he = _g.rescue_git_capture(["git", "rev-parse", "--verify", "HEAD"])
    if rc_h != 0 or not head:
        return "unknown"
    if head == merge_commit:
        return "committed"
    if pre and head == pre:
        return "in_progress"
    if merge_commit:
        rc = _g.rescue_git_capture(["git", "merge-base", "--is-ancestor", merge_commit, "HEAD"])[0]
        if rc == 0:
            # HEAD is a later commit built ON the recorded merge, never the merge itself
            # (#6668 defect 15): a proven descendant answers diverged, so a stop holds the
            # update instead of resetting the owner's later work together with the merge.
            return "diverged"
        if rc != 1:
            return "unknown"
    if pre and target_sha:
        rc_p, parents, _pe = _g.rescue_git_capture(["git", "rev-list", "--parents", "-n", "1", "HEAD"])
        descends = _g.rescue_git_capture(["git", "merge-base", "--is-ancestor", pre, "HEAD"])[0] == 0
        if rc_p == 0 and parents.split()[:1] == [head] and descends:
            return "committed" if target_sha in parents.split()[1:] else "diverged"
    return "unknown"


@local_git_objects()
def assisted_boot_merge_head() -> str:
    from ouroboros.update_channels import get_rescue_git_timeout_sec
    from supervisor import git_ops as _g

    repo = _g.current_repo_dir()
    rc, path, _ = _g._run_git_process_bounded(["git", "rev-parse", "--git-path", "MERGE_HEAD"],
        cwd=repo, env=_g.host_git_env(), text=False, timeout=get_rescue_git_timeout_sec())
    if rc:
        raise ValueError(f"Git could not locate MERGE_HEAD (exit {rc})")
    return merge_head_record(repo, path)


@local_git_objects()
def observe_assisted_checkout(tx: Dict[str, Any]) -> tuple[str, str, list[str]]:
    """Read the checkout before an automatic reset, stash restore or resolver admission."""
    from supervisor import git_ops as _g, update_merge as recovery

    git = _g.rescue_git_capture
    state = recovery._assisted_head_state(tx)
    if state == "unknown":
        raise ValueError("Git could not verify HEAD for this update")
    snapshot = str(tx.get("local_snapshot") or "")
    materializing = tx.get("phase") == "materializing_assisted" or tx.get("assisted_recovery_hold") == "projection_pending"
    if state == "diverged" and materializing and snapshot and snapshot != tx.get("pre_update_sha"):
        rc, head, _ = git(["git", "rev-parse", "--verify", "HEAD"])
        if rc or not head:
            raise ValueError("Git could not verify the materialization base")
        if head == snapshot:
            state = "interrupted"
    merge_head = recovery._assisted_boot_merge_head()
    if merge_head and (merge_head != tx.get("target_sha") or state not in {"in_progress", "interrupted"}
                       or git(["git", "rev-parse", "--verify", "MERGE_HEAD^{commit}"])[:2] != (0, merge_head)):
        raise ValueError("Git could not verify MERGE_HEAD for this update")
    branch = tx.get("pre_update_branch") or (_g.BRANCH_DEV if state == "diverged" or tx.get("stash_sha") else "")
    if branch and git(["git", "rev-parse", "--abbrev-ref", "HEAD"])[:2] != (0, branch):
        raise ValueError("Git could not confirm the update's original branch")
    if git(["git", "status", "--porcelain"])[0] or (conflicts := recovery.live_unmerged_paths()) is None:
        raise ValueError("Git could not read the worktree status or unresolved paths")
    return state, merge_head, conflicts


@local_git_objects()
def reestablish_merge_head(tx: Dict[str, Any]) -> None:
    """Repair only the missing marker left by older pathless unstaging; current unstaging preserves it."""
    from supervisor import git_ops as _g, git_ops_updates

    target = str(tx.get("target_sha") or "")
    marker = _g._git_dir() / "MERGE_HEAD"
    if not target or os.path.lexists(marker) or git_ops_updates.boot_checkout_refusal(_g.current_repo_dir()):
        return
    try:
        branch, git = str(tx.get("pre_update_branch") or _g.BRANCH_DEV), _g.rescue_git_capture
        if (git(["git", "rev-parse", "--abbrev-ref", "HEAD"])[:2] != (0, branch)
                or git(["git", "rev-parse", "--verify", "HEAD"])[:2] != (0, tx.get("pre_update_sha"))
                or git(["git", "rev-parse", "--verify", f"{target}^{{commit}}"])[:2] != (0, target)):
            return
        with marker.open("xb") as stream:  # another merge's marker may have appeared after the reads
            stream.write((target + "\n").encode("utf-8"))
    except FileExistsError:
        return
    except OSError:
        _g.log.warning("reestablish_merge_head failed", exc_info=True)


def boot_outcome_notice(result: Dict[str, Any]) -> Dict[str, Any]:
    """Say the observed outcome and verified stash status, keeping raw details off the lead.

    A deferred rollback only recorded its switch. The command for a kept stash is optional:
    unsafe restores disclose the reason, and incomplete restores stay the next start's to finish.
    """
    from ouroboros.host_notice import fields, managed_update_source

    outcome = str((result.get("observed") or {}).get("outcome") or "")
    if result.get("rollback_deferred") is True:
        code = "managed_update_rollback_recorded"
    elif result.get("rolled_back") is True or outcome == "rolled_back":
        code = "managed_update_rolled_back"
    elif outcome == "not_applied":
        code = "managed_update_not_applied"
    elif result.get("finalized") is True and outcome in ("", "applied"):
        code = "managed_update_finalized"
    else:
        code = "managed_update_unfinished"
    status = str(result.get("stash_restore_status") or "")
    command = str(result.get("stash_command") or "") if status == "preserved" else ""
    step = ("inspect_then_restore_kept_changes" if result.get("stash_interrupted") else "restore_kept_changes") if command else ""
    return {"text": managed_update_source(code, status), "progress_meta": fields(
        code, step=step, details=str(result.get("stash_note") or ""), instruction=command)}


@local_git_objects()
def rollback_to_version(tag_or_sha: str, reason: str = "manual_rollback") -> Tuple[bool, str]:
    """Restore one exact local commit after pinning committed and dirty local state. Never fetch at reset.

    A refusal during preparation says ``before_tree_effects`` on the tuple outcome.
    Git's refusal to lock its sole reset carries the same fact on ``IndexLockRefusal``.
    """
    from ouroboros.store_switch import UnappliedCheckout
    from supervisor import git_ops as _g
    from supervisor.git_ops_rescue import ignored_transition_refusal

    # Ref preservation and rescue copy evidence, but cannot replace working
    # source. Only the reset below enters the uncertain tree-effect boundary.
    try:
        rc, target_sha, error = _g.git_capture(["git", "rev-parse", "--verify", f"{tag_or_sha}^{{commit}}"])
        if rc != 0:
            return UnappliedCheckout(False, f"Cannot resolve {tag_or_sha}: {error}")
        # Before the snapshot, whose stash commit would archive an ignored file that the index already dropped.
        if at_risk := ignored_transition_refusal(target_sha, via_head=False):
            return UnappliedCheckout(False, "Git-ignored files could not be kept safe; checkout was left "
                                           f"unchanged: {at_risk}")
        keep_ok, keep_branch = _g.preserve_local_ref_branch("HEAD", prefix="rollback-keep")
        if not keep_ok:
            return UnappliedCheckout(False, f"Could not preserve current HEAD before rollback: {keep_branch}")
        repo_state = _g._collect_repo_sync_state()
        rescue = _g._create_rescue_snapshot(branch=repo_state.get("current_branch", "unknown"),
                                           reason=reason, repo_state=repo_state)
        if rescue.get("diff_error"):
            return UnappliedCheckout(False, "Rescue snapshot could not capture tracked changes; checkout was left "
                                           f"unchanged: {rescue['diff_error']}")
        if incomplete := _g._rescue_untracked_incomplete(rescue):
            return UnappliedCheckout(False, f"Untracked-file rescue was incomplete; checkout was left unchanged: {incomplete}")
        cmd = ["git", "reset", "--hard", target_sha]
        _g._guard_live_repo_destructive_git(cmd)
    except Exception as exc:
        _g.log.warning("Rollback preparation failed", exc_info=True)
        return UnappliedCheckout(False, f"Rollback preparation failed; checkout was left unchanged: {exc}")
    except BaseException as exc:
        exc.before_tree_effects = True
        raise
    rc, out, error = _g.git_capture(cmd, repair_index=False)
    if rc != 0:
        from supervisor.git_ops_reset import IndexLockRefusal, _index_lock_refused

        if not _index_lock_refused(cmd, subprocess.CompletedProcess(cmd, rc, out, error)):
            return False, f"git reset failed: {error}"  # it may have moved the tree: the caller stays fenced
        refusal = IndexLockRefusal(rc, cmd, output=out, stderr=error)
        refusal.before_tree_effects = True  # this reset is the only tree command; Git died taking its lock
        _g.append_jsonl(_g.DRIVE_ROOT / "logs" / "supervisor.jsonl", {
            "ts": _g.utc_now_iso(), "type": "checkout_step_failed", "reason": reason, "target": tag_or_sha,
            "cmd": " ".join(cmd), "returncode": rc, "stderr": error, "keep_branch": keep_branch,
            "rescue_path": rescue.get("path")})
        raise refusal
    from supervisor.git_ops_reset import _record_checkout_facts

    state = {"current_sha": target_sha.strip()}
    _record_checkout_facts(state)

    _g.append_jsonl(
        _g.DRIVE_ROOT / "logs" / "supervisor.jsonl",
        {
            "ts": _g.utc_now_iso(),
            "type": "manual_rollback",
            "target": tag_or_sha,
            "reason": reason,
            "new_sha": state["current_sha"],
            "keep_branch": keep_branch,
            "remote_pushed": False,
            "branch": repo_state.get("current_branch") or _g.BRANCH_DEV,
        },
    )
    return True, (
        f"Rolled back to {tag_or_sha} ({state['current_sha'][:8]}). "
        f"Previous HEAD is preserved on {keep_branch}. Nothing was pushed."
    )


def promote_branch_exact(
    source_branch: str,
    stable_branch: str,
    *,
    push_remote: bool = False,
    remote_name: str = "origin",
    repo_dir: Optional[str] = None,
    expected_source_sha: str = "",
) -> Tuple[bool, Dict[str, Any]]:
    """Move local/optional remote stable refs to one captured source SHA.

    ``repo_dir`` scopes the ref operations to the caller's repository (the
    events handler passes its ctx.REPO_DIR); by default the supervisor's own
    checkout is used. The remote push always targets the supervisor checkout's
    remotes, so it is honestly skipped for a non-default ``repo_dir``, and only a
    personal code copy receives it (``publication_refusal``). Evolution supplies
    the reviewed source SHA and refuses if the branch capture no longer matches."""
    from supervisor import git_ops as _g
    from supervisor.git_ops_remotes import publication_choice, push_approved

    repo = Path(repo_dir) if repo_dir else _g.current_repo_dir()
    if reason := _g._update_checkout.boot_checkout_refusal(repo):
        return False, {"error": reason, "reason": "git_checkout_unverified"}

    def _capture(cmd: list) -> Tuple[int, str, str]:
        rc, out, err = _g._run_git_process_bounded(cmd, cwd=repo, env=_g.host_git_env(), timeout=None)
        return rc, out.strip(), err.strip()

    scoped_elsewhere = os.path.realpath(repo) != os.path.realpath(_g.current_repo_dir())
    publish = push_remote and not scoped_elsewhere and _g._has_remote(remote_name)
    if publish:
        target, refusal = publication_choice(remote_name)

    rc, source_sha, error = _capture(
        ["git", "rev-parse", "--verify", f"{source_branch}^{{commit}}"]
    )
    if rc != 0 or not source_sha:
        return False, {"error": error or f"cannot resolve {source_branch}"}
    if expected_source_sha and source_sha != expected_source_sha:
        return False, {"error": "The development branch no longer matches the reviewed commit receipt."}
    rc, _out, error = _capture(
        ["git", "branch", "-f", stable_branch, source_sha]
    )
    if rc != 0:
        return False, {"error": error or f"cannot update {stable_branch}"}
    rc, landed_sha, error = _capture(
        ["git", "rev-parse", "--verify", f"{stable_branch}^{{commit}}"]
    )
    if rc != 0 or landed_sha != source_sha:
        return False, {"error": f"{stable_branch} did not land on captured SHA {source_sha}"}

    result: Dict[str, Any] = {
        "sha": source_sha,
        "source_branch": source_branch,
        "stable_branch": stable_branch,
        "remote_pushed": False,
    }
    if publish:
        if refusal:
            result["remote_skipped"] = refusal
            return True, result
        rc, _out, error = push_approved(target,
            ["push", "--no-follow-tags", remote_name, f"{source_sha}:refs/heads/{stable_branch}"]
        )
        if rc == 0:
            result["remote_pushed"] = True
        else:
            result["remote_error"] = error or f"push to {remote_name} failed"
    return True, result


def recovery_git_log() -> tuple[int, dict]:
    """Read the current checkout's recovery list, never a parent or redirected repository."""
    from supervisor import git_ops as _g

    if reason := _g._update_checkout.boot_checkout_refusal(_g.current_repo_dir()):
        return 409, {"error": reason, "reason": "git_checkout_unverified"}
    with local_git_objects():
        commits = _g.list_commits(max_count=30)
        tags = _g.list_versions(max_count=20)
        rc, branch, _ = _g.git_capture(["git", "rev-parse", "--abbrev-ref", "HEAD"])
        rc2, sha, _ = _g.git_capture(["git", "rev-parse", "--short", "HEAD"])
    return 200, {"commits": commits, "tags": tags, "branch": branch if rc == 0 else "unknown", "sha": sha if rc2 == 0 else ""}

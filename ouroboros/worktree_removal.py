"""Exact Git worktree and pin removal; the proofs a retirement and its retry answer to, and what ends a finished
plain copy's term early; checkout failure evidence with retries on a changed root or process.

The registry keeps the first failure stamp and root identity. Only this process's
observed failures suppress another attempt: a deep lock release need not change
the root's stat, so a new process must try again. No timer or shared retry counter.
"""
from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import posixpath
import re
import sqlite3
import stat
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ouroboros.utils import utc_now_iso

_failed_here: Dict[str, tuple] = {}


def _identity(row: Dict[str, Any]) -> Optional[List[int]]:
    try:
        seen = Path(row.get("path") or "").lstat()
    except FileNotFoundError:
        return []
    except OSError:
        return None
    return [seen.st_dev, seen.st_ino, seen.st_mtime_ns, seen.st_ctime_ns]


def unchanged(row: Dict[str, Any]) -> bool:
    if "removal_failed_identity" not in row:
        return False
    identity = _identity(row)
    return row["removal_failed_identity"] == identity and _failed_here.get(str(row.get("path") or "")) == (
        os.getpid(), identity)  # a fork must retry too, even if it inherited the map


def record_failure(row: Dict[str, Any]) -> Dict[str, Any]:
    """Remember an actual failed attempt; return its durable evidence for the registry owner."""
    identity = _identity(row)
    _failed_here[str(row.get("path") or "")] = (os.getpid(), identity)
    return {**row, "removal_failed": row.get("removal_failed") or utc_now_iso(),
            "removal_failed_identity": identity}


def retired(row: Dict[str, Any], data_root: Any) -> None:
    """A retired checkout no longer needs process-local retry evidence, and the bytecode its sources left under the
    data root's prefix is owed to retirement now (``maintenance_retirement``)."""
    from ouroboros.maintenance_retirement import artifact_changed

    _failed_here.pop(str(row.get("path") or ""), None)
    artifact_changed(data_root, immediate=True)


def delete_snapshot_refs(repo: Path, refs: Dict[str, str], *, git_dir: bool, before_delete=None) -> bool:
    """Read exact pins; condition the whole Git transaction on those direct refs still naming their recorded objects."""
    from ouroboros import work_domain
    from ouroboros.subagent_worktrees import isolated_git_env
    from ouroboros.work_domain_commands import checkpoint

    if not refs:
        return True
    if not repo.is_absolute() or any(not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", oid) for oid in refs.values()):
        return False
    git = ["git", "-c", "core.hooksPath="] + (["--git-dir", str(repo)] if git_dir else [])
    opts = dict(cwd=str(repo), capture_output=True, env=isolated_git_env(), timeout=30)
    listed = work_domain.run([*git, "for-each-ref", "--format=%(refname)%09%(objectname)%09%(symref)", *refs], **opts)
    checkpoint()
    if listed.returncode or listed.stderr:
        return False  # a skipped broken ref is not proof of absence
    seen = set()
    for line in listed.stdout.splitlines():
        fields = os.fsdecode(line).split("\t")
        if len(fields) != 3:
            return False
        ref, oid, symbolic = fields
        if ref in refs:
            if oid != refs[ref] or symbolic:
                return False
            seen.add(ref)
    if not seen:
        return True
    changes = "".join(f"delete {ref} {oid}\n" if ref in seen else f"verify {ref} {'0' * len(oid)}\n"
                      for ref, oid in refs.items()).encode("ascii")
    if before_delete is not None:
        before_delete()
    return work_domain.run([*git, "update-ref", "--no-deref", "--stdin"], input=changes, **opts).returncode == 0


def runs_of_snapshot(root, snapshot_id: str) -> list:
    """The runs whose folder copy this is. No column holds the id: SQLite looks for it in every row's text, and only
    the rows that say it are decoded."""
    from ouroboros.delegate_custody_current import runs
    from ouroboros.utils import machine_json

    said = runs(root, "instr(facts, ?)", (machine_json(snapshot_id),))
    return [run for run in said.values() if run.snapshot_id == snapshot_id]


def release_result_pins(root: Path, preview: Dict[str, Any], live, *, before_delete=None) -> str:
    """Release an exact preview's pins without disposing its saved patch. Keep their addresses until Git proves removal."""
    from ouroboros import delegate_custody as custody, subagent_worktrees as sw, work_domain
    from ouroboros.owner_keep import gate
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock

    snap = preview["snapshot_id"]
    entry = next(iter(runs_of_snapshot(root, snap)), None)
    if entry is None:
        return "unreadable_record"
    lock = custody.disposition_lock_path(root, entry)
    lock.parent.mkdir(parents=True, exist_ok=True)
    fd = acquire_exclusive_file_lock(lock, timeout_sec=0, owner_aware_stale=True)
    if fd is None:
        return "busy"
    try:
        if not sw._task_proven_over(str(preview.get("task_id") or ""), root, live):
            return "in_use"
        with sw._record_lock(preview["path"], root, op="release_pins", task_id=str(preview.get("task_id") or "")), \
                gate(root, preview.get("task_id"), timeout_sec=0) as why:
            if why:
                return why
            row = sw._record_at(preview["path"], root, op="release_pins")
            if row != preview or work_domain.present(preview["path"]) is not False:
                return "changed"
            if snap not in custody.open_snapshot_ids(root):
                return "other"  # disposition or custody GC owns it now
            if not sw._unpin_snapshot(Path(str(row.get("target_root") or "")), row, before_delete=before_delete):
                return "other"
            sw._put_record({**{key: value for key, value in row.items()
                               if key not in ("baseline_ref", "result_ref", "result_sha", "result_tree")},
                            "pins_released": utc_now_iso()}, root)
        return ""
    finally:
        release_exclusive_file_lock(lock, fd)


def _worktree_field(path: Path, *, work: bool = False) -> str:
    """A Git metadata file's text; ``work``: a work-domain file, read only through its confined reader."""
    if work:
        from ouroboros import work_domain

        try:
            raw = work_domain.read_bytes(path, limit=4097, strict=True)
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.EINVAL, errno.EISDIR):
                raise ValueError("not a regular Git metadata file") from exc
            raise
    else:
        if not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError("not a regular Git metadata file")
        with path.open("rb") as stream:
            raw = stream.read(4097)
    if len(raw) > 4096 or b"\0" in raw:
        raise ValueError("invalid Git metadata field")
    return os.fsdecode(raw.removesuffix(b"\n"))


def worktree_gitdir(path: Path, *, work: bool = False) -> Path:
    prefix, _, name = _worktree_field(path / ".git", work=work).partition(" ")
    if prefix != "gitdir:" or not name:
        raise ValueError("invalid worktree gitfile")
    return path / name


def addressed_worktree_lock(admin: Path) -> Optional[str]:
    """Read the lock of an already bound admin entry: no file means unlocked, empty content means no reason."""
    from ouroboros import work_domain

    path = admin / "locked"
    work = work_domain.is_work(admin)
    if work != work_domain.is_work(path) or work and not work_domain.identity(path):
        raise ValueError("Git worktree lock is outside its domain")
    try:
        return _worktree_field(path, work=work).strip(" \t\r\n\v\f") or None
    except FileNotFoundError:
        return ""


def worktree_admin_path(worktree: Path, *, work: bool = False) -> Path:
    """Compare a forward pointer by its registry's address without ever following its final admin entry."""
    from ouroboros import work_domain

    admin = worktree_gitdir(worktree, work=work)
    spelling = work_domain.work_spelling(admin.parent)
    if not admin.name or admin.name == ".." or bool(spelling) != work:
        raise ValueError(f"Git worktree admin directory is outside its registry: {worktree}")
    return (Path(spelling) if work else admin.parent.resolve(strict=False)) / admin.name


def worktree_linked_common(worktree: Path) -> Path:
    """Read the addressed worktree's common-directory pointer, without asking Git."""
    from ouroboros import work_domain

    work = work_domain.is_work(worktree)
    if work and not work_domain.identity(worktree):
        raise ValueError(f"Git in the work domain names this registration at another address: {worktree}")
    admin = worktree_admin_path(worktree, work=work)
    field = admin / "commondir"
    if (work != work_domain.is_work(field) or work and not work_domain.identity(field) or
            not stat.S_ISDIR(work_domain.lstat(admin).st_mode)):
        raise ValueError(f"Git worktree admin directory is not readable in its domain: {worktree}")
    name = _worktree_field(field, work=work)
    if not name or work != work_domain.is_work(admin / name):
        raise ValueError(f"Git worktree common directory is outside its domain: {worktree}")
    return work_domain.settle(admin / name, identical=True)


def directory_identity(path: Path) -> list:
    """Name a directory and its filesystem identity, not a possibly retired referring checkout. A work-domain one
    keeps its spelling and is measured through the confined descent: the service never resolves it."""
    from ouroboros import work_domain

    if spelling := work_domain.work_spelling(path):
        resolved, info = spelling, work_domain.lstat(spelling)
    else:
        resolved = path.resolve(strict=True)
        info = resolved.stat()
    if not stat.S_ISDIR(info.st_mode) or not info.st_ino:
        raise ValueError(f"directory identity unavailable: {resolved}")
    return [str(resolved), info.st_dev, info.st_ino]


def _registry_entries(registry: Path, work: bool) -> List[Tuple[Path, str]]:
    """A ``worktrees`` folder's ``(entry, kind)``, a link named and never followed; none while it does not exist."""
    from ouroboros import work_domain

    try:
        if work:
            return [(registry / name, kind) for name, kind in work_domain.entries(registry)]
        found = []
        for entry in sorted(registry.iterdir()):
            with contextlib.suppress(FileNotFoundError):  # gone meanwhile
                mode = entry.lstat().st_mode
                found.append((entry, "link" if stat.S_ISLNK(mode) else "dir" if stat.S_ISDIR(mode) else "file"))
        return found
    except FileNotFoundError:
        return []


def worktree_registration_identity(common: Path, worktree: Path, *, linked_only: bool = False,
                                   recorded_admin: Optional[Path] = None) -> list:
    """Bind a signed-off preparation to its exact admin entry, even before Git writes the forward link or after Git
    removed the entry a stale one names. An entry Git itself never lists (a file such as ``.DS_Store``, a folder
    without a readable ``gitdir``) is skipped; a link there, or a ``gitdir`` that is a link, a special file or too long
    to read, is evidence this cannot read and raises. A work-domain repository is read through the confined descent
    and compared by spelling, which needs the container to spell both as the service does (else it raises).
    With ``linked_only`` only the addressed forward and back links count. ``recorded_admin`` reads only that entry
    and accepts a matching backlink without a forward link. Neither addressed mode lists the registry."""
    from ouroboros import work_domain

    work = bool(work_domain.work_spelling(common))
    if work != work_domain.is_work(worktree) or (
            work and not (work_domain.identity(common) and work_domain.identity(worktree))):
        raise ValueError(f"Git in the work domain names this registration at another address: {worktree}")

    def spelled(path: Path) -> Path:  # as the repository's own domain names it: the service never resolves a work path
        return Path(posixpath.normpath(os.fspath(path))) if work else path.resolve(strict=False)

    def backlink(admin: Path) -> Optional[Path]:  # None: no gitdir Git can read, so Git lists this entry nowhere
        link = admin / "gitdir"
        if (admin.parent != registry or admin.name == ".." or work != work_domain.is_work(link) or
                work and not work_domain.identity(link)):
            raise ValueError(f"Git worktree admin directory is outside its registry: {worktree}")
        try:
            if not stat.S_ISDIR(work_domain.lstat(admin).st_mode):
                raise ValueError(f"Git worktree entry {admin.name} is not a directory: {worktree}")
            if stat.S_ISDIR(work_domain.lstat(link).st_mode):
                return None
        except FileNotFoundError:
            return None
        return spelled(admin / _worktree_field(link, work=work))

    registry = spelled(common / "worktrees")
    if work != work_domain.is_work(registry) or (work and not work_domain.identity(registry)):
        raise ValueError(f"Git worktree registry is outside its domain: {worktree}")
    spelling = work_domain.work_spelling(worktree)
    expected = Path(posixpath.join(spelling, ".git")) if spelling else worktree.resolve(strict=False) / ".git"
    if recorded_admin is not None:
        return directory_identity(recorded_admin) if backlink(recorded_admin) == expected else []
    try:
        admin = worktree_admin_path(worktree, work=work)
        target = backlink(admin)
    except FileNotFoundError:  # no forward link yet
        admin, target = None, None
    if target is None:
        if linked_only:
            return []
        matches = []
        for entry, kind in _registry_entries(registry, work):
            if kind == "link":
                raise ValueError(f"Git worktree entry {entry.name} is a link this cannot read: {worktree}")
            if kind == "dir" and backlink(entry) == expected:
                matches.append(entry)
        if not matches:
            return []
        if len(matches) != 1:
            raise ValueError(f"ambiguous Git worktree registration: {worktree}")
        admin, target = matches[0], expected
    if target != expected:
        raise ValueError(f"Git worktree links do not agree: {worktree}")
    return directory_identity(admin)


def checkout_identity(path: Path, common: Path, admin: str = "") -> list:
    """Match a linked checkout in both directions; deletion may change the root's directory times. ``admin``: the
    entry recorded for a checkout whose own link an interrupted removal already deleted; its backlink answers. A
    work-domain checkout is read by the confined descent and compared by spelling, never resolved here."""
    from ouroboros import work_domain

    root = work_domain.lstat(path)
    if not stat.S_ISDIR(root.st_mode) or not root.st_ino or _junction(root):
        raise ValueError("not a measurable checkout directory")
    if admin or work_domain.is_work(path):
        recorded = Path(admin) if admin else None
        bound = worktree_registration_identity(recorded.parents[1] if recorded else common, path, linked_only=True,
                                               recorded_admin=recorded)
        if not bound:
            raise ValueError("checkout registration does not match")
        if recorded:
            return [root.st_dev, root.st_ino, 0, 0, admin]
        entry = bound[0]
    else:
        entry = worktree_gitdir(path).resolve(strict=True)
        if not entry.parent.samefile(common / "worktrees") or not (  # one directory, however its project was spelled
                entry / _worktree_field(entry / "gitdir")).samefile(path / ".git"):
            raise ValueError("checkout registration does not match")
    gitfile = work_domain.lstat(path / ".git")
    if not stat.S_ISREG(gitfile.st_mode) or not gitfile.st_ino or _junction(gitfile):
        raise ValueError("not a measurable Git link")
    return [root.st_dev, root.st_ino, gitfile.st_dev, gitfile.st_ino, str(entry)]


def lost_link_admin(row: Dict[str, Any], path: Path) -> str:
    """The recorded admin entry that answers for a retiring copy whose own Git link its removal already took, else ""."""
    from ouroboros import work_domain

    return row["retirement"]["subject"]["checkout"][4] if row.get("retiring") and not work_domain.lexists(path / ".git") else ""


def _junction(info: os.stat_result) -> bool:
    return not stat.S_ISLNK(info.st_mode) and bool(getattr(info, "st_file_attributes", 0) & 0x400)


def index_entries(path: Path, *, env: Optional[Dict[str, str]] = None, run=None) -> bytes:
    from ouroboros.subagent_worktrees import _git_env, _host_env

    return _git_env(path, "ls-files", "-s", "-z", env={**(env or _host_env()), "GIT_OPTIONAL_LOCKS": "0"}, run=run).stdout


def direct_ref_target(repo: Path, ref: str, **options) -> str:
    from ouroboros.subagent_worktrees import _git

    found = _git(repo, "for-each-ref", "--format=%(refname)%09%(objectname)%09%(symref)", ref, **options)
    if found.stderr:
        raise ValueError("Git could not read the retirement ref")
    for line in found.stdout.splitlines():
        name, oid, symbolic = line.split("\t")
        if name == ref:
            if symbolic or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", oid):
                raise ValueError("not a direct retirement ref")
            return oid
    return ""


def candidate_subject(row: Dict[str, Any], path: Path, *, admin: str = "", run=None) -> Dict[str, Any]:
    """The checkout and Git state that must survive a removal retry, apart from deleted files. ``admin``: as in
    ``checkout_identity``; Git is then told that directory, never left to discover an enclosing repository. Read with
    the capture's own Git flags: what it can save (another user's copy included) can be measured too."""
    from ouroboros import work_domain
    from ouroboros.subagent_worktrees import _git, _host_env
    from ouroboros.workspace_residual import _SAFE_GIT_FLAGS

    options = {"env": _host_env(**({"GIT_DIR": admin, "GIT_WORK_TREE": str(path)} if admin else {})),
               "run": lambda cmd, **kwargs: (run or work_domain.run)([cmd[0], *_SAFE_GIT_FLAGS, *cmd[1:]], **kwargs)}
    common = row.get("git_dir") or path / _git(path, "rev-parse", "--git-common-dir", **options).stdout.strip()
    checkout = checkout_identity(path, Path(common), admin)
    head = _git(path, "symbolic-ref", "-q", "HEAD", check=False, **options)
    if head.returncode not in (0, 1):
        raise ValueError("Git HEAD identity is unreadable")
    return {"checkout": checkout, "head_ref": head.stdout.strip(),
            "tip": _git(path, "rev-parse", "--verify", "HEAD^{commit}", **options).stdout.strip(),
            "branch": direct_ref_target(path, f"refs/heads/{row['branch']}", **options) if row.get("branch") else "",
            "index_sha256": hashlib.sha256(index_entries(path, **options)).hexdigest()}


def candidate_retry_holds(row: Dict[str, Any], path: Path, expected_pin: str) -> bool:
    """Read-only revalidation of the first removal's proof, never a recapture."""
    from ouroboros.subagent_worktrees import _git_env, _host_env

    proof = row["retirement"]
    pin, saved = proof["pin"], proof["commit"]
    repo = Path(row["repo_dir"])
    if bool(pin) != bool(saved) or (pin and (pin != expected_pin or direct_ref_target(repo, pin) != saved)):
        return False
    try:
        path.lstat()
    except FileNotFoundError:
        return True  # already gone; the caller only forgets its registration, and keeps its branch
    subject = proof["subject"]
    if candidate_subject(row, path) != subject:
        return False
    tree = _git_env(path, "ls-tree", "-r", "-t", "-z", saved or subject["tip"], env=_host_env()).stdout
    return remaining_tree_matches(path, tree) and candidate_subject(row, path) == subject and (
        not pin or direct_ref_target(repo, pin) == saved)


def candidate_retry_refusal(row: Dict[str, Any], path: Path, pin_prefix: str) -> str:
    """Free's passive preview uses the same survivor proof as removal without taking its locks or writing a pin."""
    from ouroboros.work_domain_commands import checkpoint

    proof = row.get("retirement")
    if not isinstance(proof, dict) or not proof.get("subject"):
        return "capture_incomplete"
    try:
        return "" if candidate_retry_holds(row, path, pin_prefix + row["candidate_id"]) else "changed"
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        checkpoint()
        return "capture_incomplete"


def plain_retry_refusal(row: Dict[str, Any], path: Path, data_root: Path, *, run=None, index_control=None) -> str:
    """Why an interrupted removal of a plain copy may not go on, or ``""``; read-only, never a recapture.

    The first save must read back whole, and each survivor must be what that save or the copy's own commit holds, by
    the inventory that made the save. What the removal already took is expected, the copy's Git link included: the
    admin entry the record names then answers for it. Deleting ``.gitignore`` turns released entries into untracked
    ones, so a path is judged by what the save says of it, never by the list it now stands in.
    """
    from ouroboros import work_domain, workspace_residual as residual
    from ouroboros.work_domain_commands import checkpoint

    checkpoint = index_control.checkpoint if index_control else checkpoint
    proof = row.get("retirement")
    if not isinstance(proof, dict) or not proof.get("subject"):
        return "capture_incomplete"
    try:
        files, released = residual.saved_capture(data_root, row, proof)
        admin = lost_link_admin(row, path)

        def lasting(subject):  # a restart may renumber devices; a link the removal took has no inode left
            _, root, _, link, registered = subject["checkout"]
            return {**subject, "checkout": [root, link if not admin else 0, registered]}

        if lasting(candidate_subject(row, path, admin=admin, run=run)) != lasting(proof["subject"]):
            return "changed"
        work = residual.safe_checkout_work(path, {"git_dir": admin} if admin else None, run=run, index_control=index_control)
        for rel in sorted({*work["tracked"], *work["untracked"], *work["ignored"]}):
            checkpoint()
            if work_domain.lexists(path / rel) and not (
                    _saved_survivor(path / rel, files[rel]) if rel in files else
                    rel in released and residual._ignored_size(path / rel) == released[rel]
                    and not residual.is_nested_repository_entry(path, rel)):
                return "changed"
        return ""
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error, subprocess.SubprocessError):
        checkpoint()
        return "capture_incomplete"


def _saved_survivor(path: Path, saved: Dict[str, Any]) -> bool:
    """One survivor beside its row of the saved manifest. The removal itself may add owner read and write bits, which
    Windows shows for group and others too: a mode decides nothing there."""
    from ouroboros.platform_layer import IS_WINDOWS
    from ouroboros.workspace_file_outputs import _side

    side = _side(path)
    if side["kind"] == "symlink":
        return saved == {"type": "symlink", "target": side["link_target"]}
    return saved["type"] == "file" and (side["sha256"], side["size"]) == (saved["sha256"], saved["size"]) and (
        IS_WINDOWS or not (side["mode"] ^ saved["mode"]) & ~(stat.S_IRUSR | stat.S_IWUSR))


def custody_hold(row: Dict[str, Any], data_root: Path, result: Dict[str, Any], runs, owed=None) -> str:
    """Why nothing may remove this plain copy yet: its task or tree is paused, a run of ``runs`` (``data_root`` and the
    open runs read here -> rows) is its task's or works inside it, a start that is requested and not yet bound executes
    inside it, or a kept service still owes outputs in it or in the ``.env`` that goes with it (``owed``: the debts a
    listing already read). The engine may already be at work where such a start executes, whoever requested it; a start
    that only names the copy as its target, or is its task's and executes elsewhere, holds nothing (a review of its
    source may stay unbound for good). Runs and starts are one snapshot, so a start bound meanwhile is seen as its run.
    One list for the automatic pass, Free's preview and the owner's discard; a fact that cannot be read raises."""
    from ouroboros import owner_pause, subagent_worktrees as sw
    from ouroboros.delegate_custody import custody_log_unreadable
    from ouroboros.delegate_custody_current import open_held_and_pending
    from ouroboros.tools.kept_service_outputs import owed_declarations, owed_output_hold

    task_id, path = str(row.get("task_id") or ""), Path(str(row.get("path") or ""))
    tree = {task_id, str(result.get("root_task_id") or (result.get("metadata") or {}).get("root_task_id") or task_id)}
    if any(owner_pause.fence_closed(owner_pause.read_fence(data_root, member)) for member in tree):
        return "owner_paused"
    if custody_log_unreadable(data_root):
        return "record_unreadable"
    held, starts = open_held_and_pending(data_root)
    for run in runs(data_root, held):
        places = [str(getattr(run, name, "") or "") for name in ("execution_root", "target_root")]
        if task_id in (run.task_id, getattr(run, "snapshot_task_id", "")) or any(
                place and sw._is_within(Path(place), path) for place in places):
            return "custody_held"
    if any(place and sw._is_within(Path(place), path) for place in (str(start.get("execution_root") or "") for start in starts)):
        return "custody_held"
    owed = owed_declarations(data_root) if owed is None else owed
    return owed_output_hold(data_root, path, owed=owed) or owed_output_hold(data_root, f"{path}.env", owed=owed)


def early_release(row: Dict[str, Any], data_root: Any, live, *, members=None, recorded: bool = False) -> Tuple[str, ...]:
    """What ends a finished plain copy's retention term whatever its age; ``()`` keeps the term. Its own task (never a
    retry that superseded it) COMPLETED, and either its recorded parent decided ``integrated`` or ``irrelevant`` on that
    exact result in the root's ledger (``("decided", <sha256>)``) or the parent and every Continue successor are proven
    over (``("line", parent, *successors)``, ``session_scratch.line_hold``; MEMBERS: its answers for one pass). No
    parent, another status, a retry's verdict, a body candidate, an unreadable record or a ledger row that cannot be read
    keeps the term. ``recorded``: the recheck under the copy's custody (``owner_keep`` lock order), where LIVE answers
    the earlier probe and the line's processes are not counted again."""
    from ouroboros import subagent_worktrees as sw
    from ouroboros.session_scratch import line_hold
    from ouroboros.task_results import STATUS_COMPLETED, load_task_result
    from ouroboros.task_status import effective_task_result
    from ouroboros.task_tree_ledger import child_result_disposition_row
    from ouroboros.tools.join_ledger import _child_disposition_lineage, _child_result_sha256

    task, root = str(row.get("task_id") or ""), sw._data_dir(data_root)
    try:
        record = load_task_result(root, task, strict=True) if str(row.get("kind") or "plain") == "plain" else None
        parent = _child_disposition_lineage(record or {})[1]
        result = effective_task_result(root, record) if parent and parent != task else {}  # the hash's full view
        lineage = _child_disposition_lineage(result)
        if lineage[1:] != (parent, task) or result.get("status") != STATUS_COMPLETED:
            return ()
        digest = _child_result_sha256(result)
        decided = child_result_disposition_row(*lineage, digest, data_root=root, strict=True)
        if decided.get("payload", {}).get("disposition") in ("integrated", "irrelevant"):
            return ("decided", digest)
        if str(row.get("base_sha") or "") != str(row.get("target_head") or ""):  # a base only the copy's branch holds
            from ouroboros.headless import current_workspace_manifest

            if "baseline_entries" not in json.loads(current_workspace_manifest(root, task, result).read_text(encoding="utf-8")):
                return ()  # a capture older than its recorded base: a later Continue applies it against that commit
        basis: List[str] = []
        return () if line_hold(root, parent, live, members=members, basis=basis, check_processes=not recorded) else tuple(basis)
    except Exception:
        return ()


def _saved_blob(entry: os.DirEntry, info: os.stat_result, mode: bytes, oid: bytes) -> bool:
    """Exact disk bytes (not Git's clean-filter answer); never open a link or special file as a stream."""
    from ouroboros.work_domain_commands import checkpoint

    digest = hashlib.sha1() if len(oid) == 40 else hashlib.sha256()
    if stat.S_ISLNK(info.st_mode) and mode == b"120000":
        link = os.fsencode(os.readlink(entry.path))
        digest.update(f"blob {len(link)}\0".encode() + link)
    elif stat.S_ISREG(info.st_mode) and mode in (b"100644", b"100755"):
        if os.name != "nt" and bool(info.st_mode & stat.S_IXUSR) != (mode == b"100755"):
            return False
        digest.update(f"blob {info.st_size}\0".encode())
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(os.open(entry.path, flags), "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                return False
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                checkpoint()
                digest.update(chunk)
    else:
        return False
    return digest.hexdigest().encode() == oid


def remaining_tree_matches(path: Path, tree_listing: bytes) -> bool:
    """A live checkout can be retried only if every survivor still belongs to the saved Git tree.

    Missing paths are expected. Added paths (even ignored ones), byte changes, and unknown types hold the copy.
    The caller separately checks the administrative link, index and refs.
    """
    from ouroboros.work_domain_commands import checkpoint

    expected = {}
    for item in tree_listing.split(b"\0"):
        checkpoint()
        if item:
            metadata, rel = item.split(b"\t", 1)
            mode, _, oid = metadata.split()
            expected[os.fsdecode(rel)] = (mode, oid)
    pending = [(path, "")]
    while pending:
        folder, prefix = pending.pop()
        own = os.lstat(folder)
        if not stat.S_ISDIR(own.st_mode) or _junction(own):
            return False
        with os.scandir(folder) as entries:
            for entry in entries:
                checkpoint()
                if not prefix and entry.name == ".git":
                    continue  # already bound to the registered admin dir
                rel = prefix + entry.name
                info = entry.stat(follow_symlinks=False)
                mode, oid = expected.get(rel, (b"", b""))
                if _junction(info):
                    return False
                if stat.S_ISDIR(info.st_mode) and mode == b"040000":
                    pending.append((entry.path, rel + "/"))
                elif stat.S_ISDIR(info.st_mode) and mode == b"160000":
                    with os.scandir(entry.path) as contents:
                        if next(contents, None) is not None:
                            return False
                elif not _saved_blob(entry, info, mode, oid):
                    return False
    return True


def _repo_git(repo: Path):
    from ouroboros.git_observation import host_git_env

    def run(args: List[str], timeout: Optional[float] = 30) -> Tuple[int, str, str]:
        res = subprocess.run(["git", *args], cwd=str(repo), env=host_git_env(), capture_output=True, timeout=timeout)
        return res.returncode, os.fsdecode(res.stdout), os.fsdecode(res.stderr)
    return run


def _entry_mode(path: Path) -> Optional[int]:
    with contextlib.suppress(FileNotFoundError):
        return path.lstat().st_mode
    return None


def _legacy_worktree(registry: Path, worktree: Path, matches) -> Tuple[str, str, str | None]:
    # Old porcelain cannot frame arbitrary path bytes and may omit locks entirely.
    registry_mode = _entry_mode(registry)
    if registry_mode is not None and not stat.S_ISDIR(registry_mode):
        return "unknown", "", ""
    found = None
    for admin in registry.iterdir() if registry_mode is not None else ():
        if not stat.S_ISDIR(admin.lstat().st_mode):
            return "unknown", "", ""
        link = Path(_worktree_field(admin / "gitdir"))
        if not link.is_absolute() or link.name != ".git":
            return "unknown", "", ""
        if matches(str(link.parent)):
            if found:
                return "unknown", "", ""
            found = admin, link.parent
    if not found:
        return ("not listed" if _entry_mode(worktree / ".git") is None else "unknown"), "", ""
    admin, path = found
    # A vanished folder has only Git's backlink. A present folder must point back to the same admin entry.
    mode = _entry_mode(path)
    if mode is not None and (not stat.S_ISDIR(mode) or worktree_gitdir(path).resolve(strict=True) != admin.resolve()):
        return "unknown", "", ""
    lock = admin / "locked"
    return "registered", str(path), (_worktree_field(lock) or None) if _entry_mode(lock) is not None else ""


def listed_worktree(repo: Path, worktree: Path, *, git=None, literal: bool = False) -> Tuple[str, str, str | None]:
    """Read (state, Git's path spelling, lock reason); None means locked without a reason. Only a rejected ``-z`` falls
    back. ``literal``: Git ran in the work domain, so its paths match only as spelled and an old porcelain is unknown;
    this host's metadata never answers for them."""
    run = git or _repo_git(repo)
    want = os.fspath(worktree)
    real = want if literal else os.path.normcase(os.path.realpath(want))
    leaves = {os.path.basename(want.rstrip("/\\")).lower(), os.path.basename(real).lower()}

    def matches(path):
        if not literal and os.path.basename(path.rstrip("/\\")).lower() in leaves:
            with contextlib.suppress(OSError):
                return os.path.normcase(os.path.realpath(path)) == real or os.path.samefile(path, want)
        return path == want

    try:
        rc, out, err = run(["worktree", "list", "--porcelain", "-z"], 30)
        if rc == 0 and out.endswith("\0\0"):
            for row in out[:-2].split("\0\0"):
                first, *fields = row.split("\0")
                if not first.startswith("worktree "):
                    return "unknown", "", ""
                if matches(path := first[len("worktree "):]):
                    reason = next((field.partition(" ")[2] or None for field in fields
                                   if field == "locked" or field.startswith("locked ")), "")
                    return "registered", path, reason
            return "not listed", "", ""
        if (not literal and rc == 129 and not out and err.split("\n", 1)[0].rstrip("\r") == "error: unknown switch `z'"
                and (registry := repo_worktrees_registry(repo, git=run))):
            return _legacy_worktree(registry, Path(worktree), matches)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        pass
    return "unknown", "", ""


def remove_worktree_registration(repo: Path, worktree: Path, *, git=None, override_initializing: bool = False,
                                 timeout: float = 30, literal: bool = False) -> str:
    """Remove one registration; double-force an exact ``initializing`` lock only with proven ownership and writer exit.
    ``literal`` reads Git's list as ``listed_worktree`` does for a work-domain repository.
    Never ``git worktree prune`` here: it also drops the registrations of copies that belong to somebody else."""
    run = git or _repo_git(repo)

    def attempt(target: str, *, extra_force: bool = False) -> str:
        force = ["--force", "--force"] if extra_force else ["--force"]
        rc, _out, err = run(["worktree", "remove", *force, target], timeout)
        if rc < 0:
            raise subprocess.SubprocessError((err or "").strip() or f"git worktree remove ended by signal {-rc}")
        return "" if rc == 0 else ((err or "").strip() or "git worktree remove failed")

    want = os.fspath(worktree)
    try:
        if not (why := attempt(want)):
            return ""
        state, path, reason = listed_worktree(repo, worktree, git=run, literal=literal)
        if state != "registered":
            return "" if state == "not listed" else "Git could not list its worktrees"
        if override_initializing and reason == "initializing":
            return attempt(path, extra_force=True)
        return attempt(path) if path != want else why
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        from ouroboros.tools.shell_process import CommandStopped

        if isinstance(exc, CommandStopped):
            raise
        return f"{type(exc).__name__}: {exc}"


def repo_worktrees_registry(repo: Path, *, git=None) -> Optional[Path]:
    with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):
        rc, raw, _err = (git or _repo_git(repo))(["rev-parse", "--git-path", "worktrees"], 15)
        path = Path(raw.removesuffix("\r\n").removesuffix("\n"))
        if rc == 0 and path.name == "worktrees":
            return (Path(repo) / path.parent).resolve(strict=True) / path.name
    return None

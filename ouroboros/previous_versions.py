"""What a person's file held before this work changed it.

Before a file tool replaces the bytes of a person's file it keeps them in the work's own canonical store, unless they
are already safe: this work put exactly these bytes there itself, or the Git project it works in has them committed.
The copy is no result: it lies under ``source_handles``, outside every list of deliverables, and lives with the work's
other records until the person frees it in Storage, where Ouroboros proposes files (``payload_release``). The answer of
the call that changed the file names its absolute path, which a later message of the same conversation (another task)
can still open.

Nothing is kept of a new file, of an append (the former bytes are the beginning of the file), of what Ouroboros owns
itself (a folder that differs only in letter case counts as the same, as for every guard), of a skill, or inside an
isolated copy of a project, whose original stands untouched in its own folder. A document that a person opened from chat
lies in the data folder and is theirs all the same (``opened_from_chat``). Of what a command changes only the files it
declared as ``outputs`` are seen here (``keep_before_command``); what it wrote without declaring counts as somebody
else's from then on.
"""

from __future__ import annotations

import contextlib
import hashlib
import pathlib
import stat
import tempfile
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple

from ouroboros import work_domain

FOLDER = "previous_versions"
_THEIRS = "the person's "


def remember_landed(ctx: Any, target: pathlib.Path, version: Any) -> None:
    """This work itself left these bytes at ``target``: ``version`` is their running SHA-256, which an append of its
    own carries on, or the digest measured of a command's result. Kept on the work's own context, so another work's
    writes are never taken for this one's. A restart forgets it, which costs one copy more. Bytes that ``keep`` found
    there already, a person's file written once more as it was, stay the person's."""
    if _landed(ctx).get(str(target)) != _THEIRS + (version.hexdigest() if hasattr(version, "hexdigest") else version):
        _landed(ctx)[str(target)] = version


def remember_appended(ctx: Any, target: pathlib.Path, data: bytes) -> None:
    """This work added ``data`` to what stood at ``target``: its own version still, if what stood there was."""
    version = _landed(ctx).pop(str(target), None)
    if hasattr(version, "update"):
        version.update(data)
        remember_landed(ctx, target, version)


def _landed(ctx: Any) -> Dict[str, Any]:
    return vars(ctx).setdefault("_landed_whole", {})


def _own(ctx: Any, target: Any) -> str:
    version = _landed(ctx).get(str(target), "")
    return version.hexdigest() if hasattr(version, "hexdigest") else version


def keep(ctx: Any, changes: Iterable[Tuple[Any, str]]) -> Tuple[Dict[pathlib.Path, str], str]:
    """Keep what each binding's target holds before the call gives it this text: ``(lines, refusal)``.

    ``lines`` say, per target, where its previous version stands. When the bytes could not be kept (a full disk, a
    file that cannot be read) none of these files may change and ``refusal`` says why; on Cyber Pro the work decides
    for itself, so it goes on and the line says that nothing was kept."""
    from ouroboros.consciousness_authority import task_runtime_mode
    from ouroboros.protected_artifacts import block_reason_for_path
    from ouroboros.runtime_mode_policy import mode_has_unrestricted_agency
    from ouroboros.tool_access import canonical_data_root

    lines: Dict[pathlib.Path, str] = {}
    present: List[Tuple[Any, Dict[str, Any]]] = []
    lost: Dict[pathlib.Path, Tuple[Exception, bool]] = {}  # why, and whether the file itself had been read
    for binding, text in changes:
        target = pathlib.Path(binding.target_path)
        try:
            if not _persons_file(ctx, binding) or work_domain.kind(target) not in {"file", "link"}:
                continue  # a link is left only on a container's path, whose writer goes through it
            measured = _measure(target)
        except Exception as exc:  # noqa: BLE001 - the person's bytes are still in place
            lost[target] = exc, False
            continue
        if measured["sha256"] == _own(ctx, target):
            continue
        if measured["sha256"] == hashlib.sha256(text.encode("utf-8")).hexdigest():
            _landed(ctx)[str(target)] = _THEIRS + measured["sha256"]
            continue
        if denied := next((reason for operation in ("read_bytes", "copy") if (
                reason := block_reason_for_path(ctx, target, operation, binding))), ""):
            lines[target] = f"Previous version of {target} not kept: this work may not copy it ({denied})"
            continue
        present.append((binding, measured))
    committed = _committed(present)
    made: List[pathlib.Path] = []
    for binding, measured in present:
        target = pathlib.Path(binding.target_path)
        if target in committed:
            continue
        try:
            copy, new = _store(ctx, target, measured)
            made += [copy] if new else []
            lines[target] = _kept(target, copy, measured["size"])
        except Exception as exc:  # noqa: BLE001 - the person's bytes are still in place
            lost[target] = exc, True
    for target, (exc, read) in lost.items():
        if not mode_has_unrestricted_agency(task_runtime_mode(ctx)):
            _drop(made)
            return {}, (f"⚠️ PREVIOUS_VERSION_ERROR: {_problem(target, exc)}, so nothing was written. "
                        f"{_way(exc, canonical_data_root(ctx), read)}, then repeat the call.")
        lines[target] = f"⚠️ PREVIOUS_VERSION_NOT_KEPT: {_problem(target, exc)}"
    return lines, ""


def keep_before_command(ctx: Any, outputs: Mapping[str, Tuple[bool, int, str]], project: Optional[pathlib.Path],
                        unread: str = "") -> List[Dict[str, Any]]:
    """Keep the declared outputs of a command that already stand as files, by what was measured of them just before it.

    A document that is no text (a spreadsheet, a PDF) is changed by a script. A command is never refused over a copy:
    what could not be kept is said, and so is ``unread``, why some of the outputs could not be measured. Nothing is
    kept inside ``project``, the Git checkout it runs in, where a build makes its products again and Git has what was
    committed; and nothing of a folder's members. ``changed_by_command`` words the answer once the command ended."""
    from ouroboros.tool_access_user_files import ouroboros_owns

    checkout = work_domain.settle(project) if project is not None else None
    kept: List[Dict[str, Any]] = [{"line": "⚠️ PREVIOUS_VERSION_NOT_KEPT: a declared output could not be read before "
                                           f"the command ({unread})"}] if unread else []
    for name, (exists, size, digest) in outputs.items():
        target = pathlib.Path(name)
        if (not exists or _own(ctx, name) == digest or ouroboros_owns(ctx, target)
                or checkout is not None and target.is_relative_to(checkout)):
            continue
        one: Dict[str, Any] = {"target": target, "sha256": digest}
        try:
            if work_domain.kind(target) == "dir":
                continue
            one["copy"], one["made"] = _store(ctx, target, {"size": size, "sha256": digest})
            one["line"] = _kept(target, one["copy"], size)
        except Exception as exc:  # noqa: BLE001 - the command runs all the same, and its result says so
            one["line"] = f"⚠️ PREVIOUS_VERSION_NOT_KEPT: {_problem(target, exc)}"
        kept.append(one)
    return kept


def changed_by_command(kept: Iterable[Dict[str, Any]]) -> List[str]:
    """What the answer of an ended command says: a document it left as it was needs neither a line nor the new copy.
    Equal files of one name share a copy, on a Mac or Windows also when the names differ in letter case: the disk tells
    which copies are one file, and a copy some line names stays."""
    said, spare = [], []
    for one in kept:
        try:
            same = "target" in one and _measure(one["target"])["sha256"] == one["sha256"]
        except Exception:  # noqa: BLE001 - gone or unreadable by now: what was kept of it is said
            same = False
        if not same:
            said.append(one)
        elif one.get("made"):
            spare.append(one)

    def stored(one: Dict[str, Any]) -> Tuple[int, int]:
        info = one["copy"].stat()
        return info.st_dev, info.st_ino

    with contextlib.suppress(OSError):  # the disk does not tell: all of them stay
        named = {stored(one) for one in said if "copy" in one}
        _drop([one["copy"] for one in spare if stored(one) not in named])
    return [one["line"] for one in said]


def _drop(copies: Iterable[pathlib.Path]) -> None:
    """Remove copies this call made and no answer names. One that will not go never costs the call its answer."""
    from ouroboros.artifact_storage import unlink_owned_temp

    for copy in copies:
        with contextlib.suppress(OSError):
            unlink_owned_temp(copy, copy.lstat(), failed=True)


def _kept(target: pathlib.Path, copy: pathlib.Path, size: int) -> str:
    return f"Previous version of {target} kept at {copy} ({size} bytes); copying it over the file puts it back"


def _way(exc: Exception, root: pathlib.Path, read: bool) -> str:
    """What the refusal advises: free the full disk, look at a file that could not even be read, or at both ends of a
    copy that failed (another program may have saved the file meanwhile)."""
    from ouroboros.artifact_storage import _NO_SPACE

    if getattr(exc, "errno", None) in _NO_SPACE:
        return f"Free space on the disk of {root} (Dashboard → Storage → Free shows what can go)"
    return ("See that nothing else is writing the file and that its copy can be written under "
            f"{root / 'task_results' / 'artifacts'}" if read else "Make the file readable or move it aside")


def _problem(target: pathlib.Path, exc: Exception) -> str:
    return f"the previous version of {target} could not be kept ({type(exc).__name__}: {exc})"


def _persons_file(ctx: Any, binding: Any) -> bool:
    from ouroboros.config import SETTINGS_PATH
    from ouroboros.contracts.task_constraint import normalize_task_constraint
    from ouroboros.settings_launch_inputs import settings_control_path
    from ouroboros.tool_access_user_files import opened_from_chat, ouroboros_owns

    target = pathlib.Path(binding.target_path)
    if binding.skill_name or binding.root not in {"user_files", "active_workspace"} and not opened_from_chat(ctx, target):
        return False
    if binding.root == "active_workspace":
        constraint = normalize_task_constraint(getattr(ctx, "task_constraint", None))
        if "self_worktree" in {getattr(ctx, "workspace_mode", ""), constraint.surface if constraint else ""}:
            return False  # an isolated copy: the original stands in the project's own folder
    return not ouroboros_owns(ctx, target) and settings_control_path(target, SETTINGS_PATH) is None


def _measure(target: pathlib.Path) -> Dict[str, Any]:
    from ouroboros.artifact_storage import stream_artifact_file

    return work_domain.measure(target) if work_domain.is_work(target) else stream_artifact_file(target)


def _committed(present: List[Tuple[Any, Dict[str, Any]]]) -> Set[pathlib.Path]:
    """The workspace targets whose very bytes are committed, by content: an empty ``git status`` proves less (a local
    setting hides untracked files, ``skip-worktree`` hides an edit, an outer repository says nothing of a submodule).
    By content as Git stores it: a project's own line-end conversion is what a checkout gives back. No repository, no
    Git or a refusal of it commits nothing."""
    targets = [pathlib.Path(binding.target_path) for binding, _ in present if binding.root == "active_workspace"]
    if not targets:
        return set()
    from ouroboros.git_observation import host_git_env

    base = next(pathlib.Path(binding.base_path) for binding, _ in present if binding.root == "active_workspace")

    def git(*command: str) -> Optional[str]:
        answer = work_domain.run(["git", "--literal-pathspecs", *command, "--", *names], cwd=str(base),
                                 env=host_git_env(), capture_output=True)
        return answer.stdout.decode("utf-8", errors="surrogateescape") if answer.returncode == 0 else None

    try:
        names = [target.relative_to(base).as_posix() for target in targets]
        tree, blobs = git("ls-tree", "-z", "HEAD"), git("hash-object")
    except (OSError, ValueError):
        return set()
    if tree is None or blobs is None:
        return set()
    head = {name: row.split(" ")[2] for row, tab, name in (entry.partition("\t") for entry in tree.split("\0")) if tab}
    return {target for target, name, blob in zip(targets, names, blobs.split()) if head.get(name) == blob}


def _store(ctx: Any, target: pathlib.Path, measured: Dict[str, Any]) -> Tuple[pathlib.Path, bool]:
    """The copy's own file in the canonical store of this work, and whether it is new there: named by its bytes (sixteen
    digits of their digest, for a Windows path has 260 characters), with the permissions the file had; equal files of
    one name share it."""
    from ouroboros.artifacts import (
        copy_artifact_file, immutable_artifact_name, task_artifact_dir_path, task_id_for_artifacts,
    )
    from ouroboros.tool_access import canonical_data_root

    store = task_artifact_dir_path(canonical_data_root(ctx), task_id_for_artifacts(ctx), create=True)
    kept = store / "source_handles" / FOLDER / immutable_artifact_name(target, measured["sha256"][:16])
    if kept.is_file() and kept.stat().st_size == measured["size"]:
        return kept, False
    if not work_domain.is_work(target):
        # Its permissions alone: a document locked in Finder would hand its lock on, and nothing could remove the copy.
        copy_artifact_file(target, kept, expected=measured, mode=stat.S_IMODE(target.stat().st_mode))
        return kept, True
    held = work_domain.lstat(target).st_mode
    with tempfile.TemporaryFile() as spool:  # a container's file is read out by its confined intake first
        work_domain.measure(target, spool)
        spool.flush()
        copy_artifact_file(spool, kept, expected=measured, mode=0o600 if stat.S_ISLNK(held) else stat.S_IMODE(held))
    return kept, True

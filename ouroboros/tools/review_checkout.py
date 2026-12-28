"""The isolated review checkout's lifecycle: its marker, its materialization and its removal
(``review_subject.isolated_checkout`` and ``restore_released_subject`` make it; ``review_checking_prune`` retires it).

``<token>/checkout.json`` (``CHECKOUT_MARKER``) names the task the checkout serves and ``writer_common``, the Git
directory that made it. ``preparing``/``materializing`` mark a write before Git starts and ``removal_unconfirmed`` a
removal; a settled writer failure records ``writer_registration``, and a removal Git began without finishing leaves
``removal_ended``: its files may be partial, so it is never read again, only removed again. Missing folders and Git
entries do not measure a writer's end. The owner's Keep is read under that task's custody lock (``owner_keep.gate``), or under the hold of
a caller that has it (retirement, restore). A call with no task removes a failed preparation only by the marker it
wrote itself. A work-domain repository's Git directory and registration are read through ``worktree_removal``'s
confined reads and compared by their own spellings, only where the container spells them as the service does.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import pathlib
import re
import stat
import subprocess
import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Callable, Iterator, Optional

from ouroboros.review_copy_write import TIME_OVER, TIME_WORDS, CopyWatch, copy_git, write_files
from ouroboros.tools.review_binary_context import StagedDiffUnavailable
from ouroboros.work_domain_commands import checkpoint, command_owner

if TYPE_CHECKING:
    from ouroboros.tools.review_subject import FrozenSubject

CHECKOUT_MARKER = "checkout.json"
log = logging.getLogger(__name__)


class CheckoutPreparationUnconfirmed(StagedDiffUnavailable):
    """The isolated checkout was not prepared and what is at its path is kept as it is, unread: a preparation's
    end no wave confirmed, or a checkout Git would not unregister. No reviewer reads it; the message says what
    this process observed there."""


class CheckoutTimeOver(CheckoutPreparationUnconfirmed):
    """The time of the work that prepares the checkout was over while it was being written."""


def preparation_ended() -> tuple:
    """For ``except``: a Stop or the ended time during a preparation goes up as it is; no wave is left to run anywhere."""
    from ouroboros.tools.shell_process import CommandStopped

    return CommandStopped, CheckoutTimeOver


def _git_run(repo_dir, args, *, timeout=300) -> subprocess.CompletedProcess:
    from ouroboros.tools import review_subject  # the module's patch seam stays where it was

    return review_subject._git_run(repo_dir, args, timeout=timeout)


def _git_bytes(repo_dir, args):
    from ouroboros.tools import review_subject

    return review_subject._git_bytes(repo_dir, args)


def _checkout_git(repo, args, *, timeout=300, env=None, stop=None):
    """A review-checkout writer returns only after a measured local or backend tree exit; the Windows Job end of its
    ordinary Stop (even at publication) carries ``OWNED_STOP_EXIT``, not a Git refusal or a Panic receipt."""
    from ouroboros.git_observation import host_git_env

    if stop is None and (owner := command_owner()):
        stop = owner.stopped
    return copy_git(["git", *args], cwd=repo, env=host_git_env() if env is None else env, timeout=timeout, stop=stop)


def checkout_watch(data_root, task_id: str, ctx=None, *, closes: Optional[datetime] = None) -> CopyWatch:
    """The shared copy's writer stops with its command's owner, at the end of the window it serves (``closes``), and
    with whatever the turn that prepares it hears while it waits for a reviewer's answer: a Stop, Wrap up, its deadlines
    and its running time (``TaskModelWait.control_reason``, which leaves the letter to the turn), in the pool too. The
    supervisor's clock began before the wait's: its letter about a spent time names that time (``control_cause``). A
    call without such a wait has its task's deadline."""
    from ouroboros.deadline_utils import deadline_expired, utc_now

    owner, waiter = command_owner(), getattr(ctx, "model_wait_context", None)

    def control() -> Optional[str]:
        if owner is not None and owner.stopped():
            return "stopped"
        if closes is not None and closes <= utc_now():
            return "execution_deadline"
        if waiter is not None:
            reason, letter = waiter.control_reason(), getattr(waiter, "control_cause", "")
            return letter if reason == "finalize_requested" and letter in TIME_WORDS else reason
        return "deadline" if ctx is not None and deadline_expired(ctx) else None

    return CopyWatch("The reviewers' shared code copy", data_root=data_root, task_id=task_id, control=control,
                     progress=getattr(ctx, "emit_progress_fn", None),
                     refusal=lambda watch: CheckoutTimeOver(f"{TIME_WORDS[watch.cause]} while the reviewed copy was being "
                                                            "written; nothing was sent, its unfinished copy is kept"))


def _ended_by(watch: Optional[CopyWatch], exc: BaseException) -> BaseException:
    """Whose time ended a Git command that ``watch`` stopped: the watch's own refusal, or the Stop as it is."""
    return watch.refusal() if watch is not None and watch.ended == TIME_OVER else exc


def _checkout_domain(root: str, checkout: pathlib.Path) -> bool:
    """Require Git, the checkout and its marker to agree on domain and absolute spelling before effects."""
    from ouroboros import work_domain

    paths = (root, checkout.parent, checkout)
    mapped = [bool(work_domain.work_spelling(path)) for path in paths]
    if any(mapped) and not all(work_domain.identity(path) for path in paths):
        raise work_domain.WorkDomainRefused("Git and the checkout need the same domain and identical paths")
    return mapped[0]


def _registration(root: str, checkout: pathlib.Path, *, git_dir: str = "") -> str:
    return _registrations(root, checkout, git_dir=git_dir)[0]


def _registered_state(lock: Optional[str]) -> str:
    return "registered" if lock == "" else f"registered, locked ({lock or 'no reason'})"


def _registrations(root: str, *checkouts: pathlib.Path, git_dir: str = "") -> list[str]:
    """How Git in ``root`` lists ``checkout`` now (with its lock reason); ``unknown`` when the list is unreadable. A
    work-domain repository's list keeps its own spellings (``listed_worktree(literal=True)``): only a checkout the
    container spells as the service does can match one; any other's listing is unknown, never absent."""
    from ouroboros.worktree_removal import listed_worktree

    from functools import lru_cache

    @lru_cache(maxsize=None)  # one Git list for both spellings in this observation
    def read(args, timeout):
        try:
            result = _git_run(root, ["--git-dir", git_dir, *args] if git_dir else list(args), timeout=timeout)
        except Exception as exc:  # a refusal before any start, a RuntimeError's included: unread, never "not listed"
            return 1, "", repr(exc)
        return result.returncode, os.fsdecode(result.stdout or b""), os.fsdecode(result.stderr or b"").strip()

    result = []
    for checkout in checkouts:
        try:
            literal = _checkout_domain(root, checkout)
        except Exception as exc:
            result.append(f"unknown (worktree list failed: {exc!r})")
            continue
        detail = ""

        def git(args, timeout):
            nonlocal detail
            rc, out, detail = read(tuple(args), timeout)
            return rc, out, detail

        state, _path, lock = listed_worktree(pathlib.Path(root), checkout, git=git, literal=literal)
        result.append(f"unknown (worktree list failed: {detail or 'no detail'})" if state == "unknown" else
                      _registered_state(lock) if state == "registered" else state)
    return result


def _presence(path: pathlib.Path) -> str:
    from ouroboros.work_domain import lstat

    try:
        lstat(path)
        return "present"
    except FileNotFoundError:
        return "absent"
    except (OSError, ValueError) as exc:
        return f"unknown ({type(exc).__name__})"


def _hold_end(checkout: pathlib.Path, registration: str) -> str:
    """What ends this hold, from its marker: a fact a later wave or retirement observes, never elapsed time."""
    try:
        marker = _checkout_marker(checkout.parent) or {}
    except (OSError, ValueError):
        return "its unreadable checkout.json keeps it from every wave and retirement"
    if _writer_unconfirmed(marker):
        return ("no wave can read or replace it; retirement needs proof of another boot on the same local host "
                "and no Keep or reader hold" if marker.get("writer_boot") and (
                    marker.get("removal_unconfirmed") or marker.get("writer_registration")) else
                "its writer's end is unconfirmed and retirement has no proof with which to release it")
    if marker.get("removal_ended"):
        return ("no wave reads it again; its task's next wave or retirement can repeat the exact removal "
                "once Keep is clear and no reader still holds it")
    if registration.startswith("registered, locked") and registration != "registered, locked (initializing)":
        return "Git keeps it while its lock's holder keeps the lock"
    if marker.get("preparing"):
        if isinstance(marker.get("writer_registration"), list):
            return ("its task's next wave, or retirement after task end, can remove it while its recorded registration "
                    "still matches, Keep is clear and no reader still holds it")
        if not ("writer_common" not in marker and registration == "registered" and _linked_checkout(checkout)):
            return "nothing recorded proves what its preparation made, so no wave or retirement removes it"
        return "retirement can unregister this legacy checkout after task end, once Keep is clear and no reader holds it"
    return "retirement can unregister it once its task ended, Keep is clear and no live task or review still holds it"


def _left_facts(root: str, checkout: pathlib.Path) -> str:
    """What this process observed at a checkout it leaves as it is, each fact ``unknown`` when unread, and what
    ends the hold."""
    registration = _registration(root, checkout)
    return (f"kept as it is at {checkout} (folder {_presence(checkout)}, .git {_presence(checkout / '.git')}, "
            f"Git registration {registration}); no reviewer read it. While it is kept, this round's "
            "subject is not reviewed from a checkout in this task (a commit gate reads the live index synchronously "
            f"instead); {_hold_end(checkout, registration)}")


def _never_started(exc: BaseException) -> bool:
    """The exception itself proves no process started (``work_domain.WorkDomainRefused``, an executor's
    ``RuntimeError``). Any other, a plain ``OSError`` included, leaves the command's end unknown."""
    return getattr(exc, "process_not_started", None) is True


def _checkout_marker(checkout_root: pathlib.Path) -> Optional[dict]:
    from ouroboros import work_domain

    try:
        if not stat.S_ISDIR(work_domain.lstat(checkout_root).st_mode):
            raise ValueError("checkout token is not a directory")
        path = checkout_root / CHECKOUT_MARKER
        raw = work_domain.read_bytes(path, strict=True) if work_domain.is_work(path) else path.read_bytes()
        marker = json.loads(raw.decode("utf-8"))
    except FileNotFoundError:
        return None
    if not isinstance(marker, dict) or marker.get("schema_version") != 1:
        raise ValueError("invalid checkout marker")
    return marker


def _writer_unconfirmed(marker: Optional[dict]) -> bool:
    return bool(marker and (marker.get("materializing") or marker.get("removal_unconfirmed")))


def _local_writer_boot(checkout_root: pathlib.Path, common: str, nonce: str) -> list | None:
    """No host evidence for a deployment with a separate execution domain, even on the same computer."""
    from ouroboros import platform_layer, work_domain

    if not platform_layer.IS_MACOS or work_domain.managed():
        return None
    proof = platform_layer.local_boot_witness(nonce, checkout_root, common)
    return [nonce, *proof] if proof else None


def _removal_ended(marker: dict) -> dict:
    from ouroboros.utils import utc_now_iso

    ended = {**marker, "materializing": False, "removal_ended": utc_now_iso()}
    ended.pop("removal_unconfirmed")
    return ended


def _retirement_marker(checkout_root: pathlib.Path, marker: Optional[dict]) -> Optional[dict]:
    """A reboot proves the old local writer's end, not completion or a right to that path. Only retirement uses
    this view, after its separate checks for Keep, readers and a finished owner. No marker is changed here.
    """
    if not _writer_unconfirmed(marker):
        return marker
    boot, common = marker.get("writer_boot"), marker.get("writer_common")
    if (not isinstance(boot, list) or len(boot) != 3 or not all(
            isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{size}}}", value)
            for value, size in zip(boot, (32, 64, 64))) or not isinstance(common, list) or len(common) != 3
            or not isinstance(common[0], str) or not pathlib.Path(common[0]).is_absolute()):
        return marker
    current = _local_writer_boot(checkout_root, common[0], boot[0])
    if not current or current[1] != boot[1] or current[2] == boot[2]:
        return marker
    if marker.get("removal_unconfirmed") and isinstance(marker.get("removal_registration"), list):
        return _removal_ended(marker)
    proof = marker.get("writer_registration")
    if (marker.get("preparing") is True and isinstance(proof, list) and len(proof) == 3
            and marker.get("writer_checkout") in ("repo", "repo.noindex") and not marker.get("removal_unconfirmed")):
        return {**marker, "materializing": False}
    return marker  # add may not have registered; a reboot cannot attest what owns a new registration


def _common_dir(root: str) -> pathlib.Path | None:
    from ouroboros import work_domain

    rc, out, _err = _git_bytes(root, ["rev-parse", "--git-common-dir"])
    if rc or not out:
        return None
    named = pathlib.Path(root) / os.fsdecode(out).removesuffix("\n").removesuffix("\r")
    if bool(work_domain.work_spelling(root)) != bool(work_domain.work_spelling(named)):
        raise work_domain.WorkDomainRefused("Git's common directory is outside its domain")
    return named


def _recorded_common(marker: Optional[dict], checkout: pathlib.Path) -> str:
    """The Git common directory a marker records, while that directory is still the one recorded; else ``""``."""
    from ouroboros.worktree_removal import directory_identity

    common = (marker or {}).get("writer_common")
    if isinstance(common, list) and len(common) == 3 and isinstance(common[0], str):
        with contextlib.suppress(Exception):  # unproven, never absent
            _checkout_domain(common[0], checkout)
            if directory_identity(pathlib.Path(common[0])) == common:
                return common[0]
    return ""


def _write_marker(path: pathlib.Path, marker: dict) -> None:
    from ouroboros import work_domain
    from ouroboros.utils import atomic_write_json, machine_json

    if work_domain.is_work(path):
        work_domain.write_file(path, machine_json(marker).encode("utf-8"))
    else:
        atomic_write_json(path, marker)


def _rmdir(path: pathlib.Path) -> None:
    from ouroboros import work_domain

    if work_domain.is_work(path):
        work_domain.remove_empty_dir(path)
    else:
        path.rmdir()


def _unlink_marker(path: pathlib.Path) -> None:
    from ouroboros import work_domain

    if work_domain.is_work(path):
        work_domain.remove(path)
    else:
        path.unlink(missing_ok=True)


@contextlib.contextmanager
def _observe_removal(on_effect):
    """Keep a returned or possibly started effect; a refusal before start says nothing about earlier effects."""
    try:
        yield
    except BaseException as exc:
        if on_effect is not None and not _never_started(exc):
            on_effect()
        raise
    else:
        if on_effect is not None:
            on_effect()


def _checkout_directory_names(path: pathlib.Path) -> list[str]:
    from ouroboros import work_domain

    return [name for name, _ in work_domain.entries(path)] if work_domain.is_work(path) else os.listdir(path)


def _release_empty_token(checkout_root: pathlib.Path, *, on_effect=None) -> None:
    names = _checkout_directory_names(checkout_root)
    if any(name != CHECKOUT_MARKER for name in names):
        raise ValueError("other files remain under the checkout token")
    checkpoint()
    if CHECKOUT_MARKER in names:
        with _observe_removal(on_effect):
            _unlink_marker(checkout_root / CHECKOUT_MARKER)
    with _observe_removal(on_effect):
        _rmdir(checkout_root)


def _settled_preparation_repo(marker: Optional[dict], checkout: pathlib.Path, task_id: str,
                              *, own: Optional[dict] = None) -> str:
    """Only a settled writer's original Git common directory can release its registration: the marker of the task
    asking, or for a call with no task the very marker it wrote (``own``), never every marker without a task."""
    if not (marker and marker.get("preparing") is True and marker.get("materializing") is False
            and not marker.get("removal_unconfirmed") and not marker.get("removal_ended")
            and isinstance(marker.get("writer_registration"), list)):
        return ""
    if not (marker.get("task_id") == task_id if task_id else own is not None and marker == own):
        return ""
    return _recorded_common(marker, checkout)


def _preparation_left(checkout_root: pathlib.Path, *, settled_owner: Optional[str] = None) -> str:
    """A partial checkout cannot supply reviewed files; only a replacing writer (``settled_owner``, ``""`` for a call
    with no task) may ignore its own settled failure or the removal Git left unfinished at its own token, which it
    repeats first."""
    try:
        return _preparation_reason(checkout_root, _checkout_marker(checkout_root) or {}, settled_owner=settled_owner)
    except (OSError, ValueError) as exc:
        return f"its checkout.json is unreadable ({type(exc).__name__})"


def _preparation_reason(checkout_root: pathlib.Path, marker: dict, *, settled_owner: Optional[str] = None) -> str:
    """Judge the marker the caller actually read; a replacing writer may retry measured ends, not unknown ones."""
    if marker.get("removal_unconfirmed"):
        return f"its checkout.json records a removal at {marker['removal_unconfirmed']} whose end no wave confirmed"
    if marker.get("removal_ended") and not marker.get("materializing"):
        return "" if settled_owner is not None and settled_owner == str(marker.get("task_id") or "") else (
            f"its checkout.json records a removal at {marker['removal_ended']} that left its files partial")
    if marker.get("materializing") or marker.get("preparing") and not (settled_owner and _settled_preparation_repo(
            marker, checkout_path(checkout_root), settled_owner)):
        return (f"its checkout.json records a preparation begun at {marker.get('created_at') or 'an unrecorded time'} "
                "whose end no wave confirmed")
    return ""


@contextlib.contextmanager
def _owner_gate(data_root: pathlib.Path, owner: str) -> Iterator[str]:
    """Why the owner's Keep keeps the checkout, read under that task's custody lock (``owner_keep.gate``), else ``""``.
    A caller already holding the lock (retirement's gate, restore) is read under its own hold: the lock is not
    reentrant. A busy lock or an unreadable task document keeps the checkout too."""
    from ouroboros.owner_keep import OWNER_KEEP, gate, is_kept, kept_at
    from ouroboros.task_custody import holds_task_custody_lock

    try:
        held = holds_task_custody_lock(data_root, owner)
    except Exception:  # no task: no Keep to read (``gate`` takes no lock either); else ``gate`` answers below
        held = False
    with contextlib.ExitStack() as stack:
        if held:
            why = OWNER_KEEP if is_kept(data_root, owner) else ""
        else:
            try:
                why = stack.enter_context(gate(data_root, owner))
            except Exception as exc:  # ``CustodyBusy``, or a root whose custody cannot be read: nothing goes
                why = f"busy ({exc!r})"
        yield ("" if not why else f"task {owner}'s custody lock is {why}" if why.startswith("busy") else
               f"the owner kept task {owner}'s materials" if kept_at(data_root, owner) else
               f"task {owner}'s document shows no readable Keep, so it is kept as if the owner kept it")


def _discard_checkout(root: str, checkout_root: pathlib.Path, checkout: pathlib.Path, *, task_id: str = "",
                      git_dir: str = "", retired: bool = False, own: Optional[dict] = None, on_effect=None,
                      watch: Optional[CopyWatch] = None) -> str:
    """Record intent before removal, under the Keep of the task the marker names (``_owner_gate``), which a release
    and every other remover take too. After a failed preparation, let Git remove owned files and rmdir the empty
    shell (``_removed``). An unconfirmed writer, including a remover, keeps everything. With a preparation's ``watch``
    Git removes until a Stop or that time ends it, else five minutes."""
    try:
        judged = _checkout_marker(checkout_root)
    except (OSError, ValueError) as exc:
        return f"cannot record worktree removal: {exc!r}"
    removal = _retirement_marker(checkout_root, judged) if retired else judged
    if _writer_unconfirmed(removal):
        action = "a removal" if removal.get("removal_unconfirmed") else "file materialization"
        return f"its checkout.json records {action} whose end no wave confirmed"
    owner = str(judged.get("task_id") or "") if judged is not None else task_id
    with _owner_gate(checkout_root.parents[2], owner) as kept:
        if kept:
            return kept
        try:
            if _checkout_marker(checkout_root) != judged:
                return "the checkout marker changed before its owner's Keep was read"
        except (OSError, ValueError) as exc:
            return f"cannot record worktree removal: {exc!r}"
        return _removed(root, checkout_root, checkout, removal, task_id=task_id, git_dir=git_dir, retired=retired,
                        own=own, on_effect=on_effect, watch=watch)


def _override_initializing(marker: dict, *, failed: bool, ended: bool, retired: bool) -> bool:
    return failed or retired and (ended or "writer_common" not in marker and not marker.get("preparing"))


def _lock_prevents_removal(state: str, override: bool) -> bool:
    return state.startswith("registered, locked") and not (state == _registered_state("initializing") and override)


def _removed(root: str, checkout_root: pathlib.Path, checkout: pathlib.Path, marker: Optional[dict], *,
             task_id: str, git_dir: str, retired: bool, own: Optional[dict], on_effect,
             watch: Optional[CopyWatch] = None) -> str:
    """Remove linked files only through Git, under Keep. Once Git may have touched a copy it never becomes readable
    again. Retry a measured failure through the same registration, not whatever replaced it at that path."""
    from ouroboros import work_domain
    from ouroboros.force_remove import force_rmtree
    from ouroboros.utils import utc_now_iso
    from ouroboros.worktree_removal import (
        directory_identity, remove_worktree_registration, worktree_admin_path, worktree_registration_identity,
    )

    marker_path = checkout_root / CHECKOUT_MARKER
    prior = marker or {}
    ended = bool(prior.get("removal_ended"))
    failed = bool(prior.get("preparing") and "writer_common" in prior and not ended)
    try:
        if failed or ended:
            producer = (_settled_preparation_repo(marker, checkout, task_id, own=own) if failed
                        else _recorded_common(marker, checkout))
            if not producer:
                return "the earlier writer's Git directory is unrecorded or no longer matches"
            root = git_dir = producer
        elif not root:  # only a finished checkout with a readable link can outlive its Git directory
            if not _detached_finished(checkout, prior, None):
                return "the checkout's original Git registration is unproven"
            root = git_dir = str(worktree_admin_path(checkout).parent.parent)
        literal = _checkout_domain(root, checkout)
        common = pathlib.Path(git_dir) if git_dir else _common_dir(root)
        if common is None:
            return "the checkout's Git common directory could not be read"
        common = work_domain.settle(common)
        original_name = prior.get("removal_checkout" if ended else "writer_checkout" if failed else "")
        if original_name in ("repo", "repo.noindex"):
            checkout = checkout_root / original_name
        other = checkout_root / ("repo" if checkout.name == "repo.noindex" else "repo.noindex")
        detached = _detached_finished(checkout, prior, common)
        missing_common = detached and _presence(common) == "absent"
        state, alternate = ("not listed", "not listed") if missing_common else _registrations(
            root, checkout, other, git_dir=git_dir)
        if state.startswith("unknown") or alternate.startswith("unknown"):
            return f"Git registration unavailable ({state}; alternate spelling {alternate})"
        if not (failed or ended) and alternate.startswith("registered") and state == "not listed" and all(
                _presence(path) == "absent" for path in (checkout, other)):
            checkout, other, state, alternate = other, checkout, alternate, state
        if alternate != "not listed" or _presence(other) != "absent":
            return f"the other checkout spelling is still present or registered: {other.name}"
        current = worktree_registration_identity(common, checkout) if state != "not listed" else []
        if state != "not listed" and not current:
            return "Git lists a registration but its ownership could not be read"
        if _retry_registration_changed(prior, current, failed=failed, ended=ended):
            return "the earlier writer's Git registration no longer matches"
        override = _override_initializing(prior, failed=failed, ended=ended, retired=retired)
        if _lock_prevents_removal(state, override):
            return f"worktree remove failed (Git keeps the worktree {state})"
        had_home = _presence(checkout_root) == "present"
        was_present = _presence(checkout)
        linked = _linked_checkout(checkout)
        if was_present.startswith("unknown"):
            return f"the checkout folder is {was_present}"
        if linked and _finished_registration_changed(checkout, prior, current):
            return "the finished checkout's folder or Git pointer changed"
        checkpoint()
        work_domain.make_dirs(checkout_root)
        removing = {"schema_version": 1, "task_id": task_id, **prior,
                    "writer_common": prior.get("writer_common", []) if missing_common else directory_identity(common),
                    "removal_checkout": checkout.name,
                    "removal_registration": current,
                    "preparing": True, "materializing": True, "removal_unconfirmed": utc_now_iso()}
        removing["writer_boot"] = _local_writer_boot(checkout_root, str(common), uuid.uuid4().hex)
        _write_marker(marker_path, removing)
    except Exception as exc:
        return f"cannot record worktree removal: {exc!r}"

    unknown = touched = False
    recheck_error = None

    def recheck(read, /, *args, **kwargs):
        nonlocal recheck_error
        try:
            return read(*args, **kwargs)
        except BaseException as exc:
            recheck_error = exc  # this reader's unknown exit cannot change a previous writer's exit
            raise

    def retain_after_failure() -> None:
        if touched and not failed:  # its files may be partial now: never read again, only removed again
            _write_marker(marker_path, _removal_ended(removing))
        elif marker is not None:
            _write_marker(marker_path, marker)
        else:
            _unlink_marker(marker_path)
            if not had_home:
                _rmdir(checkout_root)

    def git(args, timeout):
        nonlocal unknown, touched
        argv = ["--git-dir", git_dir, *args] if git_dir else args
        if args[:2] != ["worktree", "remove"]:
            result = recheck(_git_run, root, argv, timeout=timeout)
        else:
            if unknown:
                raise subprocess.SubprocessError("the earlier remove's end is not confirmed")
            if _checkout_marker(checkout_root) != removing or directory_identity(common) != removing["writer_common"] or (
                    worktree_registration_identity(common, checkout) != current) or (
                    _presence(checkout) != "absent" and not _linked_checkout(checkout)):
                raise ValueError("the checkout or its Git registration changed before removal")
            checkpoint()  # after the final identity/Keep checks, before the command can change files
            try:
                with _observe_removal(on_effect):
                    result = _checkout_git(root, argv, timeout=None if watch else timeout, stop=watch)
            except BaseException as exc:
                stopped = getattr(exc, "tree_ended", False) is True
                unknown, touched = unknown or not (_never_started(exc) or stopped), touched or stopped
                if isinstance(exc, Exception) and not isinstance(
                        exc, (OSError, ValueError, subprocess.SubprocessError)):
                    raise subprocess.SubprocessError(repr(exc)) from exc  # the remover's own refusal, never escaping
                raise
            unknown = getattr(result, "backend_settled", True) is False or (
                result.returncode < 0 and not getattr(result, "backend_settled", False))
            touched = True  # every started removal may have changed files regardless of its exit code
            if unknown:
                raise subprocess.SubprocessError("Git returned without confirming its writer ended")
        return result.returncode, os.fsdecode(result.stdout or b""), os.fsdecode(result.stderr or b"")

    try:
        why = ""
        if was_present == "present" and (not current or not linked):
            checkpoint()
            try:
                with _observe_removal(on_effect):
                    if detached and _detached_finished(checkout, prior, common):
                        touched = True  # only a finished, still-bound directory may go after its producer vanished
                        work_domain.remove_tree(checkout, local=force_rmtree)
                    else:
                        _rmdir(checkout)  # absence cannot confer ownership of its contents
                touched = True
            except (work_domain.WorkDomainUnsettled, subprocess.TimeoutExpired) as exc:
                return f"worktree remove failed ({exc!r}); its end is not confirmed"
            except OSError as exc:
                why = f"its unlinked folder cannot be removed as an empty directory ({exc!r})"
        if not why and current:
            why = remove_worktree_registration(pathlib.Path(root), checkout, git=git, timeout=300,
                                               override_initializing=override, literal=literal)
        if unknown:
            return f"worktree remove failed ({why}); its end is not confirmed"
        if not why:
            states = ("not listed", "not listed") if missing_common and _presence(common) == "absent" else recheck(
                _registrations, root, checkout, other, git_dir=git_dir)
            for path, registration in zip((checkout, other), states):
                if registration != "not listed" or (folder := _presence(path)) != "absent":
                    why = f"Git answers {registration} at {path.name}" if registration != "not listed" else (
                        f"Git answers {registration}, folder {folder} at {path.name}")
                    break
        try:
            if _checkout_marker(checkout_root) != removing:
                return "the checkout marker changed during removal"
        except (OSError, ValueError) as exc:
            return f"could not reread the checkout marker: {exc!r}"
        try:
            if not why:
                try:
                    _release_empty_token(checkout_root, on_effect=on_effect)
                    return ""
                except (work_domain.WorkDomainUnsettled, subprocess.TimeoutExpired) as exc:
                    return f"worktree remove failed ({exc!r}); its end is not confirmed"
                except (OSError, ValueError) as exc:
                    why, touched = f"the checkout token could not be removed as an empty directory ({exc!r})", True
            retain_after_failure()
        except BaseException as exc:
            if isinstance(exc, (OSError, ValueError)) or why and _never_started(exc):
                return f"worktree remove failed ({why or 'registration ended'}; could not restore checkout marker: {exc!r})"
            raise
        return f"worktree remove failed ({why})"
    except BaseException as exc:
        if not unknown and (exc is recheck_error or not getattr(exc, "unconfirmed", False)):
            try:
                if _checkout_marker(checkout_root) == removing:
                    retain_after_failure()
            except BaseException as restore:
                if not isinstance(restore, Exception) and not _never_started(restore):
                    raise
                log.warning("Could not record the interrupted checkout removal; its intent stays held", exc_info=True)
        raise


def checkout_path(parent: pathlib.Path) -> pathlib.Path:
    from ouroboros.unindexed import SUFFIX

    legacy = parent / "repo"
    return legacy if _presence(legacy) != "absent" else parent / ("repo" + SUFFIX)


def _linked_checkout(checkout: pathlib.Path) -> bool:
    from ouroboros.work_domain import lstat

    try:
        return stat.S_ISDIR(lstat(checkout).st_mode) and stat.S_ISREG(lstat(checkout / ".git").st_mode)
    except OSError:
        return False


def _detached_finished(checkout: pathlib.Path, marker: dict, common: pathlib.Path | None) -> bool:
    """A readable, finished checkout can outlive its Git repository. Require its original folder and pointer
    when recorded, and the pointer's exact missing admin entry (a broken or unreadable entry proves nothing)."""
    from ouroboros import work_domain
    from ouroboros.worktree_removal import directory_identity, worktree_admin_path

    if marker.get("preparing") or not _linked_checkout(checkout):
        return False
    work = work_domain.is_work(checkout)
    try:
        admin = worktree_admin_path(checkout, work=work)
        registry = work_domain.settle(common / "worktrees") if common is not None else admin.parent
    except (OSError, ValueError, RuntimeError):
        return False
    if common is None and (not marker or work or registry.name != "worktrees" or registry.parent.name != ".git"):
        return False
    if admin.parent != registry or work != work_domain.is_work(admin):
        return False
    proof = marker.get("finished_checkout")
    if proof is not None:
        with contextlib.suppress(OSError, ValueError):
            return proof == [directory_identity(checkout), str(admin)] and _presence(admin) == "absent"
        return False
    return _presence(admin) == "absent"


def _retry_registration_changed(marker: dict, current: list, *, failed: bool, ended: bool) -> bool:
    return bool((failed or ended) and current and
                current != marker.get("writer_registration" if failed else "removal_registration"))


def _finished_registration_changed(checkout: pathlib.Path, marker: dict, current: list) -> bool:
    from ouroboros.worktree_removal import directory_identity

    proof = marker.get("finished_checkout")
    return bool(current and proof is not None and proof != [directory_identity(checkout), current[0]])


def _unlinked_retry_registration(common: pathlib.Path, recorded: object) -> list:
    """With no forward link, return only the still-matching recorded admin entry; never discover registrations."""
    from ouroboros import work_domain

    if recorded == []:  # the prior writer recorded no registration
        return []
    if not isinstance(recorded, list) or len(recorded) != 3 or not isinstance(recorded[0], str):
        raise ValueError("the earlier writer's Git registration was not recorded")
    admin = pathlib.Path(recorded[0])
    registry = work_domain.settle(common / "worktrees", identical=True)
    if admin.parent != registry or admin.name == ".." or work_domain.is_work(admin) != work_domain.is_work(common):
        raise ValueError("the earlier writer's Git registration is outside its registry")
    try:
        info = work_domain.lstat(admin)
    except FileNotFoundError:
        return []  # removal still checks Git's full registration judgment
    if not stat.S_ISDIR(info.st_mode) or not info.st_ino or recorded[1:] != [info.st_dev, info.st_ino]:
        raise ValueError("the earlier writer's Git registration no longer matches")
    return recorded


def _checkout_offer_hold(checkout: pathlib.Path, marker: dict, task_id: str) -> str:
    """Free's passive filter: require addressed ownership, then check its lock. Remove still asks Git."""
    from ouroboros import work_domain
    from ouroboros.worktree_removal import addressed_worktree_lock, worktree_linked_common, worktree_registration_identity

    unproven = "checkout_ownership_unproven"
    try:
        linked = _linked_checkout(checkout)
        ended = bool(marker.get("removal_ended"))
        failed = bool(marker.get("preparing") and "writer_common" in marker and not ended)
        recorded = failed or ended or "writer_common" in marker
        common_hint = (_settled_preparation_repo(marker, checkout, task_id) if failed else
                       _recorded_common(marker, checkout) if recorded else "")
        if any(name not in (CHECKOUT_MARKER, checkout.name) for name in _checkout_directory_names(checkout.parent)):
            return unproven
        if marker and not failed and not ended and linked and _detached_finished(checkout, marker, None):
            return ""
        if recorded and not common_hint:
            return unproven
        if linked:
            # A retry goes by its recorded common directory, just as removal does.
            common = pathlib.Path(common_hint) if failed or ended else worktree_linked_common(checkout)
            _checkout_domain(str(common), checkout)
            if common_hint and common_hint != str(common):
                return unproven
            current = worktree_registration_identity(common, checkout, linked_only=True)
            if not current or _retry_registration_changed(marker, current, failed=failed, ended=ended) or (
                    _finished_registration_changed(checkout, marker, current)):
                return unproven
        else:
            present = _presence(checkout)
            if present != "absent" and not (
                    common_hint and stat.S_ISDIR(work_domain.lstat(checkout).st_mode)
                    and not _checkout_directory_names(checkout)):
                return unproven
            if failed or ended:
                _checkout_domain(common_hint, checkout)
                current = _unlinked_retry_registration(
                    pathlib.Path(common_hint), marker.get("writer_registration" if failed else "removal_registration"))
            elif (finished := marker.get("finished_checkout")) is not None:
                if not (common_hint and isinstance(finished, list) and len(finished) == 2 and isinstance(finished[1], str)):
                    return unproven
                # Either spelling can be recorded. A different folder in the token is not this checkout.
                folder = finished[0]
                other = checkout.with_name("repo" if checkout.name == "repo.noindex" else "repo.noindex")
                if not isinstance(folder, list) or len(folder) != 3 or _presence(other) != "absent":
                    return unproven
                parent = work_domain.settle(checkout.parent, identical=True)
                if present == "absent" and folder[0] == str(parent / other.name):
                    checkout = other
                if folder[0] != str(parent / checkout.name):
                    return unproven
                current = worktree_registration_identity(pathlib.Path(common_hint), checkout,
                                                        recorded_admin=pathlib.Path(finished[1]))
            else:
                return ""
        if current:
            state = _registered_state(addressed_worktree_lock(pathlib.Path(current[0])))
            if _lock_prevents_removal(state, _override_initializing(marker, failed=failed, ended=ended, retired=True)):
                return "checkout_git_locked"
        return ""
    except (OSError, ValueError, RuntimeError):
        return unproven


def _retained_checkout_proof(checkout: pathlib.Path, subject: dict, marker: dict) -> list:
    """Prove the parent, index and tracked files of this registered copy, including a markerless legacy copy.

    A surviving .git and index alone can describe files an interrupted removal no longer leaves. This proof is
    for reading a particular copy, never authority to remove it or to reconstruct missing diff bytes.
    """
    from ouroboros.worktree_removal import directory_identity, worktree_admin_path, worktree_registration_identity

    work = _checkout_domain(subject["root"], checkout)
    if left := _preparation_reason(checkout.parent, marker):
        raise ValueError(left)
    if (not _linked_checkout(checkout) or (common := _common_dir(subject["root"])) is None
            or not (registration := worktree_registration_identity(common, checkout))
            or worktree_admin_path(checkout, work=work) != pathlib.Path(registration[0])):
        raise ValueError("the retained checkout or its exact Git registration is unavailable")
    folder = directory_identity(checkout)
    if marker.get("finished_checkout") not in (None, [folder, registration[0]]):
        raise ValueError("the retained checkout's folder or Git pointer changed")
    rc, head, _err = _git_bytes(checkout, ["rev-parse", "--verify", "HEAD^{commit}"])
    if rc or head.decode("ascii", "replace").strip() != subject["base"]:
        raise ValueError("the retained checkout is no longer at the reviewed parent")
    rc, _out, _err = _git_bytes(checkout, ["diff-index", "--cached", "--quiet", "--ignore-submodules=none",
                                          subject["tree_sha"], "--"])
    if rc:
        raise ValueError("the retained checkout no longer contains the reviewed index")
    # Unlike diff-files, porcelain can recheck a stat-only change in memory. An offer must not refresh the disk index.
    rc, _out, _err = _git_bytes(checkout, ["--no-optional-locks", "-c", "diff.autoRefreshIndex=true", "diff",
                                           "--quiet", "--no-ext-diff", "--no-textconv", "--ignore-submodules=none", "--"])
    if rc:
        raise ValueError("the retained checkout's tracked files do not verify against its index")
    try:
        current = _checkout_marker(checkout.parent) or {}
    except (OSError, ValueError) as exc:
        raise ValueError(f"the retained checkout could not be verified: its checkout.json is unreadable ({exc})") from exc
    if current != marker:
        raise ValueError("the retained checkout changed during inspection")
    return [folder, registration]


def _materialize_checkout(root: str, checkout_root: pathlib.Path, checkout: pathlib.Path,
                          frozen: FrozenSubject, *, task_id: str = "", prior_owner: str = "",
                          watch: Optional[CopyWatch] = None) -> None:
    """Make the frozen subject's checkout at its path; the shared body of ``isolated_checkout`` and a restore, whose
    docstring says what each refusal leaves. A Stop (``CommandStopped``) or the ended time that ``watch`` hears while Git
    works, or when Git has just failed, removes nothing: the marker records that this writer ended, so the same task's
    next preparation replaces the partial copy."""
    from ouroboros import work_domain
    from ouroboros.git_observation import host_git_env
    from ouroboros.tools.shell_process import CommandStopped
    from ouroboros.utils import utc_now_iso
    from ouroboros.worktree_removal import directory_identity, worktree_registration_identity

    def refused(reason: str, *, made: bool = True, own: Optional[dict] = None) -> StagedDiffUnavailable:
        """Preserve the original refusal. A first-step refusal claims no registration; it releases only its empty
        token once neither spelling is present or registered."""
        if not made:
            paths = (checkout_root / "repo", checkout_root / "repo.noindex")
            try:
                states = _registrations(root, *paths)
                folders = [_presence(path) for path in paths]
                if states == ["not listed"] * 2 and folders == ["absent"] * 2:
                    _release_empty_token(checkout_root)
                    return StagedDiffUnavailable(reason)
                seen = f"Git answers {next(state for state in states if state != 'not listed')}" if any(
                    state != "not listed" for state in states) else f"the worktree folder is not absent ({folders})"
                _write_marker(checkout_root / CHECKOUT_MARKER, {**marker, "preparing": True, "materializing": False,
                                                              "writer_registration": []})
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                seen = f"its empty token could not be released ({exc!r})"
            return CheckoutPreparationUnconfirmed(
                f"{reason}; its preparation is kept because {seen}; " + _left_facts(root, checkout))
        if kept := _discard_checkout(root, checkout_root, checkout, task_id=task_id, own=own):
            return CheckoutPreparationUnconfirmed(f"{reason}; {kept}; " + _left_facts(root, checkout))
        return StagedDiffUnavailable(reason)

    def step(failure: str, run: Callable[[], subprocess.CompletedProcess], *, first: bool = False) -> bytes:
        try:
            ended = run()
        except CommandStopped as exc:
            settle_interrupted(exc, first)
            raise _ended_by(watch, exc)  # no new Git during unwinding
        except Exception as exc:  # an executor's RuntimeError that started nothing is a refusal, never unknown
            if first and _never_started(exc):
                raise refused(f"{failure}: {exc!r}", made=False) from exc
            if not (_never_started(exc) or getattr(exc, "tree_ended", False) is True):
                raise unconfirmed(f"{failure}: {exc!r}") from exc
            reason = repr(exc)
        except BaseException as exc:
            settle_interrupted(exc, first)
            raise
        else:
            if getattr(ended, "backend_settled", True) is False:
                raise unconfirmed(f"{failure}: the work domain did not confirm the writer ended")
            if ended.returncode == 0:
                return ended.stdout or b""
            reason = (ended.stderr or b"").decode("utf-8", "replace").strip() or f"Git exited {ended.returncode}"
            if ended.returncode < 0 and not getattr(ended, "backend_settled", False):
                raise unconfirmed(f"{failure}: {reason}")
            if first and ended.returncode > 0:  # an add may have refused a registration it did not make
                raise refused(f"{failure}: {reason}", made=False)
        settled_refusal(f"{failure}: {reason}")

    def unconfirmed(reason: str) -> CheckoutPreparationUnconfirmed:
        return CheckoutPreparationUnconfirmed(f"{reason}; its end is not confirmed, so it is " + _left_facts(root, checkout))

    def settle_interrupted(exc: BaseException, first: bool) -> None:
        if _never_started(exc) or getattr(exc, "tree_ended", False) is True:
            try:  # an add that Git itself refused made no registration, as one that never started
                # A signal can end an add after it registered the folder. Only a positive Git refusal disowns it.
                refused_add = (getattr(exc, "returncode", None) or 0) > 0
                settle_preparation(first and (_never_started(exc) or refused_add))
            except Exception:
                log.warning("Could not record the interrupted checkout preparation; its intent stays held", exc_info=True)

    def settle_preparation(nonstart: bool = False) -> dict:
        common_dir = pathlib.Path(common[0])
        if _checkout_marker(checkout_root) != writing or directory_identity(common_dir) != common:
            raise ValueError("the checkout marker or Git directory changed during preparation")
        proof = writing.get("writer_registration")
        if proof is None:
            proof = [] if nonstart else worktree_registration_identity(common_dir, checkout)
        settled = {**marker, "writer_registration": proof, "preparing": True, "materializing": False}
        _write_marker(checkout_root / CHECKOUT_MARKER, settled)
        return settled

    def settled_refusal(reason: str) -> None:
        try:
            settled = settle_preparation()
        except Exception as exc:  # unread evidence binds nothing: the preparation stays held
            raise CheckoutPreparationUnconfirmed(f"{reason}; cannot bind the Git registration ({exc!r}); "
                                                 + _left_facts(root, checkout)) from exc
        raise refused(reason, own=settled)

    watch = watch or checkout_watch(None, task_id)
    try:
        _checkout_domain(root, checkout)
    except work_domain.WorkDomainRefused as exc:
        raise CheckoutPreparationUnconfirmed(f"isolated checkout registration could not be read: {exc}") from exc
    present = _presence(checkout_root) != "absent"
    if present and (left := _preparation_left(checkout_root, settled_owner=prior_owner or task_id)):
        raise CheckoutPreparationUnconfirmed(
            f"isolated checkout was not prepared: an earlier preparation at this path is left because {left}; "
            + _left_facts(root, checkout))
    # Stale content under the round's name, or a registration Git keeps for a folder removed outside it (which
    # ``worktree add`` refuses): replaced, never read, once Git confirms the registration gone.
    registrations = [] if present else _registrations(root, checkout, checkout_root / (
        "repo" if checkout.name == "repo.noindex" else "repo.noindex"))
    if unread := next((state for state in registrations if state.startswith("unknown")), ""):
        raise CheckoutPreparationUnconfirmed(f"isolated checkout registration could not be read: {unread}")
    try:
        kept = (present or any(state != "not listed" for state in registrations)) and _discard_checkout(
            root, checkout_root, checkout, task_id=prior_owner or task_id, watch=watch)
    except CommandStopped as exc:
        raise _ended_by(watch, exc)
    if kept:
        raise CheckoutPreparationUnconfirmed(
            f"isolated checkout could not be replaced: {kept}; " + _left_facts(root, checkout))
    try:
        if (named := _common_dir(root)) is None:
            raise ValueError("Git returned no common directory")
        common = directory_identity(named)
    except (OSError, ValueError) as exc:
        raise CheckoutPreparationUnconfirmed(f"isolated checkout Git directory could not be read: {exc}") from exc
    marker = {"task_id": task_id, "created_at": utc_now_iso(), "schema_version": 1, "writer_common": common}
    try:  # first, so a crash below leaves the owner and the unfinished preparation a later wave and retirement read
        work_domain.make_dirs(checkout_root.parent)
        if work_domain.is_work(checkout_root):
            work_domain.make_dir(checkout_root)
        else:
            checkout_root.mkdir()
    except OSError as exc:
        raise StagedDiffUnavailable(f"isolated checkout could not reserve {checkout_root}: {exc!r}") from exc
    writing = {**marker, "preparing": True, "materializing": True}
    try:
        if boot := _local_writer_boot(checkout_root, common[0], uuid.uuid4().hex):
            writing.update(writer_boot=boot, writer_checkout=checkout.name)
        _write_marker(checkout_root / CHECKOUT_MARKER, writing)
    except OSError as exc:
        raise refused(f"isolated checkout could not be created: checkout.json not written ({exc!r})", made=False) from exc
    # The domain check above guarantees Git and the checkout share one domain. Populate only the frozen tree.
    step("isolated checkout could not be created", lambda: _checkout_git(
        root, ["worktree", "add", "--detach", "--no-checkout", str(checkout), frozen.parent_sha], stop=watch),
        first=True)
    if "writer_boot" in writing:  # an add whose registration was never recorded cannot confer ownership on reboot
        try:
            registered = {**writing, "writer_registration": worktree_registration_identity(pathlib.Path(common[0]), checkout)}
            _write_marker(checkout_root / CHECKOUT_MARKER, registered)
            writing = registered
        except (OSError, ValueError) as exc:
            settled_refusal(f"isolated checkout registration could not be recorded ({exc!r})")
    step("isolated checkout files could not be written", lambda: write_files(
        lambda args, **options: _checkout_git(checkout, args, **options), frozen.tree_sha, watch,
        env=host_git_env(), checkout=checkout, parallel=not work_domain.is_work(checkout)))
    applied_tree = step("isolated checkout tree could not be written",
                        lambda: _checkout_git(checkout, ["write-tree"], stop=watch)).decode("ascii", "replace").strip()
    if applied_tree != frozen.tree_sha:
        settled_refusal(f"isolated checkout tree {applied_tree[:12]} is not the frozen subject tree {frozen.tree_sha[:12]}")
    try:  # the preparation ended with the frozen tree: from here a rerun may read or replace it
        if not common or not (admin := worktree_registration_identity(pathlib.Path(common[0]), checkout)):
            raise ValueError("Git did not leave a readable registration for the written tree")
        marker["finished_checkout"] = [directory_identity(checkout), admin[0]]
        _write_marker(checkout_root / CHECKOUT_MARKER, marker)
    except (OSError, ValueError) as exc:
        settled_refusal(f"isolated checkout could not be marked prepared ({exc!r})")

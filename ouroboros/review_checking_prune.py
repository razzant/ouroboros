"""Retire review checking copies whose review is over; the same pass migrates older copies.

A copy goes only on positive evidence that nobody can use it any more: a receipt of its operation; custody, read fresh
for that seat, showing that a run started in this copy is terminal and none still runs or is pending there; or, past
the retention term and for a local copy that neither describes (a start never sent, a worker that died, a turn moved
aside), the end of its whole task: a real task proven over, with no start pending and no run without a terminal in its
custody, whatever folder they name. A copy without a receipt goes only once its one save, whole and read back, has a
receipt of its own. Only a copy whose making broke off (still marked ``materializing``, its lock free) has nothing to
save, for nobody was given its path: it goes at once, unless a run that may still be open names its folder. Age, an
empty lookup or another operation's receipt releases nothing. Each seat is decided under its cross-process lock, which
workers also take to prepare, refresh, hand on and capture it, so a pass never removes a copy in the middle of these;
the custody row of a review's start is written after them, outside that lock. Threads live with their task. A held
one-shot copy stays for a live author or the Skills continuation door, within recorded run limits. Failed captures
retry; what no proof and no save covers stays regardless of age, with its typed reason, one of its own where the
engine was asked and cannot say what became of the run (``run_fate_unknown``). Only a copy without any marker expires;
a refresh's staging goes once its seat's lock is free, and an older body's staging inside a seat at once (a pristine
copy). Evidence, markers and the frozen views needed by uncaptured copies stay.

Copies are judged in name order, in turns: a pass ends at the first copy past its time (``enough``) and names where it
stood (``cursor``) and what it kept so far (``lap``), which the job row carries to the next pass, a restarted server's
too. The pass that judges the last copy ends the lap: only it reads what every copy that stays needs, and so only it
retires the checkouts and the views below.

The views pass runs once per process (``views_since``: when the process began), under the
lock (``.views.lock`` beside ``views/``) a freeze takes to reuse or publish a view. It removes
discarded views, and a view that no seat holding a copy needs and whose last use predates the
process, when a finished seat names it or it is older than the retention period. It does not
run after a pass that stopped early, found a seat busy or could not read a seat used within
the retention period.

The same pass retires an isolated checkout (``state/review_checkouts/<token>/``, made by
``review_subject.isolated_checkout``) that its wave kept for open custody or that a crash left,
once no review can still read it: its task is terminal and not live, no active review custody
(``state/advisory_review.json``) names its round, no live review operation runs for the task and
no seat that still holds a copy checks from it. Before judging, the pass repairs, in one locked
write, the attempts that custody still holds whose seats are proven closed (#2710), so a leftover
of an old writer is released by its own proof, never by age. Its owner is the task its ``checkout.json`` names;
a checkout made before the marker is owned only through a recorded round of that state, and goes
only once older than the retention period. Targeted ``git worktree remove`` retires only this
checkout's registration. Unknown writers stay held even if their paths vanish. For a stamped local macOS writer,
retirement can prove its end on another boot of the same host (PERSISTENCE); partial copies stay unreadable and
retire only their original registration. A rejoin rebuilds a retired checkout at its frozen tree.
Before every POST of a read-only
seat's explicit continuation (``review_subject.restore_released_subject``) its checkout is put back under the
custody locks of its marker's task and the deciding task, the locks this removal takes (``owner_keep.gate``), with a
marker naming the deciding task (a live Continue successor holds it as ``task_live``); a removal re-reads the
marker under its gate and keeps a checkout rewritten since it was judged. An unreadable review state or a busy or
unreadable seat keeps every such checkout; an unreadable marker or task row keeps its own. A gate rejoin's reuse
shares no such lock: one starting after the custody judgment can reuse the tree and then lose it during removal.
"""
from __future__ import annotations

import contextlib
import json
import os
import pathlib
import threading
import time
import uuid
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, Mapping, Optional

from ouroboros.owner_keep import OWNER_KEEP, gate, is_kept
from ouroboros.tools.review_checkout import _checkout_marker
from ouroboros.review_checking import (
    VIEWS_LOCK_NAME,
    _RECEIPTED,
    _capture_locked,
    _checking_area_present,
    _clear_kept_summary,
    _receipt,
    _release_area,
    _seat_locked,
    seat_dir,
)
from ouroboros.review_continuation import _holder
from ouroboros.session_scratch import release_seat_scratch
from ouroboros.unindexed import SUFFIX, unindexed
from ouroboros.workspace_preflight import SESSION_SCRATCH_DIRNAME

_PASS_LOCK = threading.Lock()
_PSEUDO_SEAT_OWNERS = frozenset({"api_skill_review", "marketplace_install"})


def seat_scratch_released(data_root: Any, key: str) -> bool:
    """Declared-disposable scratch follows the checking copy, not its evidence receipt.
    A missing home means no copy; an unreadable path is present, so it retains.
    Existing homes are checked under their seat lock by the caller."""
    home = pathlib.Path(data_root) / "state" / "review_checkouts" / "seats" / key[5:]
    return not _checking_area_present(unindexed(home, "area"))


def seat_capture_owed(data_root: Any, row: Any) -> bool:
    """Whether the seat copy a custody ``row`` ran in (``execution_root``) still waits for its capture receipt: until
    one stands, a remote run's host copy keeps what that capture brings home (``remote_retirement.copy_hold``). A run in
    no seat copy owes nothing here; an unreadable marker or receipt is owed (a host copy goes only on a receipt)."""
    root = str(getattr(row, "execution_root", "") or "")
    try:
        marker = json.loads((pathlib.Path(root).parent / "checking.json").read_text(encoding="utf-8")) if root else {}
    except FileNotFoundError:
        return False
    except (OSError, ValueError):
        return True
    if not marker:
        return False
    holder = str(marker.get("holder_operation_id") or marker.get("operation_id") or "")  # a handed-on copy's holder
    return _receipt(data_root, str(marker.get("task_id") or ""), holder).get("status") not in _RECEIPTED


def _last_use(path: pathlib.Path) -> float:
    """ctime too: a copy's mtime is its source's (copystat); a reuse touches a view."""
    try:
        info = path.lstat()
    except OSError:
        return float("inf")  # unknown counts as recent
    return max(info.st_mtime, info.st_ctime)


def _view_containers(views: pathlib.Path, source: Mapping[str, Any]) -> set:
    """The ``views/`` entries a frozen source names (its folder view and evidence views)."""
    paths = [pathlib.Path(str(path)).resolve(strict=False)
             for path in [source.get("view"), *(source.get("evidence_views") or {}).values()] if path]
    return {views / path.relative_to(views).parts[0] for path in paths if path.is_relative_to(views) and path != views}


def _checking_source_root(source: Any) -> pathlib.Path:
    """The root a seat can still read, in the same domain spelling as the checkout it might hold."""
    from ouroboros import work_domain

    root = source.get("root") if isinstance(source, dict) else None
    if not isinstance(root, str) or "\0" in root or not pathlib.Path(root).is_absolute():
        raise ValueError("no absolute checking source root")
    return work_domain.settle(root)


def _started_after(started: Any, since: Any) -> bool:
    try:
        return datetime.fromisoformat(str(started)) >= datetime.fromisoformat(str(since))
    except (TypeError, ValueError):
        return False  # an unknown start proves nothing about this copy


def _working_in(snapshot: Mapping[str, Any], area: pathlib.Path) -> tuple:
    """``(starts, runs)`` of a task's custody SNAPSHOT that name AREA as their folder: its pending starts, its runs."""
    target = str(area.resolve(strict=False))

    def names(root: Any) -> bool:
        return bool(root) and str(pathlib.Path(str(root)).resolve(strict=False)) == target

    return ([row for row in snapshot["pending"] if names(row.get("execution_root"))],
            [run for run in snapshot["runs"].values() if names(run.execution_root)])


def _custody_hold(starts: Any, runs: Any) -> tuple:
    """``(class, since)`` of a copy that a start without a run (STARTS) or a run without a terminal (among RUNS) keeps;
    ``("", "")`` when neither does. ``run_open`` while one of them may still end or be found. ``run_fate_unknown``, dated
    by the oldest, once the engine was asked about each and cannot say what became of it
    (``delegate_custody_reconcile.look_up_ended_review_starts``, a run closed as absent): such a copy stays too, counted
    apart, for neither its age nor another "not found" releases it, only a start bound, proven unsent or refused."""
    from ouroboros.delegate_custody import TERMINAL_STATES

    unended = [run for run in runs if run.terminal_state not in TERMINAL_STATES]
    if not starts and not unended:
        return "", ""
    if not all(start.get("start_lookup") for start in starts) or not all(run.settled for run in unended):
        return "run_open", ""
    asked = [start["start_lookup"]["requested_at"] for start in starts]
    asked += [str(run.request_event.get("ts") or run.started_ts or "") for run in unended]
    return "run_fate_unknown", min(filter(None, asked), default="")


def _copy_run_state(data_root: Any, task_id: str, area: pathlib.Path, marker: Mapping[str, Any], snapshot: Any = None) -> tuple:
    """One custody read (or the caller's ``snapshot`` of the task's custody): (runs over, continuation window
    open). False/None terminality retains; only runs born in this copy (``marker``) prove completion. A read that found
    a run dates it by the finding: it counts when its start names this copy's holder or none, or was made after the copy
    was (one handed on in place), so never when it names the earlier turn whose folder this copy took. Their recorded
    start/cap bound continuation; no new deadline is invented for unbounded or unknown timing."""
    from ouroboros import delegate_custody_current as current
    from ouroboros.delegate_custody import TERMINAL_STATES
    from ouroboros.deadline_utils import parse_deadline_ts, utc_now

    starts, runs = _working_in(current.task_snapshot(data_root, task_id) if snapshot is None else snapshot, area)
    if starts or not all(entry.terminal_state in TERMINAL_STATES for entry in runs):
        return False, True
    made, turn = marker.get("created_at"), str(marker.get("holder_operation_id") or marker.get("operation_id") or "")
    own = [entry for entry in runs if _started_after(entry.started_ts, made)
           and (getattr(entry, "window_started_at", None) is None or not turn
                or entry.request_event.get("operation_id") in (None, "", turn) or _started_after(entry.request_event.get("ts"), made))]
    ends = []
    for entry in own:
        start, cap = parse_deadline_ts(entry.window_origin), int(getattr(entry, "max_seconds", 0) or 0)
        if start is not None and cap > 0:
            ends.append(start + timedelta(seconds=cap))
    return (True if own else None), (not ends or min(ends) > utc_now())


def _seat_proven_over(data_root: Any, task_id: str, home: pathlib.Path, live: Any, snapshot: Any = None) -> bool:
    """Use a pseudo owner's seat proof when no task row can prove it over."""
    if task_id not in _PSEUDO_SEAT_OWNERS:
        from ouroboros.subagent_worktrees import _task_proven_over

        return _task_proven_over(task_id, data_root, live)
    try:
        marker = json.loads((home / "checking.json").read_text(encoding="utf-8"))
        for area in (home / "area", home / "area.noindex"):
            over, _window = _copy_run_state(data_root, task_id, area, marker, snapshot)
            if over is True:
                return True
        return False
    except Exception:
        return False


def _proven(data_root: Any, proven: Dict[Any, Any], task_id: str, home: pathlib.Path, live: Any) -> bool:
    """HOME's seat proof, cached in PROVEN: one per task, or one per home for a pseudo owner, whose own copy's
    runs decide it; such an owner's custody snapshot is read once into PROVEN (an unreadable one proves none)."""
    if task_id not in _PSEUDO_SEAT_OWNERS:
        if task_id not in proven:
            proven[task_id] = _seat_proven_over(data_root, task_id, home, live)
        return proven[task_id]
    key, custody = (task_id, home.name), ("custody", task_id)
    if key not in proven:
        if custody not in proven:
            from ouroboros import delegate_custody_current as current

            try:
                proven[custody] = current.task_snapshot(data_root, task_id)
            except Exception:
                proven[custody] = None
        proven[key] = proven[custody] is not None and _seat_proven_over(data_root, task_id, home, live, proven[custody])
    return proven[key]


def _ended_task_hold(data_root: Any, home: pathlib.Path, marker: Mapping[str, Any], snapshot: Any,
                     proven: Dict[Any, Any], live: Callable[[str], Any]) -> tuple:
    """Why, and since when, a copy that no receipt describes and no run of its own proves over (a start never sent, a
    worker that died, a turn moved aside) stays although its task is over: ``_custody_hold`` while a start of that task is
    pending or a run of it has no terminal, whatever folder it names. Rows name a copy by a path it may no longer have, so
    "no row names it" proves nothing; a task proven over whose custody (``snapshot``) is closed as a whole does: ``""``,
    nobody can use it. ``None``: not this rule's copy (a pseudo owner, a task not proven over, a copy held for its
    continuation, whose window no run of its own bounds)."""
    task_id = str(marker.get("task_id") or "")
    if (task_id in _PSEUDO_SEAT_OWNERS or marker.get("held_for_continuation")
            or not _proven(data_root, proven, task_id, home, live)):
        return None, ""
    return _custody_hold(snapshot["pending"], snapshot["runs"].values())


def _save_unreceipted(data_root: Any, home: pathlib.Path, area: pathlib.Path, marker: Mapping[str, Any],
                      operation: str) -> tuple:
    """``(receipt, hold)`` of a copy no receipt describes: the only save it gets (a Git tree's residual capture; a
    folder's own capture, against the view it was copied from), and why the copy stays (``""``: it may go). The receipt
    goes where ``_receipt`` reads it: the home of the OPERATION that holds the copy, which for a thread's turn and an
    explicit successor is not HOME, whose own receipt may be the predecessor's. When a cleanup removed that home, its
    marker is made again from HOME's, which records the same basis (as a thread's next turn makes it). While that home
    keeps a copy of its own, a receipt there would stand for that copy, so this one waits; so does a copy that names no
    operation, whose save would have no address."""
    from ouroboros.utils import atomic_write_json
    from ouroboros.workspace_residual import CAPTURE_UNPROVEN, prepare_review_seat_release

    task_id, folder = str(marker.get("task_id") or ""), (marker.get("source") or {}).get("kind") != "git_tree"
    reader = seat_dir(data_root, task_id, operation)
    if not operation or reader.name != home.name and _copy_present(reader):
        return {}, CAPTURE_UNPROVEN
    try:
        named = json.loads((reader / "checking.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        kept = ("schema", "created_at", "task_id", "source", "area", "thread_seat", "thread_id", "git")
        named = {**{key: marker[key] for key in kept if key in marker}, "operation_id": operation,
                 **({} if marker.get("thread_seat") else {"held_home": str(marker.get("operation_id") or "")})}
        if folder:  # its capture reads the marker there; a tree's writes it with the receipt
            reader.mkdir(parents=True, exist_ok=True)
            atomic_write_json(reader / "checking.json", named)
    if folder:
        _capture_locked(data_root, task_id, operation, release=False)
    elif not (auto := prepare_review_seat_release(pathlib.Path(data_root), task_id, area, reader, marker=named)).get("ok"):
        return {}, str(auto.get("reason") or CAPTURE_UNPROVEN)
    receipt = _receipt(data_root, task_id, operation)  # only what the pass itself will read counts
    return receipt, "" if receipt.get("status") in _RECEIPTED else str(receipt.get("status") or CAPTURE_UNPROVEN)


def _checkout_entries(base: pathlib.Path) -> list:
    """The ``<token>/`` folders ``review_subject.isolated_checkout`` makes (not ``seats/``, ``views/`` or dot names)."""
    try:
        return [entry for entry in sorted(base.iterdir()) if entry.name not in {"seats", "views"}
                and not entry.name.startswith(".") and not entry.is_symlink() and entry.is_dir()]
    except OSError:
        return []


def _review_rounds(data_root: Any, *, repair: bool = False) -> tuple:
    """``(active, owners)`` from the one review state (``state/advisory_review.json``): the checkout
    names of rounds whose custody is still active (the one custody predicate,
    ``review_state._attempt_has_active_review_custody``), and every recorded round's task by its
    checkout name. ``repair`` (the background pass, never Storage → Free, which only reads): the
    attempts the predicate still holds whose exact records prove their seats closed first take that
    repair, in one locked write (``review_change_custody.repair_held_attempts``). A state that cannot
    be read raises: no checkout is judged without it."""
    from ouroboros.review_state import _load_state_unlocked
    from ouroboros.tools.review_subject import checkout_token

    state = _load_state_unlocked(pathlib.Path(data_root), strict_attempt_authority=True)
    if repair:
        from ouroboros.tools.review_change_custody import repair_held_attempts

        state = repair_held_attempts(data_root, state)

    def name(attempt: Any) -> str:
        return checkout_token(attempt.review_retry_key, task_id=attempt.task_id)

    return ({name(row) for row in state.get_active_attempts() if row.review_retry_key},
            {name(row): str(row.task_id) for row in state.attempts if row.review_retry_key and row.task_id})


def _checkout_hold(data_root: Any, entry: pathlib.Path, *, rounds: tuple, sources: set,
                   live: Callable[[str], Optional[bool]], cutoff: float, for_offer: bool = False) -> str:
    """Why the isolated checkout stays: custody first, then addressed ownership and lock for Free."""
    from ouroboros import work_domain
    from ouroboros.review_operation import task_has_live_review_operation
    from ouroboros.store import StoreBusy
    from ouroboros.task_results import load_task_result
    from ouroboros.task_status import SETTLED_STATUSES
    from ouroboros.tools.review_checkout import (
        _checkout_offer_hold,
        _linked_checkout,
        _retirement_marker,
        _settled_preparation_repo,
        _writer_unconfirmed,
        checkout_path,
    )

    active, owners = rounds
    try:
        marker = _retirement_marker(entry, _checkout_marker(entry))
    except (OSError, ValueError):
        return "marker_unreadable"
    task_id = str(marker.get("task_id") or "") if marker is not None else owners.get(entry.name, "")
    name = marker and marker.get("removal_checkout" if marker.get("removal_ended") else "writer_checkout")
    repo = entry / name if name in ("repo", "repo.noindex") else checkout_path(entry)
    source = work_domain.settle(repo)
    if not for_offer:
        repo = source  # the background reader keeps its old comparison; Free checks the remover's spelling
    if _writer_unconfirmed(marker) or (
            marker and marker.get("preparing") and not marker.get("removal_ended") and not _linked_checkout(repo)
            and not _settled_preparation_repo(marker, repo, task_id)):
        return "preparation_unconfirmed"
    if not task_id and not for_offer:
        return "owner_unknown"
    if task_id and is_kept(data_root, task_id):
        return OWNER_KEEP
    if entry.name in active:
        return "review_custody_active"
    if any(root == source or root.is_relative_to(source) for root in sources):
        return "seat_checking"
    if not task_id:
        return _checkout_offer_hold(repo, marker or {}, "") or "owner_unknown"
    if marker is None and _last_use(entry) >= cutoff:
        return "younger_than_retention"
    try:
        row = load_task_result(data_root, task_id, strict=True) or {}
    except StoreBusy:
        return "store_busy"
    except (OSError, ValueError, KeyError, TypeError):
        return "task_result_unreadable"
    if str(row.get("status") or "") not in SETTLED_STATUSES:
        return "task_not_terminal"
    try:
        alive = live(task_id)
    except StoreBusy:
        return "store_busy"
    if alive is None:
        return "liveness_unknown"
    if alive:
        return "task_live"
    try:
        if task_has_live_review_operation(data_root, task_id, result_loader=lambda tid: row if tid == task_id else (
                load_task_result(data_root, tid, strict=True) or {})):
            return "operation_live"
    except StoreBusy:
        return "store_busy"
    except (OSError, ValueError, KeyError, TypeError):
        return "task_result_unreadable"
    return _checkout_offer_hold(repo, marker or {}, task_id) if for_offer else ""


def _remove_unless_kept(data_root: Any, entry: pathlib.Path, rounds: tuple, judged: Optional[dict],
                        *, on_effect=None) -> str:
    """The removal under the keep gate of the checkout's task, read as ``_checkout_hold`` reads it. ``judged``: the
    marker as the hold judged it; one rewritten since (a released read-only checkout put back for its continuation
    under the same gate, ``review_subject.restore_released_subject``) is a new checkout, kept for the next pass."""
    task_id = str(judged.get("task_id") or "") if judged is not None else rounds[1].get(entry.name, "")
    with gate(data_root, task_id, timeout_sec=0) as why:
        if not why and _checkout_marker(entry) != judged:
            why = "rebuilt_since_judged"
        return f"{entry.name}: {why}" if why else _remove_checkout(entry, task_id=task_id, on_effect=on_effect)


def _remove_checkout(entry: pathlib.Path, *, task_id: str = "", on_effect=None) -> str:
    """Retry known removals through their recorded Git directory; an unreadable registration never falls back."""
    from ouroboros import work_domain
    from ouroboros.tools.review_checkout import (
        _detached_finished, _discard_checkout, _git_bytes, _linked_checkout, _preparation_left, _presence,
        _recorded_common, _release_empty_token, _writer_unconfirmed, checkout_path,
    )

    repo = checkout_path(entry)
    marker = _checkout_marker(entry) or {}
    if _writer_unconfirmed(marker):
        why = _discard_checkout("", entry, repo, task_id=task_id, retired=True, on_effect=on_effect)
        return f"{entry.name}: {why}" if why else ""
    if marker.get("removal_ended") or "writer_common" in marker and (marker.get("preparing") or not _linked_checkout(repo)):
        common = _recorded_common(marker, repo)
        if not common:
            return f"{entry.name}: the recorded Git directory is unrecorded or no longer matches"
    elif _linked_checkout(repo):
        rc, out, err = _git_bytes(repo, ["rev-parse", "--git-common-dir"])
        text = os.fsdecode(out).removesuffix("\r\n" if os.name == "nt" and out.endswith(b"\r\n") else "\n")
        if rc or not text:
            why = (_discard_checkout("", entry, repo, task_id=task_id, retired=True, on_effect=on_effect)
                   if _detached_finished(repo, marker, None) else f"Git common directory unavailable: {err.strip()}")
            return f"{entry.name}: {why}" if why else ""
        if work_domain.is_work(repo) != work_domain.is_work(repo / text):
            return f"{entry.name}: Git common directory unavailable: {err.strip()}"
        common = str(work_domain.settle(repo / text))
        if marker.get("writer_common") and _recorded_common(marker, repo) != common:
            return f"{entry.name}: the checkout's Git directory changed"
    else:
        if left := _preparation_left(entry):
            return f"{entry.name}: no .git, and {left}"
        if any(_presence(entry / leaf) != "absent" for leaf in ("repo", "repo.noindex")):
            return f"{entry.name}: cannot prove Git ownership of the checkout files"
        try:
            _release_empty_token(entry, on_effect=on_effect)
        except (OSError, ValueError) as exc:
            return f"{entry.name}: the checkout token could not be removed: {exc}"
        return ""
    why = _discard_checkout(common, entry, repo, task_id=task_id, git_dir=common, retired=True,
                             on_effect=on_effect)
    return f"{entry.name}: {why}" if why else ""


def _retire_checkouts(data_root: Any, entries: list, live: Callable[[], Any], cutoff: float, sources: set,
                      stopped: Callable[[], bool], holds: Any, report: Dict[str, Any]) -> None:
    """Judge and remove the isolated checkouts ENTRIES; ``sources`` are the roots kept seats check from."""
    try:
        rounds = _review_rounds(data_root, repair=True)
    except Exception as exc:  # unknown custody: every checkout stays
        report["errors"].append(f"review state unreadable: {type(exc).__name__}: {exc}")
        report["partial"] = True
        return
    for entry in entries:
        if stopped():
            report["partial"] = True  # the checkouts not judged keep the row's holds
            return
        try:
            try:
                judged = _checkout_marker(entry)  # rechecked under Keep
            except (OSError, ValueError):
                holds.note("marker_unreadable", entry.name)
                report["checkouts_kept"] += 1
                continue
            hold = _checkout_hold(data_root, entry, rounds=rounds, sources=sources,
                                  live=lambda task: task in live(), cutoff=cutoff)
            error = "" if hold else _remove_unless_kept(data_root, entry, rounds, judged)
        except Exception as exc:  # an unreadable marker, row or tree keeps the checkout
            hold, error = "", f"{entry.name}: {type(exc).__name__}: {exc}"
        if error:
            report["errors"].append(error)
        elif hold:
            report["checkouts_kept"] += 1
            if hold != "younger_than_retention":
                holds.note(hold, entry.name)
        else:
            report["checkouts_removed"] += 1


def _copy_present(home: pathlib.Path) -> bool:
    """HOME holds a checking copy under either name of its folder. Both names are looked at: an older ``area`` that
    cannot be read is a copy, where choosing one name first (``unindexed``) would read it as no entry at all."""
    return _checking_area_present(home / "area") or _checking_area_present(home / ("area" + SUFFIX))


def _copy_home(data_root: Any, home: pathlib.Path, marker: Mapping[str, Any]) -> pathlib.Path:
    """The home that keeps the copy HOME's operation works in, whose seat lock serializes that copy with a worker
    (``review_checking.capture_seat_evidence``'s choice): its thread's home, the home a stopped seat handed on
    (``held_home``), else HOME. A handed-on home that is gone can hold no copy again (only a hand-on names a
    successor, and it needs that copy), and taking a missing home's lock would only make an empty one: HOME then
    stands for itself. A thread's home is named even when gone: a turn that rejoins makes its copy there."""
    task_id, seat, held = (str(marker.get(key) or "") for key in ("task_id", "thread_seat", "held_home"))
    if seat:
        return seat_dir(data_root, task_id, f"thread:{seat}")
    if held and (other := seat_dir(data_root, task_id, held)).is_dir():
        return other
    return home


def _named_elsewhere(data_root: Any, home: pathlib.Path, marker: Mapping[str, Any]) -> str:
    """Why HOME, its own copy gone, must stay for a copy another home keeps, or ``""``. That copy's capture and
    receipt live in the home of the operation its marker names (the holder ``review_checking._capture_locked``
    finds; ``_receipt`` reads there), so while the copy is present and names this home: ``seat_checking``; while
    its marker cannot be read: ``marker_unreadable`` (unknown is not "nothing needs it"). A copy that names another
    operation (a later turn, a later successor) holds nothing here, and neither does a home whose copy is gone.
    Pure and constant per home: a look at the copy and one marker read; no listing, no store."""
    keeper = _copy_home(data_root, home, marker)
    if keeper.name == home.name or not _copy_present(keeper):
        return ""
    try:
        holder = _holder(json.loads((keeper / "checking.json").read_text(encoding="utf-8")),
                         "thread" if marker.get("thread_seat") else "held")
    except (OSError, ValueError, AttributeError):
        return "marker_unreadable"
    return "seat_checking" if seat_dir(data_root, str(marker.get("task_id") or ""), holder).name == home.name else ""


def _seat_hold_cause(data_root: Any, home: pathlib.Path, marker: Mapping[str, Any], proven: bool, in_place: bool) -> str:
    """The exact fact that keeps a seat home, or ``""`` when it is finished: its own copy is present, its task is
    not proven over, or, for a caller that would remove it (not ``in_place``), another home's copy names it."""
    if _copy_present(home):
        return "seat_checking"
    if not proven:
        return "not_proven_over"
    return "" if in_place else _named_elsewhere(data_root, home, marker)


def finished_seat_homes(data_root: Any, live: Callable[[str], Any], stopped: Callable[[], bool],
                        proven: Optional[Dict[Any, Any]] = None, only: Optional[Any] = None,
                        *, causes: Optional[Dict[pathlib.Path, str]] = None, in_place: bool = False) -> list:
    """For the owner's Storage -> Free and the ``record_compression`` job: ``(home, verdict, task_id)`` per
    seat home (``only``: these home names), ``offer`` when its copy is gone, its task is proven over
    (``proven`` caches that per task, per home for a pseudo owner: ``_proven``) and no copy another home keeps
    still names it (``_named_elsewhere``), else ``in_use``, or ``unreadable`` when its marker or that copy's
    cannot be read. ``in_place``: the caller leaves the home where it is (the job compresses the same bytes
    under the same paths), so a copy that names it does not hold it.
    Pure: markers and task rows are read, no seat lock is taken (a lock writes a file)."""
    seats, proven, found = pathlib.Path(data_root) / "state" / "review_checkouts" / "seats", {} if proven is None else proven, []
    for home in sorted(seats.iterdir()) if seats.is_dir() else ():
        if stopped():
            break
        if home.name.startswith(".") or home.is_symlink() or not home.is_dir() or only is not None and home.name not in only:
            continue
        try:
            marker = json.loads((home / "checking.json").read_text(encoding="utf-8"))
            task_id = str(marker.get("task_id") or "")
        except (OSError, ValueError, AttributeError):
            if causes is not None:
                causes[home] = "marker_unreadable"
            found.append((home, "unreadable", ""))
            continue
        why = _seat_hold_cause(data_root, home, marker, _proven(data_root, proven, task_id, home, live), in_place)
        if causes is not None and why:
            causes[home] = why
        found.append((home, "unreadable" if why == "marker_unreadable" else "in_use" if why else "offer", task_id))
    return found


@contextlib.contextmanager
def finished_home_held(data_root: Any, home: pathlib.Path, live: Callable[[str], Any], proven: Dict[Any, Any],
                       *, causes: Optional[Dict[pathlib.Path, str]] = None, in_place: bool = False):
    """HOME under the seat lock of the home that keeps its copy (``_copy_home``; never waits): yields ``""``
    while the home is still finished (``_seat_hold_cause``; ``in_place`` as in ``finished_seat_homes``), else
    ``busy``, ``in_use``, or ``marker_unreadable`` for a copy whose marker cannot be read; the lock is held until
    the caller's block ends, so no worker prepares, refreshes, hands on or captures that copy meanwhile."""
    marker = json.loads((home / "checking.json").read_text(encoding="utf-8"))
    task_id = str(marker.get("task_id") or "")
    with _seat_locked(_copy_home(data_root, home, marker), wait=False) as held:
        if not held:
            if causes is not None:
                causes[home] = "seat_busy"
            yield "busy"
            return
        why = _seat_hold_cause(data_root, home, marker, _proven(data_root, proven, task_id, home, live), in_place)
        if causes is not None and why:
            causes[home] = why
        yield why if why in ("", "marker_unreadable") else "in_use"


def retire_seat_home(data_root: Any, home: pathlib.Path, live: Callable[[str], Any], proven: Dict[Any, Any]) -> str:
    """Move one finished seat home (its evidence and marker) into the custody trash the maintenance child
    empties, after re-checking it under the seat lock (``finished_home_held``); returns why it stayed, or ``""``.
    Its task is proven over before the owner's keep gate (the probe takes the supervisor's queue lock, which drive
    settlement holds while it waits for custody); inside, only the recorded terminal status is read again."""
    from ouroboros.body_candidate import _recorded_terminal
    marker = json.loads((home / "checking.json").read_text(encoding="utf-8"))
    task_id = str(marker.get("task_id") or "")
    over = _proven(data_root, proven, task_id, home, live)
    with gate(data_root, task_id, timeout_sec=0) as kept:  # outside the seat lock's file: it covers the move too
        if kept:
            return kept
        if over and task_id not in _PSEUDO_SEAT_OWNERS and not _recorded_terminal(task_id, data_root):
            return "in_use"  # continued since it was proven over: no stale proof deletes it
        with contextlib.ExitStack() as lock:
            if why := lock.enter_context(finished_home_held(data_root, home, live, proven)):
                return why
            if _copy_home(data_root, home, marker).name == home.name:
                lock.close()  # its own lock's file is inside it: Windows moves no folder with an open file
            trash = pathlib.Path(data_root) / "state" / "custody_trash" / f"{home.name}-{uuid.uuid4().hex[:12]}"
            trash.parent.mkdir(parents=True, exist_ok=True)
            home.replace(trash)  # another home's lock stays held: no turn or successor comes to name it meanwhile
    return ""


def orphan_review_checkouts(data_root: Any, live: Callable[[str], Any], homes: Optional[list] = None,
                            *, causes: Optional[dict] = None, stop: Optional[Callable[[], bool]] = None) -> list:
    """Storage -> Free's offers and holds. Offers need addressed ownership and readable seat custody;
    the run lists again before the separate removal checks. Pure, like ``finished_seat_homes``."""
    from ouroboros.store import StoreBusy

    entries = _checkout_entries(pathlib.Path(data_root) / "state" / "review_checkouts")
    if not entries:
        return []

    def unreadable() -> list:  # an unknown reader cannot be matched to only one checkout
        if stop is not None and stop():
            return []
        if causes is not None:
            causes.update((entry, "review_state_unreadable") for entry in entries)
        return [(entry, "unreadable") for entry in entries]

    try:
        rounds = _review_rounds(data_root)
        if stop is not None and stop():
            return []
    except Exception:
        return unreadable()
    sources = set()
    for home, verdict, _task in finished_seat_homes(data_root, live, stop or (lambda: False)) if homes is None else homes:
        if stop is not None and stop():
            return []  # a cancelled preview never publishes
        if verdict == "offer":
            continue  # the seat is proven over and its area is gone
        try:
            marker = json.loads((home / "checking.json").read_text(encoding="utf-8"))
            sources.add(_checking_source_root(marker.get("source")))
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError):
            if _copy_present(home):
                return unreadable()
    found = []
    for entry in entries:
        if stop is not None and stop():
            return []
        try:  # an active round first: its marker may name no task yet
            hold = "review_custody_active" if entry.name in rounds[0] else _checkout_hold(
                data_root, entry, rounds=rounds, sources=sources, live=live, cutoff=float("inf"), for_offer=True)
        except StoreBusy:
            hold = "store_busy"
        except Exception:
            hold = "review_state_unreadable"
        if causes is not None and hold:
            causes[entry] = hold
        found.append((entry, "offer" if hold in ("", "owner_unknown") else OWNER_KEEP if hold == OWNER_KEEP else
                      "unreadable" if hold in {"marker_unreadable", "review_state_unreadable", "task_result_unreadable"} else "in_use"))
    return found


def retire_orphan_checkouts(data_root: Any, chosen: list, live: Callable[[str], Any],
                            stop: Callable[[], bool], *, outcome: Optional[Dict[pathlib.Path, str]] = None) -> Dict[pathlib.Path, str]:
    """Remove the listed checkouts ``chosen`` still offered, re-judged once under the pass lock: each
    attempted one's reason for staying, ``""`` once removed. A later nonstart cannot undo an earlier effect."""
    from ouroboros.work_domain import present

    outcome = {} if outcome is None else outcome
    if not _PASS_LOCK.acquire(blocking=False):
        outcome.update(dict.fromkeys(chosen, "busy"))
        return outcome
    try:
        causes: dict = {}
        judged = {}
        for entry in chosen:  # before the judgment the removal re-checks
            if stop():
                return outcome
            try:
                judged[entry] = _checkout_marker(entry)
            except (OSError, ValueError):
                pass
        verdicts = dict(orphan_review_checkouts(data_root, live, causes=causes, stop=stop))
        rounds: Optional[tuple] = None
        for entry in chosen:
            if stop():
                break
            if entry not in judged:
                outcome[entry] = "marker_unreadable"
                continue
            verdict = verdicts.get(entry, "other")
            if verdict == "offer" and rounds is None:
                try:  # once, for a checkout with no marker; unknown custody keeps every checkout, as the listing does
                    rounds = _review_rounds(data_root)
                except Exception:
                    rounds = ()
            if verdict == "offer" and not rounds:
                outcome[entry] = "review_state_unreadable"
                continue
            if verdict != "offer":
                outcome[entry] = causes.get(entry, verdict)
                continue
            try:
                outcome[entry] = "other" if _remove_unless_kept(
                    data_root, entry, rounds, judged[entry], on_effect=lambda: outcome.__setitem__(entry, "other")) else ""
            except BaseException as exc:
                if entry in outcome:
                    if (not getattr(exc, "unconfirmed", False) and getattr(exc, "exit_observed", None) is not False
                            and getattr(exc, "tree_ended", None) is not False
                            and present(entry) is False):
                        outcome[entry] = ""
                    else:
                        exc.interrupted = True  # this item, not the batch's last selection
                raise
        return outcome
    finally:
        _PASS_LOCK.release()


def prune_in_turns(data_root: Any, live_task_ids: Any, seconds: float, **options: Any) -> Dict[str, Any]:
    """The server's pass of SECONDS. Until half of it is gone it takes up ended reviews' lost starts and asks the engine
    about each, for a copy can only follow what became of its start; a failure there never keeps the copies from being
    judged. The rest judges them from the place the last pass left on the job row: a lap over hundreds of copies outlives
    a server; one that began again at the first name with every restart never reached the last."""
    from ouroboros import maintenance_jobs
    from ouroboros.delegate_custody_reconcile import look_up_ended_review_starts

    live = live_task_ids if callable(live_task_ids) else (lambda: live_task_ids)
    stop, until, errors = options.get("stop") or (lambda: False), time.monotonic() + seconds, []
    try:
        look_up_ended_review_starts(data_root, lambda task: task in live(),
                                    lambda: time.monotonic() < until - seconds / 2 and not stop())
    except Exception as exc:
        errors.append(f"lost review starts: {type(exc).__name__}: {exc}")
    row = maintenance_jobs.job(data_root, "review_checkout_prune") or {}
    place = {"cursor": str(row.get("cursor") or ""), "lap": row.get("lap") or []}
    report = prune_review_checkouts(data_root, live_task_ids, enough=lambda: time.monotonic() > until,
                                    after=place["cursor"], lap=place["lap"], **options)
    if errors:
        report["errors"] = [*errors, *report["errors"]]
    reached = {key: report.pop(key, value) for key, value in place.items()}
    if reached != place:  # also of a pass a Restart ends
        maintenance_jobs.record(data_root, "review_checkout_prune", **reached)
    return report


def prune_review_checkouts(data_root: Any, live_task_ids: Any, *, views_since: Optional[float] = None,
                           retention_days: Optional[int] = None, now: Optional[float] = None,
                           stop: Optional[Callable[[], bool]] = None, enough: Optional[Callable[[], bool]] = None,
                           after: str = "", lap: Any = ()) -> Dict[str, Any]:
    """One pass over ``state/review_checkouts`` (see the module docstring).

    ``live_task_ids`` is a set or a callable asked again for each thread seat; ``stop`` is
    asked before each seat, ``enough`` before each copy after the first. ``after`` and ``lap`` are the last pass's
    ``cursor`` and ``lap``, both empty once a lap ended. ``views_done`` reports a completed views pass, ``partial`` one
    that did not end its lap or whose checkouts were not judged (a busy or unread seat, a stop, an unreadable review
    state)."""
    from ouroboros import delegate_custody_current as current
    from ouroboros.body_candidate import _recorded_terminal
    from ouroboros.maintenance_jobs import Holds
    from ouroboros.retention import age_cutoff, get_gc_retention_days

    base = (pathlib.Path(data_root) / "state" / "review_checkouts").resolve(strict=False)
    seats, view_root = base / "seats", base / "views"
    views = views_since is not None
    holds = Holds(lap)  # the shared retirer shape (maintenance_jobs.record_pass): each kept copy by its typed reason
    report: Dict[str, Any] = {"released": 0, "removed": 0, "kept": 0, "busy": 0, "capture_failed": 0,
                              "checkouts_removed": 0, "checkouts_kept": 0, "errors": [], "holds": holds.rows(),
                              "cursor": after, "lap": holds.rows()}
    checkouts = _checkout_entries(base)
    if not (seats.is_dir() or checkouts or views and view_root.is_dir()):
        return {**report, "views_done": views}
    if not _PASS_LOCK.acquire(blocking=False):
        return {**report, "skipped": "pass_in_progress", "rested": True}
    try:
        if current.unreadable(data_root):
            return {**report, "skipped": "custody_unreadable", "rested": True}
        live = live_task_ids if callable(live_task_ids) else (lambda: live_task_ids)
        stopped = stop or (lambda: False)
        cutoff = age_cutoff(get_gc_retention_days() if retention_days is None else retention_days, now)
        named, kept_views, unread, busy, sources = set(), set(), [], [], set()
        unknown_source = False
        proven: Dict[Any, Any] = {}  # each ended task's proof, once a pass; its recorded status is read again at the gate

        def remove(path: pathlib.Path) -> None:
            if not _checking_area_present(path):
                return
            error = _release_area(path, {}).get("cleanup_error")
            if error:
                report["errors"].append(error)
            else:
                report["removed"] += 1

        def scratch(home: pathlib.Path, task_id: str) -> None:
            """Under the seat lock: the scratch records of a home whose copy is gone go to the custody trash
            (a capture inside this pass already hands them over with the copy; this covers a copy released
            earlier whose record stayed)."""
            report["errors"].extend(release_seat_scratch(data_root, task_id, home)["errors"])

        def retire(home: pathlib.Path, area: pathlib.Path) -> bool:
            """Under the seat lock: True keeps the copy (and the views it names)."""
            marker = json.loads((home / "checking.json").read_text(encoding="utf-8"))
            # A copy handed to an explicit successor is that holder's: its receipt and capture decide.
            task_id = str(marker.get("task_id") or "")
            operation = str(marker.get("holder_operation_id") or marker.get("operation_id") or "")
            thread = str(marker.get("thread_seat") or "")
            thread_home = bool(thread) and seat_dir(data_root, task_id, f"thread:{thread}").resolve(
                strict=False) == home

            def stays(why: str, since: str = "") -> bool:
                report["capture_failed" if why == "capture_failed" else "kept"] += 1
                holds.note(why, home.name, since)
                return True

            snapshot = current.task_snapshot(data_root, task_id)  # one read: this copy's runs, then the task's closure
            over, window_open = _copy_run_state(data_root, task_id, area, marker, snapshot)
            # Finished managed authors cannot continue this seat. The canonical Skills
            # endpoint can; its explicit continuation still enforces the original limits.
            continuation = bool(marker.get("held_for_continuation")) and window_open and (
                task_id == "api_skill_review" or task_id in live())
            if over is False:
                return stays(*_custody_hold(*_working_in(snapshot, area)))
            if continuation or thread_home and task_id in live():
                return stays("task_live")
            # Its maker marks a copy before the first byte and takes the mark off once it is whole, before anybody is
            # told its path, all under this lock: a marked one was given to nobody, and its maker is gone.
            unmade = bool(marker.get("materializing"))
            receipt = _receipt(data_root, task_id, operation) if operation else {}
            # A local Git seat's own residual capture is the fallback; a remote seat's work exists only on its host,
            # and one whose frozen tree is not recorded keeps its copy: a capture against the parent would take the
            # author's staged candidate for the reviewer's work.
            basis, local = marker.get("source") or {}, not marker.get("remote")
            local_git = local and basis.get("kind") == "git_tree" and bool(basis.get("tree"))
            folder = local and basis.get("kind") in ("directory", "workspace")
            if (over or receipt.get("status") == "capture_failed") and operation and not (
                    unmade or receipt.get("status") in _RECEIPTED):
                _capture_locked(data_root, task_id, operation, release=False)  # the run ended unobserved
                receipt = _receipt(data_root, task_id, operation)  # only a durable receipt counts
                homeless = not (seat_dir(data_root, task_id, operation) / "checking.json").exists()  # a cleanup removed it
                if not receipt and not (over and (local_git or folder and homeless)):  # a full volume: a later pass
                    return stays("capture_failed")
            saved = unmade or receipt.get("status") in _RECEIPTED  # nothing of a reviewer's is left to save
            folder = folder and not receipt  # a failed save was retried above
            ended, since = (None, "") if saved or over or not (local_git or folder) else _ended_task_hold(
                data_root, home, marker, snapshot, proven, lambda task: task in live())  # "": nobody can use the copy
            if ended:
                return stays(ended, since)
            if saved or over and (local_git or folder) or ended == "":
                if not saved and _last_use(area) >= cutoff:
                    return stays("younger_than_retention")
                with gate(data_root, task_id, timeout_sec=0) as held:  # the owner's keep holds a captured copy too
                    if not held and ended == "" and not _recorded_terminal(task_id, data_root):
                        held = "task_not_terminal"  # continued since it was proven over: no stale proof deletes it
                    if held:
                        return stays(held)
                    if not saved:  # the copy goes on its only save alone
                        receipt, why = _save_unreceipted(data_root, home, area, marker, operation)
                        if why:
                            return stays(why)
                    elif local_git and receipt:  # what its own receipt's patch rules left out: it goes whatever this saves
                        from ouroboros.workspace_residual import prepare_review_seat_release

                        prepare_review_seat_release(pathlib.Path(data_root), task_id, area, home, marker=marker, receipt=receipt)
                    receipt = _release_area(area, receipt, marker.get("git"))
                    if error := receipt.get("cleanup_error"):
                        report["errors"].append(error)
                        holds.note("removal_failed", home.name)
                        return True
                    _clear_kept_summary(data_root, receipt)
                    scratch(home, task_id)  # the seat's scratch goes with its copy (#2706, #2707)
                report["released"] += 1
                return False
            # Age proves neither execution completion nor retention of unique work. A failed or unknown
            # capture keeps the copy and its basis while its task lives, or where the save above cannot take it.
            return stays("capture_failed" if receipt else "capture_unproven")

        def staging(entry: pathlib.Path) -> None:
            """``.next-<home>.<nonce>``: a refresh holds its home's lock while it builds one."""
            with _seat_locked(seats / entry.name[len(".next-"):].rsplit(".", 1)[0], wait=False) as held:
                if held:
                    remove(entry)

        def seat(home: pathlib.Path, judge: bool) -> set:
            """One seat home; returns the views it still needs. JUDGE: a copy this pass decides; any other stays."""
            nonlocal unknown_source
            area = unindexed(home, "area")
            if home.is_symlink():  # never followed; it names no copy this pass could own
                if views:
                    report["errors"].append(f"{home.name}: the seat home is a link")
                return set()
            if not views and not _checking_area_present(area) and not os.path.lexists(home / SESSION_SCRATCH_DIRNAME):
                return set()  # a periodic pass reads (marker included) only seats that still hold a copy or a scratch record
            try:
                marker = json.loads((home / "checking.json").read_text(encoding="utf-8"))
                thread, task_id = marker.get("thread_seat"), marker.get("task_id")
            except (OSError, ValueError, AttributeError):
                thread, task_id = "", ""
            lock_home = seat_dir(data_root, task_id, f"thread:{thread}") if thread else home
            with _seat_locked(lock_home, wait=False) as held:  # same owner for active and relocated thread turns
                if not held:  # a worker is changing it; the views it needs are read in a later pass
                    report["busy"] += 1
                    if judge:
                        holds.note("seat_busy", home.name)
                    busy.append(home.name)
                    return set()
                try:
                    source = json.loads((home / "checking.json").read_text(encoding="utf-8")).get("source") or {}
                except FileNotFoundError:
                    if _last_use(area) < cutoff:  # a materialization that never wrote its marker
                        remove(area)
                    for leftover in home.glob(".next-*"):  # an older body's staging: never a reviewer's work
                        remove(leftover)
                    return set()  # any other failure to read it is the caller's: an unknown basis keeps every view
                views_of = _view_containers(view_root, source)
                named.update(views_of)
                try:
                    for leftover in home.glob(".next-*"):  # an older body's interrupted thread refresh
                        remove(leftover)
                    if not _checking_area_present(area):
                        if not thread:  # a copy already gone holds no scratch (a handoff a crash interrupted)
                            scratch(home, str(task_id or ""))
                        return set()
                    kept = retire(home, area) if judge else True
                except Exception as exc:  # its views are known and stay; the views pass need not wait for it
                    report["errors"].append(f"{home.name}: {type(exc).__name__}: {exc}")
                    kept = True
                if kept and checkouts:  # a copy that stays may still read the checkout it came from
                    try:
                        sources.add(_checking_source_root(source))
                    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
                        unknown_source = True  # the views are known, but the checkout's identity is not
                        report["errors"].append(f"{home.name}: {type(exc).__name__}: {exc}")
                return views_of if kept else set()

        def visit(home: pathlib.Path, judge: bool = False) -> None:
            seen.add(home.name)
            try:
                if home.name.startswith(".next-"):
                    staging(home)
                elif home.is_symlink() or home.is_dir():  # a stray file (.DS_Store) is not a seat
                    kept_views.update(seat(home, judge))
            except Exception as exc:  # a seat whose views are unknown never stops the pass; it keeps every view
                unread.append(home.name)
                report["errors"].append(f"{home.name}: {type(exc).__name__}: {exc}")

        homes, seen = sorted(seats.iterdir()) if seats.is_dir() else [], set()
        for home in homes:
            if home.name <= after or not _copy_present(home):
                continue
            if stopped():  # what it released is on record; one that judged nothing rested
                return {**report, "skipped": "stopped", "rested": not seen, "partial": True}
            if seen and enough is not None and enough():
                return {**report, "partial": True}
            visit(home, judge=True)
            report["cursor"] = home.name
        for home in homes:  # the lap ends: what the copies the passes before judged still need
            if home.name > after:
                break
            if stopped():
                return {**report, "skipped": "stopped", "rested": not seen, "partial": True}
            if _copy_present(home):
                visit(home)
        report["lap"] = [dict(row) for row in holds.rows()]  # the copies' own: the checkouts are judged whole each time
        if checkouts and not unread and not busy and not unknown_source and not stopped():
            _retire_checkouts(data_root, checkouts, live, cutoff, sources, stopped, holds, report)
        elif checkouts:  # a seat could not be judged: the checkouts wait, and the row keeps their holds
            report["partial"] = True
        if stopped():  # the lap's end, and the checkouts it had not judged, is the next pass's
            return {**report, "skipped": "stopped", "partial": True}
        report.update(cursor="", lap=[])  # before the homes that hold no copy: a busy installation has thousands
        if views:  # existing once-per-process recovery pass; no periodic historical scan
            from ouroboros.workspace_preflight import restore_seat_scratch_notes
            restore_seat_scratch_notes(data_root, stop=stopped)
        for home in homes:
            if stopped():
                return {**report, "skipped": "stopped"}  # the lap is whole, only the views wait
            if home.name not in seen:
                visit(home)
        if views and not unread and not stopped():
            doomed = []
            with _seat_locked(base, wait=False, name=VIEWS_LOCK_NAME) if view_root.is_dir() else contextlib.nullcontext(
                    True) as held:
                if not held or busy:
                    return {**report, "skipped": "views_busy"}
                for view in sorted(view_root.iterdir()) if view_root.is_dir() else ():
                    if view in kept_views or not (view.is_symlink() or view.is_dir()):  # a stray file is no view
                        continue
                    if view.name.startswith(".discarded-"):
                        doomed.append(view)
                    elif _last_use(view) < views_since and (view in named or _last_use(view) < cutoff):
                        aside = view_root / f".discarded-{view.name.lstrip('.')}.{uuid.uuid4().hex[:8]}"
                        try:
                            view.rename(aside)  # gone at once for a freeze that takes the lock next
                        except OSError as exc:  # held open on Windows: the next process start retries it
                            report["errors"].append(f"{view.name}: {type(exc).__name__}: {exc}")
                            continue
                        doomed.append(aside)
            for view in doomed:
                remove(view)
            report["views_done"] = True
        return report
    except Exception as exc:  # housekeeping never breaks startup or maintenance
        return {**report, "partial": True, "errors": [*report["errors"], f"{type(exc).__name__}: {exc}"]}
    finally:
        _PASS_LOCK.release()

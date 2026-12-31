"""Retention of child and task drives and trees: the bounded drive selector and the pruners of both drive
layouts (``state/headless_tasks/<id>`` and ``task_drives/<id>``), the task-tree pruner, and the immediate removal
of one subagent drive; ``task_custody.settle_child_drive`` decides each drive, this module selects and paces."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import pathlib
import shutil
import time
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

from ouroboros.headless_status import _FINAL_STATUSES
from ouroboros.retention import task_result_timestamp as _timestamp_from_result
from ouroboros.task_results import load_task_result, validate_task_id

log = logging.getLogger(__name__)

# Unadopted child results one prune pass adopts before holding the rest; the gate adds its clock, which
# the first adoption begun starts (``workspace_residual.try_adopt_unadopted_drive``).
_ADOPT_PER_PASS_LIMIT = 50

HEADLESS_TASKS_DIR = pathlib.Path("state") / "headless_tasks"
TASK_DRIVES_DIR = pathlib.Path("task_drives")
DRIVE_ARRIVALS = "drive_arrivals"  # counter + addresses the layout's next lap has not read


def layout_basis(parent: pathlib.Path, base: pathlib.Path, days: int) -> Dict[str, Any]:
    """A layout's rest inputs: directory identity, published arrivals, terminal writes,
    generation (one whole lap per boot), retention and release. The youngest date
    stays beside the basis; a directory change with no arrival is walked whole."""
    from ouroboros import __version__
    from ouroboros.maintenance_retirement import STARTUP
    from ouroboros.store import TERMINAL_WRITES, open_store

    try:
        info = base.lstat()
        directory: Any = [info.st_ino, info.st_mtime_ns]
    except OSError as exc:
        directory = type(exc).__name__
    with open_store(parent, write=False) as txn:
        terminal, startup, arrivals = txn.meta(TERMINAL_WRITES), txn.meta(STARTUP), txn.meta(DRIVE_ARRIVALS)
    return json.loads(json.dumps({"directory": directory, "terminal": terminal, "startup": startup,
                                  "arrivals": arrivals, "days": int(days), "release": str(__version__)}, default=str))


def _rests(rest: Dict[str, Any], basis: Dict[str, Any], cutoff: float) -> bool:
    """What the last whole pass of a layout saw still stands: its inputs did not move, nothing it left waits for an
    address, and no drive it left young has come of age."""
    youngest = rest.get("youngest")
    return rest.get("basis") == basis and not rest.get("waiting") and not (youngest is not None and float(youngest) <= cutoff)


_LOOKED: Dict[str, Tuple[Dict[str, Any], int]] = {}  # {layout: (its recorded basis, the terminal counter looked up to since)}


def layout_at_rest(parent: pathlib.Path, base: pathlib.Path, rest: Dict[str, Any]) -> bool:
    """Whether a pass over this layout would find nothing to do, from its inputs alone (no listing): rows written terminal
    elsewhere (every answered message is one) cost one indexed read, not a pass, until so many of them have gathered
    that a pass should record how far it looked. Each of them is read by one look of this process, not by every look."""
    from ouroboros.retention import age_cutoff
    from ouroboros.task_store import DRIVE_RETENTION_BATCH

    if not base.is_dir():
        return True
    days = _resolve_retention_days(None)
    basis, cutoff = layout_basis(parent, base, days), age_cutoff(days, None)
    if _rests(rest, basis, cutoff):
        return True
    if _moved_inputs(rest.get("basis"), basis) != {"terminal"} or not _rests(rest, rest["basis"], cutoff):
        return False
    recorded, terminal = rest["basis"], int(basis["terminal"] or 0)
    known, looked = _LOOKED.get(str(base), (None, 0))
    since = looked if known == recorded else recorded["terminal"]
    if (not since <= terminal <= recorded["terminal"] + DRIVE_RETENTION_BATCH
            or terminal > since and _changed_drives(base, parent, since)):
        return False
    _LOOKED[str(base)] = (recorded, terminal)
    return True


def record_drive_arrival(canonical: pathlib.Path, base: pathlib.Path, task_id: str) -> bool:
    """After creation, publish one address so the next layout lap need not walk.
    Never wait or fail the creator: absent, busy, migrating, retired or foreign
    stores take no row. The moved directory mtime then asks for a whole lap."""
    from ouroboros.store import StoreError, acquisition_budget, open_store, probe

    tid = validate_task_id(task_id)
    try:
        if probe(canonical)[0] != "present":
            return False
        with acquisition_budget(0), open_store(canonical, write=True) as txn:
            txn.set_meta(DRIVE_ARRIVALS, int(txn.meta(DRIVE_ARRIVALS) or 0) + 1)
            txn.put_row(DRIVE_ARRIVALS, f"{base.name}/{tid}", {"layout": base.name, "task_id": tid})
        return True
    except (StoreError, OSError):
        log.debug("the arrival of drive %s under %s was not published", tid, base.name, exc_info=True)
        return False


def arrived_drives(parent: pathlib.Path, base: pathlib.Path) -> List[str]:
    """Read unread arrivals after the basis. An arrival between reads is selected now;
    its counter alone will advance the next lap without a listing."""
    from ouroboros.store import open_store

    with open_store(parent, write=False) as txn:
        rows = txn.set_rows(DRIVE_ARRIVALS)
    return sorted({str(facts["task_id"]) for facts in rows.values()
                   if facts.get("layout") == base.name and facts.get("task_id")})


def forget_arrivals(txn: Any, base_name: str, task_ids: List[str]) -> None:
    """Forget the selected arrivals in the transaction that records the lap."""
    for task_id in task_ids:
        txn.delete_row(DRIVE_ARRIVALS, f"{base_name}/{task_id}")


def _resolve_retention_days(retention_days: Optional[int]) -> int:
    """Only None reads the owner knob; explicit days reach age_cutoff unchanged.
    That shared owner floors at zero, which prunes everything before now."""
    from ouroboros.retention import get_gc_retention_days

    if retention_days is None:
        return get_gc_retention_days()
    return retention_days


def _effective_task_result(parent: pathlib.Path, task_id: str) -> Dict[str, Any]:
    """Prune reads the projected result; a projection failure reads canonical."""
    try:
        from ouroboros.task_status import load_effective_task_result

        return load_effective_task_result(parent, task_id) or {}
    except Exception:
        return load_task_result(parent, task_id) or {}


# How many drive settlements one off-loop pass attempts before yielding (each may copy and
# hash a whole child store); the caller carries the cursor so later passes continue. At 16 a busy
# install created helper drives three to four times faster than the passes released them (a lap of
# ~10k drives took days, and a transient hold waited the whole lap for its retry).
DRIVE_SETTLEMENTS_PER_PASS = 64
# ... or once this long at it, after one attempt at least: only a pass's end records the place it reached, so one that
# spent hours on slow attempts began again from the same drive after each restart.
DRIVE_PASS_SEC = 600.0


def _prompt_settlement(result: Dict[str, Any]) -> bool:
    """Consider a cancelled subagent early. The work's own hold and age still
    apply when it has related tasks; cancellation itself never moves a drive."""
    return (str(result.get("status") or "").lower() == "cancelled"
            and str(result.get("delegation_role") or "") == "subagent")


def _drive_retention_rows(parent: pathlib.Path, names: List[str], stop: Any, *,
                          record: bool = True) -> Iterable[Tuple[str, Any]]:
    """Select only this layout's names in bounded transactions; never hold one across a yield.

    A selector/upgrade failure does not become absence: the existing strict reader
    handles each name, preserving missing/quarantined/unreadable-result outcomes.
    ``record=False`` reads without filling the retention projection (the preview).
    """
    from ouroboros import store
    from ouroboros.task_store import DRIVE_RETENTION_BATCH, drive_retention_facts

    for start in range(0, len(names), DRIVE_RETENTION_BATCH):
        batch = names[start:start + DRIVE_RETENTION_BATCH]
        try:
            facts = drive_retention_facts(parent, batch, stop=stop, record=record)
        except (store.StoreError, ValueError, TypeError):
            facts = {}
        for task_id in batch:
            yield task_id, facts.get(task_id)


def drive_candidates(base: pathlib.Path, parent: pathlib.Path, cutoff: float, stop: Any = None,
                     *, after: str = "", record: bool = True,
                     names: Optional[List[str]] = None) -> Iterable[Tuple[str, str, Optional[float], bool, Dict[str, Any]]]:
    """The selection half the prune and the free-space preview share: every drive folder under
    BASE in name order (wrapping after AFTER), each with the cheap canonical facts of its task row
    as ``(task_id, status, drive_retention_at, inside_wait, fact)``. ``inside_wait`` says the
    row is terminal but its retention instant is after CUTOFF; a missing row yields ``""`` as
    status and None as the instant (the strict reader decides later). A hint never authorizes
    removal: the prune re-reads the strict row before any settlement. ``record=False`` (the
    preview) classifies a legacy row in memory only; the prune fills the projection. ``names``
    replaces the listing: only those are selected, in the order given (the walk's is name order)."""
    names = _drive_names(base) if names is None else names
    names = [name for name in names if name > after] + [name for name in names if name <= after]
    for task_id, fact in _drive_retention_rows(parent, names, stop, record=record):
        status, retention_at, inside = "", None, False
        usable = fact is not None and fact["body_present"] and fact["drive_retention_at"] is not None
        if usable:
            status = str(fact.get("status") or "").lower()
            raw = fact["drive_retention_at"]
            retention_at = float(raw) if raw else None
            if status in _FINAL_STATUSES and not _prompt_settlement(fact):
                try:
                    inside = (retention_at if retention_at is not None else (base / task_id).stat().st_mtime) > cutoff
                except OSError:
                    inside = False
        yield task_id, status, retention_at, inside, fact if usable else {}


def _drive_names(base: pathlib.Path) -> List[str]:
    """The drive folders of a layout in name order, from one listing (the entry's type, never a stat per name)."""
    with os.scandir(base) as entries:
        return sorted(entry.name for entry in entries if entry.is_dir())


def _walk_place(row: Tuple[str, str, Optional[float], bool, Dict[str, Any]]) -> Tuple[str, str]:
    """Where a candidate stands in a lap: the drives of one work together, by its root's id, then by their own. The row's
    root only orders the walk: a drive without one stands alone, and each drive's family is read from its signed rows."""
    return str(row[4].get("root_task_id") or row[0]), row[0]


def _cursor(place: Tuple[str, str]) -> str:
    """A place as the job row keeps it: ``<root>/<task>``, or the id alone where they are one."""
    root, task_id = place
    return task_id if root == task_id else f"{root}/{task_id}"


def _cursor_place(cursor: str) -> Tuple[str, str]:
    """The place a cursor names; the id alone an older body left names a root's own (``""``: before every drive)."""
    root, _, task_id = cursor.rpartition("/")
    return root or task_id, task_id


def _earliest(known: Optional[float], instant: float) -> float:
    return float(instant) if known is None else min(float(known), float(instant))


class _Stages(dict):
    """Where one pass's seconds went, by stage (a prune report's ``stage_sec``): totals for diagnosis, no contract."""

    @contextlib.contextmanager
    def spent(self, stage: str) -> Iterator[None]:
        began = time.monotonic()
        try:
            yield
        finally:
            self[stage] = self.get(stage, 0.0) + time.monotonic() - began

    def rows(self, stage: str, rows: Iterable[Any]) -> Iterator[Any]:
        """ROWS as they come, the time each took to produce counted under STAGE."""
        rows = iter(rows)
        while True:
            with self.spent(stage):
                row = next(rows, None)
            if row is None:
                return
            yield row


def _moved_inputs(recorded: Any, basis: Dict[str, Any]) -> Optional[set]:
    """The inputs of the layout's recorded basis that differ from the current one, when each has an
    addressed reading: the terminal-write counter (rows were written terminal somewhere: look at the
    drives whose rows those are), the published arrivals (drive creators published: look at those
    drives), the layout directory together with the arrivals (the moved mtime is the published drives').
    ``None`` when another input moved, or the directory moved and nobody published: a whole walk."""
    if not isinstance(recorded, dict):
        return None
    moved = {key for key in set(recorded) | set(basis) if recorded.get(key) != basis.get(key)}
    explained = (moved <= {"terminal", "arrivals", "directory"} and ("directory" not in moved or "arrivals" in moved)
                 and ("terminal" not in moved or isinstance(recorded.get("terminal"), int)))
    return moved if explained else None


def _changed_drives(base: pathlib.Path, parent: pathlib.Path, since: int) -> List[str]:
    """The drives of BASE whose own task rows were written terminal since the counter stood at SINCE: one
    indexed read of those rows (``task_store.terminal_writes_since``) and one stat per row, never a listing."""
    from ouroboros.task_store import terminal_writes_since

    changed = []
    for task_id in terminal_writes_since(parent, since):
        try:
            validate_task_id(task_id)
        except ValueError:
            continue
        if (base / task_id).is_dir():
            changed.append(task_id)
    return changed


def _prune_drives(base: pathlib.Path, parent: pathlib.Path, *, drive_of: Any, not_terminal: str,
                  retention_days: Optional[int], now: Optional[float], live: Any, guard: Any, stop: Any,
                  budget: Optional[int], after: str, extra_checks: Any, rested: Any = None,
                  only: Optional[Any] = None, progress: Any = None, rest: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The prune both layouts share: cheap per-name facts select possible work;
    fresh strict canonical status/date and existing checks still decide eligibility.
    Settlement through ``task_custody.settle_child_drive`` runs family by family (``_walk_place``) after ``after``
    (wrapping), at most ``budget`` attempts and ``DRIVE_PASS_SEC`` per call; ``cursor`` is the place of the last drive
    that walk attempted and never moves back;
    ``deferred`` the unreached rest (no verdict is read and no row decoded for it). A pass's adoption allowance
    (``_ADOPT_PER_PASS_LIMIT`` adoptions, none later than the gate's clock allows after the first one begun:
    ``workspace_residual.try_adopt_unadopted_drive``) can be spent before a drive's turn. A drive retained with
    its adoption not tried is carried in the rest (``untried_adoptions``: in the order met, at most one budget of
    names; a drive beyond that is met by the walk again), and the next pass looks at the carried drives first,
    while its allowance is whole, then walks with the budget they left. A carried drive never moves the cursor.
    It stays carried while a pass does not reach it or again does not try its adoption (the first that finds
    the allowance spent ends the carried turn: those behind it cost no attempt), and leaves on any other look
    (an adoption begun was tried, also when a closing generation cut it off) or with its folder.
    ``rested`` is the caller's durable verdicts
    (``task_custody.rested_verdict``), updated in place, or a callable that loads them: a pass that walks reads
    them, one that looks at named drives only when one of them reaches a verdict (a running or young drive
    never does), one at rest never. ``rest`` is the layout's durable rest, updated in place: the inputs
    (``layout_basis``) and the earliest retention instant of a drive it left young; while both
    hold, the pass lists nothing (``rested`` in the report). When only inputs with an addressed reading moved
    (``_moved_inputs``: the terminal-write counter, rows written terminal somewhere; the published arrivals,
    with or without the directory's mtime they moved), the pass looks only at the drives whose own rows
    those were (``_changed_drives``) and at the drives published (``arrived_drives``; the
    report's ``arrivals``, which the caller forgets in the transaction recording the pass): a completion
    elsewhere or a new drive leaves the rest standing under the moved inputs, still without a listing. A
    whole pass that attempted nothing and read no row busy (``store_busy``) records the rest; any other clears it.
    ``only`` restricts the pass to those task ids (the free action's previewed folders; every other drive is
    untouched, no rest is kept and no drive carried); ``progress`` is called with the report after each of those
    drives, kept, moved or failed, and that report alone names the trash entry a moved one became (``trash``:
    task id -> entry name). A pass that looked at drives reports ``stage_sec``: the seconds it spent selecting
    (the listing and the candidates' facts), on verdicts (the departure sweep, ``rested_verdict``, the strict
    re-read), observing families (``drive_use_observation``), settling (``settle_child_drive``) and in the whole
    pass, each rounded to 0.1: pass totals for diagnosis, not a contract."""
    from ouroboros.drive_use import DriveUse, HOLDS
    from ouroboros.retention import age_cutoff
    from ouroboros.store import StoreBusy, StoreError
    from ouroboros.task_custody import drive_use_observation, forget_departed, record_rest, rested_verdict, settle_child_drive
    from ouroboros.tools.kept_service_outputs import owed_declarations

    days = _resolve_retention_days(retention_days)
    cutoff = age_cutoff(days, now)
    stages, began = _Stages(dict.fromkeys(("select", "verdicts", "observe", "settle"), 0.0)), time.monotonic()
    adopt_budget: Dict[str, Any] = {"attempts": 0, "limit": _ADOPT_PER_PASS_LIMIT}  # its clock: the first adoption begun
    report: Dict[str, Any] = {"retention_days": days, "scanned": 0, "pruned": [], "skipped": [], "errors": [],
                              "deferred": [], "cursor": after, "rested": False, "arrivals": [],
                              **({"trash": {}} if progress is not None else {})}
    if not base.is_dir():
        return report
    chosen = None if only is None else {str(task_id) for task_id in only}
    basis = layout_basis(parent, base, days) if rest is not None and chosen is None else None
    waiting = set(rest.get("waiting", ())) if basis is not None else set()
    young_due = basis is not None and rest.get("youngest") is not None and float(rest["youngest"]) <= cutoff
    if basis is not None and _rests(rest, basis, cutoff):
        report["rested"] = True
        return report  # nothing listed, decoded, copied or hashed: what the last whole pass saw still stands
    names = None
    if basis is not None:
        report["arrivals"] = arrived_drives(parent, base)  # looked at by this pass, alone or inside the walk
    if basis is not None and not young_due and (moved := _moved_inputs(rest.get("basis"), basis)) is not None:
        changed = _changed_drives(base, parent, rest["basis"]["terminal"]) if "terminal" in moved else []
        # A related member's closure or an OS exit need not change this drive's
        # own row. Revisit those explicit addresses, not the entire layout.
        waiting = {task for task in waiting if (base / task).is_dir()}
        names = sorted({*changed, *report["arrivals"], *waiting})
        if not names:
            rest["basis"] = basis  # the rows written and the drives published were none of this layout's: its rest stands
            report["rested"] = True
            return report
    def verdicts() -> Any:  # the durable verdicts, decoded by the first drive whose verdict is compared or kept
        nonlocal rested
        rested = rested() if callable(rested) else rested
        return rested

    attempts, busy, youngest = 0, False, (None if names is None else rest.get("youngest"))
    if names is None:
        with stages.spent("select"):
            names = _drive_names(base)
        with stages.spent("verdicts"):
            forget_departed(verdicts(), base.name, names)
        waiting.clear()  # the full lap replaces the previous addressed wait set
    if chosen is not None:
        names = [name for name in names if name in chosen]  # select facts only for actual entries in this layout
    carried: List[str] = []  # the drives the last pass left with their adoption untried, still standing: the first turn
    if basis is not None and rest.get("untried_adoptions"):
        listed = set(names)
        carried = [name for name in rest["untried_adoptions"] if name in listed]
    ahead, carry, spent = set(carried), [], False  # carry: what this pass leaves untried; spent: its allowance ran out
    use = DriveUse(parent, live, before_publish=True, stop=stop) if live is not None else None
    owed = owed_declarations(parent)  # one read of the kept-output debts for this whole pass

    def defer(task_id: str) -> None:  # unreached this pass: its turn comes after the cursor, a carried drive's first
        report["deferred"].append(task_id)
        if task_id in ahead:
            carry.append(task_id)

    def candidates() -> Iterator[Any]:
        """The carried drives in one selection, in the order they were met; then the walk over the others from the cursor,
        family by family: a drive's proof reads its whole family, and what a pass read of one serves all its drives."""
        yield from drive_candidates(base, parent, cutoff, stop, names=carried)
        others, cut = [name for name in names if name not in ahead], _cursor_place(after)
        yield from sorted(drive_candidates(base, parent, cutoff, stop, names=others),
                          key=lambda row: ((place := _walk_place(row)) <= cut, place))  # those past the cursor, then the wrapped

    for row in stages.rows("select", candidates()):
        task_id, status, retention_at, inside_wait, fact = row
        task_dir = base / task_id
        report["scanned"] += 1
        try:
            validate_task_id(task_id)
            if fact:
                if status not in _FINAL_STATUSES:
                    waiting.discard(task_id)  # now driven by this task's own terminal write
                    report["skipped"].append({"task_id": task_id, "reason": not_terminal, "status": status})
                    continue
                if inside_wait:
                    waiting.discard(task_id)
                    youngest = _earliest(youngest, retention_at if retention_at is not None else task_dir.stat().st_mtime)
                    report["skipped"].append({"task_id": task_id, "reason": "younger_than_retention"})
                    continue
            if ((stop is not None and stop())
                    or (budget is not None and (attempts >= budget or attempts and time.monotonic() - began > DRIVE_PASS_SEC))
                    or (spent and task_id in ahead)):  # ... or a carried drive behind one that found the allowance spent
                defer(task_id)
                continue
            with stages.spent("verdicts"):
                verdict = rested_verdict(verdicts(), parent, task_id, task_dir, drive_of(task_dir))
            if verdict:
                waiting.discard(task_id)
                report["skipped"].append({"task_id": task_id, "reason": "custody_unchanged", "retained": verdict.get("reason")})
                continue
            # A hint never authorizes removal. In particular a date changed after
            # selection must be checked here; settlement rechecks custody, not age.
            try:
                with stages.spent("verdicts"):
                    result = load_task_result(parent, task_id, strict=True) or {}
            except (OSError, ValueError, StoreError) as exc:  # this drive's own hold, never the pass's error:
                busy = busy or isinstance(exc, StoreBusy)  # contention says nothing of the row: no rest, read next pass
                reason = "store_busy" if isinstance(exc, StoreBusy) else "task_result_unreadable"  # quarantined or torn
                waiting.add(task_id)
                report["skipped"].append({"task_id": task_id, "reason": reason})
                continue
            status = str(result.get("status") or "").lower()
            if status not in _FINAL_STATUSES:
                report["skipped"].append({"task_id": task_id, "reason": not_terminal, "status": status})
                continue
            instant = _timestamp_from_result(result, task_dir.stat().st_mtime)
            if not _prompt_settlement(result) and instant > cutoff:
                youngest = _earliest(youngest, instant)
                report["skipped"].append({"task_id": task_id, "reason": "younger_than_retention"})
                continue
            skip = extra_checks(task_dir, result)
            if skip is not None:
                report["skipped"].append({"task_id": task_id, **skip})
                continue
            if use is not None:
                with stages.spent("observe"):
                    proof = drive_use_observation(use, drive_of(task_dir), task_id)
                if proof.reason == "generation_closed":
                    defer(task_id)
                    continue
                if proof.reason in HOLDS or proof.reason in {"task_result_unreadable", "task_live", "liveness_unknown"}:
                    waiting.add(task_id)
                    report["skipped"].append({"task_id": task_id, "reason": proof.reason})
                    continue  # do not spend a copy/settlement attempt on a live holder
                if proof.reason == "store_busy":
                    busy = True
                    report["skipped"].append({"task_id": task_id, "reason": proof.reason})
                    continue
                if days > 0 and proof.related and proof.ended > cutoff:
                    youngest = _earliest(youngest, proof.ended)
                    report["skipped"].append({"task_id": task_id, "reason": "younger_than_retention"})
                    waiting.discard(task_id)
                    continue
            attempts += 1
            adoptions = adopt_budget["attempts"]
            if task_id not in ahead:
                report["cursor"] = _cursor(_walk_place(row))  # the walk's last attempt: a carried drive never moves it
            with stages.spent("settle"):
                outcome = settle_child_drive(parent, task_id, drive_of(task_dir), live=live, guard=guard, stop=stop,
                                             report=report, owed=owed, adopt_budget=adopt_budget, use=use,
                                             related_cutoff=cutoff if days > 0 else None)
            if outcome["status"] == "removed":
                report["pruned"].append({"task_id": task_id, "path": str(task_dir)})
            if adopt_budget["attempts"] == adoptions:  # none begun for it (a begun one was tried, whatever cut it off)
                untried = outcome["reason"] == "adoption_deferred"
                spent = spent or untried  # the allowance is out: the carried drives behind this one keep their place
                if untried or (task_id in ahead and outcome["reason"] == "generation_closed"):
                    carry.append(task_id)  # adoption not tried: the next pass begins with it, so no lap skips it forever
            if outcome["reason"] in HOLDS or outcome["reason"] in {"task_result_unreadable", "task_live", "liveness_unknown"}:
                waiting.add(task_id)
            else:
                waiting.discard(task_id)
            record_rest(verdicts(), base.name, parent, task_id, task_dir, drive_of(task_dir), outcome)
        except Exception as exc:
            report["errors"].append({"task_id": task_id, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            if progress is not None:
                progress(report)  # each row as it is written: the pass may fail before the next drive
    stages["pass"] = time.monotonic() - began
    report["stage_sec"] = {stage: round(seconds, 1) for stage, seconds in stages.items()}
    if basis is not None:
        rest.clear()
        if waiting:
            rest["waiting"] = sorted(waiting)
        if carry := carry[:budget]:  # at most one budget of names, the longest carried first
            rest["untried_adoptions"] = carry  # each was attempted or deferred by this pass: no basis is recorded below
        if not (attempts or busy or report["deferred"] or report["errors"] or (stop is not None and stop())):
            rest.update({"basis": basis, "youngest": youngest})  # a whole pass with nothing to do: its inputs stand
    return report


def prune_headless_task_drives(
    parent_drive_root: pathlib.Path,
    *,
    retention_days: Optional[int] = None,
    now: Optional[float] = None,
    live: Any = None,
    guard: Any = None,
    stop: Any = None,
    budget: Optional[int] = None,
    after: str = "",
    rested: Any = None,
    only: Optional[Any] = None,
    progress: Any = None,
    rest: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Prune terminal child drives past retention (an isolated cancelled helper's promptly). Removal is
    ``task_custody.settle_child_drive``'s decision alone: ``live`` is the supervisor's probe (without it nothing
    is removed), ``guard`` its interlock, ``stop`` the generation's close, ``budget``/``after`` the pass bound/cursor,
    ``rested`` the durable verdicts of retained drives, ``only``/``progress`` the free action's selection and
    progress callback (``_prune_drives``)."""
    parent = pathlib.Path(parent_drive_root)

    def checks(task_dir: pathlib.Path, result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        # Phase A may complete adoption. Pending artifact work that remains
        # afterward is a hold on the move in either layout.
        known_child = str(result.get("child_drive_root") or result.get("headless_child_drive_root")
                          or result.get("drive_root") or "").strip()
        if known_child and pathlib.Path(known_child).resolve(strict=False) != (task_dir / "data").resolve(strict=False):
            return {"reason": "child_drive_mismatch"}
        return None

    return _prune_drives(parent / HEADLESS_TASKS_DIR, parent, drive_of=lambda task_dir: task_dir / "data",
                         not_terminal="parent_not_terminal", retention_days=retention_days, now=now, live=live,
                         guard=guard, stop=stop, budget=budget, after=after, extra_checks=checks, rested=rested,
                         only=only, progress=progress, rest=rest)


def prune_task_drives(
    parent_drive_root: pathlib.Path,
    *,
    retention_days: Optional[int] = None,
    now: Optional[float] = None,
    live: Any = None,
    guard: Any = None,
    stop: Any = None,
    budget: Optional[int] = None,
    after: str = "",
    rested: Any = None,
    only: Optional[Any] = None,
    progress: Any = None,
    rest: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Prune direct-task scratch drives past retention (``settle_child_drive`` decides;
    same knobs as ``prune_headless_task_drives``)."""
    parent = pathlib.Path(parent_drive_root)
    return _prune_drives(parent / TASK_DRIVES_DIR, parent, drive_of=lambda task_dir: task_dir,
                         not_terminal="task_not_terminal", retention_days=retention_days, now=now, live=live,
                         guard=guard, stop=stop, budget=budget, after=after, extra_checks=lambda *_a: None,
                         rested=rested, only=only, progress=progress, rest=rest)


def prune_task_trees(
    parent_drive_root: pathlib.Path,
    *,
    retention_days: Optional[int] = None,
    now: Optional[float] = None,
    exclude_root_ids: Optional[set[str]] = None,
) -> Dict[str, Any]:
    """Prune ephemeral task-tree ledgers once the root is terminal or absent and
    older than GC retention, with the Safety flags the store keeps for a work whose
    tree refused them (``safety_records.retire_kept_flags``; a work with such flags
    and no tree is aged by them); durable project memory is outside this plane."""

    from ouroboros.retention import age_cutoff, keep_until
    from ouroboros.safety_records import kept_flag_roots, retire_kept_flags

    parent = pathlib.Path(parent_drive_root)
    base = parent / "task_trees"
    days = _resolve_retention_days(retention_days)
    cutoff = age_cutoff(days, now)
    report: Dict[str, Any] = {"retention_days": days, "scanned": 0, "pruned": [], "skipped": [], "errors": []}
    trees = {path.name: path for path in base.iterdir() if path.is_dir()} if base.is_dir() else {}
    try:
        kept = kept_flag_roots(parent)
    except Exception as exc:  # they stay for a pass the store answers
        kept = {}
        report["errors"].append({"root_task_id": "", "error": f"kept Safety flags unread: {type(exc).__name__}: {exc}"})
    for root_id in sorted({*trees, *kept}):
        tree_dir = trees.get(root_id)
        report["scanned"] += 1
        if root_id in (exclude_root_ids or ()):
            report["skipped"].append({"root_task_id": root_id, "reason": "source_recovery_pending"})
            continue
        try:
            dir_mtime = max(tree_dir.stat().st_mtime if tree_dir else 0.0, kept.get(root_id, 0.0))
            result = _effective_task_result(parent, root_id)
            status = str(result.get("status") or "").lower()
            if status and status not in _FINAL_STATUSES:
                report["skipped"].append({"root_task_id": root_id, "reason": "root_not_terminal", "status": status})
                continue
            if _timestamp_from_result(result, dir_mtime) > cutoff:
                keep_until(report, _timestamp_from_result(result, dir_mtime), days)
                report["skipped"].append({"root_task_id": root_id, "reason": "younger_than_retention"})
                continue
            from ouroboros.owner_keep import gate

            with gate(parent, root_id, timeout_sec=0) as why:
                if why:
                    report["skipped"].append({"root_task_id": root_id, "reason": why})
                    continue
                if tree_dir is not None:
                    shutil.rmtree(tree_dir)
                if root_id in kept:
                    retire_kept_flags(parent, root_id)
            report["pruned"].append({"root_task_id": root_id, "path": str(tree_dir or base / root_id)})
        except Exception as exc:
            report["errors"].append({"root_task_id": root_id, "error": f"{type(exc).__name__}: {exc}"})
    return report


def remove_subagent_task_drive(parent_drive_root: pathlib.Path, task_id: str, *, live: Any = None,
                               guard: Any = None, admission_rollback: bool = False) -> bool:
    """Remove TASK's own drives through ``task_custody.settle_child_drive`` (the one deletion owner):
    ``live`` is the supervisor's probe, ``guard`` its interlock, ``admission_rollback`` frees a never-started drive.
    No report is passed, so the steps under the interlock are not measured here."""
    from ouroboros.task_custody import own_child_drives, settle_child_drive

    try:
        drives = own_child_drives(parent_drive_root, validate_task_id(task_id))
    except Exception:
        return False
    return any([settle_child_drive(parent_drive_root, task_id, drive, live=live, guard=guard,
                                   admission_rollback=admission_rollback)["status"] == "removed"
                for drive in drives])

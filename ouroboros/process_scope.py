"""Work-scoped process lifetime: membership, one reap, task scopes, Panic, the engine index.

POSIX membership comes from inherited marks, recorded groups and individually captured
processes. A recorded group needs its original leader or an independent witness (see
``scope_members``). A retained session leader also reserves its number until whole-tree
retirement. On Linux a member known only by marker must show it under a pidfd on every
attempt, including a later startup. Panic binds second-resolution records to measured
start ticks across the server and launcher passes.

Every answer about one process is typed: confirmed absent or reused (ESRCH, a corpse, or
a measured birth that differs), ended by our signal, a survivor, or UNVERIFIED (identity
unreadable, a stalled reader, a denied or failed signal); unverified is never ended or
gone. A pending obligation (a task scope record, ``panic_sweep_pending``) retires only on a
recorded outcome: settled for its requested scope, or unsupported coverage. Discovery
must be readable when requested; only installation-wide Panic requires the engine index
absent or read. Ordinary startup retries a pending Panic's saved identities without either discovery source.
Survivors and undecidable identities remain owed. Only a target-specific denial (EPERM) is disclosed as
final. Remaining known members stay recorded by pid and birth for the next pass. Inheritance is not a lifetime
transfer: a process handed to a longer-lived custodian sheds every shorter-lived marker at
its spawn env (``shed_scopes``). Environment bytes are never logged or persisted. Windows:
``end_scope`` reports ``unsupported`` as a final disclosure; the Job/TerminateProcess paths
stay the truth.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import hashlib
import json
import logging
import os
import pathlib
import threading
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from ouroboros import platform_layer as _pl
from ouroboros.process_identity import same_birth
from ouroboros.engine_scopes import (  # noqa: F401 - the index's path is read by this module's name too
    _INDEX_COMPLETE_STATUSES, ENGINE_RUN_SCOPES_FILE, _engine_scope_targets, _iso_floor, engine_run_scopes_path,
    engine_scope_index,
)
from ouroboros.process_census import (
    IDENTITY_ABSENT,
    IDENTITY_ALIVE,
    IDENTITY_UNREADABLE,
    IDENTITY_ZOMBIE,
    INSTALL_SCOPE_PREFIX,
    RUN_SCOPE_PREFIX,
    SCOPE_NAME_RE,
    SCOPE_VALUE,
    TASK_SCOPE_PREFIX,
    LinuxBindings,
    _Identity,
    _Row,
    birth_epoch,
    birth_text,
    canonical_birth,
    census,
    confirms_scope_link,
    installation_scope_entries,
    is_scope_name,
    leader_facts,
    launch_token,
    leader_member,
    lstart_text,
    measure_birth,
    member_key,
    member_marks,
    member_matches,
    member_record,
    merge_members,
    mint_marker,
    parse_proc_stat,
    pin_members,
    prune_kept_task_scope,
    read_identities,
    readable_members,
    separate_proof,
    scope_entries,
    shed_scopes,
    shows_marker,
)
from ouroboros.utils import append_jsonl, atomic_write_json, read_json_dict, read_json_strict, update_json_locked, utc_now_iso

log = logging.getLogger(__name__)


INSTALLATION_SCOPE_FILE = "installation_scope.json"
PANIC_SWEEP_PENDING_FILE = "panic_sweep_pending.json"
TASK_SCOPES_DIR = "task_scopes"

# Task-end: TERM, a bounded grace, then KILL; Panic sends KILL at once. Bounded rescans
# catch a fork between the snapshot and the signal; nothing here is a polling monitor.
TASK_END_GRACE_SEC = 2.0
_KILL_CONFIRM_SEC = 1.0
_RESCAN_SETTLE_SEC = 0.1
_CLEANUP_RUNNING_STALE_SEC = 60.0

COVERAGE_POSIX = "marker+groups"
COVERAGE_UNSUPPORTED = "unsupported"

# Why a member is unverified (``process_census`` types the identity answers themselves).
UNVERIFIED_IDENTITY = "identity_unreadable"
UNVERIFIED_DENIED = "signal_denied"
UNVERIFIED_FAILED = "signal_failed"
UNVERIFIED_CENSUS = "census_unreadable"  # the table itself could not be read: a known identity stays owed
UNVERIFIED_SPARE_UNKNOWN = "spared_roots_unknown"  # only the parent chain reached it, and daemon roots are unreadable
UNVERIFIED_GROUP = "group_leader_gone"  # a live group under a recorded number, and no member known as the scope's own
UNVERIFIED_UNPUBLISHED = "custody_unwritten"  # a launch's chain-only member no custody could name: nothing signalled
UNVERIFIED_MARKER = "marker_unconfirmed"  # only its marker named it, and once held it showed none: nothing signalled

# The disclosure the installation census cannot resolve itself (owner decision
# 2026-10-12, accepted and disclosed): on macOS a system binary started with ``&`` by a
# shell that exited before any group or capture was recorded shows no environment and
# belongs to no recorded group; engine harness shells' leftovers are the engine's capture
# set, read from its index below when that index is available.
PANIC_CENSUS_RESIDUAL = ("marker discovery is incomplete: Linux nondumpable/setuid peers may hide environments; "
                        "macOS system binaries started with & by a shell gone before capture are not reached; "
                        "engine leftovers require a readable run-scope index")
PANIC_KNOWN_RESIDUAL = ("known identities only, not a full cleanup: old processes the last installation-wide "
                        "attempt did not reach (late descendants, cutoff or unreadable sources) are not discovered; "
                        "ending an old controller may affect new work attached to it")


# --------------------------------------------------------------------------- installation scope

def _state_dir(data_dir: Any) -> pathlib.Path:
    return pathlib.Path(data_dir) / "state"


def installation_scope_path(data_dir: Any) -> pathlib.Path:
    return _state_dir(data_dir) / INSTALLATION_SCOPE_FILE


def _install_marker(name: Any) -> str:
    return name if is_scope_name(name) and name.startswith(INSTALL_SCOPE_PREFIX) else ""


def installation_marker(data_dir: Any, *, create: bool = True) -> str:
    """The installation marker of ``data_dir``: the one this server planted, whatever its record reads now, else the
    recorded one: minted once, stable across server generations, unique per (temporary) installation. ``""`` when
    absent and ``create`` is false."""
    path = installation_scope_path(data_dir)
    marker = _PLANTED["marker"] if path in _PLANTED.get("records", ()) else _install_marker((read_json_dict(path) or {}).get("marker"))
    if marker or not create:
        return marker
    path.parent.mkdir(parents=True, exist_ok=True)
    return update_json_locked(path, lambda current: None if _install_marker(current.get("marker")) else {
        "marker": mint_marker(INSTALL_SCOPE_PREFIX), "created_at": utc_now_iso()}, strict_existing_dict=False)["marker"]


_PLANTED: Dict[str, Any] = {}


def plant_installation_scope(data_dir: Any, environ: Optional[Dict[str, str]] = None) -> str:
    """Put the installation marker into the server's environment BEFORE any child spawns.

    Idempotent: an exec-restarted generation already carries it. Remembers the
    launcher's pid (the parent at planting) so the Panic census can exclude it.
    A record that cannot be read stays and keeps no server from starting: this one goes on under a new
    marker. One it inherited may be the outer installation's, whose processes its Panic must not reach."""
    target = os.environ if environ is None else environ
    try:
        marker = installation_marker(data_dir, create=True)
    except (OSError, ValueError):
        marker = mint_marker(INSTALL_SCOPE_PREFIX)
        log.warning("The installation record %s could not be read", installation_scope_path(data_dir), exc_info=True)
    target[marker] = SCOPE_VALUE
    if environ is None:
        _PLANTED.update(marker=marker, launcher_pid=os.getppid(), server_pid=os.getpid(), records={
            installation_scope_path(name) for name in (data_dir, os.path.realpath(data_dir))})  # Panic asks by the pinned one
    return marker


def panic_census_exclusions() -> set:
    """Never signalled by the installation census: this server, its launcher, pid 1."""
    return {os.getpid(), int(_PLANTED.get("launcher_pid") or os.getppid()), 1}


def initialize_installation_scope(data_dir: Any) -> str:
    """The one post-admission, pre-child scope initialization every server entry runs:
    retry only the old Panic's saved identities, then plant the marker. An old pending
    record never authorizes discovery of this generation's independent work.
    Idempotent; ``main`` and the imported ASGI ``lifespan`` share it."""
    try:
        complete_pending_panic_sweep(data_dir, exclude={os.getpid(), os.getppid(), 1})
    except Exception:
        log.warning("pending Panic scope sweep failed; its record stays for the next start", exc_info=True)
    return plant_installation_scope(data_dir)


# --------------------------------------------------------------------------- membership

def scope_members(rows: Mapping[int, _Row], *, marker: str = "", markers: Iterable[str] = (),
                  groups: Iterable[Mapping[str, Any]] = (), captured: Iterable[Mapping[str, Any]] = (),
                  scope_start_epoch: float = 0.0, exclude: Iterable[int] = (),
                  descendants: bool = False, marker_targets: Optional[Mapping[str, Any]] = None,
                  spared: Iterable[int] = (), witnesses: Iterable[Tuple[int, str, Any]] = ()) -> Dict[str, Any]:
    """Combine marker sightings, eligible groups and captured identities from one census.
    Ask for omitted leaders and captured PIDs by birth. Unreadable identities stay owed.
    A leaderless group needs a live marker, independent captured member or witness from
    this pass for that target. A floor alone bounds age and proves no identity.
    Descendants inherit origins. Excluded PIDs break chains. Held entries remain owed
    until their chain is known to clear the spared roots or to belong to one of them.
    Keep marker requirements even with a possible independent link. For Linux members
    discovered by group or parent alone, carry start ticks across reparenting and retries.
    Without those ticks each signal requires a link verified under the target descriptor.
    """
    excluded = {int(pid) for pid in exclude} | {0, 1}
    spared_roots = {int(pid) for pid in spared}
    names = {str(name) for name in [marker, *markers] if name}
    by_marker = dict(marker_targets or {})
    members: Dict[int, _Row] = {}
    marked: Dict[int, set] = {}
    origins: Dict[int, set] = {}
    proven = set(witnesses)
    leaders, anchors = set(), set()

    def own(pid: int, target: Any) -> None:
        if target is not None:
            origins.setdefault(int(pid), set()).add(target)

    for row in rows.values():
        if row.pid not in excluded and row.markers and names & row.markers:
            members[row.pid], marked[row.pid] = row, names & row.markers
            for name in marked[row.pid]:
                own(row.pid, by_marker.get(name))
    known = [{**item, "pid": int(item["pid"]), "birth": canonical_birth(item["birth"])} for item in captured
             if int(item.get("pid") or 0) > 1 and int(item["pid"]) not in excluded and canonical_birth(item.get("birth"))]
    recorded = [(leader_member(group), group) for group in groups if int(group.get("pgid") or 0) > 1]
    pin_members([*known, *(entry for entry, _ in recorded)], ())
    # Ask for omitted identities in one batch. Only a real table row has a parent chain to judge.
    asked = {m["pid"] for m in [*known, *(leader for leader, _ in recorded)]
             if m["birth"] and m["pid"] not in rows and m["pid"] not in excluded}
    answers = _read_identities(asked) if asked else {}
    found = {pid: _Row(pid, a.ppid, a.pgid, a.birth, birth_epoch(a.birth), a.state, set(), a.linux_birth)
             for pid, a in answers.items() if a.state in (IDENTITY_ALIVE, IDENTITY_ZOMBIE)}
    unread = {pid for pid in asked if pid not in answers or answers[pid].state == IDENTITY_UNREADABLE}
    unverified: List[Dict[str, Any]] = []
    reused: List[int] = []
    gone: List[int] = []
    refuted = set()
    linked, required, needs_link = {}, {}, set()
    for item in known:
        pid = item["pid"]
        row = rows.get(pid) or found.get(pid)
        if not row or not member_matches(item, row):
            continue  # a different member can occupy that number even in the same second
        if _pl.IS_LINUX and "markers" in item:
            required[pid] = member_marks(item["markers"], required.get(pid))
        if _pl.IS_LINUX and item.get("linux_birth") == "":
            needs_link.add(pid)
        if not item.get("held") and item.get("linux_birth") != "":
            anchors.add((pid, row.birth, item.get("target")))
    proven.update(anchors)
    for entry, group in recorded:
        pgid, leader_birth, target = entry["pid"], entry["birth"], entry.get("target")
        candidates = [row for row in rows.values() if row.pgid == pgid]
        leader = rows.get(pgid) or found.get(pgid)
        match = member_matches(entry, leader) if leader else False
        if pgid in unread or match is None:
            unverified.append({**entry, "reason": UNVERIFIED_IDENTITY})
            continue
        if leader_birth and not match and pgid not in excluded:
            refuted.add((pgid, leader_birth))
        if leader and pgid in found and leader.pgid == pgid:
            candidates.append(leader)
        if leader and leader_birth and match and leader.state == IDENTITY_ALIVE and pgid not in excluded:
            members[pgid] = leader  # the recorded leader itself, whatever group it is in now
            marked.pop(pgid, None)
            own(pgid, target)
        if not candidates:
            gone.append(pgid)  # an emptied group is simply gone
            continue
        # A floor bounds age only. An undecipherable first floor leaves the group owed.
        source = leader_birth or str(group.get("floor") or "")
        floor = birth_epoch(source) if source else float(scope_start_epoch or 0.0)
        if source and not floor:
            unverified.append({**entry, "reason": UNVERIFIED_IDENTITY})
            continue
        floor -= 1.0
        # A PID cannot be recycled while its group exists. A live leader needs the recorded birth,
        # even when a spawn-time read failure could explain its absence.
        if (leader is not None and (not leader_birth or not match)) or any(
                row.epoch and row.epoch < floor for row in candidates):
            reused.append(pgid)  # the id names another group now: skipped entirely
            continue
        alive = [row for row in candidates if row.state != IDENTITY_ZOMBIE and row.pid not in excluded]
        if leader is None and not any(
                row.pid not in required and row.pid not in needs_link and (row.pid, row.birth, target) in proven
                or row.pid in members and (target is None or target in origins.get(row.pid, ()))
                and (row.pid not in required or required[row.pid] & (row.markers or set())) for row in alive):
            if alive:
                unverified.append({**entry, "birth": "", "reason": UNVERIFIED_GROUP})
                own(pgid, target)
            else:
                gone.append(pgid)
            continue
        if (leader and leader.state == IDENTITY_ALIVE and leader.pgid == pgid and pgid not in excluded
                and pgid not in required):
            leaders.add(pgid)
        for row in candidates:
            if row.pid not in excluded:
                members[row.pid] = row
                if _pl.IS_LINUX and row.pid != pgid and row.pid not in marked:
                    linked[row.pid] = row.linux_birth
                own(row.pid, target)
    captured_gone: List[Dict[str, Any]] = []  # identities: a pid is resolved per recorded birth, never as a number
    descended: set = set()

    def below_spared(pid: int) -> Optional[bool]:
        seen, parent = {pid}, rows[pid].ppid
        while parent > 1:
            if parent in spared_roots:
                return True
            if parent in seen or parent not in rows:
                return None  # a parent this snapshot does not show
            seen.add(parent)
            parent = rows[parent].ppid
        return False

    for item in known:
        pid, held = item["pid"], item.get("held")
        row = rows.get(pid) or found.get(pid)
        match = member_matches(item, row) if row else False
        if pid in unread or match is None:
            unverified.append({**item, "reason": UNVERIFIED_SPARE_UNKNOWN if held else UNVERIFIED_IDENTITY})
        elif not match or pid in found and row.state == IDENTITY_ZOMBIE:
            captured_gone.append(item)
            refuted.add((pid, item["birth"]))
        elif held and (pid not in rows or below_spared(pid) is None):
            unverified.append({**launch_token({"linux_birth": row.linux_birth}), **item, "reason": UNVERIFIED_SPARE_UNKNOWN})
        elif not held or below_spared(pid) is False:
            members[pid] = row
            marked.pop(pid, None)
            linked.pop(pid, None)
            if pid in needs_link:
                linked[pid] = ""
            own(pid, item.get("target"))
            if held:
                descended.add(pid)
    marked.update({pid: proof for pid, proof in required.items() if pid in members})
    parents = leaders | {pid for pid, _, _ in anchors if pid not in required and pid not in needs_link} if descendants else set()
    if descendants:
        children: Dict[int, List[_Row]] = {}
        for row in rows.values():
            children.setdefault(row.ppid, []).append(row)
        # A retry still checks the saved PID directly, but a stranger under it cannot enroll new children.
        pending = [pid for pid, row in members.items()
                   if linked.get(pid) != "" and (pid not in marked or marked[pid] & (row.markers or set()))]
        while pending:
            parent = pending.pop()
            for row in children.get(parent, ()):
                if row.pid not in excluded:
                    for target in origins.get(parent, ()):
                        own(row.pid, target)
                if row.pid not in members and row.pid not in excluded:
                    members[row.pid] = row
                    descended.add(row.pid)
                    if _pl.IS_LINUX:
                        linked[row.pid] = row.linux_birth
                    pending.append(row.pid)
    if _pl.IS_LINUX:
        for pid, row in members.items():
            if row.linux_birth:
                linked.setdefault(pid, row.linux_birth)
    return {"members": members, "groups_reused": reused, "groups_gone": gone, "captured_gone": captured_gone,
            "captured_unverified": unverified, "origins": origins, "descended": descended, "marked": marked,
            "leaders": leaders, "parents": parents, "linked": linked, "refuted": refuted}


def _member(pid, target):
    """An exact stop target or the earlier plain lstart spelling."""
    return target if isinstance(target, Mapping) else {"pid": pid, "birth": canonical_birth(target)}


def _await_exit(targets: Mapping[int, Any], deadline: float) -> Tuple[dict, Dict[int, str]]:
    """Poll the signal's targets with ONE batched identity read per iteration until every
    target is gone or ``deadline``. Returns ``(still alive with the same birth,
    unverified {pid: reason})``: a target whose identity turned unreadable is never read
    as gone."""
    remaining = dict(targets)
    unverified: Dict[int, str] = {}
    while remaining:
        identities = _read_identities(remaining)
        alive = {}
        unverified = {}
        for pid, birth in remaining.items():
            identity = identities.get(pid) or _Identity(IDENTITY_UNREADABLE)
            if identity.state == IDENTITY_UNREADABLE:
                unverified[pid] = UNVERIFIED_IDENTITY
                alive[pid] = birth  # keep asking until the deadline
            elif identity.state == IDENTITY_ALIVE:
                match = member_matches(_member(pid, birth), identity)
                if match is not False:
                    alive[pid] = birth
                if match is None:
                    unverified[pid] = UNVERIFIED_IDENTITY
            # absent, zombie, or another birth: this exact process is gone
        remaining = alive
        if not remaining or time.monotonic() >= deadline:
            break
        time.sleep(0.05)
    return {pid: birth for pid, birth in remaining.items() if pid not in unverified}, unverified


def end_scope(*, marker: str = "", markers: Iterable[str] = (), groups: Iterable[Mapping[str, Any]] = (),
              captured: Iterable[Mapping[str, Any]] = (), scope_start_epoch: float = 0.0,
              exclude: Iterable[int] = (), grace_sec: float = TASK_END_GRACE_SEC, term_first: bool = True,
              rescans: int = 2, descendants: bool = False, marker_targets: Optional[Mapping[str, Any]] = None,
              env_rows: Any = None, hold_descended: bool = False, spared: Iterable[int] = (),
              census_timeout: Optional[float] = None, before_signal: Any = None, retained: Any = None,
              per_target: Optional[dict] = None, bindings: Optional[LinuxBindings] = None) -> Dict[str, Any]:
    """End every live member of a scope by measured identity; report what is left, typed.

    ``ended``: members gone after our signal. ``already_gone``: members confirmed absent or
    reused (ESRCH, a corpse, or a measured birth that differs) before the signal.
    ``survivors``: members alive with their recorded birth after the last pass.
    ``unverified``: members whose identity could not be read or whose signal was denied
    or failed, one only its marker named that showed none once held and lives on (``marker_unconfirmed``, Linux: left
    running), a group nothing vouches for (``group_leader_gone``), and every recorded identity a failed table left unchecked
    (``census_unreadable``) — never counted as ended or gone; an entry whose exact identity
    (pid AND birth) a later scan of the same pass ended or confirmed gone is dropped, while
    another birth on the same pid keeps its own. ``census_failed``: the table could not be
    read and NOTHING is claimed clean. ``settled`` requires readable requested discovery,
    no survivors and no unverified member other than a target-specific denial (EPERM).
    System-wide refusal leaves the request retryable. ``env_rows`` narrows the marker
    read and ``census_timeout`` bounds it (``census``); ``hold_descended`` leaves members only
    the parent chain reached, held identities included, unsignalled, ``unverified`` as
    ``spared_roots_unknown`` (``spared``: ``scope_members``). ``before_signal(view)`` runs on each
    scan before any signal and returns the pids to leave unsignalled, ``unverified``. With tagged
    entries the outcome also carries ``origins``, ``{pid: [target]}``. Split pending members
    into ``per_target`` by exact birth before reducing the public facts to PID and lstart.
    """
    outcome: Dict[str, Any] = {
        "coverage": COVERAGE_UNSUPPORTED if _pl.IS_WINDOWS else COVERAGE_POSIX,
        "ended": [], "already_gone": [], "survivors": [], "unverified": [],
        "groups_reused": [], "groups_gone": [], "captured_gone": [],
        "census_failed": False, "settled": False, "scans": 0,
    }
    if _pl.IS_WINDOWS:
        return outcome
    # One spelling per recorded identity, so an old padded record and the engine's collapsed
    # one of the same process resolve, de-duplicate and stay owed as one (``canonical_birth``).
    groups = [dict(group) for group in groups]
    captured = [{**item, "birth": canonical_birth(item.get("birth"))} for item in captured]
    if bindings is not None:
        bindings.track(captured, groups)
    excluded = set(int(pid) for pid in exclude)
    seen: set = set()
    resolved: set = set()
    origins: Dict[tuple, set] = {}
    witnesses: set = set()  # whom an earlier scan of this pass judged its own, and which target's (None: the whole scope's)

    def own(member, targets: Iterable[Any]) -> None:
        for target in targets:
            if target is not None:
                origins.setdefault(member_key(member), set()).add(target)

    for scan in range(max(1, int(rescans) + 1)):
        names = [name for name in [marker, *markers] if name]
        # saved identities alone use the addressed reader below
        share = _grace_share() if census_timeout is not None else None  # each scan: half of what is left
        reading = {**({"env_rows": env_rows} if env_rows is not None else {}),
                   **({"timeout": census_timeout if share is None else min(census_timeout, share)}
                      if census_timeout is not None else {})}
        rows = census(names, **reading) if (names or groups or descendants) else {}
        if rows is None:
            outcome["census_failed"] = True
            pin_members(captured, groups)
            # The table could not be read: every recorded identity this pass has not resolved
            # stays owed, including a group leader known before this census. Otherwise the
            # next known-only startup could forget it merely because discovery failed.
            judged = resolved | {member_key(item) for item in outcome["survivors"]}
            for item in [*captured, *map(leader_member, groups)]:
                pid, birth, _ = member_key(item)
                if pid > 1 and pid not in excluded and birth and member_key(item) not in judged:
                    _add_unverified(outcome, pid, item, UNVERIFIED_SPARE_UNKNOWN if item.get("held") else UNVERIFIED_CENSUS)
                    own(item, [item.get("target")])
            break
        outcome["scans"] = scan + 1
        proven = {(pid, birth, owner) for pid, birth, token, owner in witnesses
                  if not token or pid in rows and same_birth(token, rows[pid].linux_birth) is True}
        view = scope_members(rows, markers=names, groups=groups, captured=captured,
                             scope_start_epoch=scope_start_epoch, exclude=excluded, descendants=descendants,
                             marker_targets=marker_targets, spared=spared, witnesses=proven)
        pin_members(captured, groups, view["members"], view["refuted"])
        fresh = {pid: member_record(view, pid) for pid in view["members"]}
        for pid, member in fresh.items():
            own(member, view["origins"].get(pid, ()))
        for key in ("groups_reused", "groups_gone"):
            outcome[key] = sorted(set(outcome[key]) | set(view[key]))
        for item in view["captured_gone"]:
            _add_gone(outcome, resolved, "captured_gone", item["pid"], item)
            own(item, [item.get("target")])
        fresh = {pid: m for pid, m in fresh.items() if member_key(m) not in seen}
        # A later census can show a survivor's number in use by a new process.
        # Discharge the old birth alone, even if the new member also survives.
        for item in [*outcome["survivors"], *outcome["unverified"]]:
            pid = item["pid"]
            current = rows.get(pid) or view["members"].get(pid)
            if current and item["birth"] and member_matches(item, current) is False:
                resolved.add(member_key(item))
        # Each scan judges anew the groups (what the last one could not attribute may have ended since) and whoever
        # shows its marker again: it was between two programs.
        outcome["unverified"] = [m for m in outcome["unverified"] if member_key(m) not in resolved
                                 and m["reason"] != UNVERIFIED_GROUP
                                 and not (m["pid"] in fresh and m["birth"] == fresh[m["pid"]]["birth"]
                                          and member_matches(m, view["members"][m["pid"]]))]
        for item in view["captured_unverified"]:
            _add_unverified(outcome, item["pid"], item, item["reason"])
            own(item, [item.get("target")])
        if hold_descended:  # nothing tells such a member from a spared root: never signalled on a guess
            view["parents"] = set()
            for pid in [pid for pid in fresh if pid in view["descended"]]:
                seen.add(member_key(fresh[pid]))
                _add_unverified(outcome, pid, fresh.pop(pid), UNVERIFIED_SPARE_UNKNOWN)
        if before_signal is not None:
            for pid in before_signal(view).intersection(fresh):
                seen.add(member_key(fresh[pid]))
                _add_unverified(outcome, pid, fresh.pop(pid), UNVERIFIED_UNPUBLISHED)
        if not fresh:
            break  # nothing in the scope, or a quiet rescan after the kill pass
        marked = view["marked"]
        # Only a still-waitable leader can replace unavailable pidfd signalling. Every member must be eligible after
        # exclusions and publication, including anyone reached by a different launch in this batch.
        groups_held = _safe_groups(retained, rows, fresh, excluded) if retained and not hold_descended else {}
        if term_first:
            termed = _signal_pass(fresh, outcome, resolved, graceful=True, gone_bucket="already_gone",
                                  marked=marked, retained=groups_held, view=view)
            alive, unverified = _await_exit(termed, time.monotonic() + max(0.0, float(grace_sec)))
            _note_unverified(outcome, unverified, termed)
            _note_ended(outcome, resolved, termed, alive, unverified)
            to_confirm = _signal_pass(alive, outcome, resolved, graceful=False, gone_bucket="ended",  # died of our TERM
                                      marked=marked, retained=groups_held, view=view)
        else:
            to_confirm = _signal_pass(fresh, outcome, resolved, graceful=False, gone_bucket="already_gone",
                                      marked=marked, retained=groups_held, view=view)
        left, unverified = _await_exit(to_confirm, time.monotonic() + _KILL_CONFIRM_SEC)
        _note_unverified(outcome, unverified, to_confirm)
        _note_ended(outcome, resolved, to_confirm, left, unverified)
        outcome["survivors"].extend(left.values())
        for pid, item in _unshown(outcome).items():
            if pid in fresh and member_key(item) == member_key(fresh[pid]):
                fresh.pop(pid)  # proves nobody, and is taken anew if a later scan names it
        seen.update(map(member_key, fresh.values()))
        witnesses.update((*member_key(item), target) for pid, item in fresh.items() if pid not in marked
                         for target in [None, *view["origins"].get(pid, ())])
        time.sleep(_RESCAN_SETTLE_SEC)
    # A process that is ending shows no environment either: whoever is gone after the last signal owes nothing.
    unshown = _unshown(outcome)
    running, unread = _await_exit(unshown, time.monotonic())  # one look, no additional wait
    for pid in unshown.keys() - running.keys() - unread.keys():
        _add_gone(outcome, resolved, "already_gone", pid, unshown[pid])
    for key in ("ended", "captured_gone"):
        outcome[key] = sorted(set(outcome[key]))
    # An identity a later scan ended or confirmed gone owes nothing: its earlier unverified
    # entry goes. Another birth on the same pid is another process: its entry stays.
    for key in ("unverified", "survivors"):
        outcome[key] = [item for item in outcome[key] if member_key(item) not in resolved]
    outcome["settled"] = not outcome["census_failed"] and not outcome["survivors"] and all(
        item["reason"] == UNVERIFIED_DENIED for item in outcome["unverified"])
    # Private retry evidence only. Never copy marker names to a task result, stop facts or the journal.
    separate_proof(outcome, UNVERIFIED_SPARE_UNKNOWN, origins, per_target)
    return outcome


def _safe_groups(retained, rows, fresh, excluded):
    """No group request reaches a spared branch, a withheld member or an unreadable exclusion."""
    if not _pl.IS_LINUX:
        return {}
    blocked = {row.pgid for row in rows.values() if row.pid not in fresh}
    for pid in excluded - rows.keys() - {0, 1}:
        group = _pl.process_group_id(pid, denied=None)
        if group is None:
            return {}
        blocked.add(group)
    return {proc.pid: proc for proc in retained if proc.pid not in blocked}


def _signal_pass(targets: Mapping[int, Any], outcome: Dict[str, Any], resolved: set, *, graceful: bool,
                 gone_bucket: str, marked: Optional[Mapping[int, set]] = None, retained: Any = None, view=None) -> dict:
    """Re-measure targets in one batch, on Linux individually under a descriptor. Only a retained group
    can replace an unavailable descriptor signal. Recheck markers or independent links on every attempt.
    Returns the members whose signal was accepted. A target found absent, a corpse or
    reborn lands in ``gone_bucket`` (``already_gone`` before any signal of ours, ``ended``
    after our TERM); an unreadable identity, a denied or a failed signal is UNVERIFIED,
    and so is a member that nothing could hold or that showed no marker."""
    identities = {} if _pl.IS_LINUX else _read_identities(targets)
    accepted = {}
    sent_groups = {}
    for pid, birth in targets.items():
        names = (marked or {}).get(pid) if _pl.IS_LINUX else None
        with _pl.HeldPid(pid) as target:
            shown = names is None or bool(names) and shows_marker(pid, names)
            identity = (_read_identities([pid]) if _pl.IS_LINUX else identities).get(pid) or _Identity(IDENTITY_UNREADABLE)
            member = _member(pid, birth)
            if view and pid in view.get("linked", {}) and "linux_birth" not in member:
                birth = member = {**member, "linux_birth": view["linked"][pid]}
            same = identity.state == IDENTITY_ALIVE and member_matches(member, identity)
            if same is None:
                _add_unverified(outcome, pid, birth, UNVERIFIED_IDENTITY)
                continue
            if same and not shown and names and view:
                shown = confirms_scope_link(pid, identity, view, _read_identities)
            if same and shown and member.get("linux_birth") == "" and (
                    not view or not confirms_scope_link(pid, identity, view, _read_identities)):
                _add_unverified(outcome, pid, birth, UNVERIFIED_IDENTITY)
                continue
            result = _pl.deliver_signal(target, graceful=graceful) if same and shown else _pl.SIGNAL_ABSENT
            if (_pl.IS_LINUX and result in (_pl.SIGNAL_FAILED, _pl.SIGNAL_DENIED)
                    and isinstance(target, _pl.HeldPid)
                    and (target.held is None and result == _pl.SIGNAL_FAILED or target.send_unavailable())):
                result = _pl.SIGNAL_FAILED  # system-wide refusal stays retryable even without a retained group
                group = identity.pgid
                if retained and group in retained:
                    if group not in sent_groups:
                        sent_groups[group] = _pl.retained_child_group(retained[group], term=graceful, kill=not graceful)
                    if sent_groups[group]:
                        result = _pl.SIGNAL_SENT
        if identity.state == IDENTITY_UNREADABLE:
            _add_unverified(outcome, pid, birth, UNVERIFIED_IDENTITY)
        elif same and not shown:
            _add_unverified(outcome, pid, birth, UNVERIFIED_MARKER)
        elif result == _pl.SIGNAL_SENT:
            accepted[pid] = birth
        elif result == _pl.SIGNAL_ABSENT:  # absent, a corpse, or another process now
            _add_gone(outcome, resolved, gone_bucket, pid, birth)
        else:
            _add_unverified(outcome, pid, birth, UNVERIFIED_DENIED if result == _pl.SIGNAL_DENIED else UNVERIFIED_FAILED)
    return accepted


def _add_gone(outcome: Dict[str, Any], resolved: set, bucket: str, pid: int, birth: Any) -> None:
    """Only the public buckets collapse successive births to one number."""
    resolved.add(member_key(_member(pid, birth)))
    if pid not in outcome[bucket]:
        outcome[bucket].append(int(pid))


def _note_ended(outcome: Dict[str, Any], resolved: set, signalled: Mapping[int, Any], alive: Mapping[int, Any],
                unverified: Mapping[int, str]) -> None:
    for pid, birth in signalled.items():
        if pid not in alive and pid not in unverified:
            _add_gone(outcome, resolved, "ended", pid, birth)


def _add_unverified(outcome: Dict[str, Any], pid: int, birth: Any, reason: str) -> None:
    member = _member(pid, birth)
    key = member_key(member)
    for item in outcome["unverified"]:
        if member_key(item) == key:
            item.update(merge_members([item], [member])[0])
            return
    outcome["unverified"].append({**merge_members((), [member])[0], "reason": reason})


def _unshown(outcome: Mapping[str, Any]) -> dict:
    return {item["pid"]: item for item in outcome["unverified"] if item["reason"] == UNVERIFIED_MARKER}


def _note_unverified(outcome: Dict[str, Any], unverified: Mapping[int, str], signalled: Mapping[int, Any]) -> None:
    for pid, reason in unverified.items():
        _add_unverified(outcome, pid, signalled.get(pid, ""), reason)


# --------------------------------------------------------------------------- one owned process

_CLEANUP_FACT_KEYS = ("coverage", "reach", "exit_confirmed", "ended", "already_gone", "survivors", "unverified",
                      "census_failed", "custody")
ORPHANS_UNKNOWN_RESIDUAL = ("its leader had exited before this stop: a process that left its group and parent chain "
                            "showing no launch marker (none was recorded, or its binary hides its environment) "
                            "cannot be ruled out")


def end_owned_processes(targets: Iterable[Mapping[str, Any]], *, spared: Optional[Iterable[int]] = (),
                        graceful: bool = True) -> Dict[Any, Dict[str, Any]]:
    """End several owned processes and everything each started, in ONE pass, by measured identity.

    The stop of recorded processes (services, executor records), never of a task or an
    installation: a target is ``{key, pid, birth, floor, markers, known, custody}``, and only its
    own launch ``markers`` are read, so what another launch of the same task carries is never
    reached. Each scan reads one census for all targets and waits once: its members come from
    ``scope_members``, the target's own group under rule 2 (``birth`` vouches for a live
    leader; without it the ISO ``floor`` bounds a leaderless group's members), the process and
    ``known`` identities by pid AND birth (a ``held`` one: ``scope_members``), its markers (on
    macOS read only below launchd's children born since the earliest start: whatever left a
    chain was reparented to one, whichever ancestor hides its environment; every environment
    while ``spared`` is unknown) and every process whose parent chain reaches a member,
    whatever group it moved to. What is left is attributed to the targets whose membership
    holds it (an unattributable leftover to every target). With nothing to judge a target is
    unverified, never signalled, and a pid naming the caller, its parent or its group (a stale
    record's reused pid) is never a target, group or member. ``spared`` daemon roots, and
    held identities below them, are never members; ``None`` (unreadable) holds every member
    only a parent chain reached. ``graceful``: TERM, ``TASK_END_GRACE_SEC``, then KILL;
    otherwise KILL at once, one rescan, its table read bounded inside a running shutdown's
    grace (``_grace_share``). ``exit_confirmed``
    (everything still traceable to the target ended) is stricter than ``settled``: a denied signal
    is final for a scope record, never proof that this work ended. A target's ``custody``, ``(drive
    root, row)`` of its launch, makes this pass the launch's one publication: what could outlive its
    signals is durable before any of them (``_write_ahead``), and its ``exit_confirmed`` holds
    only once what the pass judged was reconciled (``process_custody.settle_launch``). Windows:
    ``unsupported``, its native paths stay the truth."""
    from ouroboros.process_custody import custody_lock_budget, settle_launch

    blind, prepared, terms = _owned_reach(targets, spared)
    judged = {key: _owned_outcome({"coverage": COVERAGE_POSIX, "census_failed": False, "scans": 0,
                                   "unverified": [{"pid": pid, "birth": "", "reason": UNVERIFIED_IDENTITY}]}, reach)
              for key, (pid, reach) in blind.items()}
    if not prepared:
        return judged
    pending = {item["key"]: {"survivors": [], "unverified": [], "known": []} for item in prepared}
    outcome = end_scope(**terms, per_target=pending, grace_sec=TASK_END_GRACE_SEC if graceful else 0.0, term_first=graceful,
                        rescans=2 if graceful else 1, hold_descended=spared is None,
                        census_timeout=None if graceful else _grace_share(),
                        before_signal=_write_ahead(prepared, spared is None, custody_lock_budget()),
                        retained=[item["proc"] for item in prepared if item.get("proc")])
    lock_wait = custody_lock_budget()  # settling waits for itself: a slow table read has spent the wait above
    origins, every = outcome.get("origins") or {}, [item["key"] for item in prepared]
    leaders = _unmeasured_leaders(prepared, spared)

    def mine(key: Any, pid: Any) -> bool:
        return key in (origins.get(int(pid)) or every)

    for item in prepared:
        key = item["key"]
        part = {
            "coverage": outcome["coverage"], "census_failed": outcome["census_failed"], "scans": outcome["scans"],
            **{bucket: [pid for pid in outcome[bucket] if mine(key, pid)]
               for bucket in ("ended", "already_gone", "captured_gone")},
            "survivors": pending[key]["survivors"], "unverified": pending[key]["unverified"],
            "groups_reused": [pid for pid in outcome["groups_reused"] if pid == item["pid"]],
            "groups_gone": [pid for pid in outcome["groups_gone"] if pid == item["pid"]]}
        named = {entry["pid"] for entry in part["survivors"] + part["unverified"]}
        if item["pid"] in leaders and item["pid"] not in named:
            part["unverified"].append({"pid": item["pid"], "birth": "", "reason": UNVERIFIED_IDENTITY})
        judged[key] = _owned_outcome(part, item["reach"], pending[key]["known"])
        if item["custody"]:
            settle_launch(item["custody"], judged[key], item["judged"], lock_wait)
    return judged


def _write_ahead(prepared: List[Dict[str, Any]], held: bool, lock_wait: Any) -> Any:
    """``end_scope``'s ``before_signal``: what could outlive THIS pass's signals is durable in its launch's custody
    before any of them, so no stop loses what it knows. That is every member only a parent chain reached, as this pass
    would owe it (``held`` while the daemon roots are unknown), every member of the leader's group showing no marker
    (the number stops proving it once that leader ends), and every identity the pass was handed: being judged is
    not being persisted, since a retained input may come from a stop whose every write failed. Only a successful write
    counts (nothing is appended for what the ledger already names), and only for this launch; its leader needs none,
    as its row names it, and neither does what the table shows dead. What no custody can name yet (a launch still
    registering, every write failed) holds its whole launch back: nothing of it is signalled, so the chain stays for
    the retry. This orders one stop's write against that stop's own signal only: a stop that never observed a member
    (started after its last table read) can confirm what it saw before another stop's write lands; custody names the
    member from that write on. What was newly written counts as judged by this pass (``settle_launch``)."""
    from ouroboros.process_custody import write_ahead

    every = [item["key"] for item in prepared]

    def publish(view: Mapping[str, Any]) -> set:
        withheld: set = set()
        dead = {member_key(entry) for entry in view["captured_gone"]} | {
            member_key(member_record(view, pid)) for pid, row in view["members"].items() if row.state != IDENTITY_ALIVE}
        reached: Dict[Any, List[Tuple[int, _Row]]] = {key: [] for key in every}
        for pid, row in sorted(view["members"].items()):
            for key in view["origins"].get(pid) or every:
                reached[key].append((pid, row))
        for item in prepared:
            marks, mine = set(item["markers"]), reached[item["key"]]
            chain = [member_record(view, pid, held=held and pid in view["descended"])
                     for pid, row in mine if pid in view["descended"]
                     or row.pgid == item["pid"] and not (row.markers and marks & row.markers)]
            spoken = dead | item["durable"] | {member_key(item)}
            leader = view["members"].get(item["pid"])
            if leader and member_matches(item, leader):
                spoken.add(member_key(member_record(view, leader.pid)))
            unwritten = [m for m in merge_members(item["known"], chain) if member_key(m) not in spoken]
            if not unwritten or not item["custody"]:
                continue
            if write_ahead(item["custody"], unwritten, lock_wait()):
                item["durable"].update(map(member_key, unwritten))
                judged = set(map(member_key, item["judged"]))
                item["judged"] += [entry for entry in unwritten if member_key(entry) not in judged]
            else:
                withheld.update(pid for pid, _row in mine)
        return withheld

    return publish


def gone_identities(items: Iterable[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    """Those of ``items`` whose exact process is provably gone, by one batched read: absent, a corpse or another birth.
    An unreadable identity is not gone."""
    items = list(items)
    answers = _read_identities({int(item["pid"]) for item in items})

    def gone(item: Mapping[str, Any]) -> bool:
        answer = answers.get(int(item["pid"])) or _Identity(IDENTITY_UNREADABLE)
        return answer.state != IDENTITY_UNREADABLE and not (
            answer.state == IDENTITY_ALIVE and member_matches(item, answer) is not False)

    return [item for item in items if gone(item)]


def _unmeasured_leaders(prepared: List[Dict[str, Any]], spared: Optional[Iterable[int]]) -> set:
    """The recorded leader pids, never measured, that a live (or unreadable) process still holds: one batched
    read. Each may be its leader hiding its marker, so its target is never confirmed while it lives; nothing
    measured it, so nothing signals it."""
    roots = {int(pid) for pid in spared or ()}
    asked = [item["pid"] for item in prepared if item["unmeasured"] and item["pid"] not in roots]
    return {pid for pid, identity in (_read_identities(asked) if asked else {}).items()
            if identity.state in (IDENTITY_ALIVE, IDENTITY_UNREADABLE)}


def _owned_reach(targets: Iterable[Mapping[str, Any]], spared: Optional[Iterable[int]]) -> Tuple[
        Dict[Any, Tuple[int, List[str]]], List[Dict[str, Any]], Dict[str, Any]]:
    """The one reach of ``end_owned_processes`` and ``observe_owned_processes``: targets with nothing to
    judge (``{key: (pid, reach)}``), the prepared rest and their ONE scope's membership terms."""
    own = {os.getpid(), os.getppid(), _pl.current_process_group_id()}
    blind: Dict[Any, Tuple[int, List[str]]] = {}
    prepared: List[Dict[str, Any]] = []
    for target in targets:
        key, pid = target["key"], int(target["pid"])
        birth, known = canonical_birth(target.get("birth")), list(target.get("known") or ())
        markers = [name for name in target.get("markers") or () if is_scope_name(str(name))]
        floor = target.get("floor") or ""
        mine = pid not in own
        if not mine:  # a reused pid naming this process, its parent or its group: never a target or a group
            birth, floor = "", ""
        floor_text = "" if birth else _iso_floor(floor)
        reach = [*(["group"] if birth or floor_text else []), "descendants", *(["marker"] if markers else []),
                 *(["owed"] if known else [])]
        if not (birth or floor_text or known or markers) and not _pl.IS_WINDOWS:
            blind[key] = (pid, reach)
            continue
        # what a marked launch's own row, as its store holds it, names already: nothing to write ahead
        entry = (target["custody"][1] or {}) if target.get("custody") else {}
        stored = entry.get("known_members") if markers else ()
        leader = {"pid": pid, "birth": birth, **(launch_token(target) or launch_token(entry))}
        prepared.append({"key": key, **leader, "floor": floor_text, "markers": markers,
                         "known": known, "reach": reach, "custody": target.get("custody"),
                         # the exact input this pass measures: all it can discharge, with what it writes ahead
                         "judged": [*known, *([leader] if birth else [])],
                         "durable": {member_key(item) for item in stored or () if isinstance(item, dict)},
                         "leads": bool(target.get("leads", True)), "proc": target.get("proc") if mine else None,
                         "unmeasured": mine and pid > 1 and not birth and not target.get("exited")})
    starts = [birth_epoch(item["birth"] or item["floor"]) for item in prepared]
    since = min(starts) if prepared and all(starts) else 0.0
    marker_targets = {name: item["key"] for item in prepared for name in item["markers"]}
    return blind, prepared, dict(
        groups=[{"pgid": item["pid"], "leader_pid": item["pid"], "leader_birth": item["birth"], "target": item["key"],
                 **launch_token(item), **({"floor": item["floor"]} if item["floor"] else {})} for item in prepared
                if item["birth"] or item["floor"]],
        captured=[{**entry, "target": item["key"]} for item in prepared for entry in item["judged"]],
        markers=list(marker_targets), marker_targets=marker_targets, spared=spared or (),
        exclude={1, *own, *(int(pid) for pid in spared or ())}, descendants=True,
        # Only what lies below a launchd child born since the launch needs its environment read for a marker,
        # unless the hold must tell a marker carrier from a chain-only member: then every one is read.
        env_rows=(lambda rows: _orphaned_since(rows, since - 1.0))
        if marker_targets and since and spared is not None else None)


def observe_owned_processes(targets: Iterable[Mapping[str, Any]], *,
                            spared: Optional[Iterable[int]] = ()) -> Dict[Any, str]:
    """What is left of several owned processes, read for custody readers: no signal, no wait, at most
    ONE census.

    The same targets and reach as ``end_owned_processes``. Each key answers ``live`` (a member its
    reach names is alive, never a zombie: leader by birth, group under rule 2, an owed identity, a marker carrier or
    a descendant of one), ``unknown`` (the table or an identity could not be read, nothing vouches for its group, the daemon roots
    are unknown (``spared=None``) for a member only a parent chain reached, or nothing was recorded to
    judge by) or ``settled``. A reused leader pid is another process, never this target's member.
    A leader measured alive with its recorded birth (one batched identity read) already answers
    ``live``; only the other targets need the table. A group it led and the table left empty is ``unknown`` while its
    own liveness does not say so, as for the stop (``process_custody.settle_launch``)."""
    from ouroboros import process_custody

    targets = list(targets)
    blind, prepared, _ = _owned_reach(targets, spared)
    states = {key: "unknown" for key in blind}
    if not prepared:
        return states
    if _pl.IS_WINDOWS:
        return {**states, **{item["key"]: "unknown" for item in prepared}}
    roots = {int(pid) for pid in spared or ()}  # a spared daemon root is never a member, on either path
    leaders = read_identities(item["pid"] for item in prepared if item["birth"] and item["pid"] not in roots)
    for item in prepared:
        identity = leaders.get(item["pid"])
        if (item["birth"] and identity is not None and identity.state == IDENTITY_ALIVE
                and member_matches(item, identity)):
            states[item["key"]] = "live"
    _, prepared, terms = _owned_reach([target for target in targets if target["key"] not in states], spared)
    if not prepared:
        return states
    rows = census(terms["markers"], **({"env_rows": terms["env_rows"]} if terms["env_rows"] is not None else {}))
    if rows is None:
        return {**states, **{item["key"]: "unknown" for item in prepared}}
    view = scope_members(rows, markers=terms["markers"], groups=terms["groups"], captured=terms["captured"],
                         exclude=terms["exclude"], descendants=True, marker_targets=terms["marker_targets"],
                         spared=terms["spared"])
    origins, every = view["origins"], [item["key"] for item in prepared]
    held = view["descended"] if spared is None else set()
    unmeasured = _unmeasured_leaders(prepared, spared)
    for item in prepared:
        def mine(pid: Any, key: Any = item["key"]) -> bool:
            return key in (origins.get(int(pid)) or every)

        def owed(entry: Mapping[str, Any], key: Any = item["key"]) -> bool:
            """An unverified identity is owed by the launch it was recorded for, never by another launch of the
            same census (issue #5823). With no target recorded it cannot be attributed, so it stays owed to all."""
            target = entry.get("target")
            return target == key if target is not None else key in every

        # A zombie runs nothing: its parent (a worker still holding the Popen) has not reaped it yet. The stop already
        # counts it ended (``owned_shutdown._exit_proven``); a reader calling it live would keep an ended launch open.
        live = any(mine(pid) for pid, row in view["members"].items()
                   if pid not in held and row.state != IDENTITY_ZOMBIE)
        unsure = any(mine(pid) for pid in held if pid in view["members"]) or any(
            owed(entry) for entry in view["captured_unverified"]) or item["pid"] in unmeasured
        if item["leads"] and not (live or unsure or item["pid"] in view["groups_reused"]) and (
                item["birth"] or item["unmeasured"]):
            unsure = process_custody.process_group_has_live_members(item["pid"])
        states[item["key"]] = "live" if live else "unknown" if unsure else "settled"
    return states


def _orphaned_since(rows: Mapping[int, _Row], floor: float) -> List[int]:
    """Every pid below (or being) a launchd child born at or after ``floor``. macOS has no
    subreaper: a process whose parent chain broke was reparented to launchd, so whatever still
    carries a launch's marker lies in such an orphan's subtree, whichever ancestor hides its
    environment."""
    top: Dict[int, int] = {}
    for pid in rows:
        path, current = [], pid
        while current not in top:
            parent = rows[current].ppid
            if parent <= 1 or parent not in rows or len(path) > len(rows):
                top[current] = current  # launchd's child, or the highest ancestor the table shows
                break
            path.append(current)
            current = parent
        top.update(dict.fromkeys(path, top[current]))
    return [pid for pid, head in top.items() if rows[head].epoch >= floor]


def _read_identities(pids: Iterable[int]) -> Dict[int, _Identity]:
    """``read_identities`` bounded by a running shutdown's grace share (``_grace_share``); its own bound otherwise."""
    share = _grace_share()
    return read_identities(pids) if share is None else read_identities(pids, timeout=share)


def _grace_share() -> Optional[float]:
    """Half of what is left of a running shutdown's one grace (``owned_shutdown``), for each table
    and identity read a stop makes inside it: reads that never answer still leave the native kill
    and its confirmation inside that grace. ``None`` outside a shutdown: each read's own bound."""
    from ouroboros.owned_shutdown import stop_deadline

    deadline = stop_deadline()
    return None if deadline is None else max(0.2, (deadline - time.monotonic()) / 2)


def _owned_outcome(part: Dict[str, Any], reach: List[str], proof=None) -> Dict[str, Any]:
    for bucket in ("ended", "already_gone", "captured_gone", "survivors", "unverified", "groups_reused",
                   "groups_gone"):
        part.setdefault(bucket, [])
    part["reach"] = reach
    part["exit_confirmed"] = (part["coverage"] == COVERAGE_POSIX and not part["census_failed"]
                              and not part["survivors"] and not part["unverified"])
    part["known_members"] = _known_members(part, proof)
    return part


def process_cleanup_facts(outcome: Mapping[str, Any]) -> Dict[str, Any]:
    """The bounded typed facts of one owned stop a result carries: pids and births, never environment."""
    return {key: outcome.get(key) for key in _CLEANUP_FACT_KEYS if key != "custody" or outcome.get(key)}


def end_held_processes(held: Iterable[Mapping[str, Any]], *, others: Iterable[Mapping[str, Any]] = (),
                       others_spared: Optional[Iterable[int]] = (), graceful: bool = True,
                       unread_kill: bool = True) -> Dict[Any, Dict[str, Any]]:
    """End children this process still holds (``Popen``) and everything each started, in one pass.

    ``held``: ``{key, proc, birth, started_at, markers, known, drive_root, custody}``; ``others``: recorded-only
    targets of ``end_owned_processes`` joining the same pass (their keys answer with its outcome;
    ``others_spared`` adds their daemon roots, ``None`` when unreadable). POSIX:
    ``end_owned_processes`` over each leader the Popen identifies (``birth``, else read now:
    an unreaped pid, a ``contained_popen`` corpse too, cannot be reused), sparing the installation's daemon roots.
    A failed table or an unmeasurable live leader stays unconfirmed: an immediate (shutdown) stop then still
    sends the held child's own group the native kill, once what the pass owes is durable (that kill
    breaks a chain like any signal), a graceful one signals nothing so a retry can find the whole tree,
    and so does an immediate one whose caller tries again (``unread_kill`` off). A leader gone before the stop
    leaves its chain broken: an orphan with no readable marker is beyond any retry, so the stop confirms what it
    still reaches and ``residual`` names that gap. Windows: the held tree's own end, noted on its row before
    anybody is asked (``held_launches.end_windows_child``) and confirmed once that tree ended whole.
    Returns ``{key: {"facts", "birth", "known"}}``: the facts a stop result carries, the leader's birth and the
    identities the next attempt must check."""
    from ouroboros.process_custody import custody_lock_budget, spared_daemon_roots

    held, others = list(held), list(others)
    answers: Dict[Any, Dict[str, Any]] = {}
    if _pl.IS_WINDOWS:
        from ouroboros.held_launches import end_windows_child

        if others:
            answers.update(end_owned_processes(others, spared=others_spared, graceful=graceful))
        budget = custody_lock_budget()
        for item in held:
            proc = item["proc"]  # an exited one's children too: only its handle leads there
            whole = end_windows_child(item.get("drive_root"), proc, force=not graceful, lock_wait=budget)
            with contextlib.suppress(Exception):
                proc.wait(timeout=5)
            answers[item["key"]] = {"birth": item.get("birth") or "", "known": [], "facts": {
                "coverage": COVERAGE_UNSUPPORTED, "reach": ["native tree"], "exit_confirmed": whole and proc.poll() is not None,
                "residual": "the native tree kill ended it; a descendant that left that tree is not verified"}}
        return answers
    targets, gone, roots_of = [], {}, {}
    spared = None if others_spared is None else set(others_spared)
    unread = {item["proc"].pid for item in held if not item.get("birth") and (
        item["proc"].returncode is None or getattr(item["proc"], "_ouroboros_group_held", False))}
    births = _read_identities(unread) if unread else {}
    for item in held:
        proc, birth = item["proc"], item.get("birth") or ""
        if not birth and births.get(proc.pid) is not None:
            identity = births[proc.pid]
            birth = identity.birth if identity.state in (IDENTITY_ALIVE, IDENTITY_ZOMBIE) else ""
        gone[item["key"]] = proc.poll() is not None
        started = float(item.get("started_at") or 0.0)
        token = (launch_token({"kernel_birth": getattr(proc, "_ouroboros_group_birth", "")}) or launch_token(item)
                 or launch_token(getattr(proc, "_ouroboros_custody", None) or {})
                 or (launch_token(item["custody"][1] or {}) if item.get("custody") else {}))
        if not token and proc.pid in births and births[proc.pid].linux_birth:
            token = {"linux_birth": births[proc.pid].linux_birth}
        targets.append({"key": item["key"], "pid": proc.pid, "birth": birth, **token, "markers": item.get("markers") or (),
                        "proc": proc if getattr(proc, "_ouroboros_group_held", False) else None,
                        "known": item.get("known") or (), "exited": gone[item["key"]], "custody": item.get("custody"),
                        "floor": _dt.datetime.fromtimestamp(started, _dt.timezone.utc).isoformat() if started else ""})
        drive = str(item.get("drive_root") or "")
        if drive not in roots_of:  # one ledger read per installation, not per service
            roots_of[drive] = spared_daemon_roots(item.get("drive_root"))
        spared = None if roots_of[drive] is None or spared is None else spared | roots_of[drive]
    outcomes = end_owned_processes([*targets, *others], spared=spared, graceful=graceful)
    answers.update({target["key"]: outcomes[target["key"]] for target in others})
    lock_wait = custody_lock_budget()
    for item, target in zip(held, targets):
        key, proc, outcome = item["key"], item["proc"], outcomes[item["key"]]
        measured = bool(target["birth"]) or gone[key]
        if unread_kill and not graceful and (outcome["census_failed"] or not measured) and _owed_is_durable(
                target, outcome, lock_wait):
            # Shutdown/update keep their old native group kill when nothing could be measured; a stop that
            # can be retried signals nothing, so a later readable table still finds the whole tree.
            _pl.request_process_tree_kill(proc)  # refused once the held child exited
        if not measured:  # alive but unmeasured: nothing above could judge it
            _add_unverified(outcome, proc.pid, "", UNVERIFIED_IDENTITY)
            outcome["exit_confirmed"] = False
        facts = process_cleanup_facts(outcome)
        if gone[key]:
            facts["residual"] = ORPHANS_UNKNOWN_RESIDUAL  # disclosed: no later stop could trace further either
        answers[key] = {"facts": facts, "birth": target["birth"], "known": outcome["known_members"]}
        if facts["exit_confirmed"] and outcome.get("row"):
            # Beside a record step of the same launch, each retires the row it left: whichever publishes last, it goes.
            from ouroboros.owned_shutdown import forget_ledgered_rows

            with contextlib.suppress(Exception):  # a record left behind only costs the next stop a look
                forget_ledgered_rows(item["drive_root"], [outcome["row"]], timeout_sec=lock_wait())
    for item in held:  # a confirmed leader is a corpse to reap; any other is polled, never waited for
        with contextlib.suppress(Exception):
            item["proc"].wait(timeout=5) if (ended := answers[item["key"]]["facts"]["exit_confirmed"]) else item["proc"].poll()
            if ended and getattr(item["proc"], "_ouroboros_group_held", False):
                _pl.retained_child_group(item["proc"], release=True, measured=True, wait=1.0)
    return answers


def _owed_is_durable(target: Mapping[str, Any], outcome: Mapping[str, Any], lock_wait: Any) -> bool:
    """May a native kill break this launch's chain: its pass reconciled, or what else it owes is written now."""
    from ouroboros.process_custody import write_ahead

    owed = [item for item in outcome["known_members"] if member_key(item) != member_key(target)]
    return not target.get("custody") or not owed or bool(outcome.get("row")) or write_ahead(target["custody"], owed, lock_wait())


def held_item(record: Any, proc: Any) -> Dict[str, Any]:
    """One service record's ``end_held_processes`` item: a copy of what it still owes, its launch's identity and the
    custody of that launch, found by its marker even while its registration has not returned its row yet."""
    marker = record.scope_marker
    return {"key": record.service_id, "proc": proc, "birth": record.leader_birth, "started_at": record.started_at,
            "markers": [marker] if marker else [], "known": list(record.known_members), "drive_root": record.drive_root,
            "custody": (record.drive_root, getattr(proc, "_ouroboros_custody", None)
                        or {"pid": proc.pid, "scope_marker": marker}) if record.drive_root and marker else None}


# --------------------------------------------------------------------------- task scopes

def task_scopes_dir(drive_root: Any) -> pathlib.Path:
    return _state_dir(drive_root) / TASK_SCOPES_DIR


def task_scope_path(drive_root: Any, task_id: str) -> pathlib.Path:
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in str(task_id or ""))
    return task_scopes_dir(drive_root) / f"{safe}.json"


def task_scope_record(drive_root: Any, task_id: str) -> Optional[Dict[str, Any]]:
    return read_json_dict(task_scope_path(drive_root, task_id))


def task_scope_records(drive_root: Any) -> List[Dict[str, Any]]:
    folder = task_scopes_dir(drive_root)
    try:
        paths = sorted(folder.iterdir())
    except OSError:
        return []
    records = []
    for path in paths:
        if path.suffix != ".json":
            continue
        record = read_json_dict(path)
        if record and record.get("task_id") and record.get("marker"):
            records.append(record)
    return records


def _fresh_record(task_id: str, groups: Optional[List[Dict[str, Any]]] = None, previous_markers: Iterable[str] = (),
                  known_members: Iterable[Mapping[str, Any]] = ()) -> Dict[str, Any]:
    return {"task_id": str(task_id), "marker": mint_marker(TASK_SCOPE_PREFIX),
            "minted_at": utc_now_iso(), "minted_epoch": time.time(), "groups": list(groups or []),
            "previous_markers": [name for name in previous_markers if is_scope_name(name)],
            "known_members": [dict(item) for item in known_members]}


def _rotated(task_id: str, current: Dict[str, Any]) -> Dict[str, Any]:
    """A fresh record for a NEW launch of a task whose cleanup already started: the new
    children get a fresh id so the running cleanup cannot reach them, while the groups,
    the markers AND the known members the old record still owed are carried (rule 2, the
    census and the identity reader judge each at the next settlement)."""
    previous = [str(current.get("marker") or ""), *(current.get("previous_markers") or [])]
    return _fresh_record(task_id, current.get("groups") or [], previous, _saved_members(current))


def _record_markers(record: Mapping[str, Any]) -> List[str]:
    return [name for name in [str(record.get("marker") or ""), *(record.get("previous_markers") or [])]
            if is_scope_name(name)]


def _retire_record(path: pathlib.Path, marker: str) -> bool:
    """Remove the record only while it still names ``marker`` (a rotation in between keeps
    the successor's record), under the record's own writer lock."""
    removed = []

    def tombstone(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if str((current or {}).get("marker") or "") != marker:
            return None
        return {**current, "cleanup": {"state": "done"}}

    def unlink(_written: Dict[str, Any]) -> None:
        path.unlink(missing_ok=True)
        removed.append(True)

    try:
        update_json_locked(path, tombstone, after_write=unlink)
    except (OSError, TimeoutError, ValueError):
        return False
    return bool(removed)


def task_scope_marker(drive_root: Any, task_id: str) -> str:
    """The task's marker, minted and written durably BEFORE the first launch under it.

    A record whose cleanup already started is rotated: the successor's children get a
    fresh id so a late cleanup of the ended attempt cannot reach them. A damaged one starts
    anew: it names nobody any more, and refusing here would refuse every command of the task."""
    path = task_scope_path(drive_root, task_id)
    path.parent.mkdir(parents=True, exist_ok=True)

    def ensure(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not current or not is_scope_name(str(current.get("marker") or "")):
            return _fresh_record(task_id)
        return _rotated(task_id, current) if (current.get("cleanup") or {}).get("state") else None

    return str(update_json_locked(path, ensure, strict_existing_dict=False).get("marker") or "")


def task_scope_env(drive_root: Any, task_id: str) -> Dict[str, str]:
    """The per-launch entry a task's child receives (never put into ``os.environ``)."""
    if not drive_root or not task_id:
        return {}
    return {task_scope_marker(drive_root, task_id): SCOPE_VALUE}


def task_launch_target(binding: Optional[Mapping[str, Any]] = None, *, drive_root: Any = None,
                       task_id: str = "") -> Optional[tuple]:
    """``(drive_root, task_id)`` the launch belongs to, from the context-bound invocation
    binding (``tool_custody.invocation_binding()``) or the caller's own context; ``None``
    for an unbound/non-task launch. An active invocation is authoritative, including empty
    coordinates; fallback coordinates must come from ``owner_pause._member_coordinates``,
    never a display label. Every real task id, including ``manual``, owns its scope."""
    root, task = ((binding.get("drive_root"), binding.get("task_id")) if binding
                  else (drive_root, task_id))
    if not root or not task:
        return None
    return pathlib.Path(root), str(task)


def scoped_child_env(env: Mapping[str, str], target: Optional[tuple]) -> Dict[str, str]:
    """The child's final environment: a task launch adds its task marker; a launch handed to
    a longer-lived custodian (``target=None``: a keep/session service) sheds every task and
    engine-run marker and keeps the installation marker. Never mutates ``env``."""
    if target is None:
        return shed_scopes(env)
    try:
        return {**env, **task_scope_env(*target)}
    except (OSError, TimeoutError) as exc:
        # This environment is prepared before Popen. A durable marker may exist;
        # the fact is no child launch, not rollback or a side-effect-free tool call.
        exc.process_not_started = True
        raise


def record_task_group(drive_root: Any, task_id: str, pid: int) -> Optional[Dict[str, Any]]:
    """Record the group a just-spawned task child leads, with its measured birth.

    Groups without a live member are pruned on every append (``killpg(G, 0)`` is one
    syscall), so a task that runs thousands of commands keeps a small record."""
    if _pl.IS_WINDOWS or not drive_root or not task_id or int(pid) <= 0:
        return None
    entry = {"leader_pid": int(pid)}
    pgid, birth = leader_facts(int(pid), record=entry)
    if pgid <= 1:
        return None
    entry.update(pgid=pgid, leader_birth=birth, recorded_at=utc_now_iso())
    path = task_scope_path(drive_root, task_id)
    path.parent.mkdir(parents=True, exist_ok=True)

    def append(current: Dict[str, Any]) -> Dict[str, Any]:
        if not current or not is_scope_name(str(current.get("marker") or "")):
            record = _fresh_record(task_id)
        elif (current.get("cleanup") or {}).get("state"):
            record = _rotated(task_id, current)
        else:
            record = dict(current)
        kept = [group for group in record.get("groups") or []
                if int(group.get("pgid") or 0) != pgid and _pl.process_group_is_alive(int(group.get("pgid") or 0))]
        record["groups"] = [*kept, entry]
        return record

    try:
        update_json_locked(path, append, strict_existing_dict=False)
    except (OSError, TimeoutError, ValueError):
        log.warning("task scope group for %s could not be recorded; task-end cleanup relies on the marker",
                    task_id, exc_info=True)
        return None
    return entry


def task_scope_terminal_evidence(row: Any) -> bool:
    """Positive durable terminal evidence: a truly terminal status that is not a
    reopenable presence placeholder. Running, interrupted, paused, held, handed off,
    unreadable and placeholder rows are NOT terminal."""
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, is_reconciled_presence_placeholder

    if not isinstance(row, dict) or str(row.get("status") or "") not in _TRULY_TERMINAL_STATUSES:
        return False
    return not is_reconciled_presence_placeholder(row)


_CLEANUP_THREADS: List[threading.Thread] = []
_CLEANUP_LOCK = threading.Lock()


def note_task_terminal_transition(drive_root: Any, task_id: str) -> Optional[threading.Thread]:
    """Called by the result writer right after an ACCEPTED transition into a truly
    terminal status landed: the obligation is durable already (the scope record plus
    the terminal row), so it is executed outside the store transaction on a thread.
    Nothing happens for a task that launched nothing (no record)."""
    try:
        if not task_scope_path(drive_root, task_id).exists():
            return None
    except OSError:
        return None
    thread = threading.Thread(target=settle_task_scope, args=(drive_root, task_id),
                              kwargs={"reason": "terminal_transition"}, name=f"task-scope-cleanup-{task_id}",
                              daemon=True)
    with _CLEANUP_LOCK:
        _CLEANUP_THREADS[:] = [item for item in _CLEANUP_THREADS if item.is_alive()]
        _CLEANUP_THREADS.append(thread)
    thread.start()
    return thread


def wait_for_cleanups(timeout_sec: float = 10.0) -> None:
    """Join the cleanup threads this process started (``note_task_terminal_transition``), for a
    test that observes a cleanup's outcome; no production caller waits on them."""
    deadline = time.monotonic() + timeout_sec
    with _CLEANUP_LOCK:
        threads = list(_CLEANUP_THREADS)
    for thread in threads:
        thread.join(timeout=max(0.0, deadline - time.monotonic()))


_OUTCOME_DIGEST_KEYS = ("coverage", "ended", "already_gone", "survivors", "unverified", "groups_reused",
                        "groups_gone", "captured_gone", "census_failed", "settled")


def outcome_digest(outcome: Mapping[str, Any]) -> str:
    """A digest of the facts that matter (never the clock), so a repeated unchanged
    outcome is recorded once instead of on every sweep."""
    body = json.dumps({key: outcome.get(key) for key in _OUTCOME_DIGEST_KEYS}, sort_keys=True, default=str)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _record_task_scope_outcome(drive_root: Any, task_id: str, facts: Mapping[str, Any]) -> bool:
    """Attach the outcome to the task's result row WITHOUT writing a status: the row's
    lifecycle stays whatever the terminal writer made it (C7: this is no status writer)."""
    from ouroboros.task_results import require_writable_task_result_schema, stamp_task_result_schema
    from ouroboros.task_store import patch_document

    def attach(existing: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not existing:
            return None
        require_writable_task_result_schema(existing)
        return stamp_task_result_schema({**existing, "process_scope": dict(facts), "updated_at": utc_now_iso()})

    try:
        stored = patch_document(drive_root, str(task_id), attach)
    except Exception:
        log.warning("task scope outcome for %s could not be recorded on its result", task_id, exc_info=True)
        return False
    return isinstance(stored, dict) and stored.get("process_scope") == dict(facts)


def _unsettled_reason(outcome: Mapping[str, Any]) -> str:
    if outcome.get("census_failed"):
        return "census_failed"
    if outcome.get("survivors"):
        return "survivors"
    if any(item.get("reason") != UNVERIFIED_DENIED for item in outcome.get("unverified") or []):
        return "unverified"
    return ""


def _known_members(outcome: Mapping[str, Any], proof=None) -> List[Dict[str, Any]]:
    proof = proof or outcome.get("_retry_proof") or ()
    left = [m for m in [*outcome.get("survivors", ()), *outcome.get("unverified", ())] if m.get("birth")]
    if proof:
        names = {(m["pid"], m["birth"]) for m in left}
        return [m for m in proof if (m["pid"], m["birth"]) in names]
    return [{"pid": m["pid"], "birth": m["birth"],
             **({"held": True} if m.get("reason") == UNVERIFIED_SPARE_UNKNOWN else {})} for m in left]


def _saved_members(record: Optional[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    return [{"pid": int(item["pid"]), "birth": str(item["birth"]),
             **({"linux_birth": item["linux_birth"]} if "linux_birth" in item else {}),
             **({"markers": item["markers"]} if "markers" in item else {})}
            for item in (record or {}).get("known_members") or []
            if isinstance(item, dict) and str(item.get("pid") or "").isdigit() and item.get("birth")]


def settle_task_scope(drive_root: Any, task_id: str, *, reason: str = "sweep") -> Optional[Dict[str, Any]]:
    """Execute one task's cleanup obligation on positive terminal evidence only.

    Reads the record and the durable result; a task that is not truly terminal (or whose
    row is a reopenable placeholder, or unreadable) is left alone. The locked claim holds
    only while the record still names the marker read first: a record retired or rotated
    in between is neither recreated nor claimed, and nothing runs. The outcome is attached
    to the result (``process_scope``, no status write) when it changed since the last
    attempt; the record is retired only when this task's requested discovery is readable,
    no survivor or unverified member remains except denied signals, and the outcome was recorded — otherwise it stays,
    with its marker, its group evidence and the known members (pid, birth) the next sweep
    must check, for that sweep. An unsupported platform is a final disclosure.
    """
    path = task_scope_path(drive_root, task_id)
    record = read_json_dict(path)
    if not record:
        return None
    try:
        from ouroboros.task_results import load_task_result

        row = load_task_result(drive_root, str(task_id))
    except Exception:
        return None
    if not task_scope_terminal_evidence(row):
        return None
    started_at = time.time()
    marker = str(record.get("marker") or "")

    def claim(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not current or str(current.get("marker") or "") != marker:
            return None  # retired or rotated since the read: no record to recreate, no successor's to claim
        cleanup = current.get("cleanup") or {}
        if cleanup.get("state") == "running" and started_at - float(cleanup.get("started_epoch") or 0) < _CLEANUP_RUNNING_STALE_SEC:
            return None  # another custodian is on it right now
        return {**current, "cleanup": {**cleanup, "state": "running", "started_epoch": started_at, "reason": reason}}

    try:
        claimed = update_json_locked(path, claim)
    except (OSError, TimeoutError, ValueError):
        return None
    if (claimed.get("cleanup") or {}).get("started_epoch") != started_at:
        return None
    previous_cleanup = dict(claimed.get("cleanup") or {})
    from ouroboros.process_census import try_keep_task_scope
    if (kept_facts := try_keep_task_scope(path, drive_root, task_id, row, claimed, reason, previous_cleanup, _record_task_scope_outcome)) is not None:
        return kept_facts
    outcome = end_scope(markers=_record_markers(claimed), groups=claimed.get("groups") or [],
                        captured=_saved_members(claimed), scope_start_epoch=float(claimed.get("minted_epoch") or 0.0),
                        exclude={os.getpid(), 1})
    known = _known_members(outcome, outcome.pop("_retry_proof", None))
    facts = {**outcome, "marker_role": "task", "reason": reason, "settled_at": utc_now_iso()}
    digest = outcome_digest(outcome)
    recorded = digest == str(previous_cleanup.get("last_digest") or "")  # unchanged: recorded already
    if not recorded:
        recorded = _record_task_scope_outcome(drive_root, task_id, facts)
    final = outcome["coverage"] == COVERAGE_UNSUPPORTED  # no census here: disclosed once, never retried
    if recorded and (outcome["settled"] or final):
        _retire_record(path, str(claimed.get("marker") or ""))
        return facts
    pending = {"state": "pending", "reason": _unsettled_reason(outcome) or "outcome_unrecorded",
               "attempts": int(previous_cleanup.get("attempts") or 0) + 1, "attempted_at": utc_now_iso(),
               **({"last_digest": digest} if recorded else {})}
    try:
        update_json_locked(path, lambda current: {**current, "cleanup": pending, "known_members": known}
                           if str((current or {}).get("marker") or "") == str(claimed.get("marker") or "") else None)
    except (OSError, TimeoutError, ValueError):
        pass
    return facts


def settle_task_scopes(drive_root: Any, live_task_ids: Any = None) -> List[Dict[str, Any]]:
    """The startup/periodic sweep's pass over every outstanding obligation: a record whose
    task has positive durable terminal evidence is settled; a live, unknown, retained or
    paused owner keeps its processes. ``live_task_ids`` is a set or a zero-arg callable."""
    records = task_scope_records(drive_root)
    if not records:
        return []
    live = live_task_ids() if callable(live_task_ids) else live_task_ids
    settled = []
    for record in records:
        task_id = str(record["task_id"])
        if (record.get("cleanup") or {}).get("state") == "kept":
            prune_kept_task_scope(task_scope_path(drive_root, task_id), record)
            continue
        if live is not None and task_id in live:
            continue
        try:
            facts = settle_task_scope(drive_root, task_id, reason="sweep")
        except Exception:
            log.debug("task scope sweep failed for %s", task_id, exc_info=True)
            continue
        if facts is not None:
            settled.append({"task_id": task_id, **facts})
    return settled


# --------------------------------------------------------------------------- Panic

def panic_sweep_pending_path(data_dir: Any) -> pathlib.Path:
    return _state_dir(data_dir) / PANIC_SWEEP_PENDING_FILE


def _installation_census(data_dir: Any, *, exclude: Iterable[int], rescans: int, bindings: LinuxBindings,
                         known: Iterable[Mapping[str, Any]] = ()) -> Dict[str, Any]:
    marker = installation_marker(data_dir, create=False)
    task_markers: List[str] = []
    groups: List[Dict[str, Any]] = []
    task_known: List[Dict[str, Any]] = []  # identities task cleanups still owe: Panic's to end too
    for record in task_scope_records(data_dir):
        task_markers.extend(_record_markers(record))
        groups.extend(record.get("groups") or [])
        task_known.extend(_saved_members(record))
    engine_entries, engine = engine_scope_index(data_dir)
    engine_markers, engine_groups, captured = _engine_scope_targets(engine_entries)
    known = list(known)
    outcome = end_scope(marker=marker, markers=[*task_markers, *engine_markers], groups=[*groups, *engine_groups],
                        captured=[*captured, *known, *task_known], exclude=exclude, grace_sec=0.0, term_first=False,
                        rescans=rescans, bindings=bindings)
    # The index decides completion: a pass whose index was unreadable, invalid or of a newer
    # schema may have missed recorded members, so it is not settled whatever the census said.
    outcome["settled"] = bool(outcome["settled"]) and engine.get("status") in _INDEX_COMPLETE_STATUSES
    outcome.update(marker_role="installation", scope="installation", recorded_groups=len(groups), engine_index=engine,
                   engine_groups=len(engine_groups), engine_captured=len(captured), known_members=len(known),
                   task_known=len(task_known), residual=PANIC_CENSUS_RESIDUAL)
    return outcome


def _compact_outcome(outcome: Mapping[str, Any]) -> Dict[str, Any]:
    return {key: outcome.get(key) for key in ("scope", "pending_record", "coverage", "ended", "already_gone", "survivors", "unverified",
                                              "captured_gone", "census_failed", "settled", "engine_index", "residual")}


def _record_panic_outcome(data_dir: Any, outcome: Mapping[str, Any], *, phase: str) -> bool:
    """The Panic census outcome in the supervisor journal (pid, birth, reason: never environment
    bytes). Only the writer's own ``True`` (a failed write returns ``False``) lets a pending record retire."""
    try:
        return append_jsonl(pathlib.Path(data_dir) / "logs" / "supervisor.jsonl", {
            "ts": utc_now_iso(), "type": "panic_scope_census", "phase": phase, **_compact_outcome(outcome)}) is True
    except Exception:
        log.warning("Panic scope census outcome could not be journalled", exc_info=True)
        return False


def _settle_pending_record(data_dir: Any, outcome: Dict[str, Any], *, phase: str, readable: bool,
                           bindings: Optional[LinuxBindings] = None) -> None:
    """Keep unreadable bytes. Retire only journalled, settled or unsupported attempts."""
    known = _known_members(outcome, outcome.pop("_retry_proof", None))
    outcome.update({"pending_retired": False} if readable else {
        "pending_retired": False, "pending_record": "unreadable", "settled": False})
    outcome["recorded"] = recorded = _record_panic_outcome(data_dir, outcome, phase=phase)
    if not readable:
        return
    pending, final = panic_sweep_pending_path(data_dir), outcome.get("coverage") == COVERAGE_UNSUPPORTED
    if recorded and (outcome.get("settled") or final):
        try:
            pending.unlink(missing_ok=True)
            outcome["pending_retired"] = True
            return
        except OSError:
            log.warning("panic sweep pending record could not be retired; it is kept", exc_info=True)
    try:
        update_json_locked(pending, strict_existing_dict=False, mutator=lambda current: {
            **current, "last_outcome": _compact_outcome(outcome), "known_members": known,
            **({"linux_bindings": bindings.records()} if _pl.IS_LINUX and bindings is not None else {}),
            "last_attempt_at": utc_now_iso(), "last_phase": phase, "attempts": int(current.get("attempts") or 0) + 1})
    except (OSError, TimeoutError, ValueError):
        log.warning("panic sweep pending record could not be updated", exc_info=True)


def panic_scope_census(data_dir: Any, *, exclude: Optional[Iterable[int]] = None) -> Dict[str, Any]:
    """Record the attempt before the immediate installation sweep. Until its result
    lands, a launcher cannot tell which coarse sources the server already refuted."""
    marker = installation_marker(data_dir, create=False)
    if not marker:
        return {"requested": False, "reason": "no installation marker planted"}
    excluded = set(panic_census_exclusions() if exclude is None else {int(pid) for pid in exclude})
    pending, known, readable = panic_sweep_pending_path(data_dir), [], False
    bindings = LinuxBindings([])
    try:
        record, readable = read_json_strict(pending, anew=True), True
        if _panic_record_readable(record):
            known, bindings = _saved_members(record), LinuxBindings(record.get("linux_bindings", []))
        pending.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(pending, {"requested_at": utc_now_iso(), "marker_role": "installation",
                                    **({"linux_bindings": None} if _pl.IS_LINUX else {}),
                                    "server_pid": os.getpid(), "excluded": sorted(excluded), "known_members": known})
    except OSError:  # this Panic goes on; an earlier one's record that was not read stays as it is
        log.warning("panic sweep pending record could not be %s", "written" if readable else "read", exc_info=True)
    outcome = _installation_census(data_dir, exclude=excluded, rescans=1, known=known, bindings=bindings)
    _settle_pending_record(data_dir, outcome, phase="panic", readable=readable, bindings=bindings)
    return {"requested": True, **outcome}


def _panic_record_readable(record: Optional[Mapping[str, Any]]) -> bool:
    """A malformed member list cannot be filtered into an empty, retireable obligation."""
    if record is None:
        return False
    excluded, bindings = record.get("excluded", []), record.get("linux_bindings")
    return (isinstance(excluded, list) and all(type(pid) is int for pid in excluded)
            and readable_members(record.get("known_members", []))
            and (bindings is None or readable_members(bindings, bindings=True)))


def complete_pending_panic_sweep(data_dir: Any, *, exclude: Optional[Iterable[int]] = None,
                               installation: bool = False) -> Optional[Dict[str, Any]]:
    """Retry saved pid/birth identities, not membership discovered after manual return.

    Only the launcher's observed Panic-exit branch passes ``installation=True`` to finish
    that active Panic's broad attempt. No persisted field or flag grants it to a later boot.
    Current controller, parent and pid 1 remain excluded. ``None`` means no pending file."""
    pending = panic_sweep_pending_path(data_dir)
    record = read_json_dict(pending)
    if record is None and not pending.exists():
        return None
    readable = _panic_record_readable(record)
    saved = set(record.get("excluded", [])) if readable else set()
    known = _saved_members(record) if readable else []
    excluded = saved | {os.getpid(), os.getppid(), 1} | {int(pid) for pid in (exclude or ())}
    saved_bindings = record.get("linux_bindings", None if installation else []) if readable else None
    bindings = LinuxBindings(saved_bindings)
    if installation:
        outcome = _installation_census(data_dir, exclude=excluded, rescans=1, known=known, bindings=bindings)
    else:
        outcome = end_scope(captured=known, exclude=excluded, grace_sec=0.0, term_first=False, rescans=0, bindings=bindings)
        outcome.update(marker_role="installation", scope="known_members", known_members=len(known),
                       engine_index={"status": "not_read"}, residual=PANIC_KNOWN_RESIDUAL)
    _settle_pending_record(data_dir, outcome, phase="completion", readable=readable,
                           bindings=bindings if installation else None)
    log.warning("completed the pending Panic scope sweep: ended=%s survivors=%s unverified=%s census_failed=%s "
                "retired=%s", outcome["ended"], outcome["survivors"], outcome["unverified"],
                outcome["census_failed"], outcome.get("pending_retired"))
    return outcome


__all__ = [
    "COVERAGE_POSIX", "COVERAGE_UNSUPPORTED", "ENGINE_RUN_SCOPES_FILE", "IDENTITY_ABSENT", "INSTALL_SCOPE_PREFIX", "RUN_SCOPE_PREFIX",
    "SCOPE_NAME_RE", "SCOPE_VALUE", "TASK_END_GRACE_SEC", "TASK_SCOPE_PREFIX", "birth_epoch", "birth_text",
    "census", "complete_pending_panic_sweep", "end_held_processes", "end_owned_processes", "end_scope",
    "engine_scope_index", "initialize_installation_scope", "installation_marker", "installation_scope_entries",
    "is_scope_name", "leader_facts", "lstart_text", "measure_birth", "mint_marker", "note_task_terminal_transition",
    "observe_owned_processes",
    "outcome_digest", "panic_census_exclusions", "panic_scope_census", "panic_sweep_pending_path",
    "parse_proc_stat", "plant_installation_scope", "process_cleanup_facts", "read_identities", "record_task_group",
    "scope_entries", "scope_members", "settle_task_scope", "settle_task_scopes", "shed_scopes", "task_scope_env",
    "task_scope_marker", "task_scope_record", "task_scope_records", "task_scope_terminal_evidence",
    "wait_for_cleanups",
]

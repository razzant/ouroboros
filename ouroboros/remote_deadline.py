"""The engine owns a remote session's absolute deadline (``run-deadline/1``).

Mac renews permission; lost renewals leave the server to stop its own processes. An explicit finish time lets one
session finish without Mac. The server keeps the deadline from acceptance, including while queued or preparing and
across daemon restart. The bound includes clock margin and stop grace. ``require`` refuses a weaker boundary.

Wire: opt in with ``X-Claudexor-Capabilities: 1`` on ``POST /v2/handshake``; its Linux declaration supplies
``stopGraceSec`` and ``boundary``. Starts carry ``deadline.at`` in server time, continuations too. ``snapshot`` reads
start/lookup/refusal snapshots (``read_after_start`` reads once if missing); the engine's ``at`` is what it enforces.
``_confirm`` keeps origin, stop report and its words (armed, enforcing, expired, closed, else unknown). ``start_refusal``
and ``end_cause`` distinguish nobody accepted, accepted without a run and terminal (queued alone proves no work ran).
``set_remote`` uses ``at`` and ``expectedRevision``; only an armed root or editable successor is settable, never a child.
Exact Retry, decision rerun or thread-turn replay of a deadline-bound run answers ``409 run_deadline_replay_refused``.
Remote starts themselves are never sent again under their key: they would carry a different deadline.

One record per invocation in ``state/remote_permissions``: ``_bound`` matches custody, engine, store and invocation,
never a bare run id. ``live_records``/``current_sessions`` read the live index and custody, not history. An unreadable
record may run with unknown end. ``_held`` serializes local writes, never network; a lockless live marker carries
Stop/Panic into every read. ``renew_due`` is not behind file transfer; it never sets after Stop/Panic or beyond the bound.
Record each press before connecting, apart from confirmed policy. ``apply`` records the ask before sending; readback of its
next revision proves landing at the exact end, non-landing at another, else unknown. A still-armed ask may repeat only under the same CAS, authority and bound; else a later press,
or once a renewal, takes its place at that revision under its own key (``_next_ask``). Legacy explicit asks without a
proven press are read-only. Restart reads first; ``bind_found`` controls a recovered start without POST.
"""

from __future__ import annotations

import logging
import math
import pathlib
import threading
import time
import uuid
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Tuple

from ouroboros import remote_session_policy as _session_policy

log = logging.getLogger(__name__)

CAPABILITY = "run-deadline/1"
PERIOD_SEC = 900  # "Stop after 15 min": how long a silent Mac leaves remote work running
RENEW_EVERY_SEC = 300  # the renewal rhythm; the period is at least three of them
SAFETY_SEC = 2.0  # subtracted beside half the round trip when a local moment is said in server time
POLICY_STOP = "stop"
POLICY_FINISH = "finish_until"
UPDATE_COMMAND = "claudexor update"  # what the owner runs on that computer (the engine's own updater)
RECHECK_SEC = 2.0  # an engine just started declares the capability once its startup check is done: one more look
SLACK_SEC = 60.0  # a clock measured again moves a confirmed end by seconds: a longer deadline is one past this
ARMED, ENFORCING, EXPIRED, CLOSED = "armed", "enforcing", "expired", "closed"
DEADLINE_STATES = frozenset({ARMED, ENFORCING, EXPIRED, CLOSED})
_LOCK = threading.Lock()
_INDEXED: set = set()  # live-index folders this process rebuilt once from every record (``_live_names``)


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _epoch(text: Any) -> Optional[float]:
    try:
        return datetime.fromisoformat(str(text).replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def finish_time(value: Any, *, future: bool = False) -> float:
    """Validate the same epoch seconds at the HTTP boundary and at the direct policy entry."""
    try:
        if type(value) not in (int, float):
            raise ValueError
        at = float(value)
        if not math.isfinite(at):
            raise ValueError
        _iso(at)
    except (ValueError, OverflowError, OSError) as exc:
        raise ValueError("finish_until must be finite, representable epoch seconds") from exc
    if future and at <= time.time():
        raise ValueError("finish_until needs a time still to come")
    return at


# --- the engine's clock and its capability -------------------------------------------------------------------------

@dataclass(frozen=True)
class ServerClock:
    """``server = local + offset`` measured on one answer; ``margin`` is half that request's round trip plus
    ``SAFETY_SEC``; ``grace`` the engine's declared ``stopGraceSec``, the bound of its stop (its ``enforcement`` says
    what it could not rule out)."""

    offset: float
    margin: float
    grace: float = 0.0

    def to_server(self, local_ts: float) -> str:
        """The deadline that makes ``local_ts`` the latest moment the engine's stop is due to end the run: early by
        the margin and by the engine's stop grace (``deadline.at + stopGraceSec`` is never later than ``local_ts``)."""
        return _iso(local_ts + self.offset - self.margin - self.grace)

    def to_local(self, server_at: Any) -> Optional[float]:
        at = _epoch(server_at)
        return None if at is None else at - self.offset


def measure(body: Mapping[str, Any], sent: float, answered: float, *, grace: float = 0.0,
            date_header: str = "") -> Optional[ServerClock]:
    """The clock of one answer: its ``serverNow`` against the middle of its own request, else its HTTP ``Date``
    (whole seconds: one more second of margin), ``None`` without either."""
    server_now = _epoch(body.get("serverNow")) if isinstance(body, Mapping) else None
    coarse = 0.0
    if server_now is None and date_header:
        from email.utils import parsedate_to_datetime

        try:
            server_now, coarse = parsedate_to_datetime(date_header).timestamp() + 0.5, 1.0
        except (TypeError, ValueError):
            server_now = None
    if server_now is None:
        return None
    rtt = max(0.0, answered - sent)
    return ServerClock(offset=server_now - (sent + answered) / 2.0, margin=rtt / 2.0 + SAFETY_SEC + coarse,
                       grace=grace)


def _capability(body: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    caps = body.get("capabilities") if isinstance(body, Mapping) else None
    return next((item for item in caps if isinstance(item, Mapping) and item.get("name") == CAPABILITY), None) \
        if isinstance(caps, list) else None


def stop_grace(body: Mapping[str, Any]) -> Optional[int]:
    """The declared ``stopGraceSec`` (1–30 s) of ``run-deadline/1``, ``None`` when absent or out of range: such an
    engine is unsuitable."""
    value = (_capability(body) or {}).get("stopGraceSec")
    return value if isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 30 else None


BOUNDARIES = ("cgroup", "marker")


def boundary(body: Mapping[str, Any]) -> str:
    """What the engine stops at a deadline: ``cgroup`` the run's control group, ``marker`` only those carrying its run
    mark (work started through another service, such as docker, a running tmux server or systemd-run, goes on). Absent
    or unknown reads as ``marker``, the weaker promise; only ``cgroup`` keeps a remote session's contract
    (``deadline_problem``)."""
    value = (_capability(body) or {}).get("boundary")
    return value if value in BOUNDARIES else "marker"


def declares(body: Mapping[str, Any]) -> bool:
    return _capability(body) is not None and stop_grace(body) is not None


def deadline_problem(gateway: Any) -> Tuple[str, str]:
    """``("", "")`` when the engine can keep a remote session's deadline, else ``(code, sentence)``: an engine from
    before the opt-in (update it), one that answers the opt-in without the capability (in this version only a Linux
    server declares it: updating does not help), one that declares it outside the contract (a stop grace that is
    not 1–30 s: update it or report it), or one whose stop reaches only marked processes (``marker``): its deadline
    would leave other work of the session running, so it takes no remote session."""
    name = str((getattr(gateway, "tunnel", None) or {}).get("connection") or "that computer")
    if getattr(gateway, "deadline_capable", False) and getattr(gateway, "deadline_clock", None) is not None:
        if getattr(gateway, "deadline_boundary", "") != "cgroup":  # unsaid is unproven: never the stronger promise
            return "remote_engine_boundary_weak", (
                f"The engine on {name} stops at a deadline only the processes carrying its run mark: work a session "
                "starts through another service (docker, a running tmux server, systemd-run) would go on after this "
                "computer goes silent. Remote sessions need an engine whose deadline stops the session's control group "
                "(its cgroup boundary). Nothing was sent.")
        return "", ""
    caps = getattr(gateway, "deadline_capabilities", None)
    declared = _capability({"capabilities": caps}) if isinstance(caps, list) else None
    silent = "so a silent computer could leave a session running there without end"
    if declared is not None:
        return "remote_engine_deadline_contract_mismatch", (
            f"The engine on {name} declares {CAPABILITY} but not as the contract says (stopGraceSec "
            f"{declared.get('stopGraceSec')!r}, expected whole seconds from 1 to 30), {silent}. Update it on {name} "
            f"with `{UPDATE_COMMAND}`; if it is already current, report this to Claudexor. Nothing was sent.")
    if isinstance(caps, list):
        return "remote_engine_platform_unsupported", (
            f"The engine on {name} cannot keep a deadline for remote work on that server ({CAPABILITY} is declared "
            f"on Linux servers only in this version), {silent}. Remote sessions need a Linux server. Nothing was sent.")
    return "remote_engine_cannot_keep_deadline", (
        f"The engine on {name} cannot keep a deadline for remote work ({CAPABILITY} is not declared), {silent}. "
        f"Update it on {name} with `{UPDATE_COMMAND}`, then Check it in Settings › Claudexor engines. Nothing was sent.")


def settled_problem(gateway: Any) -> Tuple[str, str]:
    """``deadline_problem`` after one more handshake where the engine answered the opt-in without the capability: an
    engine just started declares it only once its startup check is done, so a first answer is no proof of the
    platform. Any other answer is taken as it is."""
    code, sentence = deadline_problem(gateway)
    if code == "remote_engine_platform_unsupported" and callable(getattr(gateway, "handshake", None)):
        time.sleep(RECHECK_SEC)
        gateway.handshake()
        code, sentence = deadline_problem(gateway)
    return code, sentence


def _unsent(code: str, sentence: str, *, posted: Optional[float] = None) -> Exception:
    """A local refusal before the POST, naming our permission's posting mark if already written."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    error = ClaudexorUnavailable(code, sentence, status_code=0)
    error.unsent = True  # type: ignore[attr-defined]
    error._remote_posted = posted  # type: ignore[attr-defined]
    return error


def require(gateway: Any) -> ServerClock:
    """The engine's clock, or the typed refusal a remote session gets on an engine that cannot keep its deadline
    (``settled_problem``)."""
    code, sentence = settled_problem(gateway)
    if not code:
        return getattr(gateway, "deadline_clock")
    raise _unsent(code, sentence)


# --- the permission record -----------------------------------------------------------------------------------------

class RecordUnwritten(TimeoutError):
    """A permission record or a stop intent was left as it was: the folder's lock was not held, the record on disk
    cannot be read, or its live marker could not be written (``reason`` says which); what it holds is unknown."""

    def __init__(self, reason: str):
        super().__init__(f"remote permission record not written ({reason})")
        self.reason = reason


def _dir(root: Any = None) -> pathlib.Path:
    from ouroboros import config

    return pathlib.Path(root if root is not None else config.DATA_DIR) / "state" / "remote_permissions"


def _path(invocation_id: str, root: Any = None) -> pathlib.Path:
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(invocation_id))[:120]
    return _dir(root) / f"{safe}.json"


def _marker(root: Any = None, name: str = "") -> pathlib.Path:
    """The live index: ``live/<record stem>`` for every record not yet ended (no name: the folder). Its lines are the
    stop intents written there without any lock (``_mark``): ``stop <time>``, the owner's, ``owed <time>``, Panic's."""
    return _dir(root) / "live" / name


def _mark(root: Any, stem: str, word: str) -> None:
    """A stop intent appended to the session's live marker, without any lock: a line can only add a stop, so no
    writer's older copy loses it (``_load`` carries it into every read, ``_write`` into the record)."""
    _marker(root).mkdir(parents=True, exist_ok=True)
    with _marker(root, stem).open("a", encoding="utf-8") as stream:
        stream.write(f"{word} {time.time():.3f}\n")


def _intents(root: Any, stem: str) -> Dict[str, float]:
    """``{"stop"|"owed": first time}`` of a live marker; none without one. One that cannot be read raises."""
    try:
        lines = _marker(root, stem).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return {}
    found: Dict[str, float] = {}
    for word, _, at in (line.partition(" ") for line in lines):
        if word in ("stop", "owed"):
            found.setdefault(word, float(at) if at.replace(".", "", 1).isdigit() and float(at) > 0 else 1.0)
    return found


def _read_file(path: pathlib.Path) -> Tuple[str, Optional[dict]]:
    """``("ok", record)``, ``("absent", None)`` or ``("unreadable", None)``: a record that exists but cannot be read
    is never taken for an absent one."""
    import json

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return "absent", None
    except (OSError, UnicodeDecodeError, ValueError):
        return "unreadable", None
    return ("ok", data) if isinstance(data, dict) and data.get("invocation_id") else ("unreadable", None)


def _load(invocation_id: str, root: Any = None) -> Tuple[str, Optional[dict]]:
    """The record with the stop intents its live marker holds (``owed_stop``, ``stop_requested``); a marker that
    cannot be read leaves ``_intents_unknown`` (a stop may be there: nothing lengthens it)."""
    path = _path(invocation_id, root)
    status, row = _read_file(path)
    if row is not None:
        try:
            intents = _intents(root, path.stem)
        except (OSError, UnicodeDecodeError):
            row["_intents_unknown"] = True
        else:
            if intents.get("owed") and not row.get("owed_stop"):
                row["owed_stop"] = True
            if intents.get("stop") and not row.get("stop_requested"):
                row["stop_requested"] = intents["stop"]
    return status, row


def read(invocation_id: str, root: Any = None) -> Optional[dict]:
    """The record for history and cards with stop intents; writers distinguish absent from unreadable via ``_load``."""
    return _load(invocation_id, root)[1]


_MONOTONIC_FACTS = ("owed_stop", "stop_requested")  # once written, a later write of an older copy never drops them
# A read's facts do not own the latest press, the effective policy or the outstanding command.
_APPLY_KEYS = ("deadline_state", "deadline_word", "enforcement", "deadline_origin", "grace", "confirmed", "state",
               "ended", "renewed", "record_unavailable", "boundary", "unreachable_since", "unreachable_code", "refused_code")
_POLICY_KEYS = ("policy", "finish_until", "policy_at", "bound_at", "period_sec")
_SNAPSHOT_KEYS = _APPLY_KEYS[:6]


def _revision(record: Mapping[str, Any]) -> int:
    """The engine's revision at a record's last whole snapshot (-1 before any): what orders snapshots. The moment one
    was received here orders nothing."""
    confirmed = record.get("confirmed") if isinstance(record.get("confirmed"), Mapping) else {}
    return confirmed["revision"] if type(confirmed.get("revision")) is int else -1


def _ask_key(ask: Any) -> str:
    """An asked set's identity: its id, or (asked before ids) when it left, from which revision, for which end."""
    if not isinstance(ask, Mapping):
        return ""
    return str(ask.get("id") or f"{ask.get('sent')}|{ask.get('revision')}|{ask.get('at')}")


def _write(record: Mapping[str, Any], root: Any = None, *, keys: Optional[Iterable[str]] = None) -> None:
    """Write under ``_held``. An engine read may update its own facts; only settlement of the same saved ask may
    install its policy, and only its own press may change the pending choice. A terminal or stop remains durable."""
    from ouroboros.utils import atomic_write_json

    path = _path(str(record["invocation_id"]), root)
    status, on_disk = _load(str(record["invocation_id"]), root)
    if status == "unreadable" or (on_disk is None and keys is not None):
        raise RecordUnwritten(status)
    on_disk = on_disk or {}
    row = {key: value for key, value in record.items() if not str(key).startswith("_")}
    if keys is not None:
        row = {**{k: v for k, v in on_disk.items() if k not in keys}, **{k: row[k] for k in keys if k in row}}
        if on_disk.get("state") == "terminal":
            row.update({key: on_disk[key] for key in ("ended", "end_cause") if key in on_disk})
    if on_disk.get("state") == "terminal":
        row["state"] = "terminal"
    row.update({key: on_disk[key] for key in _MONOTONIC_FACTS if on_disk.get(key) and not row.get(key)})
    held = _ask_key(on_disk.get("asked"))
    if held and held == record.get("_settled"):
        if keys is not None and "asked" not in keys:
            row.pop("asked", None)
        if keys is not None and _revision(record) >= _revision(on_disk):
            _record_set(row, on_disk["asked"], record.get("_set_result"))
    elif held and held not in (_ask_key(row.get("asked")), _ask_key((row.get("asked") or {}).get("prior"))):
        row["asked"] = on_disk["asked"]  # never dropped by a copy: only an ask naming it as ``prior`` takes its place
    if _revision(on_disk) > _revision(row):
        row.update({key: on_disk[key] for key in _SNAPSHOT_KEYS if key in on_disk})
    _session_policy.apply_startup_settlement(row, on_disk, record)
    row.pop("_intents_unknown", None)
    live, marker = row.get("state") != "terminal", _marker(root, path.stem)
    (marker.parent if live else path.parent).mkdir(parents=True, exist_ok=True)
    if live:
        marker.touch()
    else:
        row.pop("asked", None)  # nothing lands on an ended run
    atomic_write_json(path, row)
    if not live:
        marker.unlink(missing_ok=True)


@contextmanager
def _held(root: Any = None, *, wait: bool = True) -> Iterator[None]:
    """One short read-change-write of the records at a time across this Mac's processes: ``_LOCK`` and the folder's
    lock, never over an engine's answer or a store read. Without both nothing is written (``RecordUnwritten``);
    ``wait=False`` waits for neither."""
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock

    if not _LOCK.acquire(blocking=wait):
        raise RecordUnwritten("contention")
    lock, outcome = _dir(root) / ".lock", {}
    try:
        held = acquire_exclusive_file_lock(lock, timeout_sec=2.0 if wait else 0.0, owner_aware_stale=True,
                                           outcome=outcome)
        if held is None:
            raise RecordUnwritten(str(outcome.get("reason") or "unknown"))
        try:
            yield
        finally:
            release_exclusive_file_lock(lock, held)
    except RecordUnwritten:
        raise
    except OSError as exc:
        raise RecordUnwritten("storage_unavailable") from exc
    finally:
        _LOCK.release()


def _save(record: Mapping[str, Any], root: Any = None) -> None:
    with _held(root):
        _write(record, root, keys=_APPLY_KEYS)


def _update(invocation_id: str, root: Any, change: Any, *, wait: bool = True) -> bool:
    """One record's short read-change-write under ``_held``; ``change`` returning ``False``, or an absent record,
    leaves it unwritten. Whether it was written."""
    with _held(root, wait=wait):
        status, record = _load(invocation_id, root)
        if status == "unreadable":
            raise RecordUnwritten("unreadable")
        if record is None or change(record) is False:
            return False
        _write(record, root)
        return True


def _live_names(root: Any = None, *, repair: bool = True) -> List[str]:
    """The live index's names. The first look of each process at a data root rebuilds it from every record once: a
    record an older version or an interrupted write left unmarked is marked, one that cannot be read too (unknown is
    never none), an ended one unmarked. Every later look lists the markers alone."""
    folder = _marker(root)
    if str(folder) not in _INDEXED:
        paths = sorted(_dir(root).glob("*.json")) if _dir(root).is_dir() else []
        if not repair:
            markers = {item.name for item in folder.iterdir()} if folder.is_dir() else set()
            return sorted(markers | {path.stem for path in paths})
        for path in paths:
            status, row = _read_file(path)
            if status == "unreadable" or (row is not None and row.get("state") != "terminal"):
                folder.mkdir(parents=True, exist_ok=True)
                _marker(root, path.stem).touch()
            elif row is not None:
                _marker(root, path.stem).unlink(missing_ok=True)
        _INDEXED.add(str(folder))
    return sorted(item.name for item in folder.iterdir()) if folder.is_dir() else []


def live_records(root: Any = None, *, tidy: bool = True, repair: bool = True) -> List[dict]:
    """The records not yet ended, read through the live index: what renewal and Panic read, never the sessions'
    history. A marked record that cannot be read is a stand-in (``unknown_session``): it may run, its end unknown, and
    its marker stays. ``tidy`` unmarks, under the lock, a record that ended or is gone (a write marks before it
    writes)."""
    out, stray = [], []
    for name in _live_names(root, repair=repair):
        status, row = _load(name, root)
        if status == "unreadable":
            out.append(unknown_session(name))
        elif row is not None and row.get("state") != "terminal":
            out.append(row)
        else:
            stray.append(name)
    with suppress(RecordUnwritten):  # busy now: a later look unmarks them
        if tidy and stray:
            with _held(root, wait=False):
                for name in stray:
                    status, row = _load(name, root)
                    if status == "absent" or (row is not None and row.get("state") == "terminal"):
                        _marker(root, name).unlink(missing_ok=True)
    return out


def unknown_session(invocation_id: str, *, run_id: str = "", engine_ref: Any = None, **facts: Any) -> Dict[str, Any]:
    """The stand-in of a session that may run while no permission of it can be read here (unreadable, absent or
    another engine's): no policy, no end and no control; a summary counts it with its end unknown."""
    ref = dict(engine_ref or {})
    return {"invocation_id": str(invocation_id), "run_id": str(run_id or ""), "engine_ref": ref,
            "connection": str(ref.get("connection") or ""), "state": "unknown", "unreadable": True, **facts}


_REF_FIELDS = ("connection", "ssh_host", "engine_home", "store", "principal")  # what ``engine_key`` compares


def proven_ref(ref: Any) -> bool:
    """Whether a recorded remote binding names its engine whole: connection, SSH address, engine home, store and SSH
    principal. Anything less is history: no engine is asked about it, nothing of today's settings stands in for it."""
    return isinstance(ref, Mapping) and ref.get("kind") == "remote" and all(str(ref.get(key) or "")
                                                                             for key in _REF_FIELDS)


def bound_to(record: Mapping[str, Any], engine_ref: Any) -> bool:
    """Whether ``record`` was made on the engine ``engine_ref`` names: both named whole (``proven_ref``) and equal in
    every field ``execution_domain.engine_key`` compares. Anything less proves nothing: no control."""
    from ouroboros.execution_domain import engine_key, recorded_ref

    mine, theirs = recorded_ref(record), dict(engine_ref or {})
    return proven_ref(mine) and proven_ref(theirs) and engine_key(mine) == engine_key(theirs)


def _bound(run_id: str, engine_ref: Any, root: Any = None) -> List[dict]:
    """The records of ``run_id`` on ``engine_ref``'s engine: the one its custody row's invocation names (read by id
    in the same data root; a stand-in when it cannot be read and custody binds the run there), else the live records
    naming it on that engine. The same id on another engine is never one of them, nor is any without a whole binding.
    Called outside ``_held``: no store read waits under it."""
    from ouroboros import config
    from ouroboros.delegate_custody_current import run as custody_run

    if not run_id or not engine_ref:
        return []
    try:
        row = custody_run(pathlib.Path(root) if root is not None else config.DATA_DIR, run_id)
    except Exception:  # an unreadable store names nothing; the records still do
        row = None
    if row is not None and row.invocation_id:
        status, record = _load(str(row.invocation_id), root)
        if record is not None and str(record.get("run_id") or "") in ("", run_id) and bound_to(record, engine_ref):
            return [{**record, "run_id": run_id}]
        if status == "unreadable" and bound_to({"engine_ref": dict(row.engine_ref or {})}, engine_ref):
            return [unknown_session(str(row.invocation_id), run_id=run_id, engine_ref=row.engine_ref)]
    return [found for found in live_records(root) if not found.get("unreadable")
            and str(found.get("run_id") or "") == run_id and bound_to(found, engine_ref)]


def records(root: Any = None) -> List[dict]:
    """Every record that can be read: the sessions' history, for the readers that show it (never periodic work)."""
    rows = [_read_file(path)[1] for path in sorted(_dir(root).glob("*.json"))] if _dir(root).is_dir() else []
    return [row for row in rows if row is not None]


def current_sessions(root: Any = None, *, read_only: bool = False) -> List[dict]:
    """Every remote session this installation holds now, once each (by invocation), from the indexes that say so:
    current custody's held remote runs (open, or holding their host copy: ``settled`` then) and its remote starts
    whose answer is unknown, each with the permission bound to it on that engine and store, then the live permission
    index's other records (a connection test, a start custody here does not name: ``uncustodied``). One whose
    permission cannot be read is a stand-in (``unknown_session``): it may run, its end unknown; a start whose own facts
    prove its POST never left is none. Custody that cannot be read leaves the live index; never the history.
    ``maybe_running`` picks those that may still run."""
    from ouroboros import config
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_custody_current import held_runs, run as custody_run
    from ouroboros.execution_domain import is_remote_ref, recorded_ref
    from ouroboros.remote_stops import unsent

    data = pathlib.Path(root) if root is not None else config.DATA_DIR
    out: Dict[str, dict] = {}
    try:
        where = "CASE WHEN json_valid(facts) THEN json_extract(facts, '$.engine_ref.kind')=? ELSE 1 END"
        rows = [row for row in held_runs(data, where, ("remote",)).values() if is_remote_ref(row.engine_ref)]
        starts = [start for start in custody.pending_invocations(data) if is_remote_ref(recorded_ref(start))]
        readable = True
    except Exception:
        log.warning("Custody could not be read for the remote sessions; the live permissions answer", exc_info=True)
        rows, starts, readable = [], [], False
    for row in rows:
        key = str(row.invocation_id or row.run_id)
        record = _load(str(row.invocation_id), root)[1] if row.invocation_id else None
        if record is not None and bound_to(record, row.engine_ref) and str(record.get("run_id") or "") in (
                "", row.run_id):
            out[key] = {**record, "run_id": row.run_id, **({"settled": True} if row.settled else {})}
        elif row.run_id and not row.settled:
            out[key] = unknown_session(key, run_id=row.run_id, engine_ref=row.engine_ref)
    for start in starts:
        key = str(start["invocation_id"])
        record = None if key in out else _load(key, root)[1]
        if record is not None and not bound_to(record, recorded_ref(start)):
            record = None  # a permission of another engine or store under this id speaks for nothing of this start
        if key not in out and (record is not None or not unsent(start)):
            out[key] = record if record is not None else unknown_session(key, engine_ref=recorded_ref(start),
                                                                          posted=True)
    for record in live_records(root, tidy=not read_only, repair=not read_only):
        key, held = str(record["invocation_id"]), None
        if key in out:
            continue
        with suppress(Exception):  # custody settled its run: it ended there, whatever this record still says
            held = custody_run(data, str(record["run_id"])) if readable and record.get("run_id") else None
        if held is not None and not (str(held.invocation_id or "") == key and bound_to(record, held.engine_ref)):
            held = None  # the same run id custody holds for another invocation, engine or store ends nothing here
        out[key] = {**record, "uncustodied": held is None, **({"settled": True} if held and held.settled else {})}
    return list(out.values())


def _no_replay() -> Exception:
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    return ClaudexorUnavailable("remote_start_not_replayed", "An earlier start may already be on its recorded "
                               "engine. Read its outcome there; nothing new was sent.")


def _read_unposted(invocation_id: str, root: Any) -> Optional[dict]:
    status, record = _load(invocation_id, root)
    if status == "unreadable" or (record is not None and any(record.get(key) for key in (
            "posted", "run_id", "accepted_job"))):
        raise _no_replay()
    return record


def check_start(gateway: Any, invocation_id: str, *, root: Any = None, recovering: bool = False) -> bool:
    """Recovery reads the recorded start only, unless it is a staging proven unposted here: that one sends once. ``True``: indexed here."""
    if recovering and not invocation_id:
        raise _no_replay()
    if not invocation_id:
        raise _unsent("remote_staging_unkeyed", "A remote start needs its invocation key. Nothing was sent.")
    from ouroboros import config, store
    from ouroboros.delegate_invocation import INVOCATIONS

    record = _read_unposted(invocation_id, root)
    try:
        with store.open_store(getattr(gateway, "custody_root", None) or config.DATA_DIR, write=False) as txn:
            saved = txn.get_row(INVOCATIONS, invocation_id) or {}
            opened = txn.get_row("custody_open", f"invocation:{invocation_id}") or {}
    except (store.StoreError, OSError) as exc:
        raise _no_replay() from exc
    phase = opened.get("remote_start_phase")
    if (saved.get("state") not in (None, "pending") or saved.get("resume_decisions")
            or opened.get("containment_fault") or phase == "posting" or (phase and record is None) or recovering and not (
                phase == "staging" and saved.get("state") == "pending" and saved.get("request") and saved["request"] == opened.get("request")
                and not opened.get("resume_decisions") and (record or {}).get("state") == "unconfirmed"
                and record.get("invocation_id") == invocation_id and bound_to(record, getattr(gateway, "engine_ref", None)))):
        raise _no_replay()
    return bool(saved or opened)  # indexed: its ``posting`` must still find that staging (``remote_phase_admits``)


def _start_at(clock: ServerClock, record: Mapping[str, Any], now: float) -> Tuple[str, float]:
    target = earliest(record, now)
    at = clock.to_server(target)
    if (_epoch(at) or 0.0) <= now + clock.offset:
        raise _unsent("remote_deadline_already_reached", "The session's earliest bound leaves no time to start "
                      "after the clock margin and stop grace. Nothing was sent.")
    return at, target


def start_deadline(gateway: Any, request: Mapping[str, Any], invocation_id: str, *, root: Any = None,
                   now: Optional[float] = None, startup_policy: Optional[Mapping[str, Any]] = None,
                   bound_at: Optional[float] = None) -> None:
    """Freeze the admitted startup policy and original absolute bound before staging; stop periods start at note_posting."""
    from ouroboros.remote_identity import installation_id

    clock, now = require(gateway), time.time() if now is None else now
    ref = dict(getattr(gateway, "engine_ref", None) or {})
    connection = str((getattr(gateway, "tunnel", None) or {}).get("connection") or "")
    effective_bound, requested = _session_policy.startup_plan(
        startup_policy, request.get("maxSeconds"), bound_at=bound_at, now=now,
        subject=_session_policy.subject_for_ref(ref) if proven_ref(ref) else None)
    try:
        with _held(root):
            record = _read_unposted(invocation_id, root)
            if record is not None:
                if record.get("state") == "terminal" or not bound_to(record, ref):
                    raise _no_replay()
                if _stopped(record, root):
                    raise _unsent("remote_start_stopped", "This unsent start has been stopped.")
                _start_at(clock, record, now)  # an unsent retry keeps its first bound and staging proof
                return
            record = {"invocation_id": str(invocation_id), "run_id": "", "connection": connection, "engine_ref": ref,
                      "installation_id": installation_id(), "policy": POLICY_STOP, "finish_until": None, **requested,
                      "period_sec": PERIOD_SEC, "bound_at": effective_bound, "confirmed": None, "state": "unconfirmed",
                      "created": now, "boundary": str(getattr(gateway, "deadline_boundary", "") or "")}
            _start_at(clock, record, now)  # refuse a spent absolute bound without staging anything
            _write(record, root)
    except (RecordUnwritten, UnicodeError) as exc:  # ``UnicodeError``: a Panic input that is not text (``_stopped``)
        raise _unsent("remote_permission_unwritten", f"This session's permission could not be saved first "
                      f"({getattr(exc, 'reason', type(exc).__name__)}). Nothing was sent.") from exc


def note_started(invocation_id: str, handle: Mapping[str, Any], *, root: Any = None, clock: Any = None,
                 sent: Optional[Mapping[str, Any]] = None) -> None:
    """The run id, what this Mac sent for it (``remote_workspace.staged_request``'s ``_sent``: files, bytes, inputs,
    instructions) and, when the start's answer carries it, the deadline the engine confirmed."""
    def started(record: dict) -> None:
        if isinstance(sent, Mapping):
            record["sent"] = {**{key: int(sent.get(key) or 0) for key in ("files", "bytes", "inputs",
                                                                         "instructions_bytes")}, "at": time.time()}
        record["grace"] = float(getattr(clock, "grace", 0.0) or 0.0)
        record["run_id"] = str(handle.get("runId") or handle.get("jobId") or record.get("run_id") or "")
        _confirm(record, handle.get("deadline"), clock)
    _update(invocation_id, root, started)


def bind_found(invocation_id: str, run_id: str, *, gateway: Any, root: Any = None) -> str:
    """A start whose answer was lost, once custody bound the run an accepted-start read found on its recorded store
    (``delegate_accepted.recover``): its permission follows that run, with no second POST, like any started one. Only
    this invocation's record on ``gateway``'s engine and store, never over another run; its deadline is read once now.
    Returns ``bound``, ``unrecorded``, ``unreadable``, ``other_engine`` or ``other_run``."""
    with _held(root):
        status, record = _load(invocation_id, root) if invocation_id and run_id else ("absent", None)
        if record is None:
            return "unreadable" if status == "unreadable" else "unrecorded"
        if not bound_to(record, getattr(gateway, "engine_ref", None)):
            return "other_engine"
        if str(record.get("run_id") or "") not in ("", str(run_id)):
            return "other_run"
        record["run_id"] = str(run_id)
        _write(record, root)
    if found := read_after_start(gateway, str(run_id)):
        _update(invocation_id, root, lambda fresh: _contact(fresh, gateway) or _confirm(
            fresh, found, getattr(gateway, "deadline_clock", None)))
    return "bound"


def end(invocation_id: str, why: str, *, root: Any = None) -> None:
    """A session this installation ended itself (a connection test): its permission is not renewed any more. A record
    that cannot be written now stays live; the session's own bound still ends it there."""
    try:
        _update(invocation_id, root, lambda record: record.update(state="terminal", ended=str(why)))
    except RecordUnwritten:
        log.warning("Remote permission %s could not be ended now; its own bound ends it", invocation_id, exc_info=True)


def note_unsent(gateway: Any, invocation_id: str, exc: BaseException, *, root: Any = None) -> bool:
    """Close only the permission of this local no-send. A different posting mark or a bound job stays live."""
    mark = getattr(exc, "_remote_posted", None)
    try:
        with _held(root):
            status, row = _load(invocation_id, root)
            if status == "absent":
                return mark is None
            if (row is None or row.get("invocation_id") != invocation_id or row.get("state") == "terminal"
                    or row.get("run_id") or row.get("accepted_job") or row.get("posted") != mark
                    or not bound_to(row, getattr(gateway, "engine_ref", None))):
                return False
            row.update(state="terminal", ended=str(getattr(exc, "code", type(exc).__name__)))
            _write(row, root)
            return True
    except RecordUnwritten:
        log.warning("Remote start %s: its local no-send could not close the permission", invocation_id, exc_info=True)
        return False


def note_returned(invocation_id: str, receipt: Mapping[str, Any], *, root: Any = None, refresh_count: bool = False) -> None:
    from ouroboros.remote_returns import merge_return_receipt

    _update(invocation_id, root, lambda row: merge_return_receipt(row, receipt, refresh_count=refresh_count))


def snapshot(answer: Any) -> Optional[Dict[str, Any]]:
    """The deadline snapshot an answer carries: itself (``GET``/``PATCH``), a receipt's ``deadline``, a lookup's
    ``handle.deadline`` or a refusal's ``context.deadline`` (``ClaudexorUnavailable.problem``); ``None`` without one."""
    body = getattr(answer, "problem", answer)
    if not isinstance(body, Mapping):
        return None
    for found in (body.get("context", {}).get("deadline") if isinstance(body.get("context"), Mapping) else None,
                  body.get("handle", {}).get("deadline") if isinstance(body.get("handle"), Mapping) else None,
                  body.get("deadline")):
        if isinstance(found, Mapping) and ("at" in found or "state" in found):
            return dict(found)
    return dict(body) if "at" in body and "revision" in body else None


def _enforcement(value: Any) -> Optional[Dict[str, str]]:
    """The engine's own report of its stop (``confirmed``, or ``unresolved`` with the remainder it names in ``detail``
    or ``reason``); ``None`` when absent."""
    if isinstance(value, str) and value:
        return {"result": value[:40], "reason": ""}
    if isinstance(value, Mapping):
        result = value.get("result") or value.get("state") or value.get("outcome") or ""
        return {"result": str(result)[:40], "reason": str(value.get("detail") or value.get("reason") or "")[:300]}
    return None


def _confirm(record: dict, deadline: Any, clock: Any) -> None:
    """What a snapshot says, kept as the engine said it: its ``state`` (a word outside the contract is ``unknown``,
    beside the word), the stop's report, where the deadline came from, and the deadline itself once it names one
    whole (``at`` and a revision: nothing stands in for a missing one), in this Mac's time only by the engine's
    measured clock (none: its local end is unknown). A snapshot of an older revision than the record's says nothing."""
    if not isinstance(deadline, Mapping) or (_whole(deadline) and deadline["revision"] < _revision(record)):
        return
    word = str(deadline.get("state") or "")
    if word:
        record["deadline_state"] = word if word in DEADLINE_STATES else "unknown"
        record["deadline_word"] = "" if word in DEADLINE_STATES else word[:40]
    if (enforcement := _enforcement(deadline.get("enforcement"))) is not None:
        record["enforcement"] = enforcement
    record["deadline_origin"] = ("inherited" if deadline.get("inheritedFrom") else
                                 "successor" if deadline.get("successorOf") else "own")
    grace = deadline.get("stopGraceSec")
    if isinstance(grace, int) and not isinstance(grace, bool) and 1 <= grace <= 30:
        record["grace"] = float(grace)  # the grace the engine states for THIS deadline, not only its handshake's
    if not _whole(deadline):
        return
    local = clock.to_local(deadline["at"]) if clock is not None else None
    record["confirmed"] = {"at": str(deadline["at"]), "local": local, "revision": deadline["revision"],
                           "read": time.time(), "margin": getattr(clock, "margin", None), "grace": record.get("grace")}
    if record.get("state") != "terminal":
        record["state"] = "confirmed"
    _session_policy.settle_startup_confirmation(record, deadline, local, _epoch)


def _whole(snapshot: Any) -> bool:
    """Whether a snapshot names a deadline whole: a readable ``at`` and a revision (a whole number from 0)."""
    if not isinstance(snapshot, Mapping):
        return False
    revision = snapshot.get("revision")
    return _epoch(snapshot.get("at")) is not None and type(revision) is int and revision >= 0


def earliest(record: Mapping[str, Any], now: float) -> float:
    """Latest moment this record may ask for, never past the session's original bound."""
    return _session_policy.earliest_target(record, now, PERIOD_SEC)


def _contact(record: dict, gateway: Any) -> None:
    """The engine answered: unreachable or refused is past, and the card names the stop boundary it declares now."""
    for key in ("unreachable_since", "unreachable_code", "refused_code"):
        record.pop(key, None)
    record["boundary"] = str(getattr(gateway, "deadline_boundary", "") or "") if getattr(
        gateway, "deadline_capable", False) else ""


def _settle_asked(record: dict) -> str:
    """Settle only by a whole current snapshot, not by elapsed time; see ``_look``."""
    asked, confirmed = record.get("asked"), record.get("confirmed") or {}
    if not isinstance(asked, Mapping):
        return ""
    base = int(asked.get("revision") or 0)
    revision = confirmed.get("revision") if type(confirmed.get("revision")) is int else base
    if revision <= base and record.get("deadline_state") not in (ENFORCING, EXPIRED, CLOSED):
        return ""
    outcome = "landed" if _receipt(confirmed, asked, require_state=False) else "past" if revision <= base + 1 else "unknown"
    _record_set(record, asked, outcome)
    _drop_ask(record, outcome)
    return outcome


def _record_set(record: dict, asked: Mapping[str, Any], outcome: Optional[str]) -> None:
    if outcome and outcome != "landed" and isinstance(prior := asked.get("prior"), Mapping) and _receipt(
            record.get("confirmed"), prior, require_state=False):
        _record_set(record, prior, "landed")  # what it superseded holds that end: in effect, whichever of them left
    if not outcome or not asked.get("policy"):
        return
    if outcome == "landed":  # actual engine policy, even when a later press is still outstanding
        record.update(policy=asked["policy"], finish_until=asked.get("finish_until"), policy_at=record["confirmed"]["read"])
    change, press = record.get("change"), record.get("press_id")
    if not isinstance(change, Mapping) or not (asked.get("press_id", asked.get("id")) == press if press else change.get(
            "state") == "unconfirmed" and all(change.get(key) == asked.get(key) for key in ("policy", "finish_until"))):
        return  # for legacy rows only the unresolved projection of their sole saved ask may settle
    if outcome == "landed":
        record.pop("change", None)
    else:  # the engine moved on without it: the latest press goes once more (``moved``), then says what reads prove
        state, code = ("unconfirmed", "moved") if press and outcome != "ended" and change.get("code") != "moved" else {
            "past": ("not_applied", "not_landed"), "unknown": ("unknown", "moved"), "ended": ("unknown", "ended")}[outcome]
        record["change"] = {**change, "state": state, "code": code}


def _drop_ask(record: dict, outcome: Optional[str] = None, *, unsent: Any = None, refusal: Any = None) -> Any:
    if unsent is not None and record.get("asked") != unsent:
        return False  # retiring an ask proven never sent or refused: only that very ask
    if isinstance(asked := record.pop("asked", None), Mapping):
        record.update(_settled=_ask_key(asked), _set_result=outcome)
        prior = asked.get("prior") if unsent is not None and isinstance(asked.get("prior"), Mapping) else None
        if prior is not None:  # what it superseded may land as before
            record["asked"] = dict(prior)
        _session_policy.settle_press_refusal(record, asked, prior, refusal, _NOTHING_TO_RENEW)


def _receipt(answer: Any, asked: Mapping[str, Any], *, require_state: bool = True) -> bool:
    if not isinstance(answer, Mapping) or (require_state and answer.get("state") not in DEADLINE_STATES):
        return False
    revision, at, wanted = answer.get("revision"), _epoch(answer.get("at")), _epoch(asked.get("at"))
    return (type(revision) is int and revision == int(asked.get("revision") or 0) + 1 and at is not None
            and at == wanted)


def _unclear(exc: Any) -> bool:
    """Whether a PATCH needs read-back: a lost or unusable answer, or failure without a typed refusal."""
    from ouroboros.transport_custody import is_pre_dispatch_transport_failure

    status = int(getattr(exc, "status_code", 0) or 0)
    return (exc.code == "run_deadline_outcome_unknown" or 200 <= status < 300
            or (status >= 500 and exc.code != "run_deadline_record_unavailable")
            or (not status and not is_pre_dispatch_transport_failure(exc)))


# --- reading and changing the engine's deadline --------------------------------------------------------------------

def _timed(gateway: Any, method: str, path: str, **kwargs: Any) -> Dict[str, Any]:
    """One deadline request; its own ``serverNow`` and round trip refresh the gateway's clock."""
    sent = time.time()
    answer = gateway._request(method, path, **kwargs)
    previous = getattr(gateway, "deadline_clock", None)
    fresh = measure(answer if isinstance(answer, Mapping) else {}, sent, time.time(),
                    grace=float(getattr(previous, "grace", 0.0) or 0.0))
    if fresh is not None:
        gateway.deadline_clock = fresh
    return answer


def read_remote(gateway: Any, run_id: str) -> Dict[str, Any]:
    """The run's deadline snapshot ``{at, revision, serverNow, state, stopGraceSec, inheritedFrom}``."""
    return _timed(gateway, "GET", f"/v2/runs/{run_id}/deadline")


def set_remote(gateway: Any, run_id: str, at: str, revision: int) -> Dict[str, Any]:
    return _timed(gateway, "PATCH", f"/v2/runs/{run_id}/deadline", json_body={"at": at, "expectedRevision": revision})


# An answer older than the contract's own words names the run's state; its terminal words end the record the same way.
_RUN_ENDED = frozenset({"completed", "failed", "cancelled", "canceled", "interrupted"})
_NOTHING_TO_RENEW = frozenset({"run_deadline_closed", "run_deadline_absent"})  # a finished run, with a deadline or not
# Refusals of a start that accepted nothing (run-deadline/1), when they name no job: definitely not running there.
START_UNACCEPTED = frozenset({"run_deadline_unsupported", "run_deadline_passed"})
# A start's refusals that prove no non-admission: an accepted start its deadline ended; a record not saved, or not read
# for an accepted start's receipt (Claudexor ``heldDeadline``).
START_UNPROVEN = frozenset({"run_deadline_expired", "run_deadline_record_unavailable"})


def read_after_start(gateway: Any, run_id: str) -> Optional[Dict[str, Any]]:
    """A start's receipt without its ``deadline``: the engine's own snapshot, ``None`` when it shows none (404) or
    cannot answer now. The start stands either way; this record's own deadline holds until a renewal reads one."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    try:
        answer = read_remote(gateway, run_id)
    except ClaudexorUnavailable:
        return None
    return dict(answer) if isinstance(answer, Mapping) and "at" in answer else None


def _ended(record: dict, why: str, root: Any) -> str:
    record["state"], record["ended"] = "terminal", why
    _drop_ask(record, "ended")  # the ask can no longer land, but may have applied before the end
    _save(record, root)
    return "terminal"


def _refusal(record: dict, exc: Any, clock: Any, root: Any) -> str:
    """What a typed refusal of a read or change says of the record (any other error is saved and re-raised): the run
    finished, its deadline came (``context.deadline`` says stopping or ended; its ``at`` is enforced, even beside a
    newer revision), or the engine could not save it (the next pass asks again)."""
    code = str(getattr(exc, "code", "") or "")
    _confirm(record, snapshot(exc), clock)
    state = record.get("deadline_state")
    if code in _NOTHING_TO_RENEW or (code == "run_deadline_expired" and state in (EXPIRED, CLOSED)):
        return _ended(record, EXPIRED if state == EXPIRED else CLOSED, root)
    if code == "run_deadline_expired":
        record["deadline_state"] = outcome = ENFORCING if state != "unknown" else "unknown"
    elif code == "run_deadline_record_unavailable":
        record["record_unavailable"], outcome = time.time(), "record_unavailable"
    else:
        _save(record, root)
        raise exc
    _save(record, root)
    return outcome


def _next_ask(saved: Mapping[str, Any], record: dict, clock: ServerClock, now: float, pressed: bool, ask_id: str) -> str:
    """What may leave while ``saved`` is unsettled at the engine's revision ("": nothing yet): a registered press as
    itself (``press``); for a renewal its exact command again (``exact``), else once the latest authority (``again``)."""
    press, policy = record.get("press_id"), saved.get("policy")
    if (record.get("deadline_origin") == "inherited" or type(saved.get("revision")) is not int
            or saved["revision"] != _revision(record)):
        return ""
    if pressed:
        return "" if _ask_key(saved) == ask_id else "press"
    if saved.get("press_id") != press:
        return "again"
    if saved.get("replayed") or (policy and (not press or (record.get("change") or {}).get("state") != "unconfirmed")):
        return ""
    if policy:  # a deferred press belongs to press_id even when renewal assigned the command its own id
        record = {**record, "policy": policy, "finish_until": saved.get("finish_until")}
    elif saved.get("finish_until") is not None or (not press and float(record.get("policy_at") or 0)
            and not (type(sent := saved.get("sent")) in (int, float) and math.isfinite(sent)
                     and sent >= float(record["policy_at"]))):
        return ""  # an older automatic ask cannot cross an already-confirmed legacy choice
    at, local, target = _epoch(saved.get("at")), saved.get("local"), earliest(record, now)
    return "exact" if isinstance(saved.get("at"), str) and at is not None and (local is None or (
        type(local) in (int, float) and math.isfinite(local) and local <= target)) and now + clock.offset < at <= (
        _epoch(clock.to_server(target if local is None else local)) or 0) else "again"


def _claim_ask(gateway: Any, record: dict, before: tuple, asked: dict, replay: bool, root: Any) -> str:
    """Record the send if nothing relevant changed during the engine read. No network under the folder lock."""
    with _held(root):
        status, fresh = _load(str(record["invocation_id"]), root)
        if fresh is None:
            raise RecordUnwritten(status)
        held = fresh.get("asked")
        if str(fresh.get("run_id") or "") != record["run_id"] or not bound_to(fresh, gateway.engine_ref):
            return "unbound"
        settled = record.get("_startup_settled")
        allowed_before = (before, (*settled, *before[2:])) if isinstance(settled, tuple) else (before,)
        word = ("terminal" if fresh.get("state") == "terminal" else "stopping" if _stopped(fresh, root) else
                "conflict" if (_revision(fresh) > _revision(record) or fresh.get("press_id") != record.get("press_id")
                               or tuple(fresh.get(k) for k in _POLICY_KEYS) not in allowed_before
                               or (replay and not held)) else
                "pending" if (held != record.get("asked") if replay else
                              _ask_key(held) not in ("", record.get("_settled"), _ask_key(asked.get("prior")))) else "")
        if not word:
            record["asked"] = {**asked, "replayed": True} if replay else asked
        _write(record, root, keys=_APPLY_KEYS if word else (*_APPLY_KEYS, "asked"))
        return word


def apply(gateway: Any, record: dict, *, now: Optional[float] = None, explicit: bool = False, root: Any = None,
          policy: Optional[Tuple[str, Optional[float]]] = None, ask_id: str = "") -> str:
    """Read then set one deadline by engine CAS, never a child's inherited deadline or a stopped session's.
    Explicit changes belong to a registered press; recovery reads first, then resends or replaces as ``_next_ask`` says."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    if record.get("state") == "terminal":
        return "terminal"
    if not (run_id := str(record.get("run_id") or "")) or not bound_to(record, getattr(gateway, "engine_ref", None)):
        return "unbound"
    if policy and (not ask_id or ask_id != record.get("press_id")):
        return "conflict"
    recovered = False
    for _ in range(2):
        before = tuple(record.get(k) for k in _POLICY_KEYS)
        clock = getattr(gateway, "deadline_clock", None)
        if outcome := _look(gateway, record, clock, root):
            return outcome
        clock, confirmed, saved = getattr(gateway, "deadline_clock", None), record["confirmed"], record.get("asked")
        replay = isinstance(saved, Mapping)
        if clock is None or (not replay and record.get("deadline_origin") == "inherited"):
            _save(record, root)
            return "clock_unknown" if clock is None else "inherited" if explicit or policy else "kept"
        now_ts = time.time() if now is None else now
        clock = ServerClock(clock.offset, clock.margin, max(clock.grace, float(record.get("grace") or 0)))
        mode = at = ""
        pending = None if policy or not (record.get("press_id") and (change := record.get("change") or {}).get(
            "state") == "unconfirmed") else (change.get("policy"), change.get("finish_until"))
        try:  # what may leave while an ask is unsettled (``_next_ask``), and the end it asks for in server time
            mode = _next_ask(saved, record, clock, now_ts, explicit or policy is not None, ask_id) if replay else ""
            choice = policy or pending  # while pending, the latest press carries every set: its limit is never outgrown
            target = earliest({**record, "policy": choice[0], "finish_until": choice[1]} if choice else record, now_ts)
            at = clock.to_server(target)
        except (ValueError, OverflowError, OSError):
            pass  # an end unsaid in server time: no new set leaves (``clock_unknown``), an unsettled one stays
        if replay and not mode:
            _save(record, root)
            return "pending"
        if mode == "exact":
            asked = dict(saved)
        else:
            current_local = None if confirmed.get("local") is None else float(confirmed["local"]) + clock.grace
            if (not (explicit or mode or pending) and current_local is not None and current_local <= target + SLACK_SEC and
                    (current_local - now_ts >= float(record.get("period_sec") or PERIOD_SEC)
                     or target <= current_local + SLACK_SEC)):
                _save(record, root)
                return "set" if recovered else "kept"
            if not at or (_epoch(at) or 0) <= now_ts + clock.offset:
                _save(record, root)
                return "clock_unknown" if not at else "run_deadline_passed"
            asked = {"id": ask_id or uuid.uuid4().hex[:12], "at": at, "local": target,
                     "revision": confirmed["revision"], "sent": time.time(), "press_id": record.get("press_id"),
                     **({"policy": choice[0], "finish_until": choice[1]} if choice else {}),
                     **({"prior": {k: v for k, v in saved.items() if k != "prior"},
                         "replayed": not policy and not (pending and saved.get("press_id") != record.get("press_id"))}
                        if mode else {})}
        replay = mode == "exact"
        if word := _claim_ask(gateway, record, before, asked, replay, root):
            return word
        key = str(record["invocation_id"])
        status, fresh = _load(key, root)  # after unlocking, before sending; bytes already on the wire are outside this barrier
        if fresh is None:
            raise RecordUnwritten(status)
        if (stopping := _stopped(fresh, root)) or fresh.get("state") == "terminal" or (
                fresh.get("press_id") != record.get("press_id") or fresh.get("asked") != record["asked"]):
            if not replay:
                with suppress(RecordUnwritten):  # keep uncertainty when we cannot safely retire the reservation
                    _update(key, root, lambda row: _drop_ask(row, unsent=asked), wait=False)
            return "stopping" if stopping else "terminal" if fresh.get("state") == "terminal" else "conflict"
        answer: Any = None
        try:
            answer = set_remote(gateway, run_id, asked["at"], asked["revision"])
        except ClaudexorUnavailable as exc:
            if not (_unclear(exc) or (replay and exc.code in ("run_deadline_revision_conflict", "run_deadline_passed"))):
                if replay:
                    return _refusal(record, exc, clock, root)
                if _update(key, root, lambda row, reason=exc: _drop_ask(row, unsent=asked, refusal=reason)):
                    _drop_ask(record, unsent=asked, refusal=exc)  # any superseded ask stays unsettled here as on disk
                    if exc.code == "run_deadline_revision_conflict" and not explicit and not policy:
                        continue
                    return _refusal(record, exc, clock, root)
                # A twin recovery already claimed it (or settled it). Read what the engine actually did.
        receipt = answer if _receipt(answer, asked) else None
        settled = _look(gateway, record, clock, root, settling=True, current=receipt, when=now_ts if receipt else None)
        if not (replay and not asked.get("policy") and settled == "set") or stop_wanted(record, root):
            return settled
        recovered = True
    return "conflict"


def _look(gateway: Any, record: dict, clock: Any, root: Any, *, settling: bool = False,
          current: Any = None, when: Optional[float] = None) -> str:
    """Read once (or accept an exact PATCH receipt). Incomplete or older armed snapshots confer no authority.
    A settling read is observation only: the exact next revision and deadline prove landing; another end at that
    revision rules it out; a later revision leaves its earlier effect unknown. At its own revision it may land yet."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    if current is None:
        try:
            current = read_remote(gateway, str(record.get("run_id") or ""))
        except ClaudexorUnavailable as exc:
            return _refusal(record, exc, clock, root)
    current = current if isinstance(current, Mapping) else {}
    word = str(current.get("state") or "")
    ended = word in (EXPIRED, CLOSED) or word in _RUN_ENDED
    if not ended and (not _whole(current) or current["revision"] < _revision(record)):
        return "unconfirmed" if settling else "unknown"
    _contact(record, gateway)
    _confirm(record, current, getattr(gateway, "deadline_clock", None) or clock)
    settled = _settle_asked(record)
    landed = settling and settled == "landed" and (word == ARMED or when is not None)
    if landed:
        record["renewed"] = time.time() if when is None else when
        record.pop("record_unavailable", None)
    if ended:
        return _ended(record, word, root)  # "interrupted" (an engine restart ended it) is said so; nothing restarts it
    if word == ARMED and not settling:
        return ""
    _save(record, root)
    return ("set" if landed else {"past": "conflict", "unknown": "moved"}.get(settled, "unconfirmed")
            if word == ARMED or landed else ENFORCING if word == ENFORCING else "unknown")


def _stopped(fresh: Mapping[str, Any], root: Any) -> bool:
    """Panic, an owed or asked stop (including its live marker), or a marker we cannot read."""
    return _panicked(root) or bool(fresh.get("owed_stop") or fresh.get("stop_requested")
                                   or fresh.get("_intents_unknown"))


def stop_wanted(record: Mapping[str, Any], root: Any = None) -> bool:
    """Reread the live stop intents; if the record cannot be read now, its permission never grows."""
    status, fresh = _load(str(record.get("invocation_id") or ""), root)
    return status != "ok" or _stopped(fresh, root)


def note_stop_requested(run_id: str, *, engine_ref: Any = None, root: Any = None, wait: bool = True) -> str:
    """A Stop of one remote run on the engine ``engine_ref`` names, recorded before its cancel is sent, locally and
    never at the engine: first in the session's live marker (no lock), then in its record (``wait=False``, Panic's
    step: no writer is waited for). Returns ``recorded`` (in its record), ``marked`` (in the marker alone: every read
    carries it, so still nothing lengthens the run), ``unrecorded`` (neither: a renewal may lengthen it until its
    cancel lands) or ``no_permission`` (no permission of this run on that engine and store is recorded here: none
    renews it; nothing was written)."""
    said = []
    for found in _bound(str(run_id), engine_ref, root):
        invocation, marked = str(found["invocation_id"]), True
        try:
            _mark(root, _path(invocation, root).stem, "stop")
        except OSError:
            marked = False
        try:
            written = _update(invocation, root, lambda record: record.update(
                stop_requested=record.get("stop_requested") or time.time()), wait=wait)
        except RecordUnwritten:
            written = False
        said.append("recorded" if written else "marked" if marked else "unrecorded")
    return next((word for word in ("unrecorded", "marked") if word in said), "recorded") if said else "no_permission"


def accepted_job(exc: Any, store: str = "") -> Tuple[str, str, str]:
    """``(job id, its state, relation)`` of the job a refused start's answer names as accepted (``context.jobId``
    first, the receipt's own ``jobId`` beside it). ``relation``: ``ours`` when the answer names ``store``, the engine's
    and known; ``foreign`` when it names another; ``unconfirmed`` when either store is not named; '' without a job.
    Only a read of its own store confirms an unconfirmed job (``remote_stops.locate_started``)."""
    body = getattr(exc, "problem", None)
    body = body if isinstance(body, Mapping) else {}
    context = body.get("context") if isinstance(body.get("context"), Mapping) else {}
    job = str(context.get("jobId") or body.get("jobId") or "")
    if not job:
        return "", "", ""
    named = str(context.get("storeId") or body.get("storeId") or "")
    relation = "unconfirmed" if not (named and store) else "ours" if named == store else "foreign"
    return job, str(context.get("state") or body.get("state") or ""), relation


def start_proven_unrun(exc: BaseException, *, recovering: bool = False) -> bool:
    """Only the fresh gateway's local no-send or canonical non-admission receipt can retire a start.

    An answer naming a job is never that proof. Recovery cannot close an earlier unknown with this call's refusal.
    """
    return not recovering and (getattr(exc, "unsent", False) is True
                               or getattr(exc, "definite_refusal", False) is True) and not accepted_job(exc)[0]


def start_refusal(invocation_id: str, exc: Any, *, root: Any = None, store: str = "", engine_ref: Any = None, at: Any = None) -> bool:
    """A remote start's POST its engine refused under a deadline code, on the engine of ``store``: its words and what
    the answer proves. ``True`` only for a refusal that accepted nothing (``START_UNACCEPTED``, naming no job) whose
    end landed on this POST's own record (``close``): then ``definite_refusal`` lets the caller close it. Every other one is
    ``False``: the start stays as unknown as a lost answer, its key never sent again, its accepted work read on its
    store (``delegate_accepted.accepted_after_refusal``). Only a ``409 run_deadline_expired`` naming a job of this very
    store (``accepted_job``: ``ours``) says it was accepted, and only that job's own terminal state says its deadline
    ended it (its record then ends as it did, ``deadline_before_run``). Any other says it is not confirmed, with no
    stage. A job not of another store is kept with the state its answer gave and the store that confirms it, for later
    reads and words (``remote_stops.kept_answer``): no binding, and apart from the record's one end, which a terminal
    read of the run custody binds rewrites (``_end_as``). ``False`` and no words for any other code."""
    code = str(getattr(exc, "code", "") or "")
    if code not in START_UNACCEPTED and code not in START_UNPROVEN:
        return False
    from ouroboros.delegate_custody import TERMINAL_STATES

    job, state, relation = accepted_job(exc, store)
    name = str((read(invocation_id, root) or {}).get("connection") or "that computer")
    definite = code in START_UNACCEPTED and not job
    confirmed = code == "run_deadline_expired" and relation == "ours"
    ended = confirmed and state in TERMINAL_STATES  # its job's own terminal state, never the code alone
    words = _START_REFUSALS[code] if definite or ended else _start_accepted if confirmed else _start_unconfirmed
    exc.args = (f"{words(name)} ({code})",)
    named = {"accepted_job": job, "accepted_state": state, "accepted_store": store if confirmed else ""}
    if not definite and not ended:
        if job and relation != "foreign":  # still live or unconfirmed: kept for its store's next read, ends nothing
            try:
                _update(invocation_id, root, lambda record: False if record.get("accepted_job") not in (
                    None, "", job) else record.update(named))
            except RecordUnwritten:
                log.warning("Remote start %s: the job its refusal named could not be kept", invocation_id,
                            exc_info=True)
        return False
    end = {"ended": code} if definite else {"ended": state, "end_cause": "deadline_before_run", **named}
    def close(record: dict) -> Any:  # only this POST's own live record (its engine and store, mark ``at``), no bound work
        return (not definite or bool(record.get("invocation_id") == invocation_id and at and record.get("requested_at") == at
            and (record.get("posted") or 0) > 0 and bound_to(record, engine_ref) and record.get("state") != "terminal"
            and not (record.get("run_id") or record.get("accepted_job")))) and (
            _confirm(record, snapshot(exc), None) or record.update(state="terminal", **end))
    try:
        written = _update(invocation_id, root, close)
    except RecordUnwritten:  # its record stays a start that may run: never renewed without a run id
        written = False
        log.warning("Remote start %s: its refusal could not be recorded", invocation_id, exc_info=True)
    exc.definite_refusal = definite and written  # only its own saved end proves that nothing was accepted
    exc.args = exc.args if written or not definite else (f"{exc.args[0]} Its end was not confirmed saved here.",)
    return exc.definite_refusal


_START_REFUSALS = {
    "run_deadline_unsupported": lambda name: (
        f"The engine on {name} keeps no deadline there ({CAPABILITY} is declared on Linux servers only in this "
        "version), so it accepted nothing. Updating it does not help: remote sessions need a Linux server."),
    "run_deadline_passed": lambda name: (
        f"This session's deadline (its own, or the one it inherits) had already passed when {name} received it, so "
        "nothing was accepted. A new start gets a new deadline."),
    "run_deadline_expired": lambda name: (
        f"{name} accepted this session, and its deadline ended it there before a run was bound. It is not sent "
        "again; a new start gets a new deadline."),
}


def _start_unconfirmed(name: str) -> str:
    """The words of a start's refusal that does not confirm what it accepted (``START_UNPROVEN`` without a job of
    this store, or any code naming a job)."""
    return f"Whether {name} accepted this session is not confirmed by its answer; it is not sent again."


def _start_accepted(name: str) -> str:
    """The words of a start a ``409 run_deadline_expired`` naming a job of this very store says was accepted, while
    that job's own state is not terminal or not given: no end is claimed."""
    return f"{name} accepted this session; its answer does not show that it ended there. It is not sent again."


def note_posting(gateway: Any, invocation_id: str, *, root: Any = None,
                 now: Optional[float] = None) -> Dict[str, Any]:
    """Mark the first POST and its refreshed deadline in the same write, after staging."""
    from ouroboros.model_wait import current_model_wait
    from ouroboros.store import StoreError

    clock = getattr(gateway, "deadline_clock", None)  # already measured: no handshake while entering the POST
    if clock is None:
        raise _unsent("remote_engine_clock_unavailable", "The engine's clock is unavailable. Nothing was sent.")
    try:
        with _held(root):
            record = _read_unposted(invocation_id, root)
            if record is None:
                raise RecordUnwritten("absent")
            if not bound_to(record, getattr(gateway, "engine_ref", None)):
                raise _no_replay()
            if record.get("state") == "terminal" or _stopped(record, root):
                raise _unsent("remote_start_stopped", "The session stopped during staging. Nothing was sent.")
            stamp = time.time() if now is None else now
            at, target = _start_at(clock, record, stamp)
            record.update(posted=stamp, requested_at=at, requested_local=target)
            _write(record, root)
    except (RecordUnwritten, UnicodeError) as exc:  # ``UnicodeError``: a Panic input that is not text (``_stopped``)
        raise _unsent("remote_permission_unwritten", f"This start's permission was not confirmed saved "
                      f"({getattr(exc, 'reason', type(exc).__name__)}). Nothing was sent.") from exc
    owner = current_model_wait()  # copied into the start worker; the staging handoff was not the POST
    try:  # a stop state that cannot be read now is unknown, never a stop or a Panic: nothing goes out meanwhile
        stop = owner and (owner.control_reason(strict_current=True) or owner.pre_dispatch_pause()) or stop_wanted(record, root)
    except (StoreError, OSError, UnicodeError) as exc:
        raise _unsent("remote_start_control_unreadable", "A stop state (the task's, or the installation's Panic input) "
                      "could not be read. Nothing was sent.", posted=stamp) from exc
    if stop:
        raise _unsent("remote_start_stopped", "The session stopped before its POST. Nothing was sent.", posted=stamp)
    return {"at": at}


def end_cause(summary: Any) -> str:
    """Why a run ended, as ``GET /v2/runs/:id`` says it of a deadline, never from a clock: ``deadline_queued`` when the
    engine's typed failure of a job its deadline ended (``cancelled``, ``code`` null) names the stage ``queued``:
    nothing ran; ``deadline_before_run`` when it names ``preparing``, or the job's own ``errorCode`` says its deadline
    ended it before a run was bound; ``deadline`` when a run's own failure names the deadline, or names a run's phase
    beside its reason; ``deadline_ended`` when the reason alone says it (no stage proven: an optional ``startedAt``
    proves none); else ''. A Stop or any other end, whatever its stage, is ''."""
    if not isinstance(summary, Mapping):
        return ""
    failure = summary.get("failure") if isinstance(summary.get("failure"), Mapping) else {}
    error = summary.get("error") if isinstance(summary.get("error"), Mapping) else {}
    phase = str(failure.get("phase") or "")
    coded = "run_deadline_expired" in (summary.get("errorCode"), error.get("code"))  # the job's record: before a run
    ran = failure.get("code") == "run_deadline_expired"  # a run's own failure record names it
    reasons = [summary.get("reason")] + [part.get("reason") for key in ("outcomeFacts", "facts")
                                         if isinstance(part := summary.get(key), Mapping)]
    if not (coded or ran or "run_deadline_expired" in reasons):
        return ""
    if failure.get("category") == "cancelled" and failure.get("code") is None and phase in ("queued", "preparing"):
        return "deadline_queued" if phase == "queued" else "deadline_before_run"
    if coded:
        return "deadline_before_run"
    return "deadline" if ran or phase not in ("", "unknown") else "deadline_ended"


def _end_as(record: dict, state: str, cause: str) -> Any:
    """``record`` ended as its run's read says. A read that proves no deadline stage keeps the deadline cause the
    record already holds (its start's own answer, or an earlier read, named it); ``False`` when nothing changes."""
    held = str(record.get("end_cause") or "")
    if cause in ("", "deadline_ended") and held.startswith("deadline"):
        cause = held
    if (record.get("ended"), held) == (state, cause):
        return False
    record.update(state="terminal", ended=state, end_cause=cause)
    return None


def note_run_end(run_id: str, summary: Any, *, engine_ref: Any = None, root: Any = None) -> None:
    """A remote run's detail as a read on ``engine_ref``'s engine found it terminal: its record (``_bound``) ends with
    the engine's word and, for a deadline, whether the run had begun (``end_cause``)."""
    from ouroboros.delegate_custody import TERMINAL_STATES

    state = str((summary or {}).get("state") or "") if isinstance(summary, Mapping) else ""
    if not run_id or state not in TERMINAL_STATES:
        return
    cause = end_cause(summary)
    for found in _bound(str(run_id), engine_ref, root)[:1]:
        try:  # never in the read's way: a record busy now is ended by the next renewal's read of its deadline
            _update(str(found["invocation_id"]), root, lambda record: _end_as(record, state, cause))
        except RecordUnwritten:
            log.warning("Remote run %s ended; its permission record could not say so now", run_id, exc_info=True)


def change_policy(invocation_id: str, policy: str, *, finish_until: Optional[float] = None, root: Any = None,
                  gateway_for=None) -> Dict[str, Any]:
    """Record the owner's choice before connecting; until the engine confirms it the previous policy stays in view and
    renewals carry the choice. ``pending``/``unreachable`` sent nothing, ``unconfirmed`` may land, ``moved`` may have
    applied before another revision. Stop, Panic, an ended run and an unproved engine are refused. An unreadable record
    after a failed attempt raises ``RecordUnwritten`` instead of claiming whether it sent."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    if policy not in (POLICY_STOP, POLICY_FINISH):
        raise ValueError("policy must be stop or finish_until")
    wanted, ask_id = (policy, finish_time(finish_until, future=True) if policy == POLICY_FINISH else None), uuid.uuid4().hex[:12]
    record: dict = {}
    def validate(row: dict) -> None:
        if row.get("_intents_unknown"):
            raise RecordUnwritten("unreadable")
        if why := ("This session has ended there; there is nothing to change" if row.get("state") == "terminal" else
                   "This session's stop was asked; its permission is never lengthened again" if _stopped(row, root) else
                   "This session's start has not been answered yet; there is no run to change" if not row.get("run_id") else
                   "This session's record does not prove the engine and store it runs on; it is shown, never changed"
                   if not bound_to(row, row.get("engine_ref")) else ""):
            raise ValueError(why)
    def register(row: dict) -> None:
        validate(row)
        row.update(press_id=ask_id, change={"policy": wanted[0], "finish_until": wanted[1], "at": time.time(),
                                           "state": "unconfirmed", "code": ""})
        record.update(row)
    try:
        if not _update(invocation_id, root, register):
            raise ValueError("No remote session is recorded under this id")
    except RecordUnwritten as exc:
        if exc.reason == "unreadable":
            raise
        if current := read(invocation_id, root):
            validate(current)  # a Stop is visible even when the record's writer lock is busy
        return {"outcome": "record_busy", "code": exc.reason, "message": str(exc)}
    code, message = "", ""
    try:
        gateway = (gateway_for or _gateway_for)(record)
    except ClaudexorUnavailable as exc:
        outcome, code, message = "unreachable", exc.code, str(exc)
    else:
        try:
            outcome = apply(gateway, record, explicit=True, root=root, policy=wanted, ask_id=ask_id)
        except (ClaudexorUnavailable, RecordUnwritten) as exc:
            status, fresh = _load(invocation_id, root)
            if fresh is None:  # whether this press left is unknown here: said neither sent nor not applied
                raise RecordUnwritten(status) from exc
            answered = isinstance(exc, ClaudexorUnavailable)  # unconfirmed only while this press's own set is held
            outcome = ("unconfirmed" if (fresh.get("asked") or {}).get("id") == ask_id else "refused" if answered and
                       exc.status_code >= 400 else "unreachable" if answered else "record_busy")
            code, message = str(getattr(exc, "code", "") or getattr(exc, "reason", "")), str(exc)
        finally:
            gateway.close()
    if outcome != "set":
        def say(fresh: dict) -> Any:
            change = fresh.get("change") or {}
            if fresh.get("press_id") != ask_id or not change or change.get("code"):
                return False  # a later press or a settlement already spoke
            final = outcome in ("stopping", "terminal", "inherited", "unbound", "run_deadline_passed", "refused") and (
                code != "run_deadline_revision_conflict")  # else it still goes: renewals carry the latest press
            state = "unknown" if outcome == "moved" else "not_applied" if final else "unconfirmed"
            change.update(code=code or outcome, state=state)
            return None
        try:
            _update(invocation_id, root, say)
        except RecordUnwritten:
            log.warning("The press on remote session %s could not be kept on its card", invocation_id, exc_info=True)
    current = read(invocation_id, root)  # as it stands now: one unreadable or gone meanwhile gives no card facts
    return {"outcome": outcome, **({"view": view(current)} if current is not None else {}),
            **({"code": code, "message": message[:400]} if code else {})}


def _gateway_for(record: Mapping[str, Any]) -> Any:
    from ouroboros.remote_engines import bound_gateway

    return bound_gateway(record.get("engine_ref") or {"connection": record.get("connection")})


def _panicked(root: Any = None) -> bool:
    from ouroboros import config
    from ouroboros.server_control import panic_termination_requested  # this process's Panic, before its flag lands
    from ouroboros import installation_stop

    return panic_termination_requested() or bool(installation_stop.panic_input(
        root if root is not None else config.DATA_DIR))


def mark_owed(root: Any = None, connections: Optional[Iterable[str]] = None) -> int:
    """Panic: every live record (of ``connections``; one that cannot be read, whatever its computer) owes its stop,
    written in its live marker without any lock, so no writer and no engine is waited for; none is renewed again, and
    every later read and write of the record carries it. A marker that cannot be written raises ``RecordUnwritten``
    once the others are marked: a boot then keeps its Panic input, whose flag stops every renewal meanwhile
    (``remote_stops.record_owed_stops``)."""
    names, count, failed = None if connections is None else set(connections), 0, ""
    for record in live_records(root, tidy=False):
        if record.get("owed_stop") or not (names is None or record.get("unreadable")
                                           or record.get("connection") in names):
            continue
        try:
            _mark(root, _path(str(record["invocation_id"]), root).stem, "owed")
            count += 1
        except OSError as exc:
            failed = failed or f"marker {type(exc).__name__}"
    if failed:
        raise RecordUnwritten(failed)
    return count


def renew_due(root: Any = None, *, now: Optional[float] = None, gateway_for=None) -> Dict[str, str]:
    """One pass of the renewal rhythm over the live index, never the history: every started record bound to its
    engine and store (else ``unbound``, no engine asked), without a stop owed, nothing after Panic. A computer that
    does not answer leaves its records as they were (the engine's deadline still holds) and is noted unreachable; a
    record that cannot be read or written now waits for the next pass (``record_busy``); no older copy stands in.
    A failed handshake is one reachability observation per exact engine and store during this pass."""
    from ouroboros.execution_domain import engine_key
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    if _panicked(root):
        return {}
    outcomes: Dict[str, str] = {}
    unreachable = {}
    for record in live_records(root):
        key = str(record["invocation_id"])
        if record.get("unreadable") or not record.get("run_id") or stop_wanted(record, root):
            continue
        if not bound_to(record, record.get("engine_ref")):
            outcomes[key] = "unbound"
            continue
        identity = engine_key(record)  # the bound_to test above already proved the whole address and store
        if (code := unreachable.get(identity)) is None:
            try:
                gateway = (gateway_for or _gateway_for)(record)
            except ClaudexorUnavailable as exc:
                unreachable[identity] = code = exc.code
        if code is not None:
            outcomes[key] = _note(record, root, unreachable=code)
            continue
        try:  # no lock spans the engine's answer: ``apply`` looks for a Stop or Panic again as its set leaves
            status, current = _load(key, root)
            if current is None:  # unreadable or gone meanwhile: unknown, and no copy read before answers for it
                raise RecordUnwritten(status)
            outcomes[key] = apply(gateway, current, now=now, root=root)
        except ClaudexorUnavailable as exc:  # the engine's typed answer is kept by its code, never taken for an outage
            answered = exc.status_code >= 400 and getattr(exc, "problem", None) is not None
            outcomes[key] = _note(record, root, **({"refused": exc.code} if answered else {"unreachable": exc.code}))
        except RecordUnwritten:
            outcomes[key] = "record_busy"
        finally:
            gateway.close()
    return outcomes


def _note(record: Mapping[str, Any], root: Any, *, unreachable: str = "", refused: str = "") -> str:
    """Whether its computer answers, said on its card: unreachable (since when, by which code) or a renewal refused by
    a code this Mac has no rule for. Its last confirmed deadline holds either way."""
    with suppress(RecordUnwritten):  # the next pass says it again
        _update(str(record["invocation_id"]), root, lambda fresh: fresh.update(
            {"refused_code": str(refused)[:80], "unreachable_since": None} if refused else
            {"unreachable_since": fresh.get("unreachable_since") or time.time(), "unreachable_code": unreachable}))
    return refused or unreachable


def view(record: Mapping[str, Any]) -> Dict[str, Any]:
    """What a card says: the policy its engine confirmed and the owner's last press it did not (``change``), the
    confirmed end ("stops no later than": centre of the clock estimate plus that snapshot's margin and stop grace;
    ``null`` when any is unknown or an unsettled set could have moved it), the engine's words of its deadline, why the run
    ended and its stop report, the boundary it declared at the last contact, whether the computer answers and its
    engine runs, and the stop intents recorded here (Panic's owed one, the owner's Stop: never a delivered stop)."""
    confirmed = record.get("confirmed") or {}
    code = str(record.get("unreachable_code") or "")
    pieces = tuple(confirmed.get(key) for key in ("local", "margin", "grace"))
    ends = None if None in pieces or isinstance(record.get("asked"), Mapping) else sum(float(x) for x in pieces)
    change = record.get("change") if isinstance(record.get("change"), Mapping) else _session_policy.pending_startup_change(record)
    return {"computer": str(record.get("connection") or ""), "policy": str(record.get("policy") or POLICY_STOP),
            "finish_until": record.get("finish_until"), "period_sec": int(record.get("period_sec") or PERIOD_SEC),
            "ends_at": ends, "boundary": str(record.get("boundary") or ""),
            "change": None if change is None else {"finish_until": change.get("finish_until"), "at": float(change.get("at") or 0),
                                                   **{k: str(change.get(k) or "") for k in ("policy", "state", "code")}},
            "confirmed": bool(confirmed), "ended": str(record.get("ended") or ""),
            "deadline_state": str(record.get("deadline_state") or ""), "deadline_word": str(record.get("deadline_word") or ""),
            "end_cause": str(record.get("end_cause") or ""),
            "enforcement": record.get("enforcement") if isinstance(record.get("enforcement"), Mapping) else None,
            "unreachable_since": record.get("unreachable_since"), "refused_code": str(record.get("refused_code") or ""),
            "engine_not_running": code == "remote_engine_not_running" and bool(record.get("unreachable_since")),
            "stop_owed": bool(record.get("owed_stop")), "stop_requested": bool(record.get("stop_requested")),
            "started_by": str(record.get("installation_id") or ""),
            "sent": record.get("sent") if isinstance(record.get("sent"), Mapping) else None,
            "returned": record.get("returned") if isinstance(record.get("returned"), Mapping) else None,
            "state": str(record.get("state") or "")}


def maybe_running(record: Mapping[str, Any]) -> bool:
    """Not ended there (by its record or by custody: ``settled``), and started (a run id) or sent without a confirmed
    answer (``posted``), or a session no permission of which can be read (``unknown_session``): it may run there."""
    return not record.get("settled") and (bool(record.get("unreadable")) or (
        record.get("state") != "terminal" and bool(record.get("run_id") or record.get("posted"))))


def promised_end(facts: Mapping[str, Any]) -> Optional[float]:
    """A ``view``'s confirmed end, only where its engine last declared the ``cgroup`` boundary: the engine's
    promise of when its stop is due, never a read end."""
    return facts.get("ends_at") if facts.get("boundary") == "cgroup" else None


def panic_summary(root: Any = None, rows: Optional[List[dict]] = None) -> List[Dict[str, Any]]:
    """The Panic screen per computer (of ``rows``, else ``current_sessions``): sessions that may run there, their stop
    not confirmed, those allowed to finish on their own (a confirmed choice), and the latest promised end. A group
    promises what its weakest member does: one without a promised end (``ends_unknown``) leaves ``latest_end``
    unknown."""
    out: Dict[str, Dict[str, Any]] = {}
    for record in current_sessions(root) if rows is None else rows:
        if not maybe_running(record):
            continue
        name = str(record.get("connection") or "")
        entry = out.setdefault(name, {"computer": name, "unconfirmed": 0, "finishing": 0, "latest_end": None,
                                      "ends_unknown": 0})
        entry["unconfirmed"] += 1
        entry["finishing"] += int(record.get("policy") == POLICY_FINISH)
        end = promised_end(view(record))
        entry["ends_unknown"] += int(end is None)
        entry["latest_end"] = None if entry["ends_unknown"] else max(entry["latest_end"] or end, end)
    return list(out.values())


class Renewer:
    """The renewal rhythm in its own daemon thread: one pass every ``RENEW_EVERY_SEC``, never behind a transfer."""

    def __init__(self, root: Any = None, every: float = RENEW_EVERY_SEC):
        self.root, self.every, self._stop = root, every, threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="remote-permission-renewal", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                renew_due(self.root)  # the live records alone, never the sessions' history
            except Exception:
                log.warning("Remote permission renewal pass failed", exc_info=True)
            self._stop.wait(self.every)

    def stop(self) -> None:
        self._stop.set()


_RENEWER: Optional[Renewer] = None


def start_renewer(root: Any = None) -> Renewer:
    """The process's one renewer (the server's boot). Its first pass reads each engine before it sets anything."""
    global _RENEWER
    if _RENEWER is None:
        _RENEWER = Renewer(root)
        _RENEWER.start()
    return _RENEWER


def ensure_renewer(root: Any = None) -> Optional[Renewer]:
    """The maintenance tick's look: the process's one renewer, started once a record is live (a listing of the live
    index, the first look of a process rebuilding it once), never a read of the sessions' history."""
    return _RENEWER if _RENEWER is not None or not _live_names(root) else start_renewer(root)


assert PERIOD_SEC >= 3 * RENEW_EVERY_SEC, "the period is at least three renewal intervals"

__all__ = ["ARMED", "BOUNDARIES", "CAPABILITY", "CLOSED", "DEADLINE_STATES", "ENFORCING", "EXPIRED", "PERIOD_SEC",
           "POLICY_FINISH", "POLICY_STOP", "RENEW_EVERY_SEC", "RecordUnwritten", "Renewer", "SLACK_SEC",
           "START_UNACCEPTED", "START_UNPROVEN", "ServerClock", "accepted_job", "apply", "bind_found", "bound_to",
           "boundary", "change_policy", "check_start", "current_sessions", "deadline_problem", "declares", "earliest",
           "end", "end_cause", "ensure_renewer", "finish_time", "live_records", "mark_owed", "maybe_running", "measure",
           "note_posting", "note_returned", "note_run_end", "note_started", "note_stop_requested", "note_unsent",
           "panic_summary", "promised_end", "proven_ref", "read", "read_after_start", "records", "renew_due", "require",
           "settled_problem", "snapshot", "start_deadline", "start_proven_unrun", "start_refusal", "start_renewer",
           "stop_wanted", "unknown_session", "view"]

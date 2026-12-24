"""Durable facts of named background jobs, one ``meta`` row per job in ``state/current.sqlite``.

Work that grows with accumulated history (a legacy reconcile, an archive backfill, a
promotion retry) is a named job, not a boot or request step. Its facts live here so that
"once" means once per installation, never once per process: a restart reads the job's
row instead of redoing the work, and a negative result ("scanned, nothing found") is a
fact like any other. A job row is a small JSON document under the ``meta`` key
``job:<name>``; every update is one store transaction, so concurrent writers (the server
and the maintenance child) never interleave half-updates. The health document, the
maintenance child and the tests read the same rows.

Row fields are the job's own; the ones every job keeps are ``state`` (one of ``STATES``),
``updated_at`` and, while it advances, ``cursor``/``done``/``total`` (``total`` is
``None`` when the job cannot know its denominator), plus ``error`` for a failed run and ``last_error``
``{class, at}`` while its last run threw (``maintenance.run``: the state is left as it was). A job
that cannot proceed records ``failed`` with its reason and the inputs it waits on; it is
retried when those inputs change, never by an elapsed-time or attempt-count rule.
"""

from __future__ import annotations

import contextlib
import pathlib
import re
from contextvars import ContextVar
from typing import Any, Dict, Iterable, List, Optional

from ouroboros import store
from ouroboros.utils import utc_now_iso

PREFIX = "job:"
STATES = ("pending", "running", "done", "failed")
_LOCK_NAME = re.compile(r"[a-z][a-z_]{0,47}\.lock")
_LOCK_REFUSALS = ("contention", "permission", "kernel_refused", "identity_unreadable", "name_tier_refused", "unknown")
_REFUSAL: ContextVar[Optional[Dict[str, str]]] = ContextVar("maintenance_lock_refusal", default=None)


def lock_fact(lock: Any, reason: Any) -> Dict[str, str]:
    """The named lock's basename and typed platform refusal, never a path, holder or SQLite wait."""
    if isinstance(lock, str) and _LOCK_NAME.fullmatch(lock) and isinstance(reason, str) and reason in _LOCK_REFUSALS:
        return {"lock": lock, "reason": reason}
    return {}


def observe_refusal(exc: BaseException) -> Dict[str, str]:
    """Keep a caught refusal in this look's or job's report, independently of retry policy."""
    fact = lock_fact(exc.lock_name, exc.reason) if isinstance(exc, store.StoreBusy) else {}
    observed = _REFUSAL.get()
    if observed is not None:
        observed.update(fact)
    return fact


@contextlib.contextmanager
def lock_observation():
    """One ephemeral refusal pair per look or job, including those caught before returning."""
    observed: Dict[str, str] = {}
    token = _REFUSAL.set(observed)
    try:
        yield observed
    finally:
        _REFUSAL.reset(token)


def contention(exc: BaseException) -> bool:
    """A held store or lock leaves the maintenance job due, without recording failure."""
    return isinstance(exc, store.StoreBusy) or getattr(exc, "reason", None) == "contention"


def _key(name: str) -> str:
    name = str(name or "").strip()
    if not name or ":" in name:
        raise ValueError(f"invalid job name: {name!r}")
    return PREFIX + name


def job(root: Any, name: str) -> Optional[Dict[str, Any]]:
    """The job's current row, or ``None`` when it never ran on this root."""
    with store.open_store(pathlib.Path(root), write=False) as txn:
        value = txn.meta(_key(name))
    return dict(value) if isinstance(value, dict) else None


def jobs(root: Any, names: Optional[Iterable[str]] = None) -> Dict[str, Dict[str, Any]]:
    """Job rows keyed by job name: every row of the root (one indexed range read of ``meta``), or
    only the named jobs' rows (the dispatcher's look: a row another owner keeps proportional to
    its own inventory, the drive settlement's verdicts, is not decoded for it)."""
    import json

    keys = None if names is None else [_key(name) for name in names]
    if keys is not None and not keys:
        return {}
    with store.open_store(pathlib.Path(root), write=False) as txn:
        if keys is None:
            rows = txn.conn.execute(
                "SELECT key, value FROM meta WHERE key >= ? AND key < ?", (PREFIX, PREFIX[:-1] + ";"),
            ).fetchall()
        else:
            rows = txn.conn.execute(
                f"SELECT key, value FROM meta WHERE key IN ({','.join('?' * len(keys))})", keys).fetchall()
    out: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        value = json.loads(row["value"])
        if isinstance(value, dict):
            out[str(row["key"])[len(PREFIX):]] = value
    return out


def record(root: Any, name: str, **facts: Any) -> Dict[str, Any]:
    """Merge ``facts`` into the job's row in one write transaction; returns the new row."""
    with store.open_store(pathlib.Path(root), write=True) as txn:
        return record_in(txn, name, **facts)


def record_in(txn: store.Txn, name: str, **facts: Any) -> Dict[str, Any]:
    """``record`` inside the caller's write transaction (a job that records the revision its own write leaves)."""
    state = facts.get("state")
    if state is not None and state not in STATES:
        raise ValueError(f"invalid job state: {state!r}")
    key = _key(name)
    current = txn.meta(key)
    row = dict(current) if isinstance(current, dict) else {}
    row.update(facts)
    row["updated_at"] = utc_now_iso()
    txn.set_meta(key, row)
    return row


def forget_in(txn: store.Txn, name: str, *fields: str) -> Dict[str, Any]:
    """Drop ``fields`` a job no longer keeps on its row, inside the caller's write transaction."""
    key = _key(name)
    current = txn.meta(key)
    row = {field: value for field, value in (current.items() if isinstance(current, dict) else ()) if field not in fields}
    txn.set_meta(key, row)
    return row


def runner_alive(row: Dict[str, Any]) -> Optional[bool]:
    """Whether the process ROW's ``runner`` names (its pid and kernel birth) runs now. ``False`` only on positive
    evidence: no such process, another birth at its pid, or an exited one its parent has not reaped. ``None`` proves
    neither (no runner on the row, a birth that cannot be read): unknown is never life and never an end."""
    from ouroboros.platform_layer import pid_provably_gone
    from ouroboros.process_containment import pid_is_zombie
    from ouroboros.process_identity import process_kernel_birth, process_zombie, same_birth

    runner = row.get("runner")
    pid = runner.get("pid") if isinstance(runner, dict) else None
    if type(pid) is not int or pid <= 0:
        return None
    if pid_provably_gone(pid):  # before any birth read: for a missing pid that one may start ``ps``
        return False
    same = same_birth(runner.get("birth"), process_kernel_birth(pid))
    if not same:
        return same
    zombie = process_zombie(pid)  # macOS answers from the kernel record; elsewhere the platform's own probe
    if zombie is None:
        zombie = pid_is_zombie(pid)
    return not (zombie or pid_provably_gone(pid))


def is_done(root: Any, name: str) -> bool:
    row = job(root, name)
    return bool(row) and row.get("state") == "done"


# ---- a retirer pass's facts: what it released and what it holds, one shape for every retirer -------------
#
# The five retirers (drive settlement, private copies, review checkouts, session scratch, engine
# program copies) and the engine's own retention pass report one shape, the engine's ``GcLastPass`` holds
# (``packages/schema/src/control-gc.ts``): ``{released, holds: [{class, count, example, since}], errors}``.
# A hold is a typed fact about what the pass kept and why (``class``: the retirer's own reason, such as
# ``task_live``, ``child_result_unadopted``, ``owner_keep``, ``task_result_unreadable``), with one example
# and the moment the class was first held in an unbroken run of passes (``since``, carried over while the
# class stays held). Age waits are not holds: a folder inside the retention term is the rule, not a keep.
# The row is written only when the pass is evidence: something released, an error, a hold set that
# differs from the row's, the job's first pass (so a tidy plane never reads "not run") or the first pass
# to return after one threw (``last_error``, which the retirer's wrapper wrote); an unchanged pass writes
# nothing (the rest law, tests/test_cost_contract.py B7), a pass that rested (listed nothing) leaves the row
# as it stands, and a ``partial`` pass (it judged only part of its plane) keeps the row's holds.

HOLD_EXAMPLE_CHARS = 160  # the engine's bound on a hold's example


class Holds:
    """What one pass kept, by class: ``note(class, example)`` per kept item, with its own date (``since``) where the
    retirer knows one, of which the class keeps the oldest; ``rows()`` the hold list, ONE live list kept sorted by
    class, so a report that holds it at its start carries every later note (a pass that returns early still reports
    what it had judged)."""

    def __init__(self, rows: Iterable[Dict[str, Any]] = ()) -> None:  # ROWS: what the lap's passes before it kept
        self._rows: List[Dict[str, Any]] = [dict(row) for row in rows]

    def note(self, hold_class: Any, example: Any = "", since: str = "") -> None:
        key = str(hold_class or "other")
        row = next((row for row in self._rows if row["class"] == key), None)
        if row is None:
            row = {"class": key, "count": 0, "example": str(example or "")[:HOLD_EXAMPLE_CHARS]}
            self._rows.append(row)
            self._rows.sort(key=lambda row: row["class"])
        row["count"] += 1
        if since:
            row["since"] = min(since, row.get("since") or since)

    def rows(self) -> List[Dict[str, Any]]:
        return self._rows

    def __len__(self) -> int:
        return sum(row["count"] for row in self._rows)


def pass_report(released: Any, holds: Any, errors: Any = ()) -> Dict[str, Any]:
    """The one shape: ``released`` a count (or the list of what went), ``holds`` a ``Holds`` or rows,
    ``errors`` the pass's own error strings (item facts belong in ``holds``, as their class)."""
    rows = holds.rows() if isinstance(holds, Holds) else [dict(row) for row in (holds or ())]
    return {"released": len(released) if isinstance(released, (list, tuple, set)) else int(released or 0),
            "holds": rows, "errors": [str(error) for error in (errors or ())]}


def _with_since(holds: List[Dict[str, Any]], previous: Any, now: str) -> List[Dict[str, Any]]:
    """Each hold's ``since``: the retirer's own when it knows one (a record's or marker's time), else the
    row's while its class stayed held, else this pass's time."""
    carried = {str(row.get("class")): row.get("since") for row in (previous or ()) if isinstance(row, dict)}
    return [{**row, "since": row.get("since") or carried.get(row["class"]) or now} for row in holds]


def _hold_set(holds: Any) -> List[tuple]:
    return sorted((str(row.get("class")), int(row.get("count") or 0)) for row in (holds or ()) if isinstance(row, dict))


def record_threw(root: Any, name: str, error: BaseException) -> None:
    """A retirer pass that threw: ``last_error`` ``{class, at}`` on its row (the maintenance child's own shape),
    which Storage and the mind's ``storage`` fact show until a pass of it is recorded again (``record_pass``).
    Best-effort: a store that cannot take the row leaves the caller's log line as the only trace."""
    try:
        record(root, name, last_error={"class": type(error).__name__, "at": utc_now_iso()})
    except Exception:
        return


def record_pass(root: Any, name: str, report: Dict[str, Any], *, event: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Record one retirer pass (a ``pass_report``) as the job ``name``'s row, with ``since`` per hold class,
    when the pass is evidence (the comment above); a pass that rested (``report["rested"]``) or changed
    nothing writes nothing and returns None, and one that judged only part of its plane
    (``report["partial"]``) records what it released and its errors under the row's holds as they stand
    (a job's first pass has no row to keep, so the holds it judged stand until a whole pass).
    A written pass clears ``last_error``. ``event`` names the events.jsonl row written beside the job row,
    with the same facts (the retirer pass's evidence of what moved and what holds) and the report as the
    retirer passes it. The drive settlement passes its layouts' reports with their young drives counted, not
    named (``drive_pass._young_counted``): which drives were young on a pass is logged nowhere."""
    if report.get("rested"):
        return None
    current = job(root, name) or {}
    released = report.get("released")
    released_count = len(released) if isinstance(released, (list, tuple, set)) else int(released or 0)
    first, recovered = current.get("state") is None, "last_error" in current
    judged = current.get("holds") if report.get("partial") and not first else report.get("holds")
    changed = _hold_set(judged) != _hold_set(current.get("holds"))
    if not (released_count or report.get("errors") or changed or first or recovered):
        return None
    now = utc_now_iso()
    holds = _with_since(judged or [], current.get("holds"), now)
    with store.open_store(pathlib.Path(root), write=True) as txn:
        row = record_in(txn, name, state="done", released=released_count, holds=holds,
                        held=sum(int(hold["count"]) for hold in holds),
                        errors=[str(error) for error in (report.get("errors") or ())][:20], pass_at=now)
        if recovered:
            row = forget_in(txn, name, "last_error")
    if event:
        from ouroboros.utils import append_jsonl

        append_jsonl(pathlib.Path(root) / "logs" / "events.jsonl",
                     {"ts": now, "type": event, "job": name, "released": released_count, "holds": holds,
                      "errors": row["errors"], "report": report})
    return row

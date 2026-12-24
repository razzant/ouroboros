"""Typed schedule surface responses; the write seam's semantics live in the queue.

One home for what `/api/schedules` says back, because the three responses share
one vocabulary: a row's lifecycle word, and what a write actually achieved.
``supervisor/queue_schedules.py`` owns the behaviour these describe.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

try:  # Python 3.11+
    from typing import NotRequired, TypedDict  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - Python 3.10 compatibility.
    from typing_extensions import NotRequired, TypedDict  # type: ignore[assignment]


class ScheduledTasksResponse(TypedDict):
    """GET /api/schedules. Every row carries its lifecycle word in ``status``:
    ``active``, ``disabled``, ``consumed`` (a one-shot that already fired, a watch
    that used its runs or whose source ended, a recurring schedule with no run left before its ``until``),
    ``held``/``waiting`` (a follow-up or Consciousness control) or ``delete_pending`` (withdrawn;
    future dispatch stopped, kept until accepted work settles and retention
    expires — ``delete_pending`` is also a boolean).
    ``retained`` marks history rather than a standing schedule; only
    ``restorable`` can come back. Row ``author`` (``own``, ``owner``, ``peer`` or ``unknown``)
    is separate from its dispatch rule, ``requires_consciousness``. ``keeps_awake`` stands only
    where this computer stays awake for the row's hour on mains power. A recurring row
    without ``until`` has no end. A watch adds
    ``watch_status``, never its read's arguments or values. An unreadable table
    is an error here, never an empty list — "no schedules" is a claim."""

    schema_version: int
    tasks: List[Dict[str, Any]]


class ScheduleUpsertResponse(TypedDict):
    """POST /api/schedules. ``schedule`` is the STORED row plus an ``audit``
    field (``recorded``/``incomplete``); ``ok`` follows it, so a change whose
    audit outcome record was lost does not read as a clean success. When the
    write also converted a legacy skill row, ``schedule`` carries ``adopted``
    with the conversion's own ``adoption_operation_id`` and ``adoption_audit``;
    ``audit`` counts that outcome fact too, so a lost conversion audit does not
    read as a clean success either.
    ``ignored_fields`` names discarded host-fact copies as ``task.metadata.<key>``
    or ``task.task_contract``. Reserved keys still refuse. The response names
    the assignment's recorded ``author``, not the editor."""

    ok: bool
    schedule: Dict[str, Any]
    ignored_fields: NotRequired[List[str]]


class ScheduleUpsertConflict(TypedDict):
    """POST /api/schedules 409: the requested change was not saved.

    The optional pair identifies an attempted audit intent that may be in the log.
    Independent normalization of an existing legacy skill row can already be durable.
    """

    error: str
    audit: NotRequired[Literal["unconfirmed", "not_written"]]
    operation_id: NotRequired[str]
    adopted: NotRequired[bool]
    adoption_operation_id: NotRequired[str]
    adoption_audit: NotRequired[str]


class ScheduleActionResponse(TypedDict, total=False):
    """POST /api/schedules/{id}/action, and DELETE /api/schedules/{id}.

    ``changed`` is the durable fact; ``ok`` means the requested lifecycle state
    was achieved and both audit records landed. A legacy conversion that rode
    the same transaction is named by ``adopted`` with its own
    ``adoption_operation_id`` and ``adoption_audit``; ``ok``/``audit`` count its
    outcome fact as well, so a requested action that succeeded and was audited
    still reports ``ok: false`` when only the conversion's audit outcome was
    lost.
    ``status`` names what happened (``updated``, ``withdrawn`` (future dispatch
    stopped; the row is retained until accepted work settles and
    retention expires), ``consumed_not_rearmed``, ``lock_timeout`` (the table
    lock was not acquired within its bound; nothing changed), ``store_unreadable``, ``audit_unavailable``, ``changed_audit_incomplete``),
    and ``operation_id`` pairs the intent and outcome events. ``audit: unconfirmed``
    names its attempted intent when confirmation was lost before saving the change;
    ``not_written`` reports no attempted intent, and ``incomplete`` an unconfirmed
    outcome. On ``audit_unavailable``, a saved restriction refresh or legacy
    conversion can yield ``changed: true`` without applying the requested action.
    Generic restore may cancel a pending deletion; exact hold release keeps it.
    A ``history_only`` Restore whose ended withdrawal or exact hold no longer
    matches returns ``restore_offer_changed``, ``changed: false``, ``audit: not_written``.
    ``schedule.author`` is the recorded assignment author. ``make_owner`` uses
    the listed ``assignment_revision`` and keeps the related letter binding,
    if any; a missing or changed revision refuses as ``assignment_changed``.
    ``running_or_queued`` reports a task this schedule already admitted:
    lifecycle actions govern future dispatch and never stop a run in flight.
    It is ``null`` when the answering process cannot see the live queue — an
    unknown in-flight run is a different statement from no run at all.
    """

    ok: bool
    changed: bool
    status: str
    schedule_id: str
    operation_id: str
    running_or_queued: Optional[bool]
    audit: str
    detail: str
    schedule: Optional[Dict[str, Any]]
    allowed: List[str]
    adopted: bool
    adoption_operation_id: str
    adoption_audit: str


class ScheduleDeleteResponse(TypedDict):
    """DELETE /api/schedules/{id}, legacy name — the public shape it always had.

    The endpoint now answers the richer ``ScheduleActionResponse``, of which this
    is the subset every previous caller read, so the legacy name stays exported
    beside the new one: dropping a published contract name is not an additive
    change, whatever the endpoint gained.
    """

    ok: bool

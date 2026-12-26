"""Records whether an attempt runs in a pool worker or on a server thread.

Actual attempt ownership, separate from historical direct-chat origin.

Two facts ride one ``execution_owner`` record. ``kind`` is the attempt's ORIGIN
(``direct``: an owner's turn, ``presence``: a correspondent's, ``pooled``: queued
work). The CARRIER facts the admission stamps beside it say where the attempt
physically runs: ``lane`` names the pool slots that carry it (``project`` or
``conversation``) and ``executor`` the process class (``worker``: a custodied
worker process; ``inline_degraded`` / ``inline_call``: a thread of the server
process). Old records carry neither: a direct or Presence row without an
executor ran in the process that admitted it, as every direct turn once did,
and a pooled row without one ran in a worker.

A direct owner turn whose worker never recorded its own facts keeps, from its
admission, only its opening row's identity (``admitted_opening``).
"""

LANE_PROJECT = "project"
# An admitted direct owner turn's opening row ref, kept for reading alone (``admitted_opening``).
ADMITTED_OPENING_REF = "admitted_opening_ref"
LANE_CONVERSATION = "conversation"
EXECUTOR_WORKER = "worker"
EXECUTOR_INLINE_DEGRADED = "inline_degraded"
EXECUTOR_INLINE_CALL = "inline_call"
INLINE_EXECUTORS = frozenset({EXECUTOR_INLINE_DEGRADED, EXECUTOR_INLINE_CALL})
EXECUTORS = frozenset({EXECUTOR_WORKER, *INLINE_EXECUTORS})


def _mapping(value) -> dict:
    return value if isinstance(value, dict) else {}


def reader_dispatch(ctx) -> dict | None:
    """The actual carrier copy for this reader, never a reconstructed phase or a queue hint."""
    task = getattr(getattr(ctx, "model_wait_context", None), "task", None)
    return task if isinstance(task, dict) and task.get("id") == getattr(ctx, "task_id", None) else None


def execution_owner(task) -> dict:
    """The recorded owner of the attempt a task dict or a tool context describes; ``{}`` when none."""
    if isinstance(task, dict):
        meta = _mapping(task.get("metadata"))
        return _mapping(task.get("_execution_owner") or task.get("execution_owner") or meta.get("_execution_owner"))
    return _mapping(_mapping(getattr(task, "task_metadata", None)).get("_execution_owner"))


def execution_kind(task) -> str:
    """Read the existing host-owned attempt fact; legacy rows retain their origin.

    A malformed metadata or owner carrier is no fact: it falls back to the origin flags.
    """
    if isinstance(task, dict):
        direct, presence = task.get("_is_direct_chat"), task.get("_presence_turn")
    else:
        direct, presence = getattr(task, "is_direct_chat", False), False
    kind = execution_owner(task).get("kind")
    return kind if kind in {"direct", "presence", "pooled"} else "presence" if presence else "direct" if direct else "pooled"


def conversation_origin(task) -> bool:
    """The ORIGIN fact: an owner's or a correspondent's turn, whatever process carries it now."""
    return execution_kind(task) in {"direct", "presence"}


def carrier_executor(task) -> str:
    """The recorded executor class, or "" for a record that predates the carrier facts."""
    executor = execution_owner(task).get("executor")
    return executor if executor in EXECUTORS else ""


def is_live_call(task) -> bool:
    """A realtime call of any origin: its transport drives the turn, never the text loop."""
    return (carrier_executor(task) == EXECUTOR_INLINE_CALL
            or _mapping(_mapping(task).get("metadata")).get("execution_transport") is not None)


def owner_wait_surface(task, durable=None) -> bool:
    """Whether a root work has an owner-facing model wait surface at all.

    Direct and moved Presence turns (including resumed moved turns whose queue
    ``execution_owner`` became ``pooled``) and bounded program returns never open
    one. Promoted independent roots (``schedule_task``) carry ``metadata.presence``
    without ``presence_event_identity`` or ``source="presence"`` and stay allowed.
    """
    from ouroboros.extension_late_result import restricted_return

    for row in (task, durable):
        if not isinstance(row, dict):
            continue
        meta = _mapping(row.get("metadata"))
        if (row.get("_presence_turn") or execution_kind(row) == "presence"
                or row.get("source") == "presence" or meta.get("presence_event_identity")
                or restricted_return(row)):
            return False
    return True


def admitted_opening(task, current, incoming) -> dict:
    """A write's fields (``write_task_result``'s ``_field_projector`` over the stored ``current``) for the
    ``task`` its supervisor or carrier admitted: ``incoming``, plus, for a direct owner turn (the owner door's own
    root turn: no Presence, agent's note, live call, Continue successor or child, owner work, its ref in its own chat)
    whose stored row would still lack the facts its worker records, the direct-turn flag or beside it the chat, that
    door's ref to the row that opened it (``ADMITTED_OPENING_REF``). Never its words, nor the ``origin_message_ref``,
    flag, chat or metadata Continue, delivery and listings read: only the own clock's interrupted-turn lines read it
    (``consciousness_observation_views``), whose exclusions such an early row cannot carry are applied here."""
    ref, meta, row = task.get("origin_message_ref"), _mapping(task.get("metadata")), {**current, **incoming}
    own = str(task.get("id") or "")
    if (task.get("_is_direct_chat") is not True or task.get("_presence_turn") or task.get("admission_author")
            or task.get("parent_task_id") or str(task.get("root_task_id") or own) != own
            or is_live_call(task)
            or meta.get("work_kind") != "owner" or not isinstance(ref, dict) or not ref
            or ref.get("chat_id") != task.get("chat_id")
            or "_is_direct_chat" in row and (row["_is_direct_chat"] is not True or row.get("chat_id") is not None)):
        return incoming
    return {**incoming, ADMITTED_OPENING_REF: dict(ref)}


def inline_execution(task) -> bool:
    """The CARRIER fact: this attempt runs on a thread of the admitting process.

    True for the two disclosed inline executors and for a legacy direct/Presence
    record that names none (it ran in-process, as every such turn once did);
    False for every attempt a worker carries, a conversation-lane turn included.
    """
    executor = carrier_executor(task)
    return executor in INLINE_EXECUTORS if executor else conversation_origin(task)

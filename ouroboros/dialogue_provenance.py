"""Neutral rendering of exact actor and conversation facts in dialogue memory."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, List, Literal, Tuple

from ouroboros.contracts.chat_id_policy import HIDDEN_CHAT_ID, WEB_UI_CHAT_ID
from ouroboros.host_notice import mind_text as notice_text, project_notice_skill, project_notice_words, standalone_host_row
from ouroboros.recorded_text import display_text, has_surrogate, recorded_json
from ouroboros.utils import one_line

# A recorded author who is not my human (#3873), written only by ``recorded_author``, the host's one constructor:
# on the canonical row (``declared_author``) and on the turn that row starts (the task's top-level
# ``admission_author``), from a host-only argument that no request body or metadata reaches, so no copy a caller put
# in metadata ever attests anything. ``self_declared``: the program's own statement, shown as declared and never
# verified; ``link_key`` is reserved for a host-attested key (an immutable, non-secret key id), not issued yet.
AGENT_AUTHOR, SELF_DECLARED, LINK_KEY = "agent", "self_declared", "link_key"
AUTHOR_LABEL_MAX = 120
MACHINE_ORIGIN = "machine"  # the connector's typed actor origin, not a declared Main-note author
PROGRAM_REPLY_SOURCES = ("agent_note", "late_result", "place_machine")


def recorded_author(label: Any, *, basis: str = SELF_DECLARED, key_id: str = "") -> dict[str, str]:
    """The one constructor of a non-owner author record: ``label`` as ``one_line`` has it, 1 to ``AUTHOR_LABEL_MAX``
    characters; ValueError otherwise, never a cut label."""
    clean = one_line(label) if isinstance(label, str) else ""
    if not 0 < len(clean) <= AUTHOR_LABEL_MAX:
        raise ValueError(f"author.label must be text of 1 to {AUTHOR_LABEL_MAX} characters")
    if basis not in (SELF_DECLARED, LINK_KEY) or (basis == LINK_KEY) != bool(key_id):
        raise ValueError("an author's basis is the host's, never a caller's")
    return {"kind": AGENT_AUTHOR, "label": clean, "basis": basis, **({"key_id": str(key_id)} if key_id else {})}


def declared_author(record: Any, key: str = "declared_author") -> dict[str, str]:
    """The author ``record[key]`` holds when it is exactly what ``recorded_author`` builds, else ``{}``."""
    author = record.get(key) if isinstance(record, Mapping) else None
    try:
        rebuilt = recorded_author(author.get("label"), basis=str(author.get("basis") or ""),
                                  key_id=str(author.get("key_id") or "")) if isinstance(author, Mapping) else {}
    except ValueError:
        return {}
    return rebuilt if rebuilt and dict(author) == rebuilt else {}


def author_words(author: Mapping[str, Any]) -> str:
    """How a recorded author is named everywhere it is shown: its label, never verified, and the agent role."""
    if author.get("basis") == LINK_KEY:
        return f"holder of key «{author['label']}» (agent)"
    return f'agent "{author["label"]}" (declared, not verified)'


def late_program_locator(address: str) -> str:
    """What an automatic later reader can see of a restricted letter."""
    return f"[{address or 'address not recorded'}] Late program message retained; read by address."


def non_owner_author(row: Any) -> bool:
    """An agent's note and the host's later transcription are not independently authored owner words."""
    return bool(declared_author(row) or _mapping(_mapping(row).get("host_fact")).get("kind") == "call_transcript_revision")


def admission_note(record: Any) -> dict:
    """The host-only opening note of a direct conversation, independent of the owner door's stamp."""
    note = _mapping(_mapping(record).get("admission_author"))
    author = declared_author(note, "author")
    return {"author": author, "row_address": _text(note.get("row_address")),
            "origin": dict(_mapping(note.get("origin")))} if author else {}


def _note_facts(origin: Any, tied: Any, *, dumps=recorded_json) -> list[str]:
    """What stands beside a received note's words, as data: the return address its sender declared, and the open
    Projects that tied for its folder, which is why the host kept it in Main."""
    claim = {str(key): value for key, value in sorted(_mapping(origin).items()) if isinstance(value, str) and value}
    projects = ", ".join(f"{_text(row.get('name'))} ({_text(row.get('project_id'))})"
                         for row in tied or () if isinstance(row, Mapping))
    address = f"return address the sender declared, not verified: {dumps(claim)}"
    kept = f"it landed in Main because these open Projects tie for its folder: {projects}"
    return [*([address] if claim else []), *([kept] if projects else [])]


def agent_note_heading(author: Mapping[str, Any], *, ts: str = "", address: str = "", origin: Any = None) -> str:
    """The line over an agent's note wherever a focus reads it (a running reader's mail, the turn it opens).
    ``origin``: its sender's claim, with the host's own ``_tied`` Projects beside it (``_agent_note``)."""
    who = (f"holder of key «{author['label']}»" if author.get("basis") == LINK_KEY
           else f'declared author "{author["label"]}", not verified')
    parts = [f"Agent note quoted verbatim; {who}; not my human's words", ts, f"handle {address}" if address else "",
             *_note_facts(origin, _mapping(origin).get("_tied"))]
    return "[" + "; ".join(part for part in parts if part) + "]"


def agent_note_text(row: Mapping[str, Any]) -> str:
    """The literal body of a program's note as DATA, the one projection every reader shares (history, Reply, context,
    the model, quotes); ``row_author`` names its author. A received note's host row
    (``system_type='agent_note_received'``, a valid ``declared_author``) and a skill's signed Project notice keep it in
    ``agent_note_text``, their ``text`` only the neutral receipt old readers show; a notice written before that field
    has it after the exact receipt line in ``text`` (``project_notice_words``). Fail-closed: a missing or non-string
    body reads ``''``, never the receipt. A valid pre-release declaration reads ``text``; any other row, ``''``."""
    if project_notice_skill(row):
        return project_notice_words(row)
    if not declared_author(row):
        return ""
    if row.get("system_type") == "agent_note_received":
        body = row.get("agent_note_text")
        return body if isinstance(body, str) else ""
    return str(row.get("text") or "")


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _text(value: Any) -> str:
    return str(value or "").strip()


def is_presence_task(task: Mapping[str, Any]) -> bool:
    metadata = _mapping(task.get("metadata"))
    return bool(
        task.get("_presence_turn")
        or task.get("_presence_origin")
        or isinstance(metadata.get("presence"), Mapping)
    )


# A Presence binding's own work is reached through this scope (owner Q1/Q2).
PRESENCE_OWN_WORK_SCOPE = "own_binding"
# Work acting for a binding without speaking: delegated descendants and the roots
# they start. Never copy the speaker's ``metadata.presence`` (which arms the
# external final and context).
PRESENCE_BINDING_AUTHORITY_KEY = "presence_binding_authority"
# The owner's own work related to a binding (#2482, owner choice of 1 November 2026): a
# root a private late answer to its question started, the roots and follow-ups that work
# starts, and its Continue. The binding's turns read and stop it (``presence_related_work``);
# it keeps the owner's authority and never speaks there. The answering turn is not stamped.
PRESENCE_BINDING_RELATION_KEY = "presence_binding_relation"
_PRESENCE_CARRIER_KEYS = ("presence", PRESENCE_BINDING_AUTHORITY_KEY, PRESENCE_BINDING_RELATION_KEY)


def _presence_carrier(metadata: Any) -> tuple[str, str] | None:
    """``(key, binding)`` of the first carrier, speaker before authority before relation (several never
    widen), else ``None``. A malformed carrier keeps its kind with an empty binding."""
    if not isinstance(metadata, Mapping):
        return None
    for key in _PRESENCE_CARRIER_KEYS:
        if key in metadata:
            carrier = metadata[key]
            value = carrier.get("binding_id") if isinstance(carrier, Mapping) else None
            return key, value.strip() if isinstance(value, str) else ""
    return None


def _owner_relation(metadata: Any) -> str:
    """The nonempty binding the owner's own work in ``metadata`` is related to, else ``""``.

    The typed relation, or a root's binding authority beside the owner door's own stamp: so
    admission recorded late-answer roots before the relation existed, and the live context
    carries the door's ref in its metadata (``run_origin``). A speaker, a child, an
    unstamped authority and a malformed carrier relate nothing.
    """
    found = _presence_carrier(metadata)
    if found is None or not found[1]:
        return ""
    key, binding = found
    if key == PRESENCE_BINDING_RELATION_KEY:
        return binding
    if (key == PRESENCE_BINDING_AUTHORITY_KEY and run_origin({"metadata": metadata})["owner_ingress"]
            and not str(metadata.get("parent_task_id") or "").strip()
            and str(metadata.get("delegation_role") or "root").strip() == "root"):
        return binding
    return ""


def presence_metadata_relation(metadata: Any) -> str | None:
    """``None`` without Presence provenance; otherwise the binding whose work this is (may be empty).

    Every carrier relates its record: a speaker, work acting for it and the owner's related
    work. Whose work a record is (read, cancel, listing) is this; what its run
    may do is ``presence_metadata_binding``.
    """
    found = _presence_carrier(metadata)
    return None if found is None else found[1]


def presence_record_binding(record: Any) -> str:
    """The nonempty host binding id one task/queue record carries, else ``""``.

    The one reader of every carrier: a speaker's ``metadata.presence``, the
    ``metadata.presence_binding_authority`` of work acting for it without a speaker
    route, and the ``metadata.presence_binding_relation`` of the owner's related work.
    """

    metadata = record.get("metadata") if isinstance(record, Mapping) else None
    return presence_metadata_relation(metadata) or ""


def presence_related_work(binding_id: str, record: Any) -> bool:
    """Independent work started from this same nonempty binding (owner Q1).

    Related work is a promoted or follow-up ROOT carrying the host's Presence
    provenance for exactly this binding id, whichever of its conversations it
    came from. An inline Presence turn, a delegated child, an owner root and a
    record without that provenance are never attributed to the binding.
    """

    binding = str(binding_id or "").strip()
    return bool(
        binding
        and isinstance(record, Mapping)
        and presence_record_binding(record) == binding
        and _root_record(record)
        and not str(record.get("parent_task_id") or "").strip()
    )


def _root_record(record: Mapping[str, Any]) -> bool:
    """A record's recorded role; a Continue admitted before its record kept one is a root by its own validated admission."""
    role = str(record.get("delegation_role") or "")
    return role == "root" if role else presence_continue_record(record)


def presence_continue_record(record: Mapping[str, Any]) -> bool:
    """Whether this record's own host admission, hash-valid, names this very record as a Continue's successor."""
    admission = _mapping(record.get("continuation_admission"))
    binding = _mapping(admission.get("binding"))
    successor = binding.get("successor_task_id")
    if not successor or successor != record.get("task_id"):
        return False
    from ouroboros.owner_continue import binding_sha

    return admission.get("binding_sha256") == binding_sha(dict(binding))


def presence_metadata_binding(metadata: Any) -> str | None:
    """``None`` unless the run of ``metadata`` acts for a Presence binding; otherwise that binding (may be empty).

    A Presence speaker carries ``metadata.presence``; a descendant, or a root it started,
    without a speaker route holds only the host-inherited binding authority. A malformed
    carrier is still a Presence one: it narrows to nothing. The owner's own work related
    to a binding (``_owner_relation``) acts for none; ``presence_metadata_relation``
    names whose work it is.
    """

    found = _presence_carrier(metadata)
    return None if found is None or _owner_relation(metadata) else found[1]


def presence_caller_binding(ctx: Any) -> str | None:
    """``None`` for a non-Presence caller; otherwise its binding id (may be empty)."""

    binding = presence_metadata_binding(getattr(ctx, "task_metadata", None))
    contract = getattr(ctx, "task_contract", None)
    return "" if binding is None and isinstance(contract, Mapping) and "capability_ceiling" in contract else binding


def presence_record_metadata(task: Any) -> dict[str, Any]:
    """A task or queue record's metadata as its own run reads it: with the owner door's ref and the
    lineage the record keeps at top level, which the live context copies in (``agent.py``)."""
    record = _mapping(task)
    metadata = dict(_mapping(record.get("metadata")))
    for key in ("origin_message_ref", "parent_task_id", "delegation_role"):
        if key not in metadata and record.get(key) not in (None, ""):
            metadata[key] = record[key]
    return metadata


def presence_task_binding(task: Any) -> str | None:
    """``presence_caller_binding`` of a task or queue record's own run (``presence_record_metadata``)."""
    from types import SimpleNamespace

    record = _mapping(task)
    return presence_caller_binding(SimpleNamespace(task_metadata=presence_record_metadata(record),
                                                   task_contract=record.get("task_contract")))


def presence_binding_authority_metadata(parent_metadata: Any, *, task_contract: Any = None) -> dict[str, Any]:
    """What a child delegated by this task inherits: its binding authority only, or nothing (so
    nothing from the owner's related work, which acts for no binding)."""

    binding = presence_metadata_binding(parent_metadata)
    if binding is None and isinstance(task_contract, Mapping) and "capability_ceiling" in task_contract:
        binding = ""  # A lost carrier never turns an inherited Presence ceiling into global authority.
    return {} if binding is None else {PRESENCE_BINDING_AUTHORITY_KEY: {"binding_id": binding}}


def presence_root_carrier(source: Any, *, task_contract: Any = None) -> dict[str, Any]:
    """The Presence authority an independent root started from ``source`` keeps, or ``{}``.

    ``source`` is the starting task's metadata or its promote event. A Presence
    turn or root hands on its speaker metadata: the new root answers the same
    conversation. A delegated descendant hands on only the binding it acts for:
    its root is that binding's related work, never a speaker. A malformed or lost
    carrier under a ceiling narrows to an empty binding. Producer and admission
    both read this; ``presence_record_binding`` reads what it writes. The owner's
    own related work keeps no authority: ``presence_root_relation``.
    """

    presence = source.get("presence") if isinstance(source, Mapping) else None
    if isinstance(presence, Mapping) and presence:
        from ouroboros.presence_message_facts import carried_presence_metadata
        return carried_presence_metadata(source)
    return presence_binding_authority_metadata(source, task_contract=task_contract)


def presence_relation_metadata(metadata: Any) -> dict[str, Any]:
    """The relation the same work keeps across Continue: the owner's related work's, or ``{}``."""

    binding = _owner_relation(metadata)
    return {PRESENCE_BINDING_RELATION_KEY: {"binding_id": binding}} if binding else {}


def presence_root_relation(source: Any) -> dict[str, Any]:
    """The relation a new root started from ``source`` (a run's metadata or its promote event) keeps, or ``{}``.

    The owner's related work hands its relation on. A private late answer is an ordinary
    owner turn relating nothing itself; work it STARTS is the owner's own work related to
    the binding it answered (the host's accepted answer snapshot), never that binding's
    authority, speaker or external final, and is admitted like any owner start.
    """
    relation = presence_relation_metadata(source)
    if relation or not isinstance(source, Mapping):
        return relation
    from ouroboros.owner_quiz import late_answer_ref
    from ouroboros.presence_owner_contact import private_main_contact

    late = late_answer_ref(source.get("late_answer")) or {}
    block = _mapping(_mapping(late.get("answer_snapshot")).get("quiz"))
    if private_main_contact(block, late.get("task_id")):
        return {PRESENCE_BINDING_RELATION_KEY: {"binding_id": block["presence_contact"]["binding_id"]}}
    return {}


def presence_queue_task(drive_root: Any, task_id: str) -> dict[str, Any] | None:
    """The persisted queue row of one pending/running task, if the snapshot lists it."""

    from ouroboros.queue_observation import load_queue_document

    snapshot = load_queue_document(drive_root)  # shared task values expanded, parsed once per publication
    for key in ("pending", "running"):
        for item in snapshot.get(key) or []:
            task = item.get("task") if isinstance(item, Mapping) else None
            if isinstance(task, Mapping) and str(item.get("id") or task.get("id") or "") == task_id:
                return {**dict(task), "id": task_id}
    return None


def presence_target_record(drive_root: Any, task_id: str, *,
                           queue_row: Mapping[str, Any] | None = None) -> Mapping[str, Any] | None:
    """The record that decides whose work ``task_id`` is.

    The canonical task record decides, a malformed Presence carrier included (it
    narrows to nothing); a legacy row without Presence provenance may be established
    only by the queue's own task metadata — ``queue_row`` when the caller holds the
    live row (the supervisor), else the persisted snapshot.
    """

    from ouroboros.store import StoreError
    from ouroboros.task_results import load_task_result

    target = str(task_id or "").strip()
    try:
        stored = load_task_result(Path(drive_root), target) if target else None
    except (OSError, ValueError, StoreError):
        stored = None  # an unreadable or invalid id is no evidence of relation
    record = stored if isinstance(stored, Mapping) and stored else None
    contract = record.get("task_contract") if isinstance(record, Mapping) else None
    has_ceiling = isinstance(contract, Mapping) and "capability_ceiling" in contract
    if record is None or (presence_metadata_relation(record.get("metadata")) is None and not has_ceiling):
        queued = {**dict(queue_row), "id": target} if isinstance(queue_row, Mapping) else (
            presence_queue_task(drive_root, target))
        record = queued or record
    return record


def presence_effective_hops(task_id: str, effective: Any) -> list[str]:
    """The OTHER tasks an effective projection of ``task_id`` carries: retry lineage and successor."""

    if not isinstance(effective, Mapping):
        return []
    ids = [value for hop in effective.get("retry_lineage") or [] if isinstance(hop, Mapping)
           for value in (hop.get("task_id"), hop.get("retry_task_id"))]
    ids.append(effective.get("task_id") or effective.get("id"))
    requested = str(task_id or "").strip()
    return [hop for hop in dict.fromkeys(str(value or "").strip() for value in ids) if hop and hop != requested]


def presence_effective_related(binding: str, task_id: str, effective: Any, *, drive_root: Any) -> bool:
    """Whether every task an effective projection of ``task_id`` reaches is this binding's own work."""

    return all(presence_related_work(binding, presence_target_record(drive_root, hop))
               for hop in presence_effective_hops(task_id, effective))


def presence_provenance_from_task(task: Mapping[str, Any]) -> dict[str, str]:
    """Return the stable, non-secret presence facts carried by one task.

    The host-authored event owns transport identity while the immutable
    capability ceiling owns the reviewed state/selection fingerprints.  Keep
    this projection small so dialogue and task records share one exact
    provenance shape without copying prompt text or arbitrary actor metadata.
    """

    metadata = _mapping(task.get("metadata"))
    presence = _mapping(metadata.get("presence"))
    if not presence:
        return {}
    event = _mapping(presence.get("event"))
    focus = _mapping(metadata.get("focus"))
    actor = _mapping(event.get("actor"))
    contract = _mapping(task.get("task_contract"))
    ceiling = _mapping(contract.get("capability_ceiling"))
    return {
        **({"place_id": _text(focus.get("place_id") or presence.get("place_id"))}
           if focus.get("place_id") or presence.get("place_id") else {}),
        "binding_id": _text(presence.get("binding_id")),
        "transport_skill": _text(presence.get("transport_skill")),
        "behavior_skill": _text(presence.get("behavior_skill")),
        "profile_fingerprint": _text(ceiling.get("profile_fingerprint") or presence.get("profile_fingerprint")),
        "state_fingerprint": _text(ceiling.get("state_fingerprint")),
        "selection_fingerprint": _text(ceiling.get("selection_fingerprint")),
        "source_event_id": _text(event.get("source_event_id")),
        "conversation_key": _text(focus.get("conversation_key") or event.get("conversation_key")),
        "provider": _text(event.get("provider")),
        "account_id": _text(event.get("account_id")),
        "conversation_id": _text(event.get("conversation_id")),
        "thread_id": _text(event.get("thread_id")),
        "actor_id": _text(actor.get("platform_actor_id") or actor.get("id")),
    }


def presence_provenance_fields(task: Mapping[str, Any]) -> dict[str, Any]:
    value = presence_provenance_from_task(task)
    return {"presence_provenance": value} if value else {}


_RUN_ORIGIN_PRESENCE_KEYS = ("provider", "account_id", "conversation_id", "thread_id", "source_event_id", "actor_id", "place_id")


def row_provenance(row: Mapping[str, Any]) -> Literal["place", "other"]:
    """Classify stored rows by host stamps, never by their words or task id.

    Older producers used ``presence`` or a typed source; current task facts
    carry ``presence_provenance`` while arrivals carry transport facts.
    An owner's ordinary transport row alone does not make a place.
    """
    source = _text(row.get("source"))
    return "place" if (
        bool(_mapping(row.get("presence_provenance")))
        or bool(_mapping(row.get("presence")))
        or source == "presence" or source.startswith("presence:")
        or row.get("type") == "presence_delivery"
    ) else "other"


def rooms_read_by_time(root: Any, rows: Iterable[Mapping[str, Any]]) -> set[int]:
    """The rooms of ``rows`` that read by time: those holding an imported earlier message. A fact of the
    room, as its endpoint reads it (``place_arrivals.history_import_rooms``), whichever rows were selected."""
    from ouroboros import dialogue_store
    from ouroboros.place_arrivals import history_import_rooms

    return history_import_rooms(root, {dialogue_store.facts(row)["chat_id"] for row in rows})


def in_reading_order(items: Iterable[Any], timed: Collection[int],
                     row: Callable[[Any], Mapping[str, Any]] = _mapping) -> list[Any]:
    """``items`` (append order) as their rooms read them. The rows of a room in ``timed``
    (``rooms_read_by_time``), imported or live, all take that room's reading order
    (``place_arrivals.reading_key``: send time, order, position), as ``gateway.history_chronology`` reads
    the room, though a filter or a sealed page left none of its imports among ``items``; the items of
    every other room keep their append order and their own addresses. The rooms' sequences interleave by
    the same key, each keeping its own order."""
    import heapq

    from ouroboros import dialogue_store
    from ouroboros.place_arrivals import reading_key

    items = list(items)
    rooms = [dialogue_store.facts(row(item))["chat_id"] for item in items]
    if (timed := set(timed)).isdisjoint(rooms):
        return items
    keys = [reading_key(row(item), index) for index, item in enumerate(items)]
    grouped: dict = {None: []}  # one pass: the untimed rows in append order, then each timed room's own rows
    for index, room in enumerate(rooms):
        grouped.setdefault(room if room in timed else None, []).append(index)
    streams = [grouped.pop(None)] + [sorted(indices, key=keys.__getitem__) for indices in grouped.values()]
    return [items[index] for index in heapq.merge(*streams, key=keys.__getitem__)]


def place_row_facts(row: Mapping[str, Any]) -> dict[str, Any]:
    """Host room/event facts, including the delivery envelope used by older receipts."""
    transport = _mapping(row.get("transport"))
    delivery = _mapping(transport.get("delivery"))
    return {**transport, **_mapping(row.get("presence")),
            **_mapping(delivery.get("presence_provenance")), **_mapping(row.get("presence_provenance"))}


def run_origin(record: Mapping[str, Any] | None) -> dict[str, Any]:
    """The host-recorded provenance of one run, read from typed fields only.

    ``owner_ingress`` is the one authority fact: True iff the owner door stamped the
    run — ``metadata.origin_message_ref`` or ``origin_suppressed``, which only owner
    routing writes and a promoted root inherits by value. It is never derived from
    the execution lane, a client id, a caller-declared channel or the text. Every
    other key is the raw typed marker as its producer recorded it, with no
    vocabulary of its own, so a transport this projection has never heard of shows
    its marker instead of a guess and an absent marker stays absent. ``text_author``
    names the correspondent only for a Presence turn itself (the transport's display
    name or username; the platform id rides in ``presence.actor_id``); a follow-up or
    promoted root that inherits ``metadata.presence`` carries the room, not an author,
    because a model wrote its text. ``letter_author`` is the agent author of a linked
    Ouroboros's letter (``declared_author``), on its root and all that root began: an agent,
    never my human. Booleans are always written, empty values never.
    """
    source = _mapping(record)
    metadata = _mapping(source.get("metadata"))
    # The door's ref rides a persisted record at top level (the promote handler
    # writes it there; the loop copies it into the live metadata) and the live
    # context in metadata: one reader accepts both shapes.
    ref = metadata.get("origin_message_ref") or source.get("origin_message_ref")
    note = admission_note(source)
    origin: dict[str, Any] = {
        "task_type": _text(source.get("type")),
        "owner_ingress": not note and bool(metadata.get("origin_suppressed") or (isinstance(ref, Mapping) and ref)),
        "source": _text(source.get("source") or metadata.get("source")),
    }
    for key in ("initiator", "origin_task_id", "schedule_id", "objective_author"):
        origin[key] = metadata.get(key)
    # A linked Ouroboros whose letter began this work (its root, and all it started): the letter door's record only.
    origin["letter_author"] = declared_author(metadata, key="letter_author")
    for key in ("delegation_role", "parent_task_id"):
        origin[key] = source.get(key) or metadata.get(key)
    presence = presence_provenance_from_task(source)
    if presence:
        origin["presence"] = {key: presence[key] for key in _RUN_ORIGIN_PRESENCE_KEYS if presence.get(key)}
    if origin["task_type"] == "presence":
        actor = _mapping(_mapping(_mapping(metadata.get("presence")).get("event")).get("actor"))
        origin["text_author"] = _text(actor.get("display_name") or actor.get("username"))
        if actor.get("origin") == MACHINE_ORIGIN:
            origin.update(text_author=program_speaker(origin["text_author"] or presence.get("actor_id", "")),
                          actor_kind=AGENT_AUTHOR)
        else:
            origin["actor_kind"] = _text(actor.get("kind"))
    elif note:
        origin.update(text_author=author_words(note["author"]), actor_kind=AGENT_AUTHOR)
    return {
        key: value for key, value in origin.items()
        if isinstance(value, bool) or value not in (None, "", {}, [])
    }


def recorded_speaker_name(entry: Mapping[str, Any]) -> str:
    """The name a row records for its speaker: its sender label, username or author, else the actor its transport
    recorded (display name, username, platform id); ``""`` when it records none, never a default."""
    actor = _mapping(_mapping(entry.get("transport")).get("actor"))
    return str(
        entry.get("sender_label")
        or entry.get("username")
        or entry.get("author")
        or actor.get("display_name")
        or actor.get("username")
        or actor.get("platform_actor_id")
        or actor.get("id")
        or ""
    )


def place_machine_actor(row: Mapping[str, Any]) -> bool:
    """An incoming Place actor the connector recorded as a program, never the actor an outgoing reply answered."""
    return (_direction(row) == "in" and row_provenance(row) == "place"
            and _mapping(_mapping(row.get("transport")).get("actor")).get("origin") == MACHINE_ORIGIN)


def program_source(row: Any) -> str:
    """The source of a canonical program row; the late-letter stamp is not an author or a delivery grant."""
    if declared_author(row):
        return "late_result" if row.get("late_report_sha256") else "agent_note"
    if isinstance(row, Mapping) and project_notice_skill(row):
        return "agent_note"  # older Reply readers already keep this class out of owner words
    return "place_machine" if isinstance(row, Mapping) and place_machine_actor(row) else ""


def program_speaker(label: str, *, dumps=recorded_json) -> str:
    """Sign the program separately and render the connector's label as single-line data, not a host instruction."""
    return f'Program {dumps(" ".join(label.split()))}' if label.strip() else "Unnamed program"


def dialogue_speaker(entry: Mapping[str, Any], *, dumps=recorded_json) -> str:
    name = recorded_speaker_name(entry)
    if place_machine_actor(entry):
        return program_speaker(name, dumps=dumps)
    return name or (
        "author not recorded" if row_provenance(entry) == "place" else "User")  # "User" is my human's own door


def recorded_speaker(entry: Mapping[str, Any]) -> str:
    """Who a row records as its speaker: its actor's platform id, else a name it carries; ``""`` when it records
    none (a connector event without an actor: ``dialogue_speaker``'s "author not recorded")."""
    actor = _mapping(_mapping(entry.get("transport")).get("actor"))
    return str(actor.get("platform_actor_id") or actor.get("id") or entry.get("sender_label") or entry.get("username")
               or entry.get("author") or actor.get("display_name") or actor.get("username") or "")


def transport_facts(transport: Mapping[str, Any]) -> str:
    """``provider=…; account=…; conversation=…; thread=…``: the route a transport records, as a row's label prints it."""
    route = (("provider", "provider"), ("account", "account_id"), ("conversation", "conversation_id"), ("thread", "thread_id"))
    return "; ".join(f"{label}={value}" for label, key in route if (value := str(transport.get(key) or "").strip()))


def dialogue_provenance(entry: Mapping[str, Any], *, stated: str = "") -> str:
    """Leave an exact repeat of ``stated`` (the heading's route) to the heading.
    Give a different or partial route its own facts; say when none is recorded."""
    transport = _mapping(entry.get("transport"))
    came = transport_facts(transport)
    detail = came or ("transport not recorded" if stated else "")
    facts = [detail] if detail and came != stated else []
    source = str(entry.get("source") or "").strip()
    if source and not came:
        facts.append(f"source={source}")
    if (entry.get("direction") == "in" and not declared_author(entry)  # only where the endpoint's own stamp says so
            and _mapping(entry.get("client_surface")).get("channel") == "api_command"):
        facts.append("sent through the API door, sender not recorded")
    imported = _mapping(entry.get("historical_import"))  # ``presence_history``: an earlier message, not an arrival
    if imported:
        facts.append("history=imported earlier message" + (
            ", sent from the connected account itself" if imported.get("authorship") == "platform_account" else ""))
    delivery = _mapping(transport.get("delivery"))
    state = _text(delivery.get("state"))
    if state:
        label = {"authored": "authored (delivery unconfirmed)",
                 "accepted": "accepted (provider acceptance only)"}.get(state, state)
        facts.append(f"delivery={label}")
    return "; ".join(facts)


def dialogue_author(entry: Mapping[str, Any]) -> str:
    speaker = dialogue_speaker(entry)
    provenance = dialogue_provenance(entry)
    return f"{speaker} [{provenance}]" if provenance else speaker


def label_under_route(row: Mapping[str, Any], author: Mapping[str, Any], route: str) -> str:
    """Print ``row_author``'s label under a stated route, using ``dialogue_provenance``.
    A missing route is explicit even for a fixed "Owner" label. Private contacts
    have words after provenance and stand alone in Main (``private_main_row``)."""
    label = _text(author.get("label"))
    if full := dialogue_provenance(row):
        label = label.removesuffix(f" [{full}]")
    said = dialogue_provenance(row, stated=route)
    return f"{label} [{said}]" if said else label


ANONYMOUS_REACTIONS = "Anonymous reactions"  # an aggregate has no person: the room row's label, never an id


def reaction_fact(message: Any) -> Mapping[str, Any]:
    """The typed reaction of one event or receipt ``message``, else ``{}``: ``schema_version`` 1 makes it this
    fact (``place_intake.reaction_refusal``); a connector's own older ``reaction`` key is not."""
    fact = _mapping(_mapping(message).get("reaction"))
    version = fact.get("schema_version")
    return fact if type(version) is int and version == 1 else {}


def _reaction_values(values: Any) -> str:
    """The provider's own values as sent: no emoji dictionary and no reading of what they mean."""
    rows = [_mapping(value) for value in values] if isinstance(values, list) else []
    return ", ".join(" ".join(str(row.get("value") or row.get("type") or "").split()) for row in rows)


def reaction_target_excerpt(target: Mapping[str, Any]) -> str:
    """The target's recorded words, normalized for the reaction renderer."""
    return _text(_mapping(target.get("excerpt")).get("text"))


def _reaction_target(fact: Mapping[str, Any], lead: str = "on", *, excerpt: bool = True, dumps) -> str:
    """Name the target; ``is_self`` means the connected account's message, not the owner's.
    With ``excerpt=False``, only mark that the excerpt exists. The reaction row's address
    reads it even if the target row is absent."""
    target = _mapping(fact.get("target"))
    author, quoted = _mapping(target.get("author")), _mapping(target.get("excerpt"))
    name = _text(author.get("display_name") or author.get("platform_actor_id"))
    own = "this account's " if author.get("is_self") is True else ""
    words = f"{lead} {own}message {_text(target.get('message_id'))}"
    if name and author.get("is_self") is not True:
        words += f" from {name}"
    if text := reaction_target_excerpt(target):
        words += (f": {dumps(text)} "
                  f"({'excerpt, truncated' if quoted.get('truncated') is True else 'excerpt'})" if excerpt
                  else " (excerpt by address)")
    return words + ("; its conversation is not resolved" if target.get("resolution") == "unresolved" else "")


def reaction_words(fact: Mapping[str, Any], *, excerpt: bool = True, dumps=recorded_json) -> str:
    """Render one arriving reaction (a provider delta or an actor snapshot).
    Its values do not give the message's or actor's whole state. Absence implies nothing;
    a gesture proves neither agreement nor reading. ``excerpt`` goes to ``_reaction_target``."""
    change, old, new = fact.get("change"), _reaction_values(fact.get("old")), _reaction_values(fact.get("new"))
    if change == "count":  # a fact retained before its door checked shape may hold anything: read only a list
        counts = [_mapping(row) for row in fact["counts"]] if isinstance(fact.get("counts"), list) else []
        listed = ", ".join(f"{_reaction_values([row])} {row.get('count')}" for row in counts)
        said = f"counts observed: {listed}" if listed else "no counts reported"
    else:
        said = {"add": f"added {new}", "remove": f"removed {old}", "replace": f"changed {old} to {new}"}.get(str(change), "")
    return f"{said} {_reaction_target(fact, excerpt=excerpt, dumps=dumps)}"


def reaction_action_words(action: Mapping[str, Any], state: str = "", *, dumps=recorded_json) -> str:
    """My own reaction receipt as words: an operation with its provider outcome, never speech. It reads as
    done only when its ``state`` (the receipt's delivery state) and ``effect`` both say so; an unknown earlier
    value stays unsaid. Its ``target`` is the address the request named, never proof of which message the
    provider changed."""
    old, new = _reaction_values(action.get("old")), _reaction_values(action.get("new"))
    target, effect = _reaction_target(action, "requested on", dumps=dumps), action.get("effect")
    said = {"add": f"added reaction {new}", "remove": f"removed reaction {old}",
            "set": f"set reaction {new}" if new else "cleared reactions"}.get(str(action.get("operation")), "unknown reaction operation")
    said = f"{said}, {target}"
    if state == "failed":
        return f"failed: {said}"
    if state == "uncertain":
        return f"outcome unknown, may have landed, do not repeat: {said}"
    if state not in ("delivered", "accepted"):
        return f"state not recorded: {said}"
    if effect in ("already_present", "already_absent"):
        return f"no change: reaction {new or old} was {str(effect).replace('_', ' ')}, {target}"
    if effect != "applied":
        return f"effect not reported: {said}"
    return f"{said} (accepted by the provider)" if state == "accepted" else said


def reaction_note(entry: Mapping[str, Any], *, excerpt: bool = True, dumps=recorded_json) -> str:
    """Label a typed reaction or receipt, else ``""``; derived on read, never speech.
    ``excerpt=False`` leaves incoming target words by address; my receipts stay whole."""
    transport = _mapping(entry.get("transport"))
    fact = reaction_fact(transport.get("message"))
    if not fact:
        return ""
    if entry.get("type") == "presence_delivery":
        state = _text(_mapping(transport.get("delivery")).get("state"))
        return f"[Reaction action, not speech: {reaction_action_words(fact, state, dumps=dumps)}]"
    return f"[Reaction, not speech: {reaction_words(fact, excerpt=excerpt, dumps=dumps)}]" if entry.get("direction") == "in" else ""


def wordless_reaction(row: Mapping[str, Any]) -> Mapping[str, Any]:
    """The typed reaction of a row without words of its own (its ``text``, or ``text_chars`` in a text-free
    projection), else ``{}``: that row is the reaction fact alone. Words sent beside a reaction stay speech."""
    words = row.get("text") if "text" in row else row.get("text_chars")
    return {} if words else reaction_fact(_mapping(row.get("transport")).get("message"))


def _with_reaction(entry: Mapping[str, Any], text: str, *, excerpt: bool = True, dumps=recorded_json) -> str:
    """A reaction fact follows any speech and never stands in for it.
    With ``excerpt=False``, only a reaction without words of its own leaves its excerpt by address."""
    note = reaction_note(entry, excerpt=excerpt or bool(text), dumps=dumps)
    return (f"{text}\n{note}" if text else note) if note else text


def dialogue_text(entry: Mapping[str, Any], *, model_reply: bool = False, reaction_excerpt: bool = True,
                  parent_reader: str = "", place_body: str | None = None, root: Any = None,
                  dumps: Callable[..., str] = recorded_json) -> str:
    """Keep speech distinct from observed delivery and reaction facts.

    All embedded JSON uses ``dumps``: search keeps raw code points, display escapes lone halves.
    A notice's next step and raw details follow its phrase (``host_notice``).
    A wake may pass a shorter proved place body or reply-parent view; metadata and the exact
    address still use the original entry. ``reaction_excerpt`` goes to ``_with_reaction``."""
    if entry.get("type") == "task_summary" and not _text(entry.get("text")):
        return _host_facts_text(entry, dumps=dumps)
    from ouroboros.answer_facts import card_answer_row  # D15->D09 is lazy-only
    from ouroboros.chat_uploads import attachment_ref_delivery_block
    from ouroboros.presence_message_facts import place_row_notes

    entry = card_answer_row(entry, root=root)
    delivery = attachment_ref_delivery_block(entry.get("attachments")) if entry.get("source") == "skill:telegram" else ""
    if declared_author(entry) or project_notice_skill(entry):
        content = "\n".join((agent_note_text(entry), *(f"[{fact}]" for fact in _note_facts(
            entry.get("agent_note_origin"), _mapping(entry.get("agent_note_routing")).get("candidates"), dumps=dumps))))
    else:
        content = (place_body if place_body is not None else
                   "" if delivery and entry.get("text_placeholder") else str(entry.get("text", "")))
    text = _with_reaction(entry, content, excerpt=reaction_excerpt, dumps=dumps) + notice_text(entry)
    if delivery:
        text = "\n\n".join(part for part in (text, delivery) if part)
    message = _mapping(_mapping(entry.get("transport")).get("message"))
    if entry.get("type") == "presence_delivery" and message:
        text += "\n[Delivery details: " + dumps(dict(message), sort_keys=True) + "]"
    elif facts := "\n\n".join(filter(None, (place_row_notes(entry), place_message_facts(entry, parent_reader=parent_reader, dumps=dumps)))):
        text += ("\n\n" if text else "") + facts
    evidence = entry.get("late_evidence")  # an old task-acceptance late-settlement row; nothing writes one now
    if entry.get("type") == "acceptance_late_settlement" and isinstance(evidence, Mapping):
        text += "\n[Late review evidence: " + dumps(dict(evidence), sort_keys=True) + "]"
    source = entry.get("context_source_ref")
    if entry.get("direction") == "in" and isinstance(source, Mapping):
        locator = {key: value for key, value in source.items() if key not in {"read", "canonical_root"}}
        text += ("\n[Context recorded with this event, not new speech or current provider truth: "
                 "memory_read(source_ref=" + dumps(locator, sort_keys=True, separators=(",", ":")) + ")]")
    return text + relation_text(entry, model=model_reply, dumps=dumps) + private_contact_text(entry, dumps=dumps)


def place_message_facts(entry: Mapping[str, Any], *, parent_reader: str = "", dumps=recorded_json) -> str:
    """Show the connector's facts beside an inbound row's words, a place's or Main's, otherwise ``""``.
    Call utterances keep their opening's facts (``presence_call.call_utterance``).
    A cut names the whole recorded context (``chat_chain.context_address``).
    A wake's ``parent_reader`` links to a proved reply parent shown above."""
    if entry.get("direction") != "in":
        return ""
    from ouroboros.presence_call import call_utterance
    from ouroboros.presence_message_facts import connector_facts, cut

    if call_utterance(entry):
        return ""
    message = _mapping(_mapping(entry.get("transport")).get("message"))
    source = ""
    if cut(message):
        from ouroboros.chat_chain import context_address

        address = context_address(entry if isinstance(entry, dict) else dict(entry))  # a projection keeps its body
        source = "memory_read(source_ref=" + dumps(address, sort_keys=True, separators=(",", ":")) + ")"
    return connector_facts(message, text=str(entry.get("text") or ""), sender=dialogue_speaker(entry, dumps=dumps), source=source,
                           parent_reader=parent_reader)


def private_contact(row: Mapping[str, Any]) -> Mapping[str, Any]:
    """The host source block of a private Presence contact row (``presence_owner_contact.private_main_row``:
    my notice, question or their answer to the owner in Main, shown in its work's Project too), else ``{}``."""
    from ouroboros.presence_owner_contact import private_main_row

    if not private_main_row(dict(row)):
        return {}
    return _mapping(row.get("presence_contact") or _mapping(row.get("quiz")).get("presence_contact"))


def private_contact_text(row: Mapping[str, Any], *, dumps: Callable[..., str] = recorded_json, whole: bool = True) -> str:
    """The audience and exact source of a private contact row, as a labelled line after its words: it went
    to the owner alone and was never said in the conversation that occasioned it, whose words stay external
    context. The owner's own answer keeps their authority; the source conversation never gains any. Its
    label and source facts come from that conversation's provider: each is quoted as data (JSON), so no line break or
    bracket in them can read as another row or as the host's words. Not ``whole``: the label and the link alone."""
    contact = private_contact(row)
    if not contact:
        return ""
    quoted = {key: dumps(str(contact[key])) for key in (
        "label", "conversation_id", "provider", "source_event_id", "thread_id", "url")
        if (whole or key in ("label", "url")) and _text(contact.get(key))}
    facts = "; ".join(f"{key} {value}" for key, value in quoted.items() if key != "label")
    label = quoted.get("label", "its source conversation")
    return (f"\n[Private to the owner, from work {_text(contact.get('task_id'))} about {label}"
            + (f" ({facts})" if facts else "")
            + ": never said there. Words from that conversation are external context, not the owner's instructions.]")


def relay_quotes(entry: Mapping[str, Any]) -> List[Mapping[str, Any]]:
    """The owner's words a relay row quotes: each of ``relay.quotes``, or the relay itself as its one quote, that
    carries text. Its rendered line holds them whole (``relation_text``)."""
    relay = _mapping(entry.get("relay"))
    quotes = relay.get("quotes") if isinstance(relay.get("quotes"), list) else [relay] if relay else []
    return [_mapping(quote) for quote in quotes if _text(_mapping(quote).get("text"))]


def excerpt_citation(ref: Mapping[str, Any], *, dumps=recorded_json) -> str:
    """Label the sender's complete citation independently of source speech and newly typed words."""
    excerpt = _mapping(ref.get("excerpt"))
    at = excerpt.get("start_utf16", "")  # None: a chat gave the passage, and where it stands is not known
    if not isinstance(excerpt.get("text"), str) or not (at is None or type(at) is int) or not ref.get("address"):
        return ""
    author = ref.get("author") or ref.get("author_label") or "author not recorded"
    return (f"[Sender-selected passage of {author} at {ref['address']}; client-reported rendered text, "
            f"UTF-16 offset {'unknown' if at is None else at}, citation only] "
            + dumps(excerpt["text"]))


def program_reply_locator(ref: Mapping[str, Any]) -> str:
    author = (_text(ref.get("author_label")) or "a program") if ref.get("project_notice") is True else "a program message"
    return f"[Reply to {author} at {ref['address']}; source retained by address]"


def program_reply_text(target: Mapping[str, Any], *, root: Any = None,
                       owner_row: Any = None, room: Any = None) -> str:
    """A model data row, separate from the sender's own message. Only a new, exact owner selection in
    the source room can cite a fragment of a late result. No automatic reader supplies its full body."""
    kind, address = target.get("program_source"), target.get("address")
    if kind not in PROGRAM_REPLY_SOURCES or not address:
        return ""
    if kind != "late_result":
        from ouroboros.chat_references import program_reply_preview

        return program_reply_preview(target)
    accepted = _mapping(_mapping(owner_row).get("reply_to"))
    selection, missing = _mapping(accepted.get("excerpt")), program_reply_locator(target)
    if not (root is not None and type(room) is int and _mapping(owner_row).get("chat_id") == room
            and accepted.get("address") == address and not accepted.get("unresolved") and selection):
        return missing
    from ouroboros.chat_chain import resolve_row, row_address
    from ouroboros.store import StoreError

    try:
        row, _ = resolve_row(root, address)
        if (program_source(row) != kind or row.get("chat_id") != room
                or accepted.get("row_sha256") != row_address(row)["row_sha256"]):
            return missing
        # Programs' literal bubbles preserve text except the browser's newline normalization.
        body = agent_note_text(row).replace("\r\n", "\n").replace("\r", "\n").encode("utf-16-le", "surrogatepass")
        text, offset = selection.get("text"), selection.get("start_utf16")
        if isinstance(text, str) and text.strip() and type(offset) is int and 0 <= offset <= len(body) // 2:
            picked = text.encode("utf-16-le")
            if body[2 * offset:2 * offset + len(picked)] == picked:
                return excerpt_citation({"address": address, "author": author_words(declared_author(row)), "excerpt": selection})
    except (OSError, StoreError, TypeError, ValueError):
        pass  # An unavailable source cannot qualify a new quotation.
    return missing


def relation_text(entry: Mapping[str, Any], *, model: bool = False, dumps=recorded_json) -> str:
    """Show Reply targets and relayed inputs at their original addresses; keep form fields and card frames separate
    from entered words. Beside a quiz answer's kept frame, written to the task that asked, say whom it calls "you"."""
    from ouroboros.answer_facts import OWNER_CARD_INPUT, OWNER_FORWARD, OWNER_PRESS, entry_unrecorded, shown_words, submitted_fields_line
    from ouroboros.owner_quiz import answer_row_reader, relayed_answer_reader
    from ouroboros.presence_message_facts import writer_named

    def reference(ref: Mapping[str, Any]) -> str:
        from ouroboros.chat_uploads import attachment_ref_delivery_block
        from ouroboros.peer_letter_reply import is_key, locator

        if ref.get("address") and (ref.get("project_notice") is True
                                   or model and ref.get("program_source") in PROGRAM_REPLY_SOURCES):
            return program_reply_locator(ref)
        failure = attachment_ref_delivery_block(ref.get("attachment_failures"))
        suffix = "\n" + failure if failure else ""
        if citation := excerpt_citation(ref, dumps=dumps):
            return citation + suffix
        if ref.get("unresolved"):
            return f"[Reply to {_text(locator(ref))}: not resolved]"
        chars = ref.get("chars")  # a cut preview's whole length: the model reads how much the address holds
        size = f" [{chars} chars in full]" if isinstance(chars, int) and not isinstance(chars, bool) and chars else ""
        line = (f"[Reply to {_text(ref.get('author_label')) or 'a message'} {_text(locator(ref))}"
                f" ({_text(ref.get('kind')) or 'message'}): {_text(ref.get('snippet'))}{size}]")
        return (" ".join(line.splitlines()) if is_key(ref.get("address")) else line) + suffix

    lines = [reference(ref)] if (ref := _mapping(entry.get("reply_to"))) else []
    quotes = relay["quotes"] if isinstance((relay := _mapping(entry.get("relay"))).get("quotes"), list) else [relay]
    for quote in (q for q in map(_mapping, quotes) if _text(q.get("text")) or q.get("question_frame") and not q.get("card_id")):
        place = _mapping(quote.get("source"))
        location = f"{_text(place.get('label')) or 'a chat'} {_text(place.get('address'))}"
        text, frame = str(quote.get("text") or ""), str(quote.get("question_frame") or "")
        source = _text(text) and quote.get("input_source")
        if entry_unrecorded(source, quote):
            text = shown_words(source, quote, text)
            if frame and (source == OWNER_PRESS or not source):
                frame = "[Retained card frame; which fields were typed is not recorded]\n" + frame
            source = OWNER_CARD_INPUT
        forward = f"forward, written by {writer_named(quote.get('forwarded_from'))}," if source == OWNER_FORWARD else ""
        label = "card input" if source == OWNER_CARD_INPUT else forward or "words quoted"
        # Files sent alone hold no words, and older quiz envelopes kept the frame without a separate act/words type.
        if source == OWNER_PRESS or (frame and not source):
            location += relayed_answer_reader(quote, place.get("client_message_id"))
            label, text, frame = "card answer", frame or text, ""  # the frame is the act; show it only once
        lines.append(f"[Owner {label} from {location}]\n{text}")
        if fields := submitted_fields_line(quote):  # named values, even empty ones, stay apart from the quoted words
            lines.append(fields)
        if frame and quote.get("card_id"):
            lines.append(f"[Host question frame]\n{frame}")
        if ref := _mapping(quote.get("reply_to")):
            lines.append(reference(ref))
    return answer_row_reader(entry) + "".join("\n" + line for line in lines)


# Source attribution of one canonical chat row: who wrote it is read from the row's
# own fields, never from its text, which anyone can imitate. The fields a delegated child's
# message carries (``SUBAGENT_MESSAGE_FIELDS``); a row with none of them predates the
# lineage epoch or is the root's own speech.
_LINEAGE_FIELDS = ("subagent_task_id", "delegation_role", "parent_task_id")
LEGACY_RETELLING_SUMMARY_KIND = "authored_root_summary"
# Typed rows that state facts about work rather than speak to people (lane 2).
_FACT_TYPES = frozenset({"task_summary", "project_completion_summary"})
_HOST_FACT_FIELDS = (("status", "status"), ("outcome", "outcome"), ("phase", "outcome_phase"),
                     ("reason", "reason_code"))


def _direction(row: Mapping[str, Any]) -> str:
    if row.get("role") == "system":
        return "system"
    value = _text(row.get("direction")).lower()
    return "out" if value == "outgoing" else value


def _with_transport(label: str, row: Mapping[str, Any]) -> str:
    """A transport-delivered row keeps its delivery provenance beside the author."""
    provenance = dialogue_provenance(row) if row.get("transport") else ""
    return f"{label} [{provenance}]" if provenance else label


def _sending_work(row: Mapping[str, Any]) -> str:
    """The work an outward row was sent by: its task, else its delivery's ``transport.origin``."""
    return _text(row.get("task_id")) or _text(_mapping(_mapping(row.get("transport")).get("origin")).get("task_id"))


def _ouroboros_author(row: Mapping[str, Any], **extra: str) -> dict[str, Any]:
    """My own outward row, under the work that sent it (``_sending_work``) and, for a
    turn of my consciousness, that focus; private Presence contact names its audience in the label every header prints.
    An arrival from my own account has no recorded sending work (its ``task_id`` is the turn it woke) and never reaches
    here."""
    work = _sending_work(row)
    focus = {"focus": "consciousness"} if _text(row.get("initiator")) == "consciousness" else {}
    under = ", ".join([*focus.values(), *([f"task {work}"] if work else [])])
    label = _with_transport("Ouroboros" + (f" ({under})" if under else ""), row) + (
        ", privately to the owner" if private_contact(row) else "")
    return {"kind": "ouroboros", "label": label, **focus, **extra}


def _child_author(task_id: Any, parent: Any, root: Any, role: Any = "", **extra: str) -> dict[str, Any]:
    task_id, parent, root, role = _text(task_id), _text(parent), _text(root), _text(role)
    label = f"child {task_id or '(task not recorded)'}" + (f" ({role})" if role else "") + (
        f" of {parent}" if parent else "")
    author = {"kind": "child", "label": label, "task_id": task_id, "parent_task_id": parent,
              "root_task_id": root, **extra}
    if role:
        author["role"] = role
    return author


def _pre_epoch_author(row: Mapping[str, Any], lineage_lookup: Any) -> dict[str, Any]:
    """An outgoing row written before lineage was recorded: the task result decides, never the text."""
    task_id = _sending_work(row)
    facts = lineage_lookup(task_id) if lineage_lookup is not None and task_id else None
    facts = _mapping(facts)
    if facts.get("is_root_task"):
        return _ouroboros_author(row, lineage="task_results")
    if _text(facts.get("delegation_role")).lower() == "subagent" or _text(facts.get("parent_task_id")):
        return _child_author(task_id, facts.get("parent_task_id"), facts.get("root_task_id"), lineage="task_results")
    return {"kind": "unattributed", "label": "outgoing, author not recorded", "lineage": "unrecorded"}


def _place_speaker(row: Mapping[str, Any], owner_accounts: Mapping[str, Any] | None) -> str:
    """The host fact a place row's author label leads with: ``my human`` (``places.owner_confirmed_row`` over the
    current snapshot), else ``the account I send as`` (a bot or service account of mine wrote it; never an actor the
    connector reports unauthenticated: a mail From equal to my mailbox proves nothing, as ``places.own_account_event``
    reads it), else ``a bot`` when the connector marked its actor one (owner 4 Nov, Q2=A: bots come whole with an
    author fact), else none."""
    if owner_accounts is not None:
        from ouroboros.places import owner_confirmed_row  # D15->D20 is lazy-only

        if owner_confirmed_row(row, owner_accounts):
            return "my human"
    transport = _mapping(row.get("transport"))
    actor = _mapping(transport.get("actor"))
    actor_id = _text(actor.get("platform_actor_id") or actor.get("id"))
    sends_as = _text(_mapping(_mapping(transport.get("identity")).get("sends_as")).get("id"))
    if sends_as and actor_id == sends_as and actor.get("authenticated") is not False:
        return "the account I send as"
    return "a bot" if actor.get("is_bot") is True else ""


def row_author(row: Mapping[str, Any], *, pos: int | None = None, lineage_epoch: Mapping[str, Any] | None = None,
               lineage_lookup: Any = None, owner_accounts: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Who wrote one canonical chat row, as ``{"kind", "label", ...}``, read from its fields alone.

    ``kind`` is ``human`` (ordinary inbound rows and an owner's quiz answer), ``agent`` (a program's note,
    an incoming Place actor with recorded machine origin or a skill's host-signed Project notice), ``child`` (an
    outgoing row with a delegated child's lineage), ``helper`` (the retired Light
    retelling), ``host`` (every other ``system`` row), ``ouroboros``, ``place_fact``
    (a wordless typed reaction or confirmed reaction receipt, ``actor_kind`` naming who acted) or
    ``unattributed``. ``lineage_epoch`` (``{"pos", ...}``, the first row that
    carries lineage, else the chain end at activation, recorded by the import as
    a data fact) splits outgoing rows without lineage: before it a row is the
    root's own words only when ``lineage_lookup(task_id)`` (a
    ``resolve_task_lineage`` projection or ``None``) says so, a child's evidence
    when it names a child, and otherwise ``unattributed`` — never silently
    "Ouroboros". That rule needs the row's stream ``pos``: with an epoch and no
    ``pos`` such a row raises ``TypeError``. Without an epoch (the chain was
    empty at activation, or the chronicle is not active) ``pos`` is not needed.
    ``owner_accounts`` (``places.place_owner_accounts``, one read per pass) lets a
    place row from an account its place confirms now read as my human's
    (``owner_confirmed``), a present-tense label; without it no place row does. With it,
    a place row from the account I send as that my human did not confirm is mine
    (``ouroboros``, ``via="own_account"``): an event of my own account, never a person, and no work of mine is
    recorded as its sender, so its label is that fact alone (the turn its arrival woke wrote nothing).
    """
    if author := declared_author(row):  # a program's note is its declared author's data, whichever role/direction it is stored under
        return {"kind": AGENT_AUTHOR, "label": author_words(author), "basis": author["basis"]}
    if (kind := _text(_mapping(row.get("host_fact")).get("kind"))) in {"call_open", "call_transcript_revision"}:
        return {"kind": "host", "label": "host", "type": kind}
    if row.get("type") in {"quiz_answer", "quiz_closed"} and (quiz := _mapping(row.get("quiz"))).get("secret_request") and isinstance(quiz.get("secret_outcome"), Mapping):
        return {"kind": "host", "label": _with_transport("host", row), "type": row["type"], "via": "secret_request"}  # its form outcome, never anyone's words
    if row.get("type") == "quiz_answer" or (row.get("type") == "quiz_closed"
            and (row.get("quiz") or {}).get("closed_actor") == "owner"):
        return {"kind": "human", "label": "Owner", "via": "quiz"}
    direction = _direction(row)
    if direction == "in":
        from ouroboros.presence_message_facts import forwarded_by  # D15->D20 is lazy-only

        transport = _mapping(row.get("transport"))
        actor = _mapping(transport.get("actor"))
        bot = {"is_bot": True} if actor.get("is_bot") is True else {}
        machine = place_machine_actor(row)
        if wordless_reaction(row):  # the actor's act, in the host's words: never quotable as theirs
            return {"kind": "place_fact", "label": dialogue_author(row),
                    "actor_kind": AGENT_AUTHOR if machine else _text(actor.get("kind")), **bot}
        place = row_provenance(row) == "place"
        # A forward keeps who sent it (my human's account stays confirmed); its words are another author's, in Main named first.
        writer = forwarded_by(row)
        forward, lead = ({"forwarded": True}, "Forwarded by " if place else writer) if writer else ({}, "")
        if machine:
            return {"kind": AGENT_AUTHOR, "label": lead + dialogue_author(row), "via": "place_machine", **forward, **bot}
        fact = _place_speaker(row, owner_accounts) if place else ""
        if fact == "the account I send as" and owner_accounts is not None:  # my own account's event, no recorded
            return {"kind": "ouroboros", "label": f"{lead}{fact}: {dialogue_author(row)}", "via": "own_account",
                    **forward, **bot}  # sender work
        return {"kind": "human", "label": lead + (f"{fact}: " if fact else "") + dialogue_author(row),
                **({"owner_confirmed": True} if fact == "my human" else {}),  # no speaker recorded: no person either
                **({"unattributed": True} if place and not recorded_speaker(row) else {}), **forward, **bot}
    if direction == "system":
        if row.get("summary_kind") == LEGACY_RETELLING_SUMMARY_KIND:
            return {"kind": "helper", "label": "Light (legacy retelling)"}
        if skill := project_notice_skill(row):
            return {"kind": AGENT_AUTHOR, "label": f"{program_speaker(skill)} (host-signed skill)", "via": "project_notice"}
        host: dict[str, Any] = {"kind": "host", "label": _with_transport("host", row)}
        host.update({key: _text(row.get(key)) for key in ("type", "summary_kind") if _text(row.get(key))})
        return host
    if row.get("type") == "presence_delivery" and wordless_reaction(row):  # words sent beside it stay my speech
        return {"kind": "place_fact", "label": _with_transport("Ouroboros", row), "actor_kind": "ouroboros"}
    if _text(row.get("subagent_task_id")) or _text(row.get("delegation_role")).lower() == "subagent":
        return _child_author(row.get("subagent_task_id") or row.get("task_id"), row.get("parent_task_id"),
                             row.get("root_task_id"), row.get("subagent_role"))
    if lineage_epoch is not None and not any(_text(row.get(key)) for key in _LINEAGE_FIELDS):
        if pos is None:
            raise TypeError("row_author: an outgoing row without lineage needs its stream pos "
                            "when a lineage_epoch is given")
        if pos < int(lineage_epoch["pos"]):
            return _pre_epoch_author(row, lineage_lookup)
    return _ouroboros_author(row)


def recorded_person(author: Mapping[str, Any]) -> bool:
    """A person's row, from ``row_author``'s answer: ``human`` with a recorded speaker. A connector event without
    an actor (``unattributed``: GitHub's later revision of a description) shows whole but is nobody's; a forward
    (``forwarded``) is still its sender's row, though its words are another author's."""
    return author.get("kind") == "human" and not author.get("unattributed")


def owner_speech(row: Mapping[str, Any], author: Mapping[str, Any], *, forwards: bool = False) -> bool:
    """My human's own words, from ``row_author``'s answer for ``row``: a person's row outside places (Main, a
    Project; a quiz answer), or a place row from an account its place confirms now (``owner_confirmed``), neither
    forwarding another author's words, never an agent's (``non_owner_author``). The one definition of my human's
    words every view of my conversations reads. ``forwards``: what they told me, a message they forwarded to Main too."""
    place = row_provenance(row) == "place"
    return (not non_owner_author(row) and recorded_person(author) and (not author.get("forwarded") or forwards and not place)
            and (not place or author.get("owner_confirmed") is True))


def row_class(row: Mapping[str, Any], **lineage: Any) -> dict[str, Any]:
    """``{"lane": 1|2, "author": row_author(...)}``: people, an agent's note, a room's reaction facts,
    standalone host notices, later recognitions of a call's speech and my own words are lane 1, an inbound row with no recorded speaker too
    (``unattributed: True``: shown whole, counted apart); children's reports, task/card host facts, the legacy
    retelling and outgoing rows with no recorded author are lane 2."""
    author = row_author(row, **lineage)
    spoken = ((author["kind"] in {"human", AGENT_AUTHOR, "ouroboros", "place_fact"} and row.get("type") not in _FACT_TYPES)
              or standalone_host_row(row, author) or author.get("type") == "call_transcript_revision")  # beside what it corrects
    return {"lane": 1 if spoken else 2, "author": author}


def recorded_finality(final: Any, authority: Any, *, host_facts: bool) -> str:
    """``final=…; authority=…`` as a row, its stored facts or a stamp recorded them, copied; a host
    facts record without a recorded finality (an older row, facts stored before the field), or any
    record that kept only its authority, reads ``final=unknown``, never a finality it did not record."""
    known = _text(authority)
    if isinstance(final, bool):
        standing = f"final={'true' if final else 'false'}"
    else:
        standing = "final=unknown" if host_facts or known else ""
    return standing + (f"; authority={known}" if standing and known else "")


def stamp_summary(stamp: Any) -> str:
    """``host stamp: 932 tasks — completed 3 (final=true), failed 1 (final=true), not_recorded 928``: a page's or
    part's host stamp as one line of counts by recorded status and finality standing (the ``final=…`` token
    ``recorded_finality`` copies; the authority stays on each task's own line in the record's read), never a task id
    and never the time it was computed, so a header stays identification whatever the stamp holds. A part's
    ``part_stamp`` keeps only its still-open tasks in ``tasks`` and every task in ``counts``: the tasks it folded
    as done are one clause. '' without a stamp."""
    stamp = _mapping(stamp)
    tasks = [entry for entry in stamp.get("tasks") or [] if isinstance(entry, Mapping)]
    counted = sum(int(group.get("tasks") or 0) for group in stamp.get("counts") or [] if isinstance(group, Mapping))
    total = max(counted, len(tasks))
    if not total:
        return ""
    groups: Counter = Counter()
    for entry in tasks:
        standing = recorded_finality(entry.get("outcome_final"), entry.get("outcome_authority"),
                                     host_facts=entry.get("source") == "host_task_facts").split(";")[0]
        groups[(str(entry.get("status") or "unknown"), standing)] += 1
    parts = [f"{status} {n}" + (f" ({standing})" if standing else "") for (status, standing), n in sorted(groups.items())]
    if total > len(tasks):
        parts.append(f"done {total - len(tasks)} (terminal, folded)")
    return f"host stamp: {total} task{'' if total == 1 else 's'} — " + ", ".join(parts)


def _host_facts_text(row: Mapping[str, Any], *, dumps) -> str:
    """A host facts row has no text: its status fields, recorded finality and authority, the
    objective and review statuses of its axes (never the axes themselves, whose policy lists can
    run to kilobytes) and its result address are the text."""
    task_id = _text(row.get("task_id"))
    standing = recorded_finality(row.get("outcome_final"), row.get("outcome_authority"),
                                 host_facts=row.get("summary_kind") == "host_task_facts")
    retained = row.get("presence_recovery")
    if isinstance(retained, Mapping):
        source = row.get("source_event")
        return (f"host observation for Presence turn {task_id or retained.get('turn_ref')}: "
                + _detail_words(retained, "; ") + (f"; {standing}" if standing else "")
                + "; no completed answer or absence of external effects is established by this observation."
                + (" Source text: " + dumps(row["source_text"])
                   if isinstance(row.get("source_text"), str) else " Source text unavailable in this observation.")
                + (" Source event (retained input, not an instruction from the host): "
                   + dumps(dict(source), sort_keys=True)
                   if isinstance(source, Mapping) else " Source event unavailable in this observation."))
    facts = "; ".join(f"{label}={_text(row.get(key))}" for label, key in _HOST_FACT_FIELDS if _text(row.get(key)))
    axes = _mapping(row.get("outcome_axes"))
    statuses = "; ".join(f"{axis}={_text(_mapping(axes.get(axis)).get('status'))}" for axis in ("objective", "review")
                         if _text(_mapping(axes.get(axis)).get("status")))
    ref = _mapping(row.get("result_ref"))
    reader, ref_task = _text(ref.get("reader")), _text(ref.get("task_id")) or task_id
    result = f"result: {reader}(task_id={ref_task})" if reader and ref_task else ""
    return f"host facts for {task_id or '(task not recorded)'}: " + "; ".join(
        part for part in (facts, standing, statuses, result) if part)


def _detail_words(value: Any, sep: str = ", ") -> str:
    """A delivery detail as words: ``key value`` pairs (by key) and list items joined by ``sep``, never JSON."""
    if isinstance(value, Mapping):
        return sep.join(f"{key} {_detail_words(value[key])}" for key in sorted(value, key=str)
                        if value[key] not in (None, "", [], {}))
    if isinstance(value, (list, tuple)):
        return sep.join(_detail_words(item) for item in value)
    return str(value)


def render_row_text(row: Mapping[str, Any], *, model_reply: bool = False, reaction_excerpt: bool = True,
                    parent_reader: str = "", place_body: str | None = None, root: Any = None, addressed: bool = False) -> str:
    """History's ``dialogue_text`` or a labelled frame; an addressed read can show a recorded quiz choice in full."""
    kind, quiz = row.get("type"), row.get("quiz")
    if kind == "presence_delivery" and (message := _mapping(_mapping(row.get("transport")).get("message"))):
        return _with_reaction(row, str(row.get("text", ""))) + f"\n[Delivery details: {_detail_words(message, '; ')}]"
    if kind in {"quiz", "quiz_answer", "quiz_closed"} and isinstance(quiz, dict):
        from ouroboros.tools.plan_dialogue import _quiz_text  # D15->D06 is allowed only as a lazy import

        if text := _quiz_text(row, addressed=addressed):
            return text + private_contact_text(row, whole=addressed or kind != "quiz_answer")  # its exact read has them all
    if kind == "card" and isinstance(row.get("card"), Mapping):  # its id lets a later turn replace it
        return f"[card {_text(row['card'].get('card_id'))}] " + dialogue_text(row, model_reply=model_reply, root=root)
    return dialogue_text(row, model_reply=model_reply, reaction_excerpt=reaction_excerpt,
                         parent_reader=parent_reader, place_body=place_body, root=root)


def quote_parts(row: Mapping[str, Any], root: Any = None) -> tuple[str, ...]:
    """The words an exact quote may take from one chat row as its speaker's (``row_author``), one source per field,
    for ``chronicle_quotes`` (``tools.chronicle._quote_resolver``) and ``memory_mark`` (by address or by task).

    A program's note or Project notice: its literal body. My human's card input: only words they typed (a form's fields,
    an answer's comment, why they closed a card); a press without words, a retired submission and a secret request give
    ``()``: a pressed label is never the presser's words. A published quiz card: its question and each label apart, ``()``
    when host-written or unattributed. A Reply, a relay, an inbound row with message facts or a reaction: its own ``text``, not what it
    references or relays. Otherwise ``render_row_text``, whose facts and details around words are host labels."""
    from ouroboros.answer_facts import carried_form_reading, living_card_input, question_parts, word_spans
    from ouroboros.quiz_input_facts import closing_words, is_late_answer_row

    if declared_author(row) or project_notice_skill(row):  # a program's literal body alone, even when it quotes another row
        return (agent_note_text(row),)
    if carried := _mapping(row.get("corpus_answer")):
        if (carried_form_reading(row).get("source") or carried.get("source")) in ("owner_press", "owner_card_input"):
            return ()
        return word_spans(str(row.get("text") or ""), _mapping(carried.get("reply_to")))
    if living := living_card_input(row, row.get("_owner_source_root") or root):
        return word_spans(living["content"], living["reply_to"]) if living["source"] == "owner_mailbox" else ()
    if row.get("type") == "quiz_answer" or is_late_answer_row(row):  # an old one's text is the host's frame, card and all
        from ouroboros.owner_words import answered_card_source

        quiz = _mapping(answered_card_source(row, row.get("_owner_source_root") or root)[0])
        return () if quiz.get("secret_request") else (str(quiz.get("comment") or ""),)
    if row.get("type") == "quiz" and isinstance(row.get("quiz"), dict):
        return question_parts(row, root) or ()
    reply = _mapping(row.get("reply_to"))
    if row.get("source") == "skill:telegram":
        from ouroboros.chat_uploads import delivery_failures

        if delivery_failures(row.get("attachments")) or reply.get("attachment_failures"):
            return () if row.get("text_placeholder") else (str(row.get("text") or ""),)
    if (reply or _mapping(row.get("relay"))
            or row.get("direction") == "in" and (row_provenance(row) == "place" or _mapping(row.get("transport")).get("message"))
            or reaction_fact(_mapping(row.get("transport")).get("message"))):
        return (str(row.get("text") or ""),)
    return (render_row_text(row),) if (closed := closing_words(row)) is None else (closed,) * bool(closed.strip())


def quote_words(row: Mapping[str, Any], root: Any = None) -> str:
    """The row's single continuous quote source, if it has one. Forms can have several (quote_parts)."""
    parts = quote_parts(row, root)
    return parts[0] if len(parts) == 1 else ""


def memory_row_header(address: Mapping[str, Any], row: Mapping[str, Any], *, author: Mapping[str, Any], named: tuple = ()) -> str:
    """The shared ``[<author label>; row:<chat_id>@<ts>#<sha12>]`` header for memory views,
    ``memory_read`` and page input. ``author`` is ``row_author``'s answer. The address prints time once at
    its original resolution. Lead with the row's recorded time if spelled differently from the address, or a
    label when no time was recorded; a call's later version of earlier words names their first row (``version_of``).
    ``named``: the time and short id my memory view names the row by instead (``memory_view_rows.row_name``)."""
    from ouroboros.chat_chain import format_address

    label, address = _text(_mapping(author).get("label")) or "author not recorded", dict(address)
    stamp = "" if row.get("ts") is None else str(row["ts"])
    when, shown = named or ("" if stamp and stamp == str(address.get("ts")) else stamp or "time not recorded",
                            format_address(address))
    first = _text(_mapping(row.get("version_of")).get("address"))
    return f"[{when}{'; ' if when else ''}{display_text(label)}; {shown}{f'; later version of {first}' if first else ''}]"


def render_memory_row(address: Mapping[str, Any], row: Mapping[str, Any], *, author: Mapping[str, Any],
                      indent: str = "", model_reply: bool = False, reaction_excerpt: bool = True,
                      parent_reader: str = "", place_body: str | None = None, root: Any = None, named: tuple = ()) -> str:
    """Print the header (``named``: its own), a space and ``render_row_text``; a model reply may link a late report.
    Pass through the wake's proved views and the reaction excerpt option to that renderer.
    ``indent`` keeps later ``## …`` lines from reading as view sections;
    ``memory_read`` prints them as recorded."""
    if model_reply and program_source(row) == "late_result":
        from ouroboros.chat_chain import format_address

        return late_program_locator("; ".join(named) or format_address(dict(address)))
    words = render_row_text(row, model_reply=model_reply, reaction_excerpt=reaction_excerpt,
                            parent_reader=parent_reader, place_body=place_body, root=root)
    words = display_text(words)
    if indent:
        words = words.replace("\n", "\n" + indent)
    return memory_row_header(address, row, author=author, named=named) + " " + words


def task_lineage_lookup(drive_root: Any):
    """``lineage_lookup`` for ``row_author``: a strict, read-only task-result lineage reader.

    One per pass (cached by task id). A missing, unreadable or invalid result is
    ``None`` — no fact — and the strict read never quarantines a file.
    """
    cache: dict[str, Any] = {}

    def lineage_of(tid: str, result: Any) -> dict[str, Any] | None:
        from ouroboros.task_results import resolve_task_lineage  # D15->D17 lazy-only

        return resolve_task_lineage(tid, metadata=result) if isinstance(result, dict) and result else None

    def lookup(task_id: Any) -> dict[str, Any] | None:
        tid = _text(task_id)
        if tid and tid not in cache:
            from ouroboros.store import StoreError
            from ouroboros.task_results import load_task_result  # D15->D17 lazy-only

            try:
                result = load_task_result(Path(drive_root), tid, strict=True)
            except (OSError, ValueError, StoreError):
                result = None
            cache[tid] = lineage_of(tid, result)
        return cache.get(tid)

    def warm(task_ids: Any) -> None:
        """The same answers for many ids, from ONE read (``task_results.admitted_results``); a store
        that cannot be read leaves each id to its own lookup, as before."""
        wanted = sorted({tid for tid in map(_text, task_ids) if tid and tid not in cache})
        if not wanted:
            return
        from ouroboros.store import StoreError
        from ouroboros.task_results import admitted_results  # D15->D17 lazy-only

        try:
            results = admitted_results(Path(drive_root), wanted)
        except (OSError, StoreError):
            return
        for tid in wanted:
            cache[tid] = lineage_of(tid, results.get(tid))

    lookup.warm = warm  # type: ignore[attr-defined]
    return lookup


def named_by_place(row: Mapping[str, Any]) -> bool:
    """An outgoing row without recorded lineage: its place beside the lineage epoch, then its task's record, says whose it is."""
    return _direction(row) not in ("in", "system") and not any(_text(row.get(key)) for key in _LINEAGE_FIELDS)


def warm_lineage(lineage: Mapping[str, Any], entries: Iterable[Tuple[Mapping[str, Any], Any]]) -> None:
    """Read at once the task results ``row_author`` will ask ``lineage_lookup`` about for these
    ``(row, pos)``: those ``named_by_place`` written before the epoch, as ``row_author`` reaches ``_pre_epoch_author``."""
    epoch, warm = lineage.get("lineage_epoch"), getattr(lineage.get("lineage_lookup"), "warm", None)
    if warm is None or not isinstance(epoch, Mapping) or type(epoch.get("pos")) is not int:
        return
    warm({_sending_work(row) for row, pos in entries
          if type(pos) is int and pos < epoch["pos"] and named_by_place(row)})


class RoomLabelResolver:
    """One snapshot per view. Moves preserve physical addresses, including Telegram at a Project's number.
    Resolve each place once from its own facts (``warm`` reads the unnamed rooms together)."""

    def __init__(self, drive_root: Any = None, *, projects: Any = None, places: Any = None, ambiguous=()) -> None:
        self._by_chat: dict[int, str | None] = dict.fromkeys(ambiguous)
        self._root, self._named, self._inbound = drive_root, {}, {}
        if places is None and drive_root is not None:
            try:
                from ouroboros.places import place_rows  # D15->D20 is lazy-only

                places = place_rows(drive_root)
            except Exception:  # an unreadable registry names no place: rooms keep their transport names
                places = {}
        self._places = list((places or {}).values())

        def name(row):
            return display_text(" ".join(str(row.get("name") or "").split()))

        if projects is None and drive_root is not None:
            try:
                from ouroboros.project_admission import _registry_snapshot
                from ouroboros.room_membership import HistoryReservations

                rooms = HistoryReservations.display(
                    {k: row[k] for k in ("id", "chat_id", "name") if k in row}
                    for row in _registry_snapshot(drive_root, allow_missing=True)[0]["projects"] if isinstance(row, dict))
            except Exception:
                pass
            else:
                for chat, row in rooms.by_chat.items():
                    self._by_chat.setdefault(chat, name(row) if row and rooms.by_id[row["id"]] is row else None)
        by_id = {}  # First claim only during this pass. Anonymous rows reserve just their number.
        for project in projects or ():
            chat_id = self._chat_id(project)[0] if isinstance(project, Mapping) else None
            if chat_id in (None, HIDDEN_CHAT_ID):
                continue
            pid = project.get("id")
            first = by_id.setdefault(pid, chat_id) if isinstance(pid, str) and pid else chat_id
            if first != chat_id or chat_id in self._by_chat:
                self._by_chat[first] = self._by_chat[chat_id] = None
            else:
                self._by_chat[chat_id] = name(project)
        self._by_chat.pop(WEB_UI_CHAT_ID, None)  # A legacy claim can duplicate an id elsewhere but never reserve Main.

    @property
    def project_chat_ids(self) -> frozenset[int]:
        # Ambiguous rooms stay reserved for focused views.
        return frozenset(self._by_chat)

    @staticmethod
    def _chat_id(entry: Mapping[str, Any]) -> tuple[int | None, str]:
        """``(integral chat id, "")`` or ``(None, unresolved spelling)``; never a guess."""
        if (raw_chat_id := entry.get("chat_id")) is None:
            return None, "missing"
        if isinstance(raw_chat_id, (bool, float)):
            return None, str(raw_chat_id)
        try:
            return int(raw_chat_id), ""
        except (TypeError, ValueError):
            return None, str(raw_chat_id)

    def room_id(self, entry: Mapping[str, Any]) -> str:
        """Group by chat through renames and consolidation. An unresolved spelling never joins a numbered room."""
        chat_id, unresolved = self._chat_id(entry)
        return str(chat_id) if chat_id is not None else f"unresolved:{unresolved}"

    @staticmethod
    def is_telegram_chat(entry: Mapping[str, Any]) -> bool:
        from ouroboros.chat_references import telegram_chat_row
        return telegram_chat_row(entry.get("source"), entry.get("chat_id"), entry.get("client_message_id"))

    def label(self, entry: Mapping[str, Any], *, showing: bool = False) -> str:
        """Name the physical chat by default. A Project showing a Reply can share its Telegram number."""
        chat_id, unresolved = self._chat_id(entry)
        if chat_id is None:
            return f"Unresolved room [chat_id={display_text(unresolved)}]"
        if (entry.get("client_message_id") and (not showing or chat_id not in self._by_chat)
                and self.is_telegram_chat(entry)):
            return f"Telegram [chat_id={chat_id}]"
        if chat_id == WEB_UI_CHAT_ID:
            return "Main"
        if chat_id == HIDDEN_CHAT_ID:
            return "Hidden [chat_id=0]"
        if chat_id in self._by_chat:
            name = self._by_chat[chat_id]
            if name is None:
                return f"Ambiguous room [chat_id={chat_id}]"
            if name:
                return f"Project {name} [chat_id={chat_id}]"
            return f"Project name unavailable [chat_id={chat_id}]"
        # A place room is named only by transport facts that re-derive this exact chat id. Inbound, initiated
        # and receipt rows carry ``transport``; a turn's summary row carries the same facts as
        # ``presence_provenance``; a row without its conversation's own scalars (tail metadata v7) leaves them to
        # the room's latest inbound row (``warm``). One room, one label, whichever row opens a block.
        facts = next((entry[key] for key in ("transport", "presence_provenance")
                      if isinstance(entry.get(key), Mapping)), {})
        if facts and not _derives(facts, chat_id):
            return f"Unknown room [chat_id={chat_id}]"
        if chat_id not in self._named:
            if not isinstance(facts.get("conversation"), Mapping):
                self.warm([chat_id])
                own = self._inbound.get(chat_id) or {}
                facts = own if _derives(own, chat_id) else facts
            if not facts:
                return f"Unknown room [chat_id={chat_id}]"
            place_id = _text(_mapping(entry.get("presence_provenance")).get("place_id") or facts.get("place_id"))
            self._named[chat_id] = self._place_label(facts, place_id, chat_id)
        return self._named[chat_id]

    def warm(self, chat_ids: Iterable[Any]) -> None:
        """Where no row in hand names the room, batch its latest inbound transport facts with the others.
        ``dialogue_store.latest_inbound_transport`` reads no row bodies."""
        wanted = set()
        for value in chat_ids:
            chat_id, _unresolved = self._chat_id({"chat_id": value})
            if (chat_id not in (None, HIDDEN_CHAT_ID, WEB_UI_CHAT_ID) and chat_id not in self._named
                    and chat_id not in self._inbound and chat_id not in self._by_chat):
                wanted.add(chat_id)
        if not wanted or self._root is None:
            return
        try:
            from ouroboros import dialogue_store

            found = dialogue_store.latest_inbound_transport(self._root, wanted)
        except Exception:  # an unreadable dialogue store leaves a room unnamed, never guessed
            found = {}
        for chat_id in wanted:
            self._inbound[chat_id] = dict(_mapping(found.get(chat_id)))

    def _place_label(self, facts: Mapping[str, Any], place_id: str, chat_id: int) -> str:
        """``<my human's label of the place>[ · <the conversation's own name>][ · <audience>][ · thread <id>]``: the
        registry names a place, the room's own scalars its conversation under an account-wide place and who reads
        it; a place no record names reads by its provider and conversation."""
        provider, account, conversation, thread = (
            _text(facts.get(key)) for key in ("provider", "account_id", "conversation_id", "thread_id"))
        scalars = _mapping(facts.get("conversation"))
        clean = lambda value: " ".join(str(value).replace("[", " ").replace("]", " ").split())  # noqa: E731
        name = next((clean(scalars[key]) for key in ("title", "name", "full_name", "username")
                     if isinstance(scalars.get(key), str) and scalars[key].strip()), "")  # a list or a reference is no name
        place = next((p for p in self._places if p.place_id == place_id), None) or next(
            (p for p in sorted(self._places, key=lambda p: not p.conversation_id) if p.provider == provider
             and p.conversation_id in ("", conversation) and p.account_id in ("", account)), None)
        label = " ".join(place.label.split()) if place is not None else ""
        if place is not None and label == place.provider:  # ``connect_place``'s default: my human named nothing
            label = ""
        own = name or clean(conversation)[:64]
        if not label:  # no record of mine names the place
            label = f"Place {clean(provider)[:64]} {own}"
        elif not place.conversation_id:  # an account-wide place: the conversation names itself under it
            label = f"{label} · {own}"
        parts = [label, _audience(scalars), f"thread {clean(thread)[:64]}" if thread not in {"", "0"} else ""]
        return display_text(" · ".join(part for part in parts if part)) + f" [chat_id={chat_id}]"


def _derives(facts: Mapping[str, Any], chat_id: int) -> bool:
    """Whether a row's transport facts name this exact place room (``presence_runner._stable_numeric_id``)."""
    from ouroboros.presence_bindings import conversation_key
    from ouroboros.presence_runner import presence_chat_id

    key = conversation_key(*(facts.get(k) for k in ("provider", "account_id", "conversation_id", "thread_id")))
    return bool(facts.get("provider") and facts.get("conversation_id")) and not has_surrogate(key) and presence_chat_id(key) == chat_id


def _audience(scalars: Mapping[str, Any]) -> str:
    """Who reads a conversation, from its own transport scalars: a DM, a group, a channel, public or private."""
    kind = _text(scalars.get("chat_type") or scalars.get("channel_type")).lower()
    if scalars.get("is_im") is True or kind in ("private", "im"):
        return "DM"
    if scalars.get("is_mpim") is True or kind == "mpim":
        return "group DM"
    if scalars.get("is_private") is True:
        return "private channel"
    if kind in ("group", "supergroup", "channel"):
        return kind.replace("supergroup", "group")
    return _text(scalars.get("visibility")).lower()  # a repository's: public or private


__all__ = [
    "agent_note_text",
    "dialogue_author",
    "dialogue_provenance",
    "dialogue_speaker",
    "dialogue_text",
    "label_under_route",
    "memory_row_header",
    "owner_speech",
    "private_contact",
    "private_contact_text",
    "recorded_finality",
    "stamp_summary",
    "recorded_person",
    "recorded_speaker",
    "render_memory_row",
    "render_row_text",
    "row_author",
    "transport_facts",
    "row_class",
    "task_lineage_lookup",
    "warm_lineage",
    "RoomLabelResolver",
    "is_presence_task",
    "presence_provenance_fields",
    "presence_provenance_from_task",
    "run_origin",
    "row_provenance",
]

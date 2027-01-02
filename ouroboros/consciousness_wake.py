"""The wake-up message, its observation and the wake's task metadata (Background Consciousness).

A wake-up is an ordinary Main turn nobody typed: ``prompts/CONSCIOUSNESS.md`` is its USER message (system prompt,
memory and tools are Main's own, owner decision В15). ``observe_wake`` captures, with no count cut or category
priority, what happened since the last ACCEPTED wake: chat-chain positions in append order (people's words by
provenance, full words except proved repeats, with author and exact address; runner failures; the rows that
announce a transition), the transitions task results record, by identity, announced or not (a task's terminal, a
card's closed state: an orphan sweep, a lost ``task_done``, an expired card), and the memory journal records after the
accepted sequence (``memory_inventory.memory_changes``), other foci's changed knowledge pages (``knowledge_versions``),
each with author and exact read (open memory is the view's), then what stands in every wake: every answerable owner
card and the standing sections (``consciousness_standing``). The wake accepts a chat position, task transition
identities (``consciousness_transitions.next_transitions``), memory sequence and knowledge byte
positions, never the alarm's finish time, so facts written during a wake or backdated reach the next one; a wake never
activates the journal.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import pathlib
import re
from collections import ChainMap, Counter, defaultdict
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Tuple

from ouroboros.recorded_text import display_text, has_surrogate, recorded_json, sha256_recorded
from ouroboros.consciousness_authority import (CONSCIOUSNESS_CATEGORY, CONSCIOUSNESS_INITIATOR, WAKE_CAUSE_OWN_CLOCK,
                                               WORK_KIND_CONSCIOUSNESS, disabled_tools_for, is_consciousness_origin,
                                               is_own_clock_wake, normalize_level, runtime_mode_cap_for)
from ouroboros.consciousness_observation_views import (INTERRUPTED_MAIN_TURN, INTERRUPTED_PROJECT_TURN,
                                                       INTERRUPTION_KINDS, RegistryRead, RoomRuleRead,
                                                       TransitionUnreadable, WakeMessageViews, _binding,
                                                       announcement_status, interrupted_turn, link_wake_events, safety_event,
                                                       separate_attempts)
from ouroboros.consciousness_standing import (FALLEN_KIND, WORK_DOCUMENT_ERRORS, StandingFacts, StandingSection,
                                              WakeProjects, _answered_card_line, _card_line,
                                              _clip_preview, _closed_card_line, _parse_iso, outstanding_cards,
                                              project_labels, published_answer, standing_sections)
from ouroboros.consciousness_transitions import (CHAT_BOUNDARY_KEYS, TRANSITIONS_VERSION, TransitionChain,
                                                 _transition_facts, accepted_transitions, bind_link, next_transitions,
                                                 check_publications, read_link, record_terminal_announcement,
                                                 reselect_decisions, resume_decision_bootstrap, transitions_since)
from ouroboros.chat_chain import format_address, row_address, source_row_id
from ouroboros.context_health import safe_read
from ouroboros.deadline_utils import ago_text
from ouroboros.dialogue_provenance import (dialogue_speaker, is_presence_task, owner_speech, program_source,
                                           reaction_note, render_memory_row, render_row_text, row_author,
                                           wordless_reaction)
from ouroboros.host_notice import coalesce_wake_host_events, standalone_host_row
from ouroboros.project_naming import work_shown_name

log = logging.getLogger(__name__)

PROMPT_REL = pathlib.Path("prompts") / "CONSCIOUSNESS.md"
WAKE_OBSERVATION_KEY = "wake_observation"  # task metadata: the bound observation's source and projection
WAKE_CONTINUITY_KEY = "wake_continuity"  # task metadata: the notes this wake carries to the next (``previous_wake_text``)
OBSERVATION_BOUNDARY_VERSION = 1
PLACEHOLDERS = ("reason", "last_wake_ago", "events", "level", "level_line", "withheld_tools", "spent_usd", "daily_usd",
                "running", "max_tasks", "interval", "spend_by_cause", "counted_roots", "places", "previous_wake", "cache_writes")
LEVEL_LINES = {
    "observe": "On its own it studies, keeps its memory and tells you; it changes nothing outside.",
    "act": "Also acts on its own: starts work, runs commands, speaks and acts in places. Its tools do not change its own code or settings; a command it runs still can.",
    "full": "Also its own code, its settings and connecting new places, as far as the Access setting allows.",
}
_FALLBACK_TEMPLATE = "[Wake-up · {reason}] No request started this turn: it is yours. Previous wake: {previous_wake}. Wake context (last wake {last_wake_ago}): {events}"


CEILING_SOURCES = frozenset({"allowance", "per_task_cap", "both"})


def wake_task_metadata(level: Any, reason: str, *, root_cost_ceiling_usd: Optional[float] = None,
                       root_cost_ceiling_source: str = "") -> Dict[str, Any]:
    """The wake's ``task_metadata``: origin label, ledger category, level and its consequences.

    ``root_cost_ceiling_usd`` is the wake tree's GRACEFUL ceiling (the allowance left, at most the per-task cap): the
    root's own by ``task_pacing.resolve_cost_ceiling``, inherited resolved by the members, the ledger fence staying at
    the owner's per-task cap. Only a strictly positive ceiling is stamped: a wake with nothing left is skipped by the
    alarm, never started under a $0 ceiling. ``root_cost_ceiling_source`` (``CEILING_SOURCES``) is stamped beside it:
    which limit set that number at launch (allowance, per-task cap, or both). The view and an explicit own-wake
    Resume use it beside the saved pause, never as a grant or as proof by itself."""
    normalized = normalize_level(level)
    metadata: Dict[str, Any] = {
        "initiator": CONSCIOUSNESS_INITIATOR, "usage_category": CONSCIOUSNESS_CATEGORY,
        "wake_cause": WAKE_CAUSE_OWN_CLOCK, "consciousness_cause": "own",
        "work_kind": WORK_KIND_CONSCIOUSNESS,
        "wake_reason": str(reason or "heartbeat"), "consciousness_autonomy": normalized,
        "model_role": "consciousness", "disabled_tools": disabled_tools_for(normalized),
        "runtime_mode_cap": runtime_mode_cap_for(normalized),
    }
    if root_cost_ceiling_usd is not None and float(root_cost_ceiling_usd) > 0:
        metadata["root_cost_ceiling_usd"] = float(root_cost_ceiling_usd)
        if root_cost_ceiling_source in CEILING_SOURCES:
            metadata["root_cost_ceiling_source"] = root_cost_ceiling_source
    return metadata


def _iso(ts: float) -> str:
    return _dt.datetime.fromtimestamp(float(ts), tz=_dt.timezone.utc).isoformat()


def wake_authorship(row: Dict[str, Any]) -> str:
    """Who ended a wake, from typed terminal facts alone: ``authored`` (``model_final``, or the sentence only
    its accepting exit publishes, whatever the outcome and however empty the note), the host's own origin,
    or ``unknown``: a missing origin proves no absence of a decision."""
    from ouroboros.task_finalization import HOST_AUTHORED_TERMINAL_ORIGINS, TERMINAL_ORIGIN_MODEL_FINAL

    origin = str(row.get("terminal_origin") or "")
    if origin == TERMINAL_ORIGIN_MODEL_FINAL or row.get("wake_summary"):
        return "authored"
    return origin if origin in HOST_AUTHORED_TERMINAL_ORIGINS else "unknown"


_ENDING_WORDS = {"authored": "its note", "host_notice": "the host's notice, not a note of mine",
                 "host_salvage": "words the host kept from its unfinished turn, not a note I chose",
                 "unknown": "its note, author not recorded"}
_DOUBT = ("unknown", "unreadable")  # endings no record attributes: a later author's end alone settles them


def wake_continuity(value: Any) -> Dict[str, Any]:
    """Two addressed attempts and whether older uncertainty also survives. No list grows with failed wakes."""
    value = value if isinstance(value, dict) else {}
    return {**{key: str(value.get(key) or "") for key in ("last_authored", "unattributed")},
            "earlier_unattributed": value.get("earlier_unattributed") is True}


def _carried(row: Any, fallback: Any) -> Dict[str, Any]:
    """The notes a wake was prepared with, from its own row, else ``fallback`` (the clock's)."""
    metadata = row.get("metadata") if row and isinstance(row.get("metadata"), dict) else {}
    own = metadata.get(WAKE_CONTINUITY_KEY)
    return wake_continuity(own if isinstance(own, dict) else fallback)


def _with_doubt(carried: Dict[str, Any], task_id: str) -> Dict[str, Any]:
    # Replacing the named doubt must not turn an earlier uninspected attempt into silence.
    return {**carried, "unattributed": task_id, "earlier_unattributed": carried["earlier_unattributed"]
            or bool(carried["unattributed"] and carried["unattributed"] != task_id)}


def wake_continuity_after(row: Any, task_id: str, fallback: Any = None) -> Dict[str, Any]:
    """What the next wake carries past this one: itself when its author ended it; else the notes it carried,
    itself the doubt when no record says who ended it (an unreadable row, ``None``, included). The host's own
    end changes neither."""
    ending = wake_authorship(row) if row else "unreadable"
    if ending == "authored":
        return wake_continuity({"last_authored": task_id})
    carried = _carried(row, fallback)
    if ending in _DOUBT and carried["last_authored"] != task_id:
        return _with_doubt(carried, task_id)
    return carried


def _shown_reader(row: Dict[str, Any]) -> str:
    """The bound observation's reader, not evidence of model delivery or comprehension."""
    try:
        read = row["metadata"][WAKE_OBSERVATION_KEY]["source"]["read"]
        return f"{read['tool']}({', '.join(f'{key}={value!r}' for key, value in read['arguments'].items())})"
    except (KeyError, TypeError, AttributeError):
        return ""


def _wake_cost(row: Dict[str, Any]) -> str:
    """What a wake cost, in its card's words with its subagents in it, and the model its last answer came from: one of
    what the choice of the next interval weighs (#1603). A wake may call others too, so the sum is never said to be that
    model's. '' for a record that says nothing of money."""
    from ouroboros.cost_projection import COST_ALIAS_PAIRS, COST_SCOPE_ROOT_TREE, cost_display, cost_projection

    if not any(key in row for key in ("cost_accounting_status", *COST_ALIAS_PAIRS[0])):
        return ""
    # The whole wake as its record's own reading of the tree has it (``with_task_cost_presentation``), else an older
    # record's sum: said by the one formatter either way, so what is open or unpriced in it stays said.
    known, carrier, final = cost_projection(row), row.get("cost_presentation"), bool(row.get("cost_final"))
    if isinstance(carrier, dict) and carrier.get("scope") == COST_SCOPE_ROOT_TREE:
        tree = carrier.get("tracked_amount")
    else:
        tree, final = known.get("accounted_upper_bound_usd_with_children"), final and not row.get("cost_with_children_partial")
    said, helped = row, False
    if row.get("cost_accounting_status") != "unavailable" and isinstance(tree, (int, float)):
        said = {**row, **dict.fromkeys(COST_ALIAS_PAIRS[0], tree), "cost_final": final}
        helped = tree > (known["accounted_upper_bound_usd"] or 0)
    execution = row.get("model_execution") if isinstance(row.get("model_execution"), dict) else {}
    model, route = execution.get("used_model"), "this computer" if execution.get("used_local") else execution.get("provider")
    return ("; cost " + cost_display(said)
            + (", its subagents included" if helped else "") + (f"; last answered by {model} ({route or 'route not recorded'})" if model else ""))


def _wake_record(row: Dict[str, Any], task_id: str, now: float) -> str:
    from ouroboros.outcome_ending import stopped_by, told_outcome
    from ouroboros.project_dialogue import _completion_verdict
    from ouroboros.terminal_time import terminal_time_fact

    stamp = _parse_iso(terminal_time_fact(row).get("occurred_at"))
    ago = ago_text(now - stamp) if stamp is not None else "at an unknown time"
    line = f"«{row['wake_summary']}»" if row.get("wake_summary") else "no line"
    outcome = told_outcome(row)
    verdict = _completion_verdict(row, {}, include_review_details=False).rstrip(".")
    cause = f"; cause: {verdict or 'not recorded'}" if stopped_by(row) else ""
    ending = wake_authorship(row)
    shown = "" if ending == "authored" else _shown_reader(row)
    return (f"{task_id}, {outcome} {ago}{cause}{_wake_cost(row)}; its line: {line}; {_ENDING_WORDS[ending]}: «{row.get('result') or ''}»"
            + (f"; retained observation: {shown}" if shown else ""))


def _previous_document(root, task_id):
    """The predecessor's own words and lifecycle, checked in the same snapshot as each other."""
    from ouroboros import task_store

    with task_store.open_store(root, write=False) as txn:
        documents = task_store.capture_selected_documents(txn, [task_id])
    [(_, document, _)] = documents
    return document


def _read_wake(drive_root: Any, task_id: str, now: float) -> Tuple[Optional[Dict[str, Any]], str]:
    """One wake by primary key: its row (``None`` when absent or unreadable) and its record, else ``unreadable``."""
    from ouroboros.task_results import _admit_stored

    row = None
    try:
        stored = _previous_document(drive_root, task_id)
        if stored is None:
            return None, "unreadable"
        _admit_stored(stored, task_id, strict=True, noun="previous wake")
        row = stored  # Only this wake can carry authorship forward, even if rendering its line fails.
        return row, _wake_record(row, task_id, now)
    except Exception:
        log.debug("consciousness: wake %s is unreadable", task_id, exc_info=True)
        return row, "unreadable"


def _last_authored_note(drive_root: Any, task_id: str, *, now: float, doubt: str = "") -> str:
    """The last wake its author ended, dated, beside newer attempts; ``doubt`` names those no record attributes."""
    unresolved = f"; unresolved authorship: {doubt}" if doubt else ""
    if not task_id:
        return ". No earlier note of mine is known" + unresolved
    row, record = _read_wake(drive_root, task_id, now)
    if not row or record == "unreadable":
        return f". My last note before it, {task_id}, is unreadable" + unresolved
    if wake_authorship(row) != "authored":  # its row changed since it was mine: never offered as my note
        return (f". My last note before it, {task_id}, no longer reads as a note of mine; "
                f"get_task_result(task_id='{task_id}') reads it" + unresolved)
    return (f". My last {'known ' if doubt else ''}note before it: {record} — dated, "
            f"what I understood then{f'; {doubt} may have changed it' if doubt else ''}")


def _previous_wake(drive_root: Any, task_id: str, now: float, fallback: Any) -> Tuple[str, Dict[str, Any]]:
    if not task_id:
        return "none", wake_continuity(fallback)
    row, record = _read_wake(drive_root, task_id, now)
    if record == "unreadable":
        record = f"{task_id}, unreadable; get_task_result(task_id='{task_id}') reads it"
    ending = wake_authorship(row) if row else "unreadable"
    if ending == "authored":
        return record, wake_continuity_after(row, task_id)
    carried = _carried(row, fallback)
    if carried["last_authored"] == task_id:  # the clock knew it as mine; its row no longer says so
        return record, carried
    doubt, between, since = ("the attempt above" if ending in _DOUBT else ""), "", carried["unattributed"]
    if since and since not in (task_id, carried["last_authored"]):
        since_row, since_record = _read_wake(drive_root, since, now)
        since_ending = wake_authorship(since_row) if since_row else "unreadable"
        if since_ending == "authored":  # it reads as mine now: the newer note
            carried = wake_continuity({"last_authored": since})
        elif since_ending in _DOUBT:
            between = f". Before it: {since + ', unreadable' if since_record == 'unreadable' else since_record}"
            doubt = "the attempts above" if doubt else since
        elif carried["earlier_unattributed"]:
            between = f". Previously unresolved: {since_record}"
        else:
            carried["unattributed"] = ""
    if carried["earlier_unattributed"]:
        older = f"earlier unattributed attempts before {since}"
        doubt = f"{doubt} and {older}" if doubt else older
    after = _with_doubt(carried, task_id) if ending in _DOUBT else dict(carried)
    if not row and not (carried["last_authored"] or between or carried["earlier_unattributed"]):
        return record, after
    return record + between + _last_authored_note(drive_root, carried["last_authored"], now=now, doubt=doubt), after


def previous_wake_text(drive_root: Any, task_id: str, *, now: float, last_authored: str = "", unattributed: str = "",
                       carried: Optional[Dict[str, Any]] = None, earlier_unattributed: bool = False) -> str:
    """The previous own wake by primary key, whole with its actual outcome; ``carried`` receives the notes this
    wake carries on (``WAKE_CONTINUITY_KEY``).

    An authored end stands alone however it ended and however empty its note: the mind's newest decision.
    Any other shows its retained observation's reader and beside it the notes it carried itself (its row's, else the
    clock's ``last_authored`` and ``unattributed``): the newest attempt since the last note that no record attributes,
    read by its current facts, and that note, dated. Resolving that one attempt as host-only cannot settle earlier
    uncertainty; only a later authored end clears that span. At most three addressed reads; no history is walked."""
    text, after = _previous_wake(drive_root, task_id, now, {"last_authored": last_authored, "unattributed": unattributed,
                                                        "earlier_unattributed": earlier_unattributed})
    if carried is not None:
        carried.update(after)
    return text


def _trigger_line(reason: str) -> str:
    """The wake's cause line. The schedule alone starts a wake (#1603), so the
    heartbeat is the cause; what happened since is in the observed events."""
    raw = str(reason or "").strip()
    if not raw:
        return ""
    if raw == "heartbeat":
        return "- wake cause: the scheduled wake time; events never move it, they are listed as observed"
    return f"- wake cause: {raw}"


def _chat_window(drive_root: pathlib.Path, boundary: Any, since: float,
                 gaps: set) -> Tuple[List[Tuple[int, Dict[str, Any]]], Dict[str, Any]]:
    """Every row of all rooms after the accepted SQL/legacy byte boundary, late old timestamps included.

    Only the initial time bootstrap surveys their retained rows; later wakes query the accepted interval, which
    imports must cover before its boundary advances; skipped intervals stay visible gaps. An empty chain keeps the zero
    boundary; a legacy segment's signature is checked against the import ledger (``generation_metadata``)."""
    from ouroboros import dialogue_store as ds, dialogue_positions as dp

    upper = ds.stream_end(drive_root, "chat")
    if not upper:
        ds.require_imported(drive_root, "chat")
        return [], {"lower": 0, "upper": 0, "basis": "empty_chain", "boundary": {
            "version": OBSERVATION_BOUNDARY_VERSION, "upper": 0, "segment_start": 0,
            "segment_sha256": "dialogue:empty"}}
    boundary = boundary if isinstance(boundary, dict) and "upper" in boundary else None
    lower, valid = 0, False
    if boundary and boundary.get("version") == OBSERVATION_BOUNDARY_VERSION:
        lower = int(boundary["upper"])
        start, signature = int(boundary.get("segment_start", 0)), str(boundary.get("segment_sha256") or "")
        if signature == "dialogue:empty":
            valid = lower <= upper and not ds.newest(drive_root, "chat", before=lower, limit=1)
        elif signature.startswith("dialogue:"):
            entry = ds.row_at(drive_root, "chat", start)
            valid = entry is not None and signature == "dialogue:" + source_row_id(entry.row) and entry.end <= lower <= upper
        else:
            ds.require_imported(drive_root, "chat", upper=lower)
            valid = any(unit["base"] == start and lower <= unit["base"] + unit["size"]
                        and (lower == start or not signature or unit["gen"] == signature)
                        for unit in ds.generation_metadata(drive_root, "chat"))
    basis = "accepted_boundary"
    if not valid:
        basis = "time_bootstrap" if boundary is None else "time_bootstrap_boundary_mismatch"
        if boundary:
            gaps.add("accepted_boundary_no_longer_matches_chat_chain")
        ds.require_imported(drive_root, "chat", upper=upper)
        lower = next((entry.seq for entry in ds.iter_rows(drive_root, "chat", upper=upper)
                      if str(entry.row.get("ts") or "") >= _iso(since)), upper)
    ds.require_imported(drive_root, "chat", lower=lower, upper=upper)
    for gap in dp.skipped_between(drive_root, "chat", lower if valid else 0, upper):
        gaps.add(f"{'jsonl_non_object' if gap.kind == 'non_object' else 'jsonl_malformed'}:state/dialog.sqlite:{gap.seq}")
    collected = [(entry.seq, entry.row) for entry in ds.iter_rows(drive_root, "chat", lower=lower, upper=upper)]
    last = ds.newest(drive_root, "chat", before=upper, limit=1)
    accepted = ({"version": OBSERVATION_BOUNDARY_VERSION, "upper": upper, "segment_start": last[0].seq,
                 "segment_sha256": "dialogue:" + source_row_id(last[0].row)} if last else {
                     "version": OBSERVATION_BOUNDARY_VERSION, "upper": upper, "segment_start": 0,
                     "segment_sha256": "dialogue:empty"})
    return collected, {"lower": lower, "upper": upper, "basis": basis, "boundary": accepted}


# A pre-fold ``acceptance_late_settlement`` row (the deleted task-acceptance machine's late
# verdict) is no wake event: it stays ordinary history of the chat it was written to.
_SYSTEM_ROW_KINDS = {"task_summary": "task_terminal", "quiz_answer": "card_answer", "quiz_closed": "card_state",
                     "task_error": "task_error"}


def _row_kind(row: Dict[str, Any], accounts: Any = None) -> str:
    """The provenance class of one chat row; "" for rows that are not wake events.

    Human input is classified by what its producer stamped, never by ``direction`` alone: A2A traffic is machine
    traffic, a place row is my human's only from an account its place confirms now (``accounts``, as ``row_author``
    reads it) and not forwarding another author's words (``owner_speech``), an Ouroboros-initiated Presence row is
    not a human, a late card answer rides its ``quiz_answer`` row, an imported earlier message (``presence_history``)
    is counted, never listed as new, and a wordless typed reaction is context, never a correspondent's message.
    """
    from ouroboros.contracts.chat_id_policy import is_a2a_chat_id

    kind, direction = str(row.get("type") or ""), str(row.get("direction") or "")
    if (kind == "task_summary" and row.get("summary_kind") == "host_task_facts"
            and isinstance(row.get("presence_recovery"), dict)):
        return "presence_observation"
    if kind in _SYSTEM_ROW_KINDS:
        return _SYSTEM_ROW_KINDS[kind]
    if not is_a2a_chat_id(row.get("chat_id")):
        author = row_author(row, owner_accounts=accounts)
        if standalone_host_row(row, author):
            return "host_notice"
        if author.get("via") == "project_notice":  # a skill's host-signed Project notice: its program's data, listed
            return "agent_note"
    if direction != "in" or is_a2a_chat_id(row.get("chat_id")):
        return ""
    if str(row.get("client_message_id") or "").startswith("quiz_late_answer:"):
        return ""
    if isinstance(row.get("historical_import"), dict):
        return "history_import"  # an earlier message a connector recorded as history, not an arrival
    if str(row.get("source") or "").startswith("presence:"):
        actor = (row.get("transport") or {}).get("actor") if isinstance(row.get("transport"), dict) else None
        if isinstance(actor, dict) and actor.get("kind") == "proactive_initiation":
            return ""
        if wordless_reaction(row):
            return "correspondent_reaction"
        # My human's own words (a forward from their account carries another author's: listed, never counted away)
        return "owner_message" if owner_speech(row, row_author(row, owner_accounts=accounts)) else "correspondent_message"
    return "agent_note" if program_source(row) else "owner_message"


_KIND_WORDS = {  # (one, many)
    "owner_message": ("owner message (counted, not listed: my view holds the words)",
                      "owner messages (counted, not listed: my view holds the words)"),
    "correspondent_message": ("message in a place", "messages in places"),
    "agent_note": ("program message", "program messages"),
    "correspondent_reaction": ("Presence reaction (context, not speech)", "Presence reactions (context, not speech)"),
    "card_answer": ("card answer", "card answers"), "task_terminal": ("task terminal", "task terminals"),
    "direct_turn": ("own direct turn ended (counted, not listed: its exchange is the dialogue itself)",
                    "own direct turns ended (counted, not listed: their exchange is the dialogue itself)"),
    "direct_turn_summary": ("own direct turn ended, listed", "own direct turns ended, listed"),
    INTERRUPTED_PROJECT_TURN: ("interrupted project work from a conversation", "interrupted project works from conversations"),
    INTERRUPTED_MAIN_TURN: ("interrupted Main turn of my human", "interrupted Main turns of my human"),
    "task_error": ("task runner failure", "task runner failures"),
    "host_notice": ("host notice", "host notices"),
    "card_state": ("card closed unanswered", "cards closed unanswered"),
    "outstanding_card": ("outstanding card", "outstanding cards"),
    "memory_change": ("memory change", "memory changes"),
    "knowledge_change": ("changed knowledge page", "changed knowledge pages"),
    "presence_observation": ("retained Presence observation", "retained Presence observations"),
    "history_import": ("imported earlier Presence message (counted, not listed: room history, not an arrival)",
                       "imported earlier Presence messages (counted, not listed: room history, not arrivals)"),
}
# Kinds the wake counts without listing: their content is the room itself, or my human's words, which my view always
# carries (``## This room``, ``## Other conversations``; folded last, by address); the stored observation keeps each
# whole. A place message is listed: my view may carry its room as one line (an engaged room's new rows stand in both).
_COUNTED_ONLY = frozenset({"direct_turn", "history_import", "owner_message"})


def _continue_open(result: Dict[str, Any], task_id: str) -> str:
    """' · Continue open (<cause>)' while this settled root may still be continued; nothing for a closed one."""
    from ouroboros.owner_continue import continuation_offer

    offer = continuation_offer(result, task_id) if result else {}
    return f" · Continue open ({offer['cause']})" if offer.get("eligible") else ""


def _presence_failure(result: Dict[str, Any]) -> bool:
    """Inline Presence shares the direct lane, but its host failure is absent from the dialogue."""
    from ouroboros.task_finalization import HOST_AUTHORED_TERMINAL_ORIGINS

    metadata = result.get("metadata") if isinstance(result.get("metadata"), dict) else {}
    return is_presence_task(result) and not is_consciousness_origin(metadata) and (
        str(result.get("status") or "") in {"failed", "cancelled"}
        or result.get("terminal_origin") in HOST_AUTHORED_TERMINAL_ORIGINS)


@dataclass(frozen=True)
class _WorkProject:
    """The work's own binding, or its recorded Project on confirmed absence. Neither determines delivery."""
    project_id: str
    binding: dict
    reservation: Optional[dict] = None
    error: str = ""

    @property
    def name(self):
        if self.error:
            return "unknown"
        if self.reservation and self.reservation["lifecycle"] == "active":
            return str(self.reservation.get("name") or self.project_id)
        return self.project_id


def _chat_events(chat_rows, accounts, transitions, known, fresh, results, invalid, first_chat):
    """Keep the first compatible position and origin. A Project hint and a final outcome have their own witnesses."""
    events, announced = [], set()
    for offset, row in chat_rows:
        kind = _row_kind(row, accounts)
        if not kind or offset in invalid:
            continue
        tid = str(row.get("task_id") or "")
        facts = transitions.get(tid, {})
        key = None
        if kind == "task_terminal":
            key = next((key for key, fact in facts.items() if fact["kind"] == kind), None)
        elif (kind in ("card_answer", "card_state") and isinstance(quiz := row.get("quiz"), dict)
              and quiz.get("quiz_id")):
            state = "answered" if kind == "card_answer" else "closed"
            candidate = f"card:{tid}:{quiz.get('quiz_id')}:{state}"
            if candidate in facts:
                key = candidate
        if key is not None:
            # If bootstrap could read only tasks, an old task date put a decision in
            # inventory without showing it. The first actual chat interval still counts.
            if key in known and key not in fresh and not (first_chat and kind in ("card_answer", "card_state")):
                continue
            fact = facts[key]
            if kind == "task_terminal" and not record_terminal_announcement(fact, row, results[tid]):
                continue
            # A late announcement can bring a result older than the time bootstrap into this window.
            fresh[key] = fact
            if key in announced:
                continue
            announced.add(key)
        events.append((offset, row, kind, key))
    return events, announced


def _chat_only_tasks(root, candidates, known_tasks, gaps):
    """Only an unbound announcement with no document needs proof that its task is absent.

    The importer keeps all refusals in one meta value. Capture it at most once, alongside a keyed check for
    both halves of a result, and decode it outside the transaction. Never reread a body.
    """
    from ouroboros import store, task_store
    from ouroboros.store_capture import capture

    if known_tasks is None:
        return set()  # the task window already reported the outage
    absent = {tid for tid in candidates if tid not in known_tasks}
    if absent:
        try:
            with store.published_transactions(), store.open_store(root, write=False) as txn:
                # A lost index row can leave a live body. A concurrent admission can add both.
                missing = capture(txn.conn, "SELECT ids.value AS task_id FROM json_each(?) AS ids "
                                  "LEFT JOIN tasks AS t ON t.task_id=ids.value "
                                  "LEFT JOIN task_bodies AS b ON b.task_id=ids.value "
                                  "WHERE t.task_id IS NULL AND b.task_id IS NULL",
                                  (json.dumps(sorted(absent)),), ("task_id",))
                raw = task_store.occupied_in(txn)
            absent.intersection_update(tid for tid, in missing.tuples())
            if absent:
                occupied = task_store.decode_occupied(raw)
                if occupied is None:
                    raise ValueError("invalid occupied identities")
                absent = {tid for tid in absent if tid not in occupied}
        except Exception as exc:
            gaps.add(f"task identity check unreadable: {type(exc).__name__}")
            absent.clear()
    for tid in candidates - absent:
        gaps.add(f"task result of {tid} unavailable for announcement")
    return absent


def _work_projects(root, registry, results, fresh, chat_events, fallen, known_tasks, mismatched):
    """Borrow the standing probes' confirmed bindings, or read only the terminals' addresses.
    An announcement can be the only Project clue even when the result records a start or an ending."""
    from ouroboros import store, store_bindings
    from ouroboros.dialogue_provenance import RoomLabelResolver

    tasks = {f["task_id"] for f in fresh.values() if f["kind"] == "task_terminal"} | mismatched
    chats, hints = set(), []
    for _, row, kind, key in chat_events:
        if kind == "task_terminal":
            tid = str(row.get("task_id") or "")
            tasks.add(tid)
            hint = fresh[key].get("project_announcement") if key is not None else row
            if hint and hint.get("project_id") and (tid in mismatched or not results.get(tid, {}).get("project_id")):
                hints.append((tid, str(hint["project_id"])))
        elif kind not in _SYSTEM_ROW_KINDS.values() and not RoomLabelResolver.is_telegram_chat(row):
            if (chat := RoomLabelResolver._chat_id(row)[0]) is not None and chat > 1:
                chats.add(chat)
    tasks.discard("")
    works, bindings = {}, fallen.bindings
    if tasks and bindings is None:
        try:
            legacy = store_bindings.legacy_present(root)
            with store.published_transactions(), store.open_store(root, write=False) as txn:
                captured = store_bindings.display_rows_in(txn, {tid.strip() for tid in tasks}, legacy=legacy)
            bindings = captured.slim(isolate_errors=True)
        except Exception as exc:
            works = {tid: _WorkProject("", {}, error=type(exc).__name__) for tid in tasks}
    if bindings is not None:
        for tid in tasks:
            try:
                binding = _binding(root, tid, bindings)
            except TransitionUnreadable as exc:
                works[tid] = _WorkProject("", {}, error=str(exc))
                continue
            if tid in mismatched and not binding.get("project_id"):
                works[tid] = _WorkProject("", {}, error="project_id mismatch")
                continue
            pid = binding.get("project_id") or (results.get(tid) or {}).get("project_id")
            works[tid] = _WorkProject(str(pid or ""), binding)

    pids = {w.project_id for w in works.values() if w.project_id}
    pids.update(pid for pid, _ in fallen.rows or ())
    candidates = set()
    for tid, pid in hints:
        if tid not in works or not (works[tid].binding or works[tid].error):
            pids.add(pid)
            if tid and tid not in results:
                candidates.add(tid)
    chat_only = _chat_only_tasks(root, candidates, known_tasks, registry.gaps)
    labels = project_labels(registry.document["projects"], pids, chats, gaps=registry.gaps)
    for tid, work in works.items():
        if work.project_id:
            works[tid] = replace(work, reservation=labels.by_id.get(work.project_id))
    physical, ambiguous = [], set()
    for chat in chats:
        try:
            if row := labels.room(chat):
                physical.append(row)
        except store.StoreError:
            ambiguous.add(chat)
    rooms = RoomLabelResolver(root, projects=physical, ambiguous=ambiguous)
    return works, rooms, labels.by_id, chat_only


def _attempt_fallback(task_id, result, current, project):
    """The current attempt's own facts for both views when the richer projection fails."""
    from ouroboros.project_completion_facts import recorded_attempt
    from ouroboros.store_hot_facts import admitted_chat

    kept = {"task_id": task_id, "status": result.get("status"), "task_attempt": recorded_attempt(result)}
    line = f"- task {task_id}, {current}"
    if parent := result.get("parent_task_id"):
        kept["parent_task_id"] = parent
        line += f", parent {parent}"
    if chat := admitted_chat(result.get("chat_id")):
        kept["chat_id"] = int(chat)
        line += f" in room {chat}"
    if project and project.name:
        line += f" in project {project.name}"
    if isinstance(summary := result.get("wake_summary"), str) and summary:
        kept["wake_summary"] = summary
        line += f": {summary}"
    return line, kept


def _event_line(kind: str, row: Dict[str, Any], results: Dict[str, Dict[str, Any]],
                rooms: Any, project: Optional[_WorkProject], now: float, *, when: str = "", accounts: Any = None,
                attention: Optional[Dict[str, Any]] = None, root: pathlib.Path | None = None,
                presentation: Optional[Dict[str, Any]] = None, published: Optional[str] = None) -> str:
    """One chat-row event, or (``when`` given) a task terminal read from its result. ``attention``: a place arrival's
    heard decision (``place_arrivals.heard_attention``), said beside it; absent says nothing."""
    stamp = _parse_iso(row.get("ts"))
    when = when or (ago_text(now - stamp) if stamp is not None else "at an unknown time")
    task_id = str(row.get("task_id") or "")
    if kind in {"owner_message", "correspondent_message", "agent_note"}:  # host-known author; only proved copies may yield
        heard = (f" (heard: {attention.get('reason') or 'reason not recorded'}"
                 + (f"; given to {attention['recipient']}" if attention.get("recipient") else "") + ")") if attention else ""
        author = row_author(row, owner_accounts=accounts)
        words = render_memory_row(row_address(row), row, author=author,
                                  indent="  ", model_reply=True, root=root, **(presentation or {}))
        return f"- {_KIND_WORDS[kind][0].split(' (counted', 1)[0]} in {rooms.label(row)}, {when}{heard}: {words}"
    if kind == "correspondent_reaction":  # who acted, the gesture and its target, in the host's words
        transport = row.get("transport") if isinstance(row.get("transport"), dict) else {}
        actor = transport.get("actor") if isinstance(transport.get("actor"), dict) else {}
        actor_kind = f" ({actor['kind']})" if isinstance(actor.get("kind"), str) and actor["kind"] else ""
        return (f"- Presence reaction in {rooms.label(row)}, {when}, by {dialogue_speaker(row)}{actor_kind}: "
                f"{reaction_note(row)}")
    if kind == "history_import":
        return f"- imported earlier message in {rooms.label(row)}, sent {when}"
    if kind in {"card_answer", "card_state"}:
        block = row.get("quiz") if isinstance(row.get("quiz"), dict) else {}
        quiz_id = str(block.get("quiz_id") or "?")
        if kind == "card_answer":
            return _answered_card_line(task_id, quiz_id, published_answer(row), now=now)
        return _closed_card_line(task_id, quiz_id, block, now=now)
    if kind == "host_notice":
        words = render_memory_row(row_address(row), row, author=row_author(row, owner_accounts=accounts),
                                  indent="  ", model_reply=True)
        return f"- host notice in {rooms.label(row)}, {when}: {words}"
    if kind == "task_error":
        return f"- task {task_id} runner failed, {when}: {_clip_preview(row.get('text'), 160)}"
    if kind == "presence_observation":
        return f"- retained Presence observation in {rooms.label(row)}, {when}: {render_row_text(row)}"
    result = results.get(task_id) or {}
    metadata = result.get("metadata") if isinstance(result.get("metadata"), dict) else {}
    report = announcement_status(row, result)
    status = report or str(row.get("status") or result.get("status") or "settled")
    if published and published != status:
        status += f" (published: {published})"
    cost = result.get("accounted_upper_bound_usd", result.get("cost_usd"))
    cost_text = f", ${float(cost):.2f}" if isinstance(cost, (int, float)) else ""
    title = _clip_preview(work_shown_name(result) or result.get("description") or result.get("text") or row.get("text"), 100)
    where = f" in project {name}" if project and (name := project.name) else ""
    summary = f": {result['wake_summary']}" if result.get("wake_summary") else ""
    opened = _continue_open(result, task_id)
    if kind in {"direct_turn", "direct_turn_summary"}:
        return (f"- {'wake' if is_consciousness_origin(metadata) else 'direct turn'} {task_id} {status}{where}, {when}"
                f"{summary}{opened}")
    if is_presence_task(result):
        if isinstance(metadata.get("presence_unknown_outcome"), dict):
            from ouroboros.presence_recovery import retained_turn_facts

            presence = metadata.get("presence") or {}
            retained = {"task_id": task_id, "type": "task_summary", "text": "",
                        "presence_recovery": retained_turn_facts(result, task_id),
                        "source_event": presence.get("event"), "source_text": presence.get("observed_text")}
            return f"- Presence turn {task_id} {status}{where}, {when}; {render_row_text(retained)}{summary}{opened}"
        outcome = str(metadata.get("presence_outcome") or "unknown")
        work = str(metadata.get("presence_work_ref") or "")
        return (f"- Presence turn {task_id} {status}{where}, {when}; Presence outcome={outcome}; see get_task_result"
                + (f"; deferred work={work}" if work else "") + summary + opened)
    parent = str(row.get("parent_task_id") or result.get("parent_task_id") or "")
    role = str(row.get("delegation_role") or result.get("delegation_role") or "")
    noun = f"child task {task_id} of {parent}" if role == "subagent" and parent else f"task {task_id}"
    outcome, cause = str(report or row.get("outcome") or status), ""
    if result:  # the card's word and recorded cause (an explicit stop's own reason too), never a bare lifecycle
        from ouroboros.outcome_ending import told_outcome
        from ouroboros.project_dialogue import _completion_verdict

        settled = {**result, "root_phase_checkpoint": {}}  # an open post-task synthesis is not how the work ended
        outcome = report or told_outcome(settled)
        cause = _completion_verdict(settled, {}, include_review_details=False)
        if published and published != outcome:
            outcome += f" (published: {published})"
    return (f"- {noun} {outcome}{cost_text}{where}, {when}: {title}".rstrip(": ") + summary
            + (f" ({cause})" if cause else "") + opened)


def _transition_line(fact: Dict[str, Any], results: Dict[str, Dict[str, Any]], rooms: Any,
                     now: float, project: Optional[_WorkProject], *, root: Optional[pathlib.Path],
                     room_rule: Optional[RoomRuleRead] = None,
                     registry: Optional[RegistryRead] = None) -> Tuple[str, str]:
    """``(kind, line)`` for one canonical transition; ``root`` None leaves an interruption unasked (a fact deciding it
    was unreadable: ``TransitionUnreadable``); ``room_rule`` and ``registry`` are the wake's one read of each."""
    kind, task_id, stamp = fact["kind"], fact["task_id"], fact["stamp"]
    ago = ago_text(now - stamp) if stamp is not None else "at an unknown time"
    if kind == "card_answer":
        return kind, _answered_card_line(task_id, fact["quiz_id"], fact["block"], now=now)
    if kind == "card_state":
        block = fact["block"]
        if block.get("state") == "closed":
            return kind, _closed_card_line(task_id, fact["quiz_id"], block, now=now)
        wait = (results.get(task_id) or {}).get("owner_wait")
        closed = f", closed {ago}" if stamp is not None else ""
        return kind, _card_line(task_id, fact["quiz_id"], block, now=now, owner_wait=wait, closed=closed)
    result = results.get(task_id) or {}
    when = ago if fact["proven"] or stamp is None else f"completion time not recorded (last updated {ago})"
    if root is not None and project and project.error:
        raise TransitionUnreadable("project binding", project.error)
    if root is not None and (interrupted := interrupted_turn(root, task_id, result, project, when, room_rule,
                                                             registry))[1]:
        return interrupted
    if result.get("_is_direct_chat") and not _presence_failure(result):
        kind = "direct_turn_summary" if result.get("wake_summary") or _continue_open(result, task_id) else "direct_turn"
    return kind, _event_line(kind, {"task_id": task_id}, results, rooms, project, now, when=when,
                             published=fact.get("announced_outcome"))


_TRANSITION_BASIS = {
    "accepted_inventory": "transitions by identity since the accepted inventory",
    "time_bootstrap": "no accepted inventory yet, transitions stamped since the last wake",
    "partial_inventory_upgrade": "old inventory covered only open tasks; unseen identities replayed once",
    "unreadable_task_results": "unreadable, the accepted inventory is kept for the next wake",
    "unreadable_transition_source": "unknown: accepted inventory source unreadable; boundary unchanged",
}


@dataclass(frozen=True)
class WakeObservation:
    """One wake's complete compact observation: every event since the accepted boundary."""

    trigger: str
    # (kind, chat-chain offset or None, rendered line): chat-positioned events in append order, then transitions
    # no chat row announced, by their stamps, then memory and knowledge changes in each journal's publication order.
    events: Tuple[Tuple[str, Optional[int], str], ...]
    outstanding: Tuple[str, ...]
    window: Dict[str, Any]
    gaps: Tuple[str, ...]
    captured_at: str
    # The chat position, transition state, memory sequence and knowledge cursors an accepting wake persists.
    boundary: Optional[Dict[str, Any]] = None
    # The accepted transition chain this observation read; the link its acceptance writes extends it.
    chain: Optional[TransitionChain] = field(default=None, repr=False, compare=False)
    # What stands after the outstanding cards in every wake, in ``consciousness_standing.STANDING_PRODUCERS`` order.
    standing: Tuple[StandingSection, ...] = ()
    # Raw standalone host rows by chat offset (used to coalesce identical machine repeats in display and keep source lossless).
    host_rows: Dict[int, Dict[str, Any]] = field(default_factory=dict, repr=False, compare=False)
    # Independent evidence alongside the exact ordinary source; the model's reading and accepted boundaries never use it.
    safety_rows: Optional[list] = field(default=None, repr=False, compare=False)
    # Those of ``gaps`` that name a knowledge journal, and so a project by its id: Safety gets their number alone.
    knowledge_gaps: frozenset = field(default=frozenset(), repr=False, compare=False)

    def counts(self) -> Dict[str, int]:
        counts = dict(Counter(kind for kind, _offset, _line in self.events))  # first-seen order
        if self.outstanding:
            counts["outstanding_card"] = len(self.outstanding)
        counts.update((section.kind, len(section.lines)) for section in self.standing)
        return counts

    def composition(self) -> str:
        words = {**_KIND_WORDS, **{section.kind: section.words for section in self.standing}}
        return ", ".join(f"{count} {words.get(kind, (kind, kind))[count != 1]}"
                         for kind, count in self.counts().items()) or "no events"

    def _standing_lines(self) -> List[str]:
        return [line for section in self.standing for line in (section.heading(), *section.lines)]

    def _coverage(self) -> str:
        window = self.window
        text = (f"chat log bytes {window.get('lower', 0)}–{window.get('upper', 0)} "
                f"({str(window.get('basis') or '').replace('_', ' ')}); task results: "
                f"{_TRANSITION_BASIS.get(str(window.get('transitions_basis') or ''), 'not read')}")
        memory = window.get("memory")
        if isinstance(memory, dict):
            text += (f"; memory records: sequence {memory.get('lower')}–{memory.get('upper', 'unknown')} "
                     f"({str(memory.get('basis') or '').replace('_', ' ')})")
            if memory.get("basis") == "initial_baseline":
                text += "; first observed sequence, earlier changes not inventoried"
                if memory.get("last_record_id"):
                    text += f"; baseline record: memory_read(node_id='{memory['last_record_id']}')"
                text += (f"; earlier records of a room: memory_read(room_id=..., after_seq=0), "
                         f"through sequence {memory.get('upper')}")
        return text + (f"; gaps: {', '.join(self.gaps)}" if self.gaps else "")

    def full_text(self) -> str:
        """A direct turn stays counted unless it has a summary, an open Continue or an announcement gap."""
        lines = [self.trigger] if self.trigger else []
        if self.events:
            lines.append(f"Observed since the last accepted wake ({self.composition()}; {self._coverage()}):")
            headers = {"memory_change": "Recorded in memory after the accepted sequence (source dates do not order publication):",
                       "knowledge_change": "Knowledge changed by other foci after the accepted journal positions:"}
            shown = set()
            for kind, offset, line in coalesce_wake_host_events(self.events, self.host_rows):
                header = headers.get(kind, "Recorded in task results with no chat row in this window (by their own stamps):"
                                     if offset is None else "")
                if header and header not in shown:
                    shown.add(header)
                    lines.append(header)
                if kind not in _COUNTED_ONLY:
                    lines.append(line)
        elif self.gaps or (self.window.get("memory") or {}).get("basis") == "initial_baseline":
            lines.append(f"Observation coverage: {self._coverage()}")
        if self.outstanding:
            lines.append(f"Outstanding owner cards ({len(self.outstanding)}):")
            lines.extend(self.outstanding)
        lines.extend(self._standing_lines())
        return "\n" + "\n".join(lines) if lines else "nothing new"

    def overview_text(self, source: Dict[str, Any], *, mine: bool = True) -> str:
        """Composition, window, coverage and the exact pointer; ``mine`` adds my human's card answers whole (their
        other words are in my view) and the standing sections whole, which the bare pointer folds to each section's
        count and the kind of its rows at the source. Every fitting form keeps the one-time interruption lines whole."""
        lines = [self.trigger] if self.trigger else []
        lines.append(
            "The complete observation of this wake does not fit this request beside the tools and the "
            "answer reserve, so it is stored whole as an exact source instead of shown here. "
            f"Composition: {self.composition()}. Window: {self._coverage()}, captured {self.captured_at}.")
        read = source.get("read") if isinstance(source.get("read"), dict) else {}
        lines.append(
            f"Source: {recorded_json(read, sort_keys=True)} — "
            f"{source.get('lines')} JSON lines (a header, then one event per line: chat-positioned in append "
            f"order, then transitions no chat row announced, then memory "
            f"{'and knowledge ' if self.counts().get('knowledge_change') else ''}changes; then outstanding cards"
            f"{'; then the standing sections, one row per line under its kind' if self.standing else ''}), sha256 "
            f"{source.get('sha256')}. Read the ranges you need; this pointer is neither a summary nor a "
            "priority order.")
        own = [line for kind, _offset, line in self.events if kind == "card_answer"]
        if mine and own:
            lines += ["My human's card answers in this window, whole:", *own]
        for kind, heading, _start in INTERRUPTION_KINDS:
            if interrupted := [line for event, _offset, line in self.events if event == kind]:
                lines += [f"{heading} in this window:", *interrupted]
        lines += self._standing_lines() if mine else [
            f"{section.title} ({len(section.lines)}): rows of kind {section.kind} at the source" for section in self.standing]
        return "\n" + "\n".join(lines)

    def source_bytes(self, chain: Optional[Dict[str, Any]] = None) -> bytes:
        """A header, then one row per event. The header's boundary is the compact one an accepting wake persists: chat
        position, memory sequence, knowledge cursors and ``chain`` (a later wake may remove that transition link)."""
        boundary = None if self.boundary is None else {
            **{key: value for key, value in self.boundary.items() if key != "transitions"},
            **({"transition_chain": chain} if chain else {})}
        header = {"kind": "wake_observation", "captured_at": self.captured_at, "window": self.window,
                  "gaps": list(self.gaps), "composition": self.counts(), "trigger": self.trigger,
                  "boundary": boundary}
        rows = [header] + [
            {"kind": kind, "chat_offset": offset, "line": line,
             **({"row": self.host_rows[offset]} if kind == "host_notice" and offset in self.host_rows else {})}
            for kind, offset, line in self.events
        ]
        rows += [{"kind": "outstanding_card", "line": line} for line in self.outstanding]
        rows += [{"kind": section.kind, "line": line} for section in self.standing for line in section.lines]
        return ("\n".join(recorded_json(row, sort_keys=True) for row in rows) + "\n").encode("utf-8")


# The question read as two indexed arms: ``tasks_has_owner_questions`` holds the 1s, the boot derivation's
# ``tasks_underived_flags`` the NULLs (rows not derived yet: unknown is never absence). One OR over both walks every row.
QUESTION_IDS = ("SELECT task_id, 1 FROM tasks WHERE has_owner_questions=1 "
                "UNION ALL SELECT task_id, NULL FROM tasks WHERE has_owner_questions IS NULL")


def _task_window(root, prior, chat_rows):
    """Capture typed signatures and only changed/question/chat-addressed bodies together, decoded off the lock.

    The accepted inventory already owns unchanged transition identities. Old boundaries without signatures scan once:
    timestamps alone cannot prove a result carrying an old date unchanged. NULL question flags are unknown.
    Return the readable rows, all stored signatures and the unreadable tasks by their SQL keys."""
    from ouroboros import task_store
    from ouroboros.owner_quiz import quiz_needs_retention

    complete = (isinstance(prior, dict) and prior.get("version") == TRANSITIONS_VERSION
                and isinstance(prior.get("inventory"), dict) and isinstance(prior.get("signatures"), dict))
    previous = prior["signatures"] if complete else {}
    prior = prior if isinstance(prior, dict) else {}
    inventory = prior.get("inventory") if isinstance(prior.get("inventory"), dict) else {}
    faults = defaultdict(set)
    with task_store.open_store(root, write=False) as txn:
        signatures, selected = {}, set()
        for tid, (seq, updated) in txn.write_seqs().items():
            if type(seq) is not int or updated is not None and not isinstance(updated, str):
                faults[tid].add("invalid write stamp")
            signatures[tid] = [seq, updated]
            if tid not in inventory or previous.get(tid) != signatures[tid]:
                selected.add(tid)
        # Only lost keys need proof of deletion. Either a body or quarantine still holds the identity.
        missing = {tid for tid in inventory if tid not in signatures}
        missing.update(tid for key in prior.get("observed") or ()
                       if (tid := key.partition(":")[2].partition(":")[0]) not in signatures)
        for _, row in chat_rows:
            tid = str(row.get("task_id") or "")
            if tid in signatures:
                selected.add(tid)
            elif tid and row.get("type") in ("quiz_answer", "quiz_closed") and not has_surrogate(tid):
                missing.add(tid)  # the index may be torn on the card's very first sighting
        for tid in missing:
            if txn.conn.execute("SELECT 1 FROM task_bodies WHERE task_id=?", (tid,)).fetchone():
                faults[tid].add("index_missing")
        lost = missing - faults.keys()
        occupied = task_store.occupied_in(txn) if lost else None
        questions = dict(txn.conn.execute(QUESTION_IDS))
        selected.update(questions)
        documents = task_store.capture_selected_documents(txn, selected)
    if lost:
        held = task_store.decode_occupied(occupied)
        for tid in lost:
            if held is None or tid in held:
                faults[tid].add("quarantine unreadable" if held is None else "quarantined")
    results = {}
    for tid, document, fault in documents:
        if fault:
            faults[tid].add(fault)
        if document is not None:
            if questions.get(tid):
                cards = document.get("owner_quiz")
                try:
                    if not isinstance(cards, dict) or not any(
                            quiz_needs_retention(block, (tid, qid)) for qid, block in cards.items()):
                        faults[tid].add("question flag disagrees with cards")
                except WORK_DOCUMENT_ERRORS:
                    faults[tid].add("question delivery unreadable")
            results[tid] = document
    return results, signatures, faults


def observe_wake(drive_root: Any, *, boundary: Any, since: float, now: float, reason: str = "",
                 clock: Optional[Dict[str, Any]] = None, safety_mask=None, question_mask=str) -> WakeObservation:
    """Capture every fact since the accepted boundary, plus outstanding cards, with no count cut or category order.

    Chat events keep their physical append order; a canonical transition takes the position of the chat row that
    announced it, and one no row of this window announced follows. Answerable cards (``open``/``expired_terminal``
    — В17a) are an inventory of the whole store, listed separately and in full, then the standing sections
    (``clock``: the own clock's facts the alarm admitted the wake with, ``StandingFacts.clock``).
    ``now``, taken before this scan, anchors the next wake's transition window. An unreadable source is a disclosed
    gap, and what the wake accepts for it stays where it was.
    """
    from ouroboros.places import PlaceError, place_owner_accounts  # D15->D20 is lazy-only

    root, gaps = pathlib.Path(drive_root), set()
    accepted = boundary if isinstance(boundary, dict) else {}
    try:  # the chain the boundary names, its previous-form wake source, or the state it holds inline
        prior, chain = accepted_transitions(root, accepted)
        source_unreadable = False
    except Exception as exc:
        prior, chain, source_unreadable = accepted.get("transitions"), None, True
        gaps.add(f"unreadable_transition_source: {type(exc).__name__}")
    try:
        chat_rows, window = _chat_window(root, accepted or None, since, gaps)
    except Exception as exc:
        chat_rows, window = [], {"lower": None, "upper": None, "basis": "chat_chain_unreadable", "boundary": None}
        gaps.add(f"chat log unreadable: {type(exc).__name__}")
        from ouroboros.store import StoreError
        if isinstance(exc, StoreError):
            gaps.add(str(exc))
    first_chat = (not source_unreadable and "upper" not in accepted and window.get("lower") is not None
                  and isinstance(prior, dict) and prior.get("version") == TRANSITIONS_VERSION
                  and isinstance(prior.get("inventory"), dict))
    try:
        results, signatures, issues = _task_window(root, reselect_decisions(prior) if first_chat else prior, chat_rows)
        scanned = True
    except Exception as exc:  # a disclosed gap beats a missing wake
        results, signatures, issues, scanned = {}, {}, {}, False
        gaps.add(f"task_results unreadable: {type(exc).__name__}")
    # A binding can decide placement, independently of any other damage to this task.
    mismatched = {tid for tid, reasons in issues.items() if tid and "project_mismatch" in reasons}
    faults = {tid: ", ".join(sorted(rest)) for tid, reasons in issues.items() if (rest := reasons - {"project_mismatch"})}
    transitions = {tid: _transition_facts(row, faults) for tid, row in results.items()}
    if first_chat and scanned:
        prior = resume_decision_bootstrap(prior, since, transitions)
    witnessed, invalid, withheld = check_publications(transitions, results, chat_rows, faults, gaps, root=root,
                                                      prior=prior, lower=window.get("lower"), since=since)
    shown, unasked = {}, {}
    outstanding = outstanding_cards(results, now=now, faults=faults, withheld=withheld)

    if source_unreadable:
        fresh, known, basis = {}, set(), "unreadable_transition_source"
    elif scanned:
        fresh, known, basis = transitions_since(transitions, prior, since=since, signatures=signatures, unasked=unasked)
    else:  # the task snapshot alone failed; chat can still report a decision
        fresh, known, basis = {}, set(), "unreadable_task_results"
    window["transitions_basis"] = basis
    try:
        accounts = place_owner_accounts(root)  # one read: whose place rows are my human's, now
    except PlaceError as exc:
        accounts = {}
        gaps.add(f"place owner confirmations unreadable: {exc.code}")
    chat_events, announced = _chat_events(chat_rows, accounts, transitions, known, fresh, results, invalid, first_chat)
    for key in unasked.keys() & announced:
        unasked.pop(key, None)  # A chat position proves inclusion without a fallback timestamp.
    for tid in unasked.values():
        faults[tid] = "terminal updated_at mismatch"
    registry = WakeProjects(root, gaps)
    fallen = registry.select_fallen()
    # A torn or quarantined task stays unconfirmed even if a later project probe sees it gone.
    known_tasks = ChainMap(signatures, faults) if scanned else None
    projects, rooms, labels, chat_only = _work_projects(
        root, registry, results, fresh, chat_events, fallen, known_tasks, mismatched)
    for tid in mismatched:
        if projects[tid].error:
            faults.setdefault(tid, projects[tid].error)
    if basis == "partial_inventory_upgrade":
        gaps.add("previous_transition_inventory_incomplete")
    try:  # why each arrival woke nothing, from its own dedup record, one read for the window
        from ouroboros.place_arrivals import heard_attention  # D15->D20 is lazy-only
        heard = heard_attention(root, (offset for offset, row in chat_rows if row.get("type") == "place_arrival"))
    except Exception as exc:
        heard = {}
        gaps.add(f"place attention unreadable: {type(exc).__name__}")
    events, views, host_rows = [], WakeMessageViews(chat_rows), {}
    safety_rows, standing_inputs = ([] if safety_mask is not None else None), {}
    named = set()  # tasks an interrupted project work line names
    room_rule, deliveries = RoomRuleRead(root, registry), RegistryRead(root)

    def transition(key: str, fact: Dict[str, Any]) -> Tuple[str, str]:
        project = projects.get(fact["task_id"])
        try:
            kind, line = _transition_line(fact, results, rooms, now, project, root=root, room_rule=room_rule,
                                          registry=deliveries)
        except TransitionUnreadable as exc:
            unasked[key] = fact["task_id"]
            subject = "project" if project and project.error else "interruption line"
            gaps.add(f"{exc.fact} of {fact['task_id']} unreadable ({exc}): the next wake decides its {subject} "
                     f"again; get_task_result(task_id='{fact['task_id']}')")
            kind, line = _transition_line(fact, results, rooms, now, project, root=None)
        return kind, line

    def add(kind, offset, line, row, result, *, fact=None, project=None):
        nonlocal safety_rows
        # Validate a document's full source before publishing either view, independently of mask availability.
        document = fact is not None or (bool(result) and kind in ("task_terminal", "direct_turn_summary"))
        if document or safety_rows is not None:
            try:
                data = safety_event(kind, row, result, fact=fact, now=now, accounts=accounts,
                                    project=projects.get(fact["task_id"]) if fact else project)
                if document and isinstance(data.get("room"), (dict, list)):
                    raise ValueError("invalid room in wake source")
                stamp = (fact or {}).get("stamp")
                if stamp is None:
                    stamp = _parse_iso(row.get("ts"))
                if data and stamp is not None:
                    data["at"] = round((stamp - now) * 1000)
                if safety_rows is not None:
                    safety_rows.append([kind, data])
            except Exception as exc:
                if document and isinstance(exc, WORK_DOCUMENT_ERRORS):
                    raise
                safety_rows = None  # a gap for Safety alone, not a change to the wake or its boundary
        events.append((kind, offset, line))

    def add_transition(key, fact, offset=None, row=None, evidence="") -> bool:
        tid = fact["task_id"]
        try:
            kind, line = transition(key, fact)
            if evidence and kind == "direct_turn":
                kind = "direct_turn_summary"
            add(kind, offset, line + evidence, row or {}, results[tid], fact=fact)
        except WORK_DOCUMENT_ERRORS as exc:
            # No part of a failed rendering, including a protected answer, can stand in Safety's view.
            unasked[key] = tid
            subject = "terminal" if fact["kind"] == "task_terminal" else "card"
            gaps.add(f"{subject} of {tid} unreadable ({type(exc).__name__}), the next wake will read it again "
                     f"(get_task_result(task_id='{tid}'))")
            return False
        if kind == INTERRUPTED_PROJECT_TURN:
            named.add(tid)
        return True

    for offset, row, kind, key in chat_events:
        tid = str(row.get("task_id") or "")
        result = results.get(tid) or {}
        project, evidence = projects.get(tid), ""
        if kind == "task_terminal":
            error = project and project.error
            if error and key is None:
                gaps.add(f"project binding of {tid} unreadable ({error})")
            hint = fresh[key].get("project_announcement", row) if key is not None else row
            parts = separate_attempts(row, result) if key is None else None
            if hint.get("project_id") and (parts or not (project and project.project_id)):
                pid = str(hint["project_id"])
                announced_project = _WorkProject(pid, {}, None if error else labels.get(pid))
                if tid in chat_only:
                    project = announced_project
                else:
                    evidence = f"; unverified project in announcement: {recorded_json(hint['project_id'])}"
                    if announced_project.name != pid:
                        evidence += f" ({recorded_json(announced_project.name)})"
            if (error or evidence or parts) and rooms._chat_id(hint)[0] is not None and hint.get("ts"):
                evidence += f"; {format_address(row_address(hint))}"
            if key is None and result:
                try:
                    if result.get("_is_direct_chat") and not _presence_failure(result):
                        listed = (parts or error or evidence or announcement_status(row, result)
                                  or result.get("wake_summary") or _continue_open(result, tid))
                        kind = "direct_turn_summary" if listed else "direct_turn"
                    if parts:
                        # The current title, parent and timestamp must not come from an older attempt.
                        line = _event_line(kind, {"task_id": tid}, results, rooms, project, now,
                                           when=f"at this wake ({parts[1]})")
                        line += f"; {parts[0]}"
                    else:
                        line = _event_line(kind, row, results, rooms, project, now)
                    add(kind, offset, line + evidence, row, result, project=project)
                    continue
                except WORK_DOCUMENT_ERRORS as exc:
                    faults[tid] = type(exc).__name__
                    if parts:
                        line, current = _attempt_fallback(tid, result, parts[1], project)
                        add(kind, offset, line + f"; {parts[0]}" + evidence, row, current, project=project)
                        continue
                    kind, result = "task_terminal", {}
        if key is not None:
            if add_transition(key, fresh[key], offset, row, evidence):
                continue
            result = {}  # The chat's own announcement may still be readable at this position.
        if kind == "task_terminal":
            if key is not None and (published := fresh[key].get("announced_outcome")):
                row = {**row, "outcome": published, "outcome_final": True}
            elif row.get("outcome_final") is True:
                row = {**row, "outcome": "unverified " + announcement_status(row, {}, standalone=True)}
        if kind == "host_notice":
            host_rows[offset] = row
        presentation = (views.presentation(row) if kind == "correspondent_message"
                        and row_author(row, owner_accounts=accounts)["kind"] != "ouroboros" else {})
        try:
            line = _event_line(kind, row, {}, rooms, project, now, accounts=accounts,
                               attention=heard.get(offset), root=root, presentation=presentation)
        except WORK_DOCUMENT_ERRORS as exc:
            if kind not in ("card_answer", "card_state"):
                raise
            gaps.add(f"card announcement at chat offset {offset} unreadable ({type(exc).__name__})")
            continue
        add(kind, offset, line + evidence, row, result, project=project)
        if offset in witnessed:
            keys = shown.setdefault(tid, set())
            if witnessed[offset] is not None:
                keys.add(witnessed[offset])
    for key, fact in sorted(((key, fact) for key, fact in fresh.items() if key not in announced),
                            key=lambda item: (item[1]["stamp"] is None, item[1]["stamp"] or 0.0, item[0])):
        add_transition(key, fact)
    for tid, reason_code in faults.items():
        condition = "incomplete" if tid in results else "unreadable"
        gaps.add(f"task result of {tid or '(empty id)'} {condition} ({reason_code}), the next wake will read it again")
    state = None
    if not source_unreadable:
        state = next_transitions({} if basis == "time_bootstrap" else prior, signatures if scanned else None, transitions,
                                 faults, unasked, _iso(now), shown)
    memory_boundary = accepted.get("memory")
    knowledge_boundary, knowledge_gaps = accepted.get("knowledge"), set()
    if not source_unreadable:
        from ouroboros.memory_inventory import memory_changes
        from ouroboros.knowledge_versions import knowledge_changes

        changes, memory_boundary, memory_window = memory_changes(root, memory_boundary, gaps)
        events.extend(changes)
        if memory_window:
            window["memory"] = memory_window
        changes, knowledge_boundary = knowledge_changes(root, knowledge_boundary, knowledge_gaps)
        events.extend(changes)
        gaps |= knowledge_gaps
    standing = standing_sections(StandingFacts(
        root=root, now=now, registry=registry, fallen=fallen, labels=labels, clock=clock,
        named_above=frozenset(named), safety_lines=standing_inputs if safety_rows is not None else None), gaps)
    if safety_rows is not None:
        try:
            from ouroboros.safety_wake import mask_events

            link_wake_events(safety_rows, events, chat_rows, heard, results)
            for kind, _, line in events[len(safety_rows):]:
                # A project's id can be cut from its name, so a part of a secret can stand in a knowledge line where no
                # mask finds it. An empty row is counted by its kind.
                safety_rows.append([kind, {} if kind == "knowledge_change" else {"text": line}])
            for line in outstanding_cards(results, now=now, for_safety=True, withheld=withheld):
                safety_rows.append(["outstanding_card", {"text": line}])
            for section in standing:
                lines = standing_inputs[section.kind] if section.kind == FALLEN_KIND else section.lines
                for line in lines:
                    safety_rows.append([section.kind, {"text": line}])
            mask_events(safety_rows, question_mask, safety_mask, _iso(now), capture=True)
        except Exception:
            safety_rows = None
    trigger = _trigger_line(reason)
    chat_boundary = window.get("boundary") or {key: accepted[key] for key in CHAT_BOUNDARY_KEYS if key in accepted}
    state_to_accept = {**chat_boundary, **({"transitions": state} if isinstance(state, dict) else {}),
                       **({"memory": memory_boundary} if memory_boundary is not None else {}),
                       **({"knowledge": knowledge_boundary} if knowledge_boundary is not None else {})}
    return WakeObservation(trigger=trigger, events=tuple(events),
                           outstanding=outstanding,
                           window=window, gaps=tuple(sorted(gaps)), captured_at=_iso(now),
                           boundary=None if source_unreadable else state_to_accept or None, chain=chain,
                           standing=standing, host_rows=host_rows, safety_rows=safety_rows,
                           knowledge_gaps=frozenset(knowledge_gaps))


def _set_wake_text(task, text):
    """Only a host draft derived from the previous text follows the rendering. Queue copies can be distinct."""
    old, task["text"] = task.get("text"), text
    for owner in (task, task.get("metadata") or {}):
        draft = owner.get("task_contract")
        if (isinstance(draft, dict) and draft.get("source") == "host_draft"
                and draft.get("objective") == str(old or "").strip()):
            draft["objective"] = str(task.get("objective") or task.get("description") or text).strip()


def prepare_wake(task: Dict[str, Any], drive_root: Any) -> None:
    """The wake's first step in its carrier: observe the window, render the message, bind the source.

    The clock admitted the wake with the facts only its process holds (``_wake_prepare``:
    the accepted boundary, the bootstrap, the allowance window, the live roots, the
    schedule and its own clock); everything that reads history runs here, in the carrier (owner decision 1A,
    L7). The complete observation becomes the task's text, its exact source is stored under
    the wake, and the boundary it accepts rides the task metadata to the clock
    (``consciousness._settle_wake``), as do the notes it carries (``previous_wake_text``). A failure
    here leaves the admitted text as the only input.
    """
    from ouroboros.owner_wait import governing_continuation

    facts = task.pop("_wake_prepare", None)
    # Inline carriers get a shallow copy. A pre-body Pause must still find the untouched
    # admission in RUNNING, including both possible copies of its draft.
    task["metadata"] = dict(task.get("metadata") or {})
    for owner in (task, task["metadata"]):
        if isinstance(draft := owner.get("task_contract"), dict):
            owner["task_contract"] = dict(draft)
    # The server keeps its unconsumed seed. Only a start without saved work owes the observation.
    if not isinstance(facts, dict) or governing_continuation(task):
        return
    from ouroboros.safety_wake import masks
    from ouroboros.consciousness_view import (cache_writes_text, cause_views, format_wake_places, place_views,
                                              root_views, wake_place_lines)
    from ouroboros.safety import _redact_secrets_in_text, configured_secret_values

    root = pathlib.Path(drive_root)
    # A pre-body hold keeps the window's lower bound. Its queued dispatch supplies a fresh wall sample.
    now = float(task.get("_execution_dispatched_at") or facts.get("now") or 0.0)
    # Capture the predecessor before unrelated observation work can fail. This carry is kept even
    # when the wake runs on its admitted text alone; it does not certify a delivered observation.
    carried: Dict[str, Any] = {}
    previous = previous_wake_text(root, str(facts.get("last_wake_task_id") or ""), now=now, carried=carried,
                                  **wake_continuity(facts.get("continuity")))
    task.setdefault("metadata", {})[WAKE_CONTINUITY_KEY] = carried
    reason = str(facts.get("reason") or "heartbeat")
    window = facts.get("window") if isinstance(facts.get("window"), dict) else {}
    try:
        question_mask, mask = masks(_redact_secrets_in_text, configured_secret_values(strict=True))
    except Exception:  # optional Safety evidence must not prevent the ordinary opening
        mask, question_mask = None, str
    observation = observe_wake(root, boundary=facts.get("boundary"), since=float(facts.get("since") or 0.0),
                               now=now, reason=reason, clock=facts.get("clock"), safety_mask=mask,
                               question_mask=question_mask)
    try:
        places = place_views(root, window)
    except Exception:
        places = None
    place_lines = wake_place_lines(root, places)
    place_text = format_wake_places(place_lines)
    template = safe_read(pathlib.Path(facts["repo_dir"]) / PROMPT_REL) or _FALLBACK_TEMPLATE
    if facts.get("now") and now != facts["now"]:
        template += f"\nAllowance and counted roots as of admission at {_iso(facts['now'])}.\n"
    context = {"spend_by_cause": cause_views(window.get("spend_by_cause"), places), "template_text": template,
               "counted_roots": root_views(list(facts.get("counted_roots") or []), places),
               "cache_writes": cache_writes_text(root, now)}  # read once: ``render`` runs for each form of the wake
    def render(events: str) -> str:
        return render_wake_message(
            facts.get("repo_dir"), drive_root=root, reason=reason, last_wake_at=float(facts.get("last_wake_at") or 0.0),
            now=now, level=facts.get("level"), disabled_tools=list(facts.get("disabled_tools") or []),
            spent_usd=window.get("settled_usd"), spent_is_floor=int(window.get("unknown_unmetered") or 0) > 0,
            daily_usd=window.get("limit_usd") or 0.0, running=len(context["counted_roots"]),
            max_tasks=int(facts.get("max_tasks") or 0), interval=int(facts.get("interval") or 0), events=events,
            previous_wake=previous, appointment_at=float(facts.get("appointment_at") or 0.0),
            places_rendered=place_text, **context)

    _set_wake_text(task, str(render(observation.full_text())))
    accepted = bind_wake_observation(root, task, observation, render, safety_mask=mask, previous=previous,
                                     place_views=places)
    if accepted is not None:
        task.setdefault("metadata", {}).setdefault(WAKE_OBSERVATION_KEY, {})["accepted_boundary"] = accepted


def read_wake_return(read):
    """Wait out positive contention under the worker's controls. Retry another read failure just once
    before giving up a source the next RUNNING write would replace."""
    from ouroboros._usage_wait import retry_presend
    from ouroboros.evidence_packs import evidence_read_contended
    from ouroboros.store import StoreBusy, StoreError

    def probe():
        try:
            return read()
        except (OSError, ValueError) as exc:
            if evidence_read_contended(exc) or evidence_read_contended(exc.__cause__):
                raise StoreBusy("Wake source busy", reason="contention") from exc
            raise

    try:
        return retry_presend(probe, check=False)
    except (OSError, ValueError, StoreError):
        return retry_presend(probe, check=False)  # final failure belongs to the worker's recovery


def unconfirmed_return(task, row, *, unstarted=None):
    """A start failure can leave the preceding attempt's observation under this same id. An ending written before
    this attempt's start (``unstarted``, its fields) read nothing: a return keeps the row's earlier read."""
    from ouroboros.owner_wait import governing_continuation
    from ouroboros.terminal_time import source_task_attempt

    returning = governing_continuation(task)
    if unstarted is not None:
        if returning and isinstance(row.get("metadata"), dict):
            return {"metadata": row["metadata"]}
        return withdraw_wake_position(row) or withdraw_wake_position(unstarted)
    if returning and "accepted_boundary" in (task["metadata"].get(WAKE_OBSERVATION_KEY) or {}):
        return {}
    if not returning and type(row.get("task_attempt")) is int and row["task_attempt"] == source_task_attempt(task):
        return {}
    return withdraw_wake_position(row, keep_notes=bool(returning) and WAKE_CONTINUITY_KEY in task["metadata"])


def withdraw_wake_position(row, *, keep_notes=False):
    """Keep the sources for diagnosis. Without verified notes the next wake uses the clock's last accepted ones."""
    prior = row.get("metadata") or {}
    wake = prior.get(WAKE_OBSERVATION_KEY)
    if not isinstance(wake, dict) and WAKE_CONTINUITY_KEY not in prior:
        return {}
    kept = dict(prior)
    if isinstance(wake, dict):
        kept[WAKE_OBSERVATION_KEY] = {k: v for k, v in wake.items() if k != "accepted_boundary"}
    if not keep_notes:
        kept.pop(WAKE_CONTINUITY_KEY, None)
    return {"metadata": kept}


def _confirmed_observation(drive_root, task_id, wake):
    """Read only this observation and its tip. A pruned tip costs the advance alone."""
    from ouroboros.artifacts import read_actor_source_bytes

    def read_header():
        raw = read_actor_source_bytes(drive_root, task_id, wake["source"])
        return json.loads(raw[:raw.index(b"\n")])

    header = read_wake_return(read_header)
    if (not isinstance(header, dict) or header.get("kind") != "wake_observation"
            or header.get("captured_at") != wake.get("captured_at") or header.get("window") != wake.get("window")):
        return None
    if "accepted_boundary" in wake:
        boundary = header.get("boundary")
        if not isinstance(boundary, dict) or wake["accepted_boundary"] != {
                **boundary, "captured_at": header["captured_at"], "task_id": task_id}:
            return None
        if "transition_chain" in boundary:
            try:
                read_wake_return(lambda: read_link(drive_root, boundary["transition_chain"]))
            except (OSError, ValueError):
                return {k: v for k, v in wake.items() if k != "accepted_boundary"}
    return wake


def restore_wake(task: dict, drive_root: Any, saved_start: dict) -> None:
    """Rejoin the clock's observation before the agent replaces its RUNNING document.

    The queue has the admission, the saved loop has the opening and the task document has the
    capture. An earlier worker could have replaced that document with a second look under the
    same id. Its boundary would skip events the saved loop never saw.
    """
    from ouroboros.owner_wait import _restores_unsent_pause
    from ouroboros.safety_wake import STAMP
    from ouroboros.task_results import load_task_result

    metadata, task_id = task["metadata"], task.get("id")
    if (not task_id or task.get("parent_task_id") or task.get("delegation_role")
            or (task.get("root_task_id") or task_id) != task_id or task.get("_presence_turn")
            or metadata.get("presence") or metadata.get("schedule_writer_kind") or metadata.get("schedule_id")):
        return
    task.pop("_wake_assignment_sha256", None)
    openings = [row for row in saved_start.get("owner_directives") or ()
                if isinstance(row, dict) and row.get("source") == "initial_text"]
    if saved_start.get("task_id") != task_id or len(openings) != 1 or not isinstance(text := openings[0].get("content"), str):
        raise ValueError("The saved wake has no matching opening")
    opening = openings[0]
    stamp = opening.get(STAMP)
    if STAMP in opening and stamp != sha256_recorded(text):
        raise ValueError("The saved wake's opening changed")
    # The loop kept this input even if the observation is gone.
    admitted = task.get("text")
    _set_wake_text(task, text)
    record = read_wake_return(lambda: load_task_result(drive_root, task_id, strict=True, body_only=True)) or {}
    previous = record.get("metadata")
    parked = record.get("park_task")
    if not isinstance(parked, dict) or parked.get("id") != task_id or not parked.get("_is_direct_chat"):
        parked = {}
    # A direct pause can outlive a failed first RUNNING write. Never retry a mismatched capture.
    if previous is None or (isinstance(previous, dict) and WAKE_OBSERVATION_KEY not in previous):
        previous = parked.get("metadata")
    wake = _matching_capture(drive_root, task_id, previous, opening, metadata)
    form = opening.get("wake_form")
    messages = saved_start.get("messages") or ()

    def opening_inputs():
        for row in messages:
            if not isinstance(row, dict) or row.get("role") not in ("system", "user"):
                break  # only the opening, possibly after a host notice
            if row.get("role") == "user":
                yield row.get("content")

    unsent, exact_input = _restores_unsent_pause(saved_start), None
    if form != "full":
        # Even an abandoned send can leave the next request needing this pointer.
        # Only proof of no send lets the loop change its delivery.
        from ouroboros.context_input_selection import task_input_source, unconsumed_input
        from ouroboros.artifacts import read_actor_source_bytes

        ref = task_input_source(text) if form in (None, "nano_pointer") else None
        if (ref is not None and text in opening_inputs()
                and unconsumed_input(messages, None, saved_start.get("usage"), None) is not None):
            exact_input = read_wake_return(lambda: read_actor_source_bytes(drive_root, task_id, ref))
        if unsent and not wake and exact_input is None and (form or ref is not None or opening.get("wake_source_sha256")):
            raise ValueError("The unsent wake's source could not be verified")
    if not wake:
        return
    forms = wake.get("opening_forms")
    metadata[WAKE_OBSERVATION_KEY] = wake
    if isinstance(carried := previous.get(WAKE_CONTINUITY_KEY), dict):
        metadata[WAKE_CONTINUITY_KEY] = carried
    if form != "full" and isinstance(forms, dict):
        # The first round can restore the whole input after a short start (_project_wake_input).
        # A direct park can also carry it. Only the original binding identifies those bytes.
        for value in (admitted, record.get("text"), parked.get("text"), *opening_inputs()):
            if isinstance(value, str) and sha256_recorded(value) == forms.get("full"):
                _set_wake_text(task, value)
                break
    elif (unsent and exact_input is not None and wake.get("safety_source_error")
          and isinstance(value := parked.get("text"), str) and recorded_json(value).encode() == exact_input):
        # A failed mask left no forms. The pointer independently binds the parked text.
        _set_wake_text(task, value)
    # attach_task_contract built one draft for the task and its metadata from the queue's seed.
    # Restore only its aim. A short opening may have no whole rendering left in the checkpoint.
    draft = task.get("task_contract")
    if (form != "full" and task["text"] == text and not task.get("objective") and not task.get("description")
            and isinstance(draft, dict) and draft.get("source") == "host_draft" and draft.get("objective") == text.strip()
            and isinstance(saved := previous.get("task_contract"), dict) and saved.get("source") == "host_draft"
            and isinstance(objective := saved.get("objective"), str) and objective and objective != text.strip()):
        draft["objective"] = objective
        task["_wake_assignment_sha256"] = sha256_recorded(objective)


def _matching_capture(drive_root, task_id, previous, opening, metadata):
    """A different capture is a gap. A read failure leaves the saved work to its recovery owner."""
    from ouroboros.safety_wake import STAMP, VERSION

    wake = previous.get(WAKE_OBSERVATION_KEY) if is_own_clock_wake(previous) else None
    if not isinstance(wake, dict):
        return
    root = str(pathlib.Path(drive_root).resolve())

    def own(ref):
        return isinstance(ref, dict) and ref.get("task_id") == task_id and ref.get("canonical_root") == root

    source, evidence = wake.get("source"), wake.get("safety_source")
    digest = opening.get("wake_source_sha256")
    matches = own(source) and source.get("sha256") and ("wake_source_sha256" not in opening or digest == source["sha256"])
    if matches and not digest and STAMP not in opening:
        # An old overview names its source. The same task can have several captures.
        matches = (opening["content"] in (wake.get("projection_text"), wake.get("pointer_text"))
                   and isinstance(source["sha256"], str) and source["sha256"] in opening["content"])
    if "safety_version" not in wake and STAMP not in opening:
        # An old process-local stamp cannot confirm a boundary.
        if matches:
            metadata[WAKE_OBSERVATION_KEY] = {k: v for k, v in wake.items() if k != "accepted_boundary"}
        return
    if wake.get("safety_version") != VERSION:
        return
    forms, form, stamp = wake.get("opening_forms"), opening.get("wake_form"), opening.get(STAMP)
    if wake.get("safety_source_error") and not evidence and STAMP not in opening:
        if not matches:
            metadata[WAKE_OBSERVATION_KEY] = {"safety_version": VERSION, "safety_source_error": wake["safety_source_error"]}
            return
    elif (not matches or not own(evidence) or not evidence.get("sha256") or evidence["sha256"] != opening.get("wake_evidence_sha256")
          or not stamp or not isinstance(forms, dict) or not isinstance(form, str)
          or form != "nano_pointer" and forms.get(form) != stamp):
        return
    elif not digest and "accepted_boundary" in wake:
        # Before the clock stamped its source, only the stamped mask record linked
        # the opening to one observation among captures under the same task id.
        from ouroboros.artifacts import read_actor_source_bytes

        try:
            proof = json.loads(read_wake_return(lambda: read_actor_source_bytes(drive_root, task_id, evidence)))
        except (OSError, ValueError):
            wake = {k: v for k, v in wake.items() if k != "accepted_boundary"}
        else:
            if (not isinstance(proof, dict) or proof.get("task_id") != task_id
                    or proof.get("source_sha256") != source["sha256"] or proof.get("forms") != forms):
                return
    return _confirmed_observation(drive_root, task_id, wake)


def bind_wake_observation(drive_root: Any, task: Dict[str, Any], observation: WakeObservation,
                          render: Any, *, safety_mask=None, previous="", place_views=None) -> Optional[Dict[str, Any]]:
    """Store the whole observation under the registered wake and name its fallback forms (``overview_text``).

    Runs after the wake is registered and before its thread starts. The task's text stays the complete observation
    (the original host input); the stored source and its overview forms let the context fit deliver it by reference
    (``loop_model_call``). A separate masked observation binds to this same source and each admitted form.
    The transition state is written first, as a link of the accepted chain (``consciousness_transitions.bind_link``);
    only exact readback of both permits accepting a compact boundary that names that link. A failure leaves the full
    input and no advance."""
    from ouroboros.chat_chain import retain_memory_source
    from ouroboros.artifacts import read_actor_source_bytes
    from types import SimpleNamespace

    metadata = task.setdefault("metadata", {})
    accepted, projection, boundary = None, None, observation.boundary or {}
    facts: Dict[str, Any] = {"captured_at": observation.captured_at, "window": observation.window,
                             "composition": observation.counts(), "gaps": list(observation.gaps)}
    try:
        chain = None
        if (boundary.get("transitions") or {}).get("version") == TRANSITIONS_VERSION:
            chain = bind_link(drive_root, observation.chain, boundary["transitions"])
        data = observation.source_bytes(chain)
        source = retain_memory_source(SimpleNamespace(drive_root=drive_root, task_id=str(task["id"])),
                                      "wake_observation", data, extension="jsonl")
        if read_actor_source_bytes(drive_root, str(task["id"]), source) != data:
            raise ValueError("wake source readback mismatch")
        source = {**source, "lines": data.count(b"\n")}
        projection = render(observation.overview_text(source))
        pointer = render(observation.overview_text(source, mine=False))
        facts.update(source=source, projection_text=str(projection))
        if pointer != projection:  # the start's and a real overflow's guarantee: the bare pointer
            facts["pointer_text"] = pointer
        if chain is not None:
            accepted = {key: boundary[key] for key in (*CHAT_BOUNDARY_KEYS, "memory", "knowledge") if key in boundary}
            accepted.update(transition_chain=chain, task_id=str(task["id"]), captured_at=observation.captured_at)
    except Exception as exc:
        facts["source_error"] = f"{type(exc).__name__}: {exc}"
    from ouroboros.safety_wake import bind

    if named := observation.knowledge_gaps:  # one entry for each: the number of gaps stays
        observation = replace(observation, gaps=(*(gap for gap in observation.gaps if gap not in named),
                                                 *["knowledge changes not read in full"] * len(named)))
    bind(task, facts, observation, safety_mask, previous, place_views)
    metadata[WAKE_OBSERVATION_KEY] = facts
    return accepted


def render_wake_message(repo_dir: Any, *, drive_root: Any, reason: str, last_wake_at: float, now: float, level: Any,
                        disabled_tools: List[str], spent_usd: Any, daily_usd: Any, running: int,
                        max_tasks: int, interval: int, events: str, spent_is_floor: bool = False,
                        spend_by_cause=None, counted_roots=None, places=None, previous_wake: str = "none",
                        appointment_at: float = 0.0, cache_writes: str = "unknown", places_rendered: Optional[str] = None,
                        template_text: Optional[str] = None) -> str:
    """Fill ``prompts/CONSCIOUSNESS.md`` for one wake; every placeholder is substituted.

    "On time" is lateness below ``ago_text``'s one-minute display granularity, not a new scheduling threshold.
    """
    template = template_text or safe_read(pathlib.Path(repo_dir) / PROMPT_REL) or _FALLBACK_TEMPLATE
    from ouroboros.consciousness_view import LEVEL_NAMES, places_text, roots_text, spend_text
    normalized = normalize_level(level)
    spent = f"{float(spent_usd):.2f}" if isinstance(spent_usd, (int, float)) else "unknown"
    if spent_is_floor and spent != "unknown":
        spent = f"at least {spent}"  # unmetered rows in the window: the number is a floor
    reason_text = str(reason or "heartbeat")
    if appointment_at:
        reason_text += f" ({'on time' if now - appointment_at < 60 else 'due ' + ago_text(now - appointment_at)})"
    facts = {
        "reason": reason_text, "previous_wake": previous_wake, "events": events or "nothing new",
        "last_wake_ago": ago_text(now - last_wake_at) if last_wake_at else "no wake since this process started",
        "level": LEVEL_NAMES[normalized],
        "level_line": LEVEL_LINES[normalized], "places": places_text(drive_root, places) if places_rendered is None else places_rendered,
        "withheld_tools": ", ".join(disabled_tools) if disabled_tools else "none",
        "spent_usd": spent, "daily_usd": f"{float(daily_usd):.2f}",
        "running": str(int(running)), "max_tasks": str(int(max_tasks)), "interval": str(int(interval)),
        "spend_by_cause": spend_text(spend_by_cause), "counted_roots": roots_text(counted_roots), "cache_writes": cache_writes,
    }
    # One pass: a fact (a task title inside {events}) that happens to contain "{daily_usd}"
    # is never substituted again.
    parts = re.split(r"\{(\w+)\}", template)
    return "".join([display_text(facts.get(part, "{" + part + "}")) if i % 2 else part for i, part in enumerate(parts)])

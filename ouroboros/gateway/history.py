"""History/cost endpoints extracted from server.py.

One mapper (``_assemble_history_response``) serves recent and older selections
over the dialogue store (``history_paging``): a room's rows are addressed by its
lens (``_room_lens``), never read out of other rooms' history. A store that is
still importing a page's range answers 503 ``migrating``; an invalid cursor, an
unreadable store or an ``OSError`` returns an error body with the exact input
cursor as ``next_cursor`` and ``has_more`` true, so the same request can be
repeated. ``has_more`` forces ``window.complete`` false; gaps, the import
frontier (``<stream>_importing``) and older pages also leave it false.
"""

from __future__ import annotations

import json
import logging
import pathlib
from functools import cache
from itertools import chain
from typing import AbstractSet, Any, Callable, Dict, Optional

from ouroboros import dialogue_store as ds
from ouroboros.checkpoint_waits import wait_episode
from ouroboros.chat_annotations import HistoryPageReceipts, owner_row_receipt as _user_annotation
from ouroboros.chat_uploads import attachment_views
from ouroboros.context_timing import timed
from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID, is_a2a_chat_id
from ouroboros.deployment_policy import managed_model_roles, served_wait
from ouroboros.dialogue_provenance import agent_note_text, declared_author
from ouroboros.host_notice import project_notice_display
from ouroboros.outcome_ending import recorded_notice
from ouroboros.project_registry_recovery import recovery_notice
from ouroboros.room_archive import registry_reservations
from ouroboros.gateway._helpers import coerce_int
from ouroboros.gateway.cost_breakdown import make_cost_breakdown_endpoint  # noqa: F401 — historical import path (router)
from ouroboros.gateway.history_paging import (
    HistoryCursorError, RegistryUnavailable, deferred_before, delivered_history_gaps, history_page_coverage, history_page_tokens, progress_quota_predicate,
    OpeningRead, replay_evidence_rows, room_lens, room_view_fingerprint, select_history_page,
    CHILD_IDENTITY, history_quotes, latest_arrival, lend_child_meta, notes_stamp, parse_around, prefetch_history_tasks,
    QUESTION_EVIDENCE_KINDS, QUESTION_HISTORY_KINDS, show_rows,
    chat_quota_predicate, window_metadata, IMPORTING, PROJECTION_FAILED, _PROBE_ROWS, _RECENT_WINDOW_BYTES, _RECENT_WINDOW_ROWS,
)
from ouroboros.gateway.history_deliveries import delivery_fields
from ouroboros.gateway.history_lineage import quiet_helpers
from ouroboros.gateway.history_live import LIVE
from ouroboros.gateway.history_response import make_history_endpoint
from ouroboros.cost_projection import carry_cost_meta, live_root_cost_projection
from ouroboros.host_notice import HISTORY_TEMPLATES, phrase, view as _notice_view
from ouroboros.gateway.completion_gist import short_gist
from ouroboros.post_task_checkpoint import post_task_synthesis_is_open
from ouroboros.project_completion_facts import (
    PageRooms, answer_ending, apply_current_ending, attach_current_outcomes, completed_tool_metrics, copied_answer_row,
    copy_task_summary_metadata as _copy_task_summary_metadata,
    matches_history_attempt, matches_result_attempt, recorded_attempt, recorded_task_name, remember_terminal, restate_copied_endings,
    same_attempt_ending,
)
from ouroboros.project_dialogue import ORIGIN_ADDRESSED_NOTICE_TYPES, SUBJECT_ROW_TYPES
from ouroboros.room_appearances import REPLY_TARGET_UNREADABLE, frame_project, room_project
from ouroboros.store import StoreBusy, StoreError, StoreMigrating
from ouroboros.subagent_messages import DELIVERY_KINDS, SUBAGENT_MESSAGE_FIELDS, delegated_activity_meta, executor_observation_meta, show_requested_executor_route, subagent_message_meta, terminal_subagent_execution_evidence
from ouroboros.task_results import TASK_COST_META_FIELDS as _TASK_COST_META_FIELDS
from ouroboros.utils import json_dumps_utf8, strip_markdown, utc_now_iso

log = logging.getLogger(__name__)


def notice_view(row, data_dir, *, stop_notices=None):
    live = LIVE.get()
    return _notice_view(row, drive_root=data_dir, lang=None if live is None else live["language"], stop_notices=stop_notices)

# Hard cap on binding-backed origin rows synthesized per /api/chat/history
# response (realistically 1-3 per project; the cap keeps the endpoint's
# bounded-row contract honest even against pathological binding state).
_ORIGIN_SYNTH_CAP = 10

# Default per-type quotas for the /api/chat/history window (perf2 P3,
# owner-approved 150/60/300). The web client's default request sends NO quota
# params, so these constants ARE the UI's effective first-load window. The
# explicit-quota caps (1500/600) remain compatible; older pages continue from
# physical source positions instead of increasing this window indefinitely.
_DEFAULT_N_HUMAN = 150
_DEFAULT_N_PROGRESS = 60
_MAX_N_HUMAN = 1500
_MAX_N_PROGRESS = 600
# Bound subagent lineage so a huge swarm fan-out can't balloon the response.
_LINEAGE_CAP = 300

_PROGRESS_META_FIELDS = (
    "subagent_event",
    *CHILD_IDENTITY,
    "accepted",
    "active_subagent_count",
    "max_active_subagents",
    "queued_behind_active_cap",
    "required_capabilities",
    "write_surface",
    "status",
    "cancelable",
    *_TASK_COST_META_FIELDS,
    "result",
    "result_truncated",
    "trace_summary",
    "trace_summary_truncated",
    "error", "error_truncated",
    "copied_final_delivery_id",  # the child's own final its ``result`` repeats (``subagent_messages``)
    "artifact_status",
    "outcome_axes",
    "reason_code",
    "delegated_runs_unreconciled",  # the current custody debt, an explicit [] included (a stamped code is not live debt)
    "peer_letter_card",  # a letter's card in the room of the work that wrote it (place_projection.letter_card_fact)
    "review_projection",
    "worker_saturation_warning",
    "model_execution",
    "model_lane",
    "requested_model_lane",
    "effective_model_lane",
    "model",
    # Phase 6: the resolved delegated route (a harness id), so a replayed
    # bubble keeps its executor chip instead of losing it on reload.
    "executor_route",
    "requested_executor_route",  # the executor the delegation selected, so a queued card keeps it on reload
    # Recorded coordinator facts only; missing facts stay absent without result enrichment.
    "parent_cognitive_route", "coordinator_route", "use_local_model",
    "coordinator_billing", "coordinator_provenance",
    "effort_level", "effort_requested", "effort_source",  # the effort decision's chip on replay
    "executor_observation", "delegated_activity",  # the executor's typed words/technical events (#1350)
    # The completion-seam evidence block (delegated runs started/settled,
    # subscription spend, harness models) — the chip's layered truth on replay.
    "execution_evidence",
    # The substrate FACT derived from that evidence
    # (harness_used/harness_attempted/native_only).
    "actual_substrate",
    "task_group_id",
    # A duplicate lifecycle call is a typed pointer/ack, not a task. Preserve
    # the pointer on reload while its outer task_id stays empty.
    "lifecycle_pointer",
    "initiator", "continue_requester", "place_origin", "convertible_to_project", "main_message_sent",  # origin + Main card role facts
    # The frame's voice: a replayed host note (or the model's display reasoning) must
    # stay what it was, or a reload would hand the card title back to a line live refused it.
    "narration", "reasoning", "spoken",
    "card_row", "card_row_id", "card_row_revision",
    "checkpoint_kind", "episode_id", "phase", "elapsed_sec", "service_stop",
)

_SKILL_REVIEW_STRING_FIELDS = (
    # ``record_id``: the review ledger record a row references (a reused review has a fresh job id but the
    # retained record; the detail reader resolves the record id, the job id only for rows of an earlier version).
    "skill", "status", "content_hash", "job_id", "record_id", "group_id",
    "presentation_owner_task_id", "origin_task_id", "origin_root_task_id",
    "root_task_id", "source", "job_status", "terminal_reason",
    "replayed_from_ts",
)
_SKILL_REVIEW_INT_FIELDS = ("review_round", "snapshot_attempt")
_SKILL_REVIEW_BOOL_FIELDS = ("snapshot_revised",)


def _skill_review_fields(source: Dict[str, Any], *, present_only: bool = False) -> Dict[str, Any]:
    from ouroboros.review_execution_projection import normalize_review_executions

    specs = ((_SKILL_REVIEW_STRING_FIELDS, lambda v: str(v or "")),
             (_SKILL_REVIEW_INT_FIELDS, lambda v: coerce_int(v, 0)), (_SKILL_REVIEW_BOOL_FIELDS, bool))
    fields = {key: cast(source.get(key)) for keys, cast in specs for key in keys if not present_only or key in source}
    fields["executions"] = normalize_review_executions(source.get("executions"))
    return fields


def _stored_chat_id(value: Any, default: int = 1) -> int:
    """Coerce a stored route while preserving explicit panel chat zero."""
    return coerce_int(value, int(default))


def _project_history_context(
    data_dir: pathlib.Path, thread_id: int, *, strict: bool = False,
) -> tuple[AbstractSet[int], list[dict], Dict[str, int], Any, OpeningRead, bool]:
    """Selection, cursor and retained openings share the bindings and import frontier.
    Strict reads raise StoreError on unreadable authority. Ordinary pages disclose gaps."""
    from ouroboros.projects_registry import RoomResolver

    index, classified = registry_reservations(data_dir, indexed=True)
    if not classified and thread_id == WEB_UI_CHAT_ID:
        raise RegistryUnavailable("Project registry unavailable")
    if strict and not classified:
        raise StoreError("Project registry unavailable")
    index.direct_only = not classified and thread_id not in index.by_chat
    rooms = RoomResolver(data_dir, strict=strict, indexed=True, reserved=index)
    destinations = {}
    selected = index.select(rooms.bindings, thread_id, destinations=destinations)
    source_refs: list[dict] = []
    opening = OpeningRead(data_dir, selected)
    if thread_id in index.chat_ids:
        try:
            from ouroboros.project_dialogue import source_refs_for_project

            source_refs = source_refs_for_project(data_dir, thread_id, bindings=selected, partial_entries=opening.partial)
        except Exception:
            if strict:
                raise StoreError("Project origins unavailable") from None
            rooms.complete = False
            log.debug("Failed to load canonical Project source refs", exc_info=True)
    return index.chat_ids, source_refs, destinations, rooms, opening, classified


def _origin_fallback_rows(data_dir, thread_id: int, human_tail: list, receipts=None, quotes=None, bindings=None,
                          opening: OpeningRead | None = None) -> list:
    """Render missing bound origins by source ref, with their files, receipt, question quote and any coverage gaps."""
    from ouroboros.chat_chain import format_address
    from ouroboros.project_dialogue import opening_words, project_origin_rows
    from ouroboros.chat_references import origin_projection

    gaps = {}
    origin_rows = project_origin_rows(data_dir, thread_id, snapshot=bindings, gap_notices=gaps,
                                      partial_entries=opening.partial if opening else None)
    emitted_origins = {m.get("origin_id") for m in human_tail if m.get("origin_id")}
    synthesized: list = []
    omission = {
        "role": "system", "ts": "", "is_progress": False, "system_type": "origin_omission",
        "markdown": False, "source": "", "sender_label": "", "sender_session_id": "",
        "client_message_id": "", "task_id": "",
    }
    for index, row in enumerate(origin_rows):
        ref = row.get("ref") or {}
        cmid = str(ref.get("client_message_id") or "")
        if row["origin_id"] in emitted_origins:
            continue
        # A retained copy can wear its exact receipt even if the physical row is gone.
        original_chat = ref.get("chat_id") if type(ref.get("chat_id")) is int else None
        projection = origin_projection(data_dir, ref, thread_id, quotes, typed=row.get("source_input"),
                                       resolve=opening.resolve if opening else None)
        address = format_address(ref) if ref.get("row_sha256") else projection.get("row_address", "")
        annotation = None
        if address and receipts is not None:
            receipts.include_origin(cmid, origin_rows, index)
            annotation = _user_annotation("user", cmid, receipts.rows, original_chat, address)
        synthesized.append({
            **({"chat_id": original_chat} if original_chat is not None else {}),
            "text": str(row.get("text") or ""),
            "role": "user", "ts": str(ref.get("ts") or ""), "is_progress": False, "system_type": "",
            "markdown": False, "source": str(row.get("channel") or ""), "sender_label": "",
            "sender_session_id": "", "client_message_id": cmid,
            **({"chat_annotation": annotation} if annotation is not None else {}),
            "task_id": "", "origin_projected": True, "origin_id": row["origin_id"],
            **({"forwarded_from": ""} if (row.get("source_input") or {}).get("source") == "owner_forward" else {}), **projection,
            **({"source_row_address": address} if address else {}),
            **({"attachments": attachment_views(row["attachments"], data_dir)} if row.get("attachments") else {}),
            **({"text_placeholder": True} if row.get("text_placeholder") is True else {}),
            **({"opening_input_kind": opening_words(row)["source"]} if row.get("source_input") else {}),
        })
        if len(synthesized) >= _ORIGIN_SYNTH_CAP:
            omitted = sum(later["origin_id"] not in emitted_origins for later in origin_rows[index + 1:])
            if omitted:
                text, said = phrase("origin_omission", HISTORY_TEMPLATES["origins_omitted"], n=omitted, details=(
                                    f"room {thread_id}; query_data db='current': SELECT b.task_id, t.text FROM task_bindings b JOIN "
                                    f"binding_texts t ON t.digest=b.text_digest WHERE b.project_chat_id={thread_id} (raw rows "
                                    "include openings this room's visibility rule hides)"))
                synthesized.append({  # where they are kept is its notice's detail (DESIGN principle 7)
                    "text": text, **notice_view({"text": text, **said}, data_dir), **omission, "ts": str(ref.get("ts") or ""),
                })
            break
    synthesized.extend({"text": gap, **omission, **notice_view({"text": gap, **gaps[gap]}, data_dir)} for gap in sorted(gaps))
    return synthesized


def _recent_entries(root: pathlib.Path, stream: str, want: int, counts) -> list:
    """Newest rows through the recent window and ``want`` counted entries, oldest first; legacy private-helper shape.
    No room lens or stored identities: read the stream newest first through the store, as the rotated-file read did."""
    entries, before, counted, seen = [], None, 0, 0
    while counted < want or (len(entries) < _RECENT_WINDOW_ROWS and seen < _RECENT_WINDOW_BYTES):
        rows = ds.newest(root, stream, limit=_PROBE_ROWS, before=before)
        for row in reversed(rows):
            entries.append(dict(row.row))
            counted += bool(counts(entries[-1]))
            seen += row.end - row.seq
            if counted >= want and (len(entries) >= _RECENT_WINDOW_ROWS or seen >= _RECENT_WINDOW_BYTES):
                break
        if len(rows) < _PROBE_ROWS:
            break
        before = rows[0].seq
    entries.reverse()
    return entries


def _history_identity(entry, *, progress=False):
    from ouroboros.chat_references import projection_fields
    return {**({"row_address": entry["row_address"]} if entry.get("row_address") else projection_fields(entry, progress=progress)),
            **{key: entry[key] for key in ("history_id", "history_position", "reply_to", "relay", "reply_to_relay", "room_revisions", "reply_excerpt_disabled", "reply_author_label", "reply_author_default", "forwarded_from") if key in entry}}


_READS = ("task_reads",)  # the request's batch reader inside its result cache (never a task id)
_NAMING_ROWS = ("project_question_pointer", *SUBJECT_ROW_TYPES)  # a row that only names its task


def _unended_child_row(message: Dict[str, Any], lent, stale: bool, deferred: Optional[set]) -> None:
    """A child's chat row whose task no readable stored result has ended (an ended child's never comes here, #4549).

    Its plain words with no ending recorded on the row itself are unfinished, never done, on the newest, an older and an
    exact page alike: no page's floor or quota decides an outcome. Nor does it take the lineage a row was written with:
    its card holds its words, shown alone until its parent can be placed (CLIENT_CONTRACT §5). Only lineage an open
    result ``lent`` a legacy row is stripped where the window cannot place that child (``stale``: below the floor,
    unanchored, #496), and the older page sends the row again.
    """
    if not any(message.get(key) for key in ("system_type", "task_phase", "task_terminal_status", "subagent_event", "historical_terminal")):
        message["task_phase"] = "unfinished"
    if not (lent and stale):
        return
    if deferred is not None and message.get("history_id"):
        deferred.add(message["history_id"])
    for key in lent:
        message.pop(key, None)
    log.debug("Stripped stale subagent lineage from chat final %s", message.get("task_id"))


def _load_terminal_result(data_dir: pathlib.Path, task_id: str, cache: Dict[Any, Any]) -> Dict[str, Any]:
    """Effective facts once per request for lineage/annotation, without artifact materialization,
    through the request's ``TaskReads`` (prefetched by ``_assemble_history_response``). Migration
    reaches the HTTP boundary; an unavailable read keeps uncertainty ({}), and only the store's own
    answer of "no row" proves the result absent."""
    if task_id not in cache:
        from ouroboros.task_reads import TaskReads

        reads = cache.setdefault(_READS, TaskReads(data_dir))
        try:
            cache[task_id] = reads.effective(task_id) or ({"_history_result_absent": True} if reads.absent(task_id) else {})
        except StoreMigrating:
            raise
        except Exception:
            cache[task_id] = {}
    return cache[task_id]


def _annotate_terminal_task_truth(
    combined: list[Dict[str, Any]],
    data_dir: pathlib.Path,
    result_cache: Optional[Dict[str, Dict[str, Any]]] = None,
    floor: str = "",
    anchored_children: Optional[set] = None,
    historical_terminals: Optional[dict] = None,
    deferred_lineage: Optional[set] = None,
    evidence_anchors: Optional[dict] = None,
    evidence_scope: Optional[Callable[[str], bool]] = None,
    ending_rows: Optional[dict] = None,
    exact_row: str = "",  # the history id of the row an exact ``around`` read lands on
) -> None:
    """Project task truth AFTER quotas, paying only for represented/current tasks.

    Use in-window cost/axes/review and inert evidence carriers; share the pre-floor cache.
    A child's row without an ending is decided AFTER injection (``_unended_child_row``), with no new read.
    Anchor live children or those with represented/live immediate parents, transitively.
    """

    try:
        from ouroboros.owner_continue import continuation_offer
        from ouroboros.projects_registry import task_presentation_name
        from ouroboros.task_status import FINAL_STATUSES
        from ouroboros.terminal_projection import terminal_answer_page_view
        cache, rooms = (result_cache if result_cache is not None else {}), PageRooms(data_dir)
        live = LIVE.get()
        held = None if live is None else {tuple(pair) for pair in (
            live.get("held_terminal_answers", ()) if live.get("custody_root") == str(data_dir) else ())}
        terminal_answer_pending = terminal_answer_page_view(data_dir, held=held)
        ending_rows = {} if ending_rows is None else ending_rows
        summary_anchors, child_row_task_ids = set(), set()
        result_task_ids = set(ending_rows)
        from ouroboros.tool_call_log import replay_evidence_for_tasks

        # Carriers are host projections after physical selection, not synthetic
        # conversation. A user's row keeps its authorship and physical identity.
        represented, tool_counts = {}, {}
        latest_progress_by_task, summaries, plain_finals = {}, {}, {}
        letter_only_tasks = set()  # tasks whose only progress rows in this page are letter cards (never carriers)
        for message in combined:
            task_id = str(message.get("task_id") or "")
            if not task_id or message.get("system_type") in ("project_question_pointer", *ORIGIN_ADDRESSED_NOTICE_TYPES):
                continue
            # A room may show a row its task does not live in (Main pins a Project's
            # notice and lifecycle rows); tool evidence follows the task's own route.
            if evidence_scope is None or evidence_scope(task_id):
                represented.setdefault(task_id, str(message.get("ts") or ""))
            if message.get("system_type") in ("subagent_admission_notice", "cancel_receipt"):
                # A parent-addressed refusal carries its own request, not the result of a task with that child id; a Stop's
                # receipt names a task whose own recorded tools are still that task's evidence, and adds no fact of it.
                continue
            if type(message.get("tool_calls")) is int:
                tool_counts[task_id] = max(tool_counts.get(task_id, 0), message["tool_calls"])
            progress, summary = bool(message.get("is_progress")), message.get("system_type") == "task_summary"
            if summary:
                summary_anchors.add(task_id)
            if str(message.get("delegation_role") or "").lower() == "subagent":
                child_row_task_ids.add(task_id)
            if progress or summary or message.get("role") in {"assistant", "system"}:
                result_task_ids.add(task_id)
            if summary:
                ending_rows.setdefault(task_id, []).append(message)
                latest = summaries
            elif progress and message.get("peer_letter_card"):  # a letter's card: its own row, never the task's carrier
                letter_only_tasks.add(task_id)
                continue
            elif progress:
                latest = latest_progress_by_task
            elif message.get("role") in {"assistant", "system"} and not message.get("system_type") and not message.get("msg_type"):
                latest = plain_finals  # the model's final, or the host's own (``host_notice``: an untyped System row)
            else:
                continue
            if str(message.get("ts") or "") >= str(latest.get(task_id, {}).get("ts") or ""):
                latest[task_id] = message
        carriers = {**latest_progress_by_task, **summaries}
        # A parent anchored by its child's row carries that row's ts, never an earlier delivery's of its own (one stands
        # alone, #496); a census anchor has none.
        for task_id, ts in (evidence_anchors or {}).items():
            represented[task_id] = ts or represented.get(task_id, "")
        if _READS in cache:  # anchored parents and current work were not in the page's first batch
            cache[_READS].prefetch((represented.keys() | result_task_ids) - cache.keys())
        tool_evidence_by_task = replay_evidence_for_tasks(data_dir, represented)
        for task_id, evidence in tool_evidence_by_task.items():
            result = _load_terminal_result(data_dir, task_id, cache)
            observations = result.get("completion_observations") or {}
            deliveries = observations.get("delivery_counts", {}) if isinstance(observations, dict) else {}
            metrics = completed_tool_metrics(result) if result.get("status") in FINAL_STATUSES else {}
            counts = [result.get("tool_calls"), tool_counts.get(task_id), metrics.get("tool_calls")]
            if isinstance(deliveries, dict):
                counts.append(sum(row["calls"] for row in deliveries.values()
                                  if isinstance(row, dict) and type(row.get("calls")) is int and row["calls"] > 0))
            known_calls = max((n for n in counts if type(n) is int and n > 0), default=0)
            coverage = evidence.get("coverage") or {}
            # Global byte/archive bounds do not establish missing calls for this task; positive counts and read gaps
            # do. A parent anchored by its child's row is always carried (zero tools included): never a bare shell (A5).
            incomplete = (coverage.get("gaps") or max(known_calls, coverage.get("matched", 0)) > coverage.get("shown", 0))
            # A progress row may outlive the terminal notice. Never lend a numbered count
            # to an unnumbered or older row: put it beside that row, on its own attempt.
            current = recorded_attempt(result)
            measured_calls = metrics.get("tool_calls")
            measured_zero = type(measured_calls) is int and measured_calls == 0
            needs_attempt = ((known_calls or measured_zero) and metrics and current is not None
                             and recorded_attempt(carriers.get(task_id, {})) != current)
            has_evidence = evidence.get("observations") or evidence.get("legacy", {}).get("calls") or incomplete
            anchored_here = (evidence_anchors or {}).get(task_id) or task_id in letter_only_tasks
            if needs_attempt or (task_id not in carriers and (has_evidence or anchored_here)):
                carrier = {"task_id": task_id, "ts": represented[task_id], "role": "system",
                           "system_type": "task_evidence", "text": "", "is_progress": False, "narration": False}
                # This new row presents the current result; it is not a stamp on a physical history row.
                if current is not None:
                    carrier["task_attempt"] = current
                combined.append(carrier)
                carriers[task_id] = carrier
                result_task_ids.add(task_id)
            if (carrier := carriers.get(task_id)) is not None:
                carrier["tool_evidence"] = evidence
                # The aggregate above is discovery/coverage for the whole task.
                # In a numbered row only its own count or a matching result's
                # count belongs to the attempt; a recorded null is not a hole.
                if recorded_attempt(carrier) == current and matches_result_attempt(carrier, current):
                    if "tool_errors" not in carrier:  # move the count and its wait list as one fact
                        for key, value in metrics.items():
                            carrier.setdefault(key, value)
                    if "tool_calls" not in carrier:
                        count = (known_calls or None) if current is None else result.get("tool_calls")
                        if type(count) is int and count >= 0:
                            carrier["tool_calls"] = count
        # On letter-only pages, use the evidence carrier for the task's own replay facts (cost, review, receipt).
        for task_id in letter_only_tasks:
            carrier = carriers.get(task_id)
            if carrier is not None and task_id not in latest_progress_by_task:
                latest_progress_by_task[task_id] = carrier
        terminal_status_by_task: Dict[str, str] = {}
        terminal_truth_by_task: Dict[str, Dict[str, Any]] = {}
        terminal_receipt_by_task: Dict[str, Dict[str, Any]] = {}
        legacy_child_meta_by_task: Dict[str, Dict[str, Any]] = {}
        suggested_name_by_task: Dict[str, dict] = {}
        live_cost_by_task: Dict[str, Dict[str, Any]] = {}
        finalizing_tasks: set = set()
        unfinished_tasks: set = set()
        running_gate_by_task: Dict[str, Dict[str, Any]] = {}  # the review-gate fact of a work not finished yet
        unread_tasks: set = set()  # no answer from the store (``_load_terminal_result``'s {}): unknown, not absent
        for task_id in result_task_ids:
            result = _load_terminal_result(data_dir, task_id, cache)
            endings = ending_rows.get(task_id, [])
            if task_id not in summaries and (carrier := carriers.get(task_id) or plain_finals.get(task_id)):
                endings = [*endings, carrier]
            speaker = result or cache.get(("legacy_speaker", task_id))
            if not speaker:
                unread_tasks.add(task_id)
            if carriers.get(task_id, {}).get("system_type") == "task_evidence":
                carriers[task_id]["_is_direct_chat"] = bool(result.get("_is_direct_chat"))
            if child_meta := subagent_message_meta(speaker, task_id=task_id):
                legacy_child_meta_by_task[task_id] = child_meta
                for receipt in ending_rows.get(task_id, ()):
                    if receipt.get("historical_terminal"):
                        lend_child_meta(receipt, child_meta)
            status = str(result.get("status") or "")
            checkpoint = result.get("root_phase_checkpoint")
            synthesis = checkpoint.get("post_task_synthesis") if isinstance(checkpoint, dict) else None
            # An open post-task checkpoint still finalizes: plain roots may say completed; split-drive roots wait for copy-back.
            # Cancellation is terminal immediately; without a checkpoint the legacy semantics stand.
            checkpoint_open = post_task_synthesis_is_open(synthesis) or terminal_answer_pending(task_id, result)
            if checkpoint_open and (status in {"completed", "failed"} or status not in FINAL_STATUSES):
                finalizing_tasks.add(task_id)
            elif status in FINAL_STATUSES:
                terminal_status_by_task[task_id] = status
            elif status:
                unfinished_tasks.add(task_id)
                if isinstance(result.get("review_overrides"), dict):
                    running_gate_by_task[task_id] = dict(result["review_overrides"])
            open_phase = "finalizing" if task_id in finalizing_tasks else "unfinished" if task_id in unfinished_tasks or not speaker else None
            # A receipt lookup may need the answer this compact view omitted. The page's own effective
            # read names where those words live (canonical, or the replica that lent them, at the revision
            # its view was read at; ``current_answer``); the row carries no address, and the page reads
            # and hashes those words once.
            rooms.reads = cache.get(_READS)  # never removed once the page's first read set it
            has_ending = task_id in finalizing_tasks or task_id in terminal_status_by_task
            # An open result also states its refusal or successor. Omitting the offer leaves an older action on the card.
            has_truth = has_ending or task_id in unfinished_tasks
            offer = continuation_offer(result, task_id) if has_truth else None
            result = rooms.with_saved_publication(endings, result) if has_ending else result
            current = attach_current_outcomes(endings, result, data_dir, offer=offer, open_phase=open_phase, rooms=rooms)
            if has_truth:
                # An answered open result is its task's current truth too (its rows carry it with outcome_final False; a
                # settled one, the root receipts copying its ending too); an unread one stays unknown, no axis invented.
                terminal_truth_by_task[task_id] = restate_copied_endings(endings, result, same_attempt_ending(
                    result, current, offer, final=has_ending and task_id not in finalizing_tasks, rooms=rooms))
            if has_ending and (receipt := terminal_subagent_execution_evidence(result)):
                terminal_receipt_by_task[task_id] = receipt
            if (saved_name := recorded_task_name(result)).get("suggested_name"):
                suggested_name_by_task[task_id] = saved_name
            live = task_id in finalizing_tasks or (status and status not in FINAL_STATUSES)
            if live and (progress := latest_progress_by_task.get(task_id)) and matches_result_attempt(progress, recorded_attempt(result)):
                # Live/replay share the non-final subtree ceiling (#469);
                # absent attributable rows remain unknown, never zero.
                live_cost_by_task[task_id] = live_root_cost_projection(
                    task_id, result, {}, data_dir,
                )

        # Answer first (agent_task_pipeline): a root's final is saved before its result is. Until the store
        # answers, its own status is a claim the saved nonterminal result refutes: its card holds Finalizing….
        answered_unstored = {m["task_id"] for m in combined if m.get("task_id") in unfinished_tasks and not m.get("is_progress")
                             and m.get("task_terminal_status") and matches_history_attempt(m, recorded_attempt(cache[m["task_id"]]))}
        anchored = anchored_children or set()
        # Keep the root's summary as its truth anchor; a child's card can settle from a later progress row.
        summary_anchors.difference_update(anchored, legacy_child_meta_by_task, child_row_task_ids)
        from ouroboros.merge_receipts import project_history_rows  # one receipt row of the page shows current truth
        project_history_rows(data_dir, combined, lambda task_id: cache.get(task_id, {}).get("merge_receipts"),
                             exact_row)
        for message in combined:
            task_id = str(message.get("task_id") or "")
            if not task_id or message.get("peer_letter_card") or message.get("system_type") in ("subagent_admission_notice", *_NAMING_ROWS):
                continue  # a letter's card carries only its own facts (place_projection), no task replay stamp
            if message.get("system_type") in {"project_started", "project_handoff"} and not message.get("task_name"):
                message["task_name"] = task_presentation_name(  # a legacy row reuses this request's result read;
                    cache.get(task_id), fallback=message.get("project_name") or "Task")  # nameless: its Project
            if cache.get(task_id, {}).get("_history_result_absent"):
                historical = (historical_terminals or {}).get(task_id)
                if historical and matches_history_attempt(message, historical.get("task_attempt")):
                    message["historical_terminal"] = dict(historical)
            truth = answer_ending(message, terminal_truth_by_task.get(task_id, {}))  # the row as saved, not backfilled
            same_attempt = matches_history_attempt(message, recorded_attempt(cache.get(task_id, {})))
            if same_attempt and message.get("system_type") == "task_model_wait":
                if task_id in terminal_status_by_task:
                    message["task_terminal_status"] = terminal_status_by_task[task_id]
                waits = cache.get(task_id, {}).get("model_waits")
                if isinstance(waits, dict):
                    message["model_waits"] = waits
            lent = ()
            if message.get("system_type") != "skill_review" and (meta := legacy_child_meta_by_task.get(task_id)):
                lent = lend_child_meta(message, meta, execution=same_attempt and bool(cache.get(task_id)))
            is_summary = message.get("system_type") == "task_summary"
            early = task_id in finalizing_tasks or task_id in answered_unstored
            # The rows of an answer that came before its settled result carry the typed phase, so replay
            # (progress cards AND the early final answer row) holds the card on "Finalizing…" instead of
            # resolving it as done. Another attempt's summary is not that early answer: it falls through.
            if early and (same_attempt or not is_summary):
                if same_attempt and task_id in answered_unstored:
                    message.pop("task_terminal_status", None)
                message.update(task_phase="finalizing", outcome_final=False)
                if same_attempt:
                    apply_current_ending(message, truth)
            elif (task_id in unread_tasks and not message.get("is_progress")
                  and (message.get("task_terminal_status") or is_summary)):
                # #2801: an unread result confirms no outcome; the row's own status is a claim, never Done, and a
                # known absent result (``_history_result_absent``) keeps its legacy/historical terminal instead.
                message.pop("task_terminal_status", None)
                message["task_phase"] = "unfinished"
            elif early or task_id in unfinished_tasks:
                # A saved open result refutes this row as the card's conclusion (the legacy "plain speech is a
                # final" fallback, another attempt's summary); the row keeps its recorded ending and attests
                # no current execution.
                message["task_phase"] = "unfinished"
                if same_attempt and latest_progress_by_task.get(task_id) is message and task_id in running_gate_by_task:
                    message["review_overrides"] = running_gate_by_task[task_id]  # the card's line on a reload
            is_latest = latest_progress_by_task.get(task_id) is message
            plain_final = task_id not in carriers and plain_finals.get(task_id) is message
            child = str(message.get("delegation_role") or "").lower() == "subagent"
            # #496: an anchored child whose progress rows fell out of the read tail keeps its executor receipt (its harness
            # chip needs no "Load older") on one answer row: its selected summary of this attempt, else its selected plain words.
            answer = task_id in anchored and task_id not in latest_progress_by_task and message is next(
                (row for row in (summaries.get(task_id), plain_finals.get(task_id))
                 if row is not None and matches_history_attempt(row, recorded_attempt(cache.get(task_id, {})))), None)
            if (same_attempt and task_id in terminal_status_by_task
                    and (message.get("is_progress") or is_summary or plain_final or message.get("system_type") == "task_evidence")):
                if plain_final and child and not message.get("task_terminal_status"):  # words saved without an end: they show
                    message["outcome_attempt"] = recorded_attempt(cache[task_id])  # their result's, not an attempt of their own
                message["task_terminal_status"] = terminal_status_by_task[task_id]
                if is_latest or answer:
                    message.update(terminal_receipt_by_task.get(task_id) or {})
            elif same_attempt and (is_latest or answer):
                message.update((live_cost_by_task if is_latest else terminal_receipt_by_task).get(task_id) or {})
            system_type = str(message.get("system_type") or "")
            final_row = not message.get("is_progress") and message.get("task_terminal_status")
            if same_attempt and (system_type in {"task_summary", "task_evidence"} or final_row or (is_latest and task_id not in summary_anchors)):
                apply_current_ending(message, truth)
            elif (same_attempt and system_type == "project_completion_summary"
                    and task_id in terminal_status_by_task and "continuation_offer" in truth):
                # Main's ending row offers what its card does; an answer's row only links the rows of a chain of Continues.
                message["continuation_offer"] = truth["continuation_offer"]
            elif same_attempt and system_type == "subagent_terminal_notice" and "delegated_runs_unreconciled" in truth:
                # Older terminal notices also state the current list, including an explicit [].
                message["delegated_runs_unreconciled"] = truth["delegated_runs_unreconciled"]
            if (same_attempt and (message.get("is_progress") or system_type in {"task_summary", "task_evidence"})
                    and (saved_name := suggested_name_by_task.get(task_id)) is not None):
                apply_current_ending(message, saved_name)
            if child and not message.get("is_progress") and task_id not in terminal_status_by_task:
                _unended_child_row(message, lent, task_id not in anchored and str(message.get("ts") or "") < floor,
                                   deferred_lineage)
    except StoreMigrating:
        raise
    except Exception as exc:
        log.debug("Failed to annotate terminal task status in history: %s", exc)
        if _READS in (result_cache or {}):  # rows sent again for a settled task must not miss their ending
            result_cache[_READS].projection_failed = True


def _make_thread_filter(
    thread_id: int,
    project_chat_ids: set,
    project_source_refs: list | Callable[[], list],
    rooms: Any,
):
    """One per-request room predicate shared by durable stream and evidence readers."""
    from ouroboros.project_dialogue import bound_room_chat, matching_project_origin, room_membership

    belongs = room_membership(thread_id, project_chat_ids, project_source_refs, rooms)

    def _row_matches_thread(entry_chat: int, entry: Optional[dict] = None) -> bool:
        if _question_project_chat(entry):
            return True
        if (thread_id == 1 and isinstance(entry, dict)
                and entry.get("summary_kind") in {"terminal_result_projection", "terminal_root_projection"}
                and entry.get("type") not in {"project_started", "project_handoff", "project_completion_summary"}):
            return False
        return belongs(entry_chat, entry)

    def _question_project_chat(entry):
        if thread_id != 1 or not isinstance(entry, dict) or entry.get("type") not in QUESTION_HISTORY_KINDS:
            return 0
        quiz = entry.get("quiz")
        if not isinstance(quiz, dict):
            return 0
        from ouroboros.presence_owner_contact import private_main_row
        if private_main_row(entry):
            return 0
        chat = bound_room_chat(rooms, entry) or _stored_chat_id(entry.get("chat_id"), 1)
        return chat if chat in project_chat_ids else 0

    _row_matches_thread.chat_id = thread_id
    _row_matches_thread.quotes = history_quotes(rooms, thread_id, project_source_refs)
    _row_matches_thread.question_project_chat = _question_project_chat
    _row_matches_thread.evidence_matches = belongs
    _row_matches_thread.origin_identity = lambda entry: matching_project_origin(
        entry, project_source_refs() if callable(project_source_refs) else project_source_refs)
    return _row_matches_thread


def _collect_chat_rows(
    chat_path: pathlib.Path,
    archive_dir: pathlib.Path,
    n_human: int,
    row_matches_thread,
    chat_annotations: Dict[str, Any],
    *,
    include_gaps: bool = False,
    historical_terminals: Optional[dict] = None,
    selected_entries: Optional[list] = None,
    projection_entries: Optional[list] = None,
    entry_gaps: Optional[set] = None,
    replay_evidence: Optional[list] = None,
    reads: Any = None,
) -> tuple[list, int] | tuple[list, int, set[str]]:
    """Project selected chat entries (or the legacy recent read), with quota/gaps; ``reads``: the
    request's ``TaskReads``, which reads every asking task's questions in one batch."""
    from supervisor.message_ingress import call_engine_fact, delivery_facts

    from ouroboros.owner_stop_receipt import saved_notice_key, saved_notices
    from ouroboros.secret_requests import quiz_history_view
    from ouroboros.task_reads import TaskReads
    reads = reads if reads is not None else TaskReads(chat_path.parent.parent)
    from ouroboros.chat_references import question_key, saved_decisions, shown_reply_fields
    def identity(entry):
        return shown_reply_fields(chat_path.parent.parent, getattr(row_matches_thread, "chat_id", 1), entry,
                                  _history_identity(entry), visibility=getattr(row_matches_thread, "quotes", {}))

    question_keys = set()

    @cache
    def _quiz_source(task_id):
        data = reads.load(chat_path.parent.parent, task_id) or {}
        return {
            "quizzes": data.get("owner_quiz") if isinstance(data.get("owner_quiz"), dict) else {},
            "wait": data.get("owner_wait") if isinstance(data.get("owner_wait"), dict) else {},
        }

    current_quiz, quiz_answer_evidence = quiz_history_view(chat_path.parent.parent, _quiz_source)

    combined: list = []
    chat_quota_rows = 0
    stream_gaps: set[str] = set()
    _chat_counts_toward_quota = chat_quota_predicate(row_matches_thread, _stored_chat_id)
    try:
        _chat_entries = (_recent_entries(chat_path.parent.parent, "chat", n_human, _chat_counts_toward_quota)
                         if selected_entries is None else selected_entries)
        stop_rows = (row for row in _chat_entries if (key := saved_notice_key(row)) and row_matches_thread(key[2], row))
        stop_receipts = saved_notices(chat_path.parent.parent, stop_rows, reads)
        stream_gaps = set(entry_gaps or ())
        reads.prefetch(row.get("task_id") for row in _chat_entries if row.get("type") == "quiz")
        # Window accounting for the response's truncation metadata: how many
        # read rows satisfy the SAME quota predicate the reader stopped on.
        chat_quota_rows = sum(1 for entry in _chat_entries if _chat_counts_toward_quota(entry))
        # Exact navigation can retain one answer outside the page: evidence only, never quota or coverage.
        def quiz_facts(rows):
            return {(str(row.get("task_id") or ""), str(row["quiz"].get("quiz_id") or "")): row
                    for row in rows if row.get("type") in {"quiz_answer", "quiz_closed"} and isinstance(row.get("quiz"), dict)}
        selected_answers = quiz_facts(projection_entries or [])
        answered = {**selected_answers, **quiz_facts(_chat_entries)}  # page and live facts still govern lifecycle
        # A card whose block has gone, its answer on no page read, settles by the decision record saved for it.
        unsettled = {key for row in _chat_entries if (key := question_key(row)) and key not in answered and key[1] not in _quiz_source(key[0])["quizzes"]}
        answered = {**saved_decisions(chat_path.parent.parent, unsettled), **answered}
        def saved(card):  # a saved card (a published question, a decision's snapshot) without the delivery it froze
            return {key: value for key, value in card.items() if key not in ("delivery", "question_delivery")}
        def _replay_row(entry, fields, tail=None):
            replay_evidence.append({"text": "", "role": "system", "is_progress": False, **fields,
                                    "task_id": str(entry.get("task_id") or ""), "ts": str(entry.get("ts") or ""),
                                    **(tail or {}), **identity(entry)})
        def show(entry):
            if entry.get("type") in QUESTION_EVIDENCE_KINDS:  # evidence, never a bubble
                if (replay_evidence is not None and isinstance(entry.get("quiz"), dict)
                        and row_matches_thread(_stored_chat_id(entry.get("chat_id"), 1), entry)
                        and (quiz := quiz_answer_evidence(entry)) is not None):
                    from ouroboros.chat_uploads import public_quiz_block
                    _replay_row(entry, {"system_type": "quiz_closed" if entry["type"] == "quiz_closed" else "quiz_answer",
                                        "quiz": public_quiz_block(quiz)})
                return
            # Keep the typed receipt before the Main conversation filter hides the synthetic row.
            if entry.get("type") == "task_summary" and historical_terminals is not None and (receipt := remember_terminal(historical_terminals, entry)):
                belongs = getattr(row_matches_thread, "evidence_matches", row_matches_thread)
                if replay_evidence is not None and belongs(_stored_chat_id(entry.get("chat_id"), 1), entry):
                    if entry["summary_kind"] == "terminal_result_projection":
                        receipt.update({key: entry[key] for key in CHILD_IDENTITY if key in entry})
                    _replay_row(entry, {"system_type": "task_summary", "summary_kind": entry["summary_kind"]}, receipt)
            # Skip A2A virtual chat_ids so A2A task traffic does not appear in human chat history.
            if is_a2a_chat_id(entry.get("chat_id", 1)):
                return
            entry_chat = _stored_chat_id(entry.get("chat_id"), 1)
            if not row_matches_thread(entry_chat, entry):
                return
            pointer_chat = getattr(row_matches_thread, "question_project_chat", lambda row: 0)(entry)
            if pointer_chat:
                from ouroboros.project_dialogue import project_question_pointer

                tid, qid = str(entry.get("task_id") or ""), str(entry["quiz"].get("quiz_id") or "")
                pointer = project_question_pointer(entry, current_quiz(entry, answered.get((tid, qid))),
                                                   room_project(chat_path.parent.parent, pointer_chat, strict=True), _quiz_source(tid)["wait"])
                if pointer and (tid, qid) not in question_keys:
                    question_keys.add((tid, qid))
                    pointer.update(identity(entry))
                    combined.append(pointer)
                return
            direction = str(entry.get("direction", "")).lower()
            role = "system" if entry.get("role") == "system" else {"in": "user", "out": "assistant", "system": "system"}.get(direction)
            if role is None:
                return
            rec = {
                "text": project_notice_display(entry) or str(entry.get("text", "")),
                "role": role,
                "ts": str(entry.get("ts", "")),
                "is_progress": False,
                "system_type": str(entry.get("system_type") or entry.get("type", "")),
                "markdown": str(entry.get("format", "")).lower() == "markdown",
                "source": str(entry.get("source", "")),
                "sender_label": str(entry.get("sender_label", "")),
                "sender_session_id": str(entry.get("sender_session_id", "")),
                "client_message_id": str(entry.get("client_message_id", "")),
                "task_id": str(entry.get("task_id", "")),
                **identity(entry),
            }
            author = declared_author(entry)
            if role == "user" and not author and entry.get("subagents_mode") == "swarm":
                rec["subagents_mode"] = "swarm"
            if author:  # an agent's note: program data (literal body + author), never the stored receipt fact
                rec["role"] = "user"
                rec["text"] = agent_note_text(entry)
                rec["declared_author"] = author
                rec.update({k: entry[k] for k in ("agent_note_origin", "agent_note_routing") if isinstance(entry.get(k), dict)})
                if entry.get("kind") == "room_echo":
                    rec["kind"] = "room_echo"
                if entry.get("late_report_id"):
                    rec["late_report_id"] = entry["late_report_id"]
            if rec["role"] == "user" and entry.get("ingress_accepted") is True:
                rec["ingress_accepted"] = True
                rec.update(delivery_facts(entry, entry_chat, drive_root=chat_path.parent.parent))
            if isinstance(entry.get("presence_contact"), dict):
                rec["presence_contact"] = dict(entry["presence_contact"])
            if role == "user" and entry.get("attachments"):  # the same views the live echo carried
                rec["attachments"] = attachment_views(entry["attachments"], chat_path.parent.parent)
            if role == "user" and entry.get("text_placeholder") is True:  # host-written text, not the owner's
                rec["text_placeholder"] = True
            rec.update(call_engine_fact(role, rec["system_type"], entry.get("host_fact")))  # a call opening's engine, as its echo said
            if role == "user" and isinstance(entry.get("new_work"), dict):  # as its live echo said: taken as new work
                rec["new_work"] = True
            if rec["system_type"] in {"project_started", "project_handoff", "project_completion_summary"}:
                # Normalize rows that predate the producer's Markdown cleanup without rewriting chat.jsonl.
                rec["text"] = strip_markdown(rec["text"])
                for key in ("terminal_time", "completion_notice", "outcome_axes"):
                    if isinstance(entry.get(key), dict):
                        rec[key] = recorded_notice(entry) if key == "completion_notice" else dict(entry[key])
                for key in ("project_id", "project_name", "task_name", "target_label", "status", "completion_answer",
                            "completion_reason", "delivery_id", "handoff_id", "wake_summary", "project_row_address"):
                    if key in entry:
                        rec[key] = str(entry.get(key) or "")
                if entry.get("named_by_summary") is True:
                    rec["named_by_summary"] = True
            rec.update(frame_project(chat_path.parent.parent, entry), **copied_answer_row(chat_path.parent.parent, entry))
            annotation = None if author else _user_annotation(role, rec["client_message_id"], chat_annotations, entry_chat, rec.get("row_address", ""))
            if origin := getattr(row_matches_thread, "origin_identity", lambda entry: "")(entry):
                rec["origin_id"] = origin
            if annotation is not None:
                rec["chat_annotation"] = annotation
            # Skill-review rows already carry the exact-job reference the
            # producer writes (v6.66.0 a776639f); pass it through so the Chat
            # card can lazily fetch the full rendered review. Rows without a
            # job_id (legacy full-text rows) keep today's behavior.
            if rec["system_type"] == "skill_review":
                rec.update(_skill_review_fields(entry))
            if entry.get("type") == "routing_options":
                # LLM-context grounding row (#198, decision 4=A): the web
                # surface renders the richer picker card from the annotation,
                # so the plain-text list never double-renders here.
                return
            # Delivered media, links and cards: a msg_type with their bubble's fields, never base64 or a card body.
            if delivery := delivery_fields(entry):
                rec.update(delivery)
            elif entry.get("type") == "quiz" and isinstance(entry.get("quiz"), dict):
                from ouroboros.chat_uploads import answer_files, public_quiz_block
                quiz = saved(public_quiz_block(entry["quiz"]))  # as published: whatever delivery it then owed, only its block says now
                quiz.pop("state_verified", None)  # only this read can attest a current block
                _qtid = str(entry.get("task_id") or "")
                if _qtid:
                    _qid = str(quiz.get("quiz_id") or "")
                    _live = current_quiz(entry, answered.get((_qtid, _qid)))
                    if isinstance(_live, dict):
                        from ouroboros.owner_quiz import CLOSURE_FIELDS, SECRET_FIELDS, question_delivery_now
                        quiz.update(question_delivery_now(_live))
                        quiz["state"] = str(_live.get("state") or quiz.get("state") or "open")
                        block = _quiz_source(_qtid)["quizzes"].get(_qid)
                        if isinstance(block, dict) and block.get("state") == quiz["state"]:
                            quiz["state_verified"] = True
                        for key in ("answered_index", "comment", "wait_ended_at", *CLOSURE_FIELDS, "materials", *SECRET_FIELDS):
                            if key in _live:
                                quiz[key] = _live[key]
                        if _files := answer_files(_live.get("attachments")):  # a Reply's files, as its card states them
                            quiz["attachments"] = _files
                        selected = selected_answers.get((_qtid, _qid))
                        answer = selected or answered.get((_qtid, _qid)) or (_live.get("delivery") or {}).get("answer_row") or {}
                        if quiz["state"] == "answered" and answer.get("type") == "quiz_answer":  # DESIGN "Replies"
                            quiz["answer_row_address"] = _history_identity(answer)["row_address"]  # its row, else its copy
                            if selected and isinstance(selected.get("quiz"), dict):
                                sel = public_quiz_block(selected["quiz"])
                                sel_index = sel.get("answered_index")
                                quiz.pop("answered_index", None)
                                if isinstance(sel_index, int) and not isinstance(sel_index, bool):
                                    quiz["answered_index"] = sel_index
                                quiz["comment"] = sel.get("comment", "")
                                if sel.get("attachments"):
                                    quiz["attachments"] = sel["attachments"]
                                else:
                                    quiz.pop("attachments", None)
                        if _live.get("host_facts") and not quiz.get("host_facts"):
                            quiz["host_facts"] = str(_live["host_facts"])  # the ask-time sentence the block holds
                        if "wait_for_answer" not in _live:
                            quiz.pop("wait_for_answer", None)  # the bound closed: the card no longer waits
                    if quiz.get("wait_for_answer") or quiz.get("wait_ended_at"):
                        # The card header reads the same wait facts the Main pointer does: a
                        # wait the owner resumed by ordinary input leaves no frame behind.
                        from ouroboros.project_dialogue import owner_wait_projection

                        quiz.update(owner_wait_projection(_qid, _quiz_source(_qtid)["wait"],
                                                          _live if isinstance(_live, dict) else quiz))
                rec.update(msg_type="quiz", quiz=quiz)
            if "task_terminal_status" in entry:
                rec["task_terminal_status"] = str(entry.get("task_terminal_status") or "")
            if (attempt := recorded_attempt(entry)) is not None:
                rec["task_attempt"] = attempt
            if role == "assistant" and entry.get("terminal_origin"):  # a child's own report, as its ending's notice names it
                rec.update(delivery_id=str(entry.get("delivery_id") or ""), terminal_origin=str(entry["terminal_origin"]))
            _copy_task_summary_metadata(rec, entry)
            # Lineage, the origin label, the host's card placement (card_row / card_row_id), a late-review row's evidence (#1369), a call's spoken
            # provenance (its caption identity), the row it is a later version of and what its model received of each owner file replay verbatim.
            rec.update({field: entry[field] for field in (*SUBAGENT_MESSAGE_FIELDS, "initiator", "continue_requester", "place_origin", "convertible_to_project", "main_message_sent",
                        "card_row", "card_row_id", "card_row_revision", "about_work_task_id", "late_evidence", "narration", "spoken", "version_of", "attachment_access") if field in entry})
            rec.update(notice_view(entry, chat_path.parent.parent, stop_notices=stop_receipts))
            combined.append(rec)
        show_rows(_chat_entries, show, stream_gaps, "chat")
    except (StoreBusy, StoreMigrating):
        raise  # a store that will answer later: the endpoint's own typed 503, never a page that ends at the fault
    except Exception as exc:
        log.warning("Failed to read chat history: %s", exc)
        stream_gaps.add(PROJECTION_FAILED)  # its rows are missing: never a clean window
    return (combined, chat_quota_rows, stream_gaps) if include_gaps else (combined, chat_quota_rows)


def _collect_progress_rows(
    progress_path: pathlib.Path,
    archive_dir: pathlib.Path,
    n_progress: int,
    row_matches_thread,
    *,
    include_gaps: bool = False,
    selected_entries: Optional[list] = None,
    entry_gaps: Optional[set] = None,
) -> tuple[list, int] | tuple[list, int, set[str]]:
    """Project selected progress entries, sharing the recent/archive predicate."""

    _progress_counts_toward_quota = progress_quota_predicate(row_matches_thread, _stored_chat_id)

    combined: list = []
    progress_quota_rows = 0
    stream_gaps: set[str] = set()
    try:
        _progress_entries = (_recent_entries(progress_path.parent.parent, "progress", n_progress,
                                             _progress_counts_toward_quota)
                             if selected_entries is None else selected_entries)
        stream_gaps = set(entry_gaps or ())
        progress_quota_rows = sum(1 for entry in _progress_entries if _progress_counts_toward_quota(entry))
        def show(entry):
            # Skip A2A virtual chat_ids.
            if is_a2a_chat_id(entry.get("chat_id", 1)):
                return
            entry_chat = _stored_chat_id(entry.get("chat_id"), 1)
            if not row_matches_thread(entry_chat, {"is_progress": True, **entry}):
                return
            if entry.get("type") == "task_model_wait":
                from ouroboros.gateway.task_model_wait import history_wait_row
                reference = history_wait_row(entry)
                if reference is not None:
                    reference.update(_history_identity(entry, progress=True))
                    combined.append(reference)
                return
            text = str(entry.get("content", entry.get("text", "")))
            is_review_reference = str(entry.get("type") or "") == "review_reference"
            if not text and not is_review_reference:
                return
            rec = {
                "text": text,
                "role": str(entry.get("role") or "assistant"),
                "system_type": str(entry.get("system_type") or ""),
                "ts": str(entry.get("ts", "")),
                "is_progress": True,
                "markdown": str(entry.get("format", "")).lower() == "markdown",
                "task_id": str(entry.get("task_id", "")),
                **_history_identity(entry, progress=True),
            }
            if is_review_reference:
                rec["system_type"] = "review_reference"
                for field in ("surface", "presentation_owner_task_id", "review_fingerprint", "state_revision"):
                    if field in entry:
                        rec[field] = str(entry.get(field) or "")
            if isinstance(entry.get("lifecycle"), dict):
                rec["lifecycle"] = dict(entry.get("lifecycle") or {})
            if (attempt := recorded_attempt(entry)) is not None:
                rec["task_attempt"] = attempt
            for field in _PROGRESS_META_FIELDS:
                if field in entry:
                    rec[field] = entry[field]
            # This cause belongs to the saved attempt, even without a matching task result.
            if rec["system_type"] == "subagent_terminal_notice" and isinstance(notice := entry.get("completion_notice"), dict):
                incident = notice.get("provider_incident")
                if isinstance(incident, str) and incident.strip():
                    rec["completion_notice"] = {"provider_incident": incident}
            rec.update(notice_view(entry, progress_path.parent.parent))
            # Keep the event's own attempt, including zero. The executor records it as a string.
            if observation := executor_observation_meta(rec.pop("executor_observation", None), task_id=rec["task_id"], task_attempt=attempt):
                rec["executor_observation"] = observation
                if attempt is None and observation["task_attempt"].isdecimal():
                    observed = coerce_int(observation["task_attempt"], -1)
                    if observed >= 0:
                        rec["task_attempt"] = observed
            if activity := delegated_activity_meta(rec.pop("delegated_activity", None), task_id=rec["task_id"]):
                rec["delegated_activity"] = activity
            # ABI-3: the whitelist passes only the honest cost names; a stored
            # legacy row's pair is CONVERTED here (deprecated-wins) instead of
            # being replayed under the retired spelling or silently dropped.
            rec.update(carry_cost_meta(entry))
            combined.append(rec)
        show_rows(_progress_entries, show, stream_gaps, "progress")
    except (StoreBusy, StoreMigrating):
        raise
    except Exception as exc:
        log.warning("Failed to read progress log: %s", exc)
        stream_gaps.add(PROJECTION_FAILED)
    return (combined, progress_quota_rows, stream_gaps) if include_gaps else (combined, progress_quota_rows)


def _fold_task_bound_skill_reviews(combined: list[Dict[str, Any]]) -> list[Dict[str, Any]]:
    """Fold already-read terminal Skill refs by their logical task-bound group.

    This is deliberately a bounded read projection over ``combined``. It never
    replays Skill history and never claims an authoritative total beyond the
    references present in this Chat window.
    """
    groups: Dict[tuple[str, str, str], list[tuple[int, Dict[str, Any]]]] = {}
    for index, row in enumerate(combined):
        if row.get("is_progress") or str(row.get("system_type") or "") != "skill_review":
            continue
        skill = str(row.get("skill") or "")
        group_id = str(row.get("group_id") or "")
        owner = str(row.get("presentation_owner_task_id") or "")
        # Legacy compatibility is intentionally narrow: only the producer's
        # historical root+skill identity is safe to reconstruct. An initiator
        # task id alone is never treated as presentation ownership.
        if not group_id and not owner:
            root_task_id = str(row.get("root_task_id") or "")
            if root_task_id and skill:
                group_id = f"task:{root_task_id}:{skill}"
                owner = root_task_id
        if not group_id or not owner or not skill:
            continue
        groups.setdefault((group_id, owner, skill), []).append((index, row))
    if not groups:
        return combined

    replacements: Dict[int, Dict[str, Any]] = {}
    removed: set[int] = set()
    for (group_id, owner, skill), indexed_rows in groups.items():
        indexed_rows.sort(key=lambda item: (str(item[1].get("ts") or ""), item[0]))
        latest_job_position: Dict[str, int] = {}
        for position, (_index, row) in enumerate(indexed_rows):
            job_id = str(row.get("job_id") or "")
            if job_id:
                latest_job_position[job_id] = position
        surviving_rows = [
            item for position, item in enumerate(indexed_rows)
            if not str(item[1].get("job_id") or "")
            or latest_job_position[str(item[1].get("job_id") or "")] == position
        ]
        attempts: list[Dict[str, Any]] = []
        for position, (_index, row) in enumerate(surviving_rows):
            attempts.append({
                "ts": str(row.get("ts") or ""),
                "task_id": str(row.get("task_id") or ""),
                # Legacy jobless rows have no exact-detail ref. Their compact
                # terminal text is therefore the only useful attempt body.
                "text": str(row.get("text") or ""),
                "superseded": position < len(surviving_rows) - 1,
                **_history_identity(row),
                **_skill_review_fields(row, present_only=True),
                "skill": skill, "group_id": group_id, "presentation_owner_task_id": owner,
            })
        latest_index, latest_source = surviving_rows[-1]
        replacements[latest_index] = {
            **latest_source, "group_id": group_id, "presentation_owner_task_id": owner,
            "review_group": {
                "surface": "skill", "id": group_id, "skill": skill, "presentation_owner_task_id": owner,
                "projected_attempt_count": len(attempts), "count_is_authoritative": False, "attempts": attempts,
            },
        }
        removed.update(index for index, _row in indexed_rows if index != latest_index)
    return [replacements.get(index, row) for index, row in enumerate(combined) if index not in removed]


def _active_lifecycle_row(row_matches_thread, data_dir) -> Optional[Dict[str, Any]]:
    """Synthesize the virtual progress row for an in-flight skill-lifecycle
    operation (or ``None`` when nothing is running)."""
    try:
        from ouroboros.skill_lifecycle_queue import lifecycle_progress_notice, queue_snapshot

        live = LIVE.get()
        active = queue_snapshot().get("active") if live is None else live["skill"]
        if isinstance(active, dict) and active.get("status") == "running":
            from supervisor.message_bus import notification_chat_route

            route = notification_chat_route(active.get("chat_id"), 0)
            chat_id = int(route if route is not None else 0)
            text, meta = lifecycle_progress_notice(active, "running")
            row = {
                "text": text,
                "role": "system", "system_type": "skill_lifecycle",
                "ts": utc_now_iso() if live is None else live["observed_at"],
                "is_progress": True,
                "markdown": False,
                "task_id": str(active.get("chat_task_id") or ""),
                "root_task_id": str(active.get("root_task_id") or ""),
                "group_id": str(active.get("group_id") or ""),
                "presentation_owner_task_id": str(
                    active.get("presentation_owner_task_id") or ""
                ),
                "origin_task_id": str(active.get("origin_task_id") or ""),
                "origin_root_task_id": str(active.get("origin_root_task_id") or ""),
                "chat_id": chat_id,
                "lifecycle_virtual": True,
                **meta,
            }
            if row_matches_thread(chat_id, row):
                row.update(notice_view(row, data_dir))
                return row
    except Exception as exc:
        log.debug("Failed to synthesize active lifecycle history: %s", exc)
    return None


def _reading_order(entries) -> Callable[[dict], str]:
    """The rows' sort key on a page: ``ts``, except for the rows a room holding imports read by its reading
    key (``history_chronology``), which sort by its time, so no projection reorders what that reader ordered
    (an equal key keeps the reader's order: these sorts are stable)."""
    reading = {entry["history_id"]: entry["_chrono_key"][0] for entry in entries or () if "_chrono_key" in entry}
    return lambda m: reading.get(m.get("history_id"), m.get("ts", "")) if reading else m.get("ts", "")


def _apply_window_quotas(
    data_dir: pathlib.Path,
    thread_id: int,
    project_chat_ids: set,
    combined: list,
    n_human: int,
    n_progress: int,
    result_cache: Optional[Dict[str, Dict[str, Any]]] = None,
    order: Optional[Callable[[dict], str]] = None,
    receipts=None,
    quotes=None,
    bindings=None,
    opening: OpeningRead | None = None,
) -> tuple[list, Dict[str, Dict[str, Any]], bool, bool, bool, str, set]:
    """Quota slicing, origin fallback, and the lineage floor/cap (perf2 P3). ``order``: the rows'
    sort key, ``ts`` unless the room reads by its reading key (``_reading_order``).

    Returns ``(messages, result_cache, human_rows_dropped, lineage_truncated,
    review_overlays_truncated, floor, anchored_children)`` for annotation and
    window metadata (the last two feed the chat-final lineage strip in
    ``_annotate_terminal_task_truth``).
    """
    from ouroboros.gateway.task_model_wait import history_wait_overlay

    order = order or (lambda m: m.get("ts", ""))
    combined, model_wait_rows, model_wait_truncated = history_wait_overlay(combined, n_progress)
    # Separate quotas protect conversation from telemetry bursts; recent child
    # lineage survives on top so the client can rebuild its cards. Older lineage
    # survives only under represented/live topology (#496), preventing orphaned
    # Working cards whose own terminal rows have aged out of the window.
    def _is_subagent_lineage(m: dict) -> bool:
        # Only true SUBAGENT lifecycle (delegation_role 'subagent' or any
        # subagent_event) is lineage-critical. delegation_role can also be
        # 'root', which must NOT bypass the progress quota.
        return str(m.get("delegation_role") or "").lower() == "subagent" or bool(m.get("subagent_event"))

    # NOTE: guard 0 explicitly — Python's list[-0:] is list[0:] (the WHOLE list),
    # so a `[-quota:]` slice with quota==0 would leak everything, not nothing.
    def _is_folded_review(m: dict) -> bool:
        return (
            not m.get("is_progress")
            and str(m.get("system_type") or "") == "skill_review"
            and isinstance(m.get("review_group"), dict)
        )

    folded_reviews = [m for m in combined if _is_folded_review(m)]
    # Folded Skill groups are a task-detail hydration overlay, just like Plan
    # references below: neither consumes human/telemetry rows, but distinct
    # owners still fan out to one lazy task-detail read each. Bound owners to
    # the requested progress window while retaining every group/attempt for a
    # selected owner. Load older already expands this one shared window.
    folded_review_owner_latest: Dict[str, str] = {}
    for message in folded_reviews:
        owner = str(message.get("presentation_owner_task_id") or "")
        if not owner:
            continue
        latest = str(message.get("ts") or "")
        if latest >= folded_review_owner_latest.get(owner, ""):
            folded_review_owner_latest[owner] = latest
    folded_review_owners = sorted(
        folded_review_owner_latest,
        key=lambda owner: (folded_review_owner_latest[owner], owner),
    )
    folded_reviews_truncated = len(folded_review_owners) > n_progress
    selected_folded_review_owners = set(
        folded_review_owners[-n_progress:] if n_progress > 0 else []
    )
    folded_reviews = [
        message for message in folded_reviews
        if str(message.get("presentation_owner_task_id") or "")
        in selected_folded_review_owners
    ]
    human = sorted(
        (
            m for m in combined
            if not m.get("is_progress") and not _is_folded_review(m)
        ),
        key=order,
    )
    progress = sorted((m for m in combined if m.get("is_progress")), key=order)
    human_tail = human[-n_human:] if n_human > 0 else []
    # The human slice also drops System rows uncounted by the in/out reader;
    # any drop therefore marks quota truncation, independent of direction.
    human_rows_dropped = len(human) > len(human_tail)
    # A Project origin absent from emitted rows uses binding-retained source_text:
    # post-quota, identity-deduped, capped with disclosed omissions.
    if thread_id in project_chat_ids and n_human > 0:
        try:
            synthesized = _origin_fallback_rows(data_dir, thread_id, human_tail, receipts, quotes, bindings, opening)
            human_tail = sorted(human_tail + synthesized, key=order) if synthesized else human_tail
        except (StoreBusy, StoreMigrating):
            raise
        except Exception:  # the opening request is missing: a gap, never a complete page
            log.debug("Project origin fallback synthesis failed", exc_info=True)
            if _READS in (result_cache or {}):
                result_cache[_READS].projection_failed = True
    # Plan references are durable invalidations on the existing progress rail.
    # They do not consume visible telemetry quota. Task detail remains
    # authority, so keep only the latest ref per owner, then independently cap
    # the overlay to the same requested progress window.
    review_references_by_owner: Dict[tuple[str, str], Dict[str, Any]] = {}
    for message in progress:
        if str(message.get("system_type") or "") != "review_reference":
            continue
        key = (
            str(message.get("surface") or ""),
            str(message.get("presentation_owner_task_id") or message.get("task_id") or ""),
        )
        review_references_by_owner[key] = message
    review_references = sorted(
        review_references_by_owner.values(), key=lambda m: m.get("ts", ""),
    )
    review_references_truncated = len(review_references) > n_progress
    review_overlays_truncated = (
        folded_reviews_truncated or review_references_truncated or model_wait_truncated
    )
    review_references = review_references[-n_progress:] if n_progress > 0 else []
    other = [m for m in progress if not _is_subagent_lineage(m) and str(m.get("system_type") or "") != "review_reference"]
    # A host wait spends no quota, as on the page read; it rides with the rows it sits among (``checkpoint_waits``).
    waits, other = [m for m in other if wait_episode(m)], [m for m in other if not wait_episode(m)]
    other_tail = other[-n_progress:] if n_progress > 0 else []
    # Recency floor = oldest retained telemetry row. Lineage older than it is
    # dropped unless anchored below, so an ABSENT finished swarm cannot
    # re-materialise as stuck "Working" cards.
    floor = str(other_tail[0].get("ts") or "") if other_tail else ""
    waits = [m for m in waits if len(other) <= n_progress or str(m.get("ts") or "") >= floor] if n_progress > 0 else []
    lineage_rows = [m for m in progress if _is_subagent_lineage(m)]
    # Resolve effective child truth BEFORE the floor/cap and share the result
    # cache with annotation: one read per task per request. Effective orphan
    # handling prevents a long-dead raw "running" child pinning itself forever.
    # A quiet live child survives, as does a child of a represented/live parent;
    # an anchored child represents its own children (#496). A delivery's task
    # id (photo/document/quiz) does not represent a closable parent card, so it
    # must not re-anchor a finished swarm into orphaned Working cards.
    result_cache = {} if result_cache is None else result_cache
    anchored_children: set = set()
    child_rows = [
        m for m in (*lineage_rows, *human_tail, *other_tail)
        if _is_subagent_lineage(m) and m.get("task_id")
    ]
    if floor and child_rows:
        def _represents(m: dict) -> str:
            """The task this row proves is present in the window, or ""."""
            owner = str(m.get("presentation_owner_task_id") or "")
            if owner:
                return owner  # a folded review / plan reference names its owner
            task_id = str(m.get("task_id") or "")
            if not task_id or m.get("is_progress"):
                return task_id  # telemetry IS the task's own narration
            # Its own message or summary closes a task; a typed delivery or a
            # host project lifecycle row does not.
            return task_id if str(m.get("system_type") or "") in ("", "task_summary") else ""

        # A child's own report seeds at any age, as every kept row ``_represents`` counts:
        # the lineage it was written with is never stripped (#4549), so its card is closable.
        seed = (*other_tail, *folded_reviews, *review_references, *human_tail)
        represented = {owner for owner in map(_represents, seed) if owner}
        try:
            from ouroboros.task_status import FINAL_STATUSES

            def _alive(task_id: str) -> bool:
                # Shared with the terminal-truth annotation above: a stored
                # "completed" whose post-task synthesis is still OPEN is
                # FINALIZING, not terminal, so its children must not be dropped.
                result = _load_terminal_result(data_dir, task_id, result_cache)
                status = str(result.get("status") or "")
                checkpoint = result.get("root_phase_checkpoint")
                synthesis = (
                    str(checkpoint.get("post_task_synthesis") or "")
                    if isinstance(checkpoint, dict) else ""
                )
                if post_task_synthesis_is_open(synthesis) and status != "cancelled":
                    return True
                return bool(status) and status not in FINAL_STATUSES

            # Fixed point: an anchored child is itself represented for its own
            # children. Seeded only from facts above, so a cycle or a
            # self-parenting row can never bootstrap itself into the window.
            pending = list(child_rows)
            while True:
                grew = False
                for m in pending:
                    task_id = str(m.get("task_id") or "")
                    if task_id in anchored_children:
                        continue
                    # The IMMEDIATE parent only: the progress quota keeps a leaf's old
                    # lifecycle for the card it nests in, and a represented tree ROOT
                    # places no such card. A leaf whose own parent is absent and dead
                    # keeps its words, shown alone (CLIENT_CONTRACT §5), not that lifecycle.
                    # The fixed point carries a live root down one real link at a time.
                    parent = str(m.get("parent_task_id") or "")
                    if (
                        (parent and (parent in represented or parent in anchored_children))
                        or _alive(task_id)
                        or (parent and parent != task_id and _alive(parent))
                    ):
                        anchored_children.add(task_id)
                        grew = True
                if not grew:
                    break
        except StoreMigrating:
            raise
        except Exception as exc:
            log.debug("Failed to resolve pre-floor lineage terminal truth: %s", exc)
    lineage = [
        m for m in lineage_rows
        if not floor
        or str(m.get("ts") or "") >= floor
        or str(m.get("task_id") or "") in anchored_children
    ]
    # The cap stays a suffix slice applied AFTER the floor: an active child with
    # more rows than the cap keeps its newest rows, so its card stays alive.
    lineage_truncated = len(lineage) > _LINEAGE_CAP
    if lineage_truncated:
        lineage = lineage[-_LINEAGE_CAP:]  # keep the most recent lineage events
    progress_tail = lineage + other_tail + waits + review_references
    messages = sorted(
        human_tail + folded_reviews + progress_tail + model_wait_rows,
        key=order,
    )
    return (
        messages, result_cache, human_rows_dropped, lineage_truncated,
        review_overlays_truncated, floor, anchored_children,
    )


def _assemble_history_response(
    data_dir: pathlib.Path,
    thread_id: int,
    n_human: int,
    n_progress: int,
    cursor: Optional[str] = None, around: Optional[str] = None, profile_scope: str = "",
    repair: str = "", *, live: dict | None = None,
) -> bytes:
    """Select from the stores with this request's serving facts (or local observations)."""
    from ouroboros.store_bindings import one_read

    token = LIVE.set(live)
    try:
        with one_read():  # the exact landing and its ordinary page share the same binding revision
            return _render_history_response(data_dir, thread_id, n_human, n_progress, cursor, around, profile_scope, live, repair)
    finally:
        LIVE.reset(token)


def _render_history_response(
    data_dir: pathlib.Path, thread_id: int, n_human: int, n_progress: int,
    cursor: Optional[str], around: Optional[str], profile_scope: str, live: dict | None, repair: str,
) -> bytes:
    """Both selectors read and project in the endpoint's one worker, off the event loop."""
    if around is not None:
        parse_around(around)
    exact = bool(around and around.startswith("row:"))
    if around is not None and cursor:
        raise HistoryCursorError("history_around_invalid", 400)
    notes = notes_stamp(data_dir)  # before the annotations are read: a later change refuses ``after``
    project_chat_ids, project_source_refs, bindings_by_task, rooms, opening, classified = (
        timed("context", _project_history_context, data_dir, thread_id, strict=exact)
    )
    row_target = None
    if exact:
        from ouroboros.chat_references import history_row_anchor
        anchor, row_target = history_row_anchor(data_dir, around, thread_id, project_chat_ids, project_source_refs,
                                                rooms, opening.unresolved)
        anchor["row_address"] = around
        if anchor["state"] != "found":  # a successful page too: it carries the serving scope like the payload
            return json.dumps({"messages": [], "anchor": anchor, "has_more": False, "next_cursor": None,
                               "page_cursor": None, "window": {"complete": False, "truncated_by": []},
                               **({"profile_scope": profile_scope} if profile_scope else {})}).encode()
        from ouroboros.projects_registry import RoomResolver
        # The ordinary display keeps the exact landing's reservations and binding revision.
        rooms = RoomResolver(data_dir, indexed=True, reserved=rooms.index)
    row_matches_thread = _make_thread_filter(thread_id, project_chat_ids, project_source_refs, rooms)
    lens = timed("lens", room_lens, data_dir, thread_id, project_chat_ids, project_source_refs,
                 bindings_by_task, opening=opening)
    chat_path = data_dir / "logs" / "chat.jsonl"
    progress_path = data_dir / "logs" / "progress.jsonl"
    archive_dir = data_dir / "archive"
    view = room_view_fingerprint(thread_id, project_chat_ids, project_source_refs, bindings_by_task)
    page = timed("selection", select_history_page, data_dir, thread_id, view, cursor,
                               {"human": n_human, "progress": n_progress},
                               {"chat": chat_quota_predicate(row_matches_thread, _stored_chat_id),
                                "progress": progress_quota_predicate(row_matches_thread, _stored_chat_id)},
                               {"human": _MAX_N_HUMAN, "progress": _MAX_N_PROGRESS},
                               lens, notes, rooms.warm, around, (row_matches_thread, _stored_chat_id), row_target, repair)
    selections, before, recent = page["selections"], page["before"], page["recent"]
    order = _reading_order(selections["chat"][0])
    n_human, n_progress = page["quotas"]["human"], page["quotas"]["progress"]
    receipts = HistoryPageReceipts(data_dir, selections["chat"][0], project_source_refs if recent and n_human > 0 else ())
    historical_terminals: Dict[str, dict] = {}
    replay_evidence: list = []
    from ouroboros.task_reads import TaskReads

    result_cache: Dict[Any, Any] = {_READS: TaskReads(data_dir, history_live=live)}  # each result read once, in batches
    combined, chat_quota_rows, chat_gaps = timed(
        "rows", _collect_chat_rows, chat_path, archive_dir, n_human, row_matches_thread, receipts.rows,
        include_gaps=True, historical_terminals=historical_terminals,
        selected_entries=selections["chat"][0], entry_gaps=selections["chat"][2],
        projection_entries=page.get("projection_entries"),
        replay_evidence=replay_evidence, reads=result_cache[_READS],
    )
    progress_rows, progress_quota_rows, progress_gaps = timed(
        "rows", _collect_progress_rows, progress_path, archive_dir, n_progress, row_matches_thread,
        include_gaps=True,
        selected_entries=selections["progress"][0], entry_gaps=selections["progress"][2],
    )
    combined.extend(progress_rows)
    candidates = list(combined)
    combined = _fold_task_bound_skill_reviews(combined)
    lifecycle_row = _active_lifecycle_row(row_matches_thread, data_dir) if not (cursor or around) or page["after"] else None
    if lifecycle_row is not None:
        combined.append(lifecycle_row)
    ending_rows = {}
    for row in replay_evidence:
        if row.get("historical_terminal"):
            ending_rows.setdefault(row["task_id"], []).append(row)

    def prefetch(task_ids, *, speakers_only=False):
        prefetch_history_tasks(result_cache[_READS], rooms, result_cache, task_ids, speakers_only=speakers_only)

    prefetch([*ending_rows, *(row.get("task_id") for row in combined)])
    named = thread_id in project_chat_ids or thread_id == WEB_UI_CHAT_ID  # an unclassifiable Main has already refused

    def speaker(task_id):
        result = _load_terminal_result(data_dir, task_id, result_cache)
        if not result:
            return result_cache.get(("legacy_speaker", task_id), {})
        # A missing display document cannot prove absence when the same page read the task's lineage.
        return {} if result.get("_history_result_absent") and task_id == task_id.strip() and rooms.lineage(task_id) else result

    arrival = latest_arrival(combined, page, data_dir, row_matches_thread, _stored_chat_id, chat_gaps,
                             speaker, rooms.warm, prefetch) if named else (
        {} if classified else {"latest_message": None})  # an unclassified room may be a Project
    if recent:  # arrival is named above, before the tail and the annotation
        (messages, result_cache, human_rows_dropped, lineage_truncated, review_overlays_truncated, floor, anchored_children) = _apply_window_quotas(
            data_dir, thread_id, project_chat_ids, combined, n_human, n_progress, result_cache, order, receipts,
            quotes=row_matches_thread.quotes, bindings=rooms.index.select(rooms.bindings, thread_id), opening=opening)
        for source in ("chat", "progress"):
            before[source] = deferred_before(source, selections[source][0], candidates, messages, before[source])
    else:
        # Physical selection already bounded this page. A page-local lineage
        # floor would permanently remove children whose parent is on another
        # page; the keyed replay joins that topology without granting liveness.
        messages = sorted(combined, key=order)
        floor, anchored_children = "", set()
        human_rows_dropped = lineage_truncated = review_overlays_truncated = False

    # Annotate only emitted rows; an absent summary must not strand a card.
    deferred_lineage: set = page.setdefault("stripped", set())  # a child row shown without its lineage
    page["lineage"] = rooms.lineage  # the facts its parents are anchored by below: no held rows for a child or parent
    evidence_anchors = {}
    if recent or page["after"]:  # current work has no history position: its evidence lands at the page end
        from ouroboros.gateway.state import current_work_in_room
        evidence_anchors = dict.fromkeys(current_work_in_room(
            data_dir, bindings_by_task, row_matches_thread.evidence_matches,
            **({"copied": live["activities"]} if live is not None else {})), "")
    # A notice, a pointer or a Stop's receipt only names its task, never a speaker, and a delivery stands alone:
    # neither is a row of that task's card (#496), so neither represents it nor anchors its parent. A legacy child
    # row's parent is in the facts index.
    alone = (*_NAMING_ROWS, *DELIVERY_KINDS)
    represented = {str(row.get("task_id") or "") for row in messages
                   if row.get("system_type") not in alone} | evidence_anchors.keys()
    parents = ["" if row.get("system_type") in alone else str(
        row.get("parent_task_id") or rooms.lineage(row.get("task_id")).get("parent_task_id") or "") for row in messages]
    rooms.warm(set(parents) - represented - {""})  # the parents this pass resolves, read together
    for row, parent in zip(messages, parents):
        if not parent or parent in represented or (floor and str(row.get("ts") or "") < floor
                                                   and row.get("task_id") not in anchored_children):
            continue
        # A child's room does not address its parent: the parent's own room decides (the room rule, else its
        # admitted chat); an in-room parent is anchored at its child's row, so its carrier carries that row's ts.
        parent_chat = rooms(parent) or rooms.lineage(parent).get("chat_id")
        if parent_chat is not None and row_matches_thread.evidence_matches(parent_chat, {"task_id": parent}):
            evidence_anchors.setdefault(parent, str(row.get("ts") or ""))

    def in_room(task_id):  # whether a card of this task belongs in this room
        return row_matches_thread.evidence_matches(rooms(task_id) or thread_id, {"task_id": task_id})

    timed(
        "truth", _annotate_terminal_task_truth, messages, data_dir, result_cache=result_cache,
        floor=floor, anchored_children=anchored_children,
        historical_terminals=historical_terminals, ending_rows=ending_rows,
        deferred_lineage=deferred_lineage,
        evidence_anchors=evidence_anchors,
        evidence_scope=in_room,
        exact_row=(page.get("anchor") or {}).get("history_id", "") if exact else "",  # the exact target, not its room
    )
    for source in ("chat", "progress"):
        before[source] = max([before[source], *(entry["_history_end"] for entry in selections[source][0] or ()
                                               if entry.get("history_id") in deferred_lineage)])

    # Progress without a result (including retired bg-consciousness) gets no terminal stamp;
    # the client's detail read shows “Outcome unavailable”.

    from ouroboros.gateway.place_history import annotate_place_history
    annotate_place_history(messages, selections["chat"][0], data_dir, result_cache[_READS])

    # Keep only the order override needed to merge portions; ts and send/display facts stay their own.
    roles = live["managed_roles"] if live is not None else None
    for message in messages:
        if (reading_at := order(message)) != message.get("ts", ""):
            message["reading_at"] = reading_at
        message.pop("summary_kind", None)  # only replay evidence carries the source kind on the wire
        show_requested_executor_route(message)
        if isinstance(waits := message.get("model_waits"), dict):
            if roles is None:
                roles = managed_model_roles()
            message["model_waits"] = {key: served_wait(row, roles) for key, row in waits.items()}
    messages.extend(replay_evidence_rows(messages, replay_evidence))
    reads = result_cache[_READS]
    quiet, teams = [], None
    if recent:  # read before ``partial`` is known, since a failed read decides it; sent after the tokens, which skip them
        carded = {str(row.get("presentation_owner_task_id") or row.get("task_id") or "") for row in messages
                  if row.get("system_type") not in (*alone, *QUESTION_EVIDENCE_KINDS)} - {""}
        quiet, teams = timed("truth", quiet_helpers, reads, rooms, thread_id,
                             chain(filter(in_room, carded), evidence_anchors), carded, _LINEAGE_CAP)
    stream_gaps = delivered_history_gaps(data_dir, page, {
        "chat": chat_gaps | selections["chat"][2], "progress": progress_gaps | selections["progress"][2]})
    if thread_id in rooms.reply_gaps:  # a prior index can predate the missing target evidence
        stream_gaps["chat"].add(REPLY_TARGET_UNREADABLE)
        page.update(arrival_incomplete=True, quiet_below=False)
    if page.get("arrival_incomplete"):
        arrival = {"latest_message": None}
    uncertain = not rooms.complete or page.get("speaker_unavailable")
    partial = (rooms.index.direct_only or uncertain or page.get("arrival_incomplete") or reads.failed or reads.projection_failed
               or PROJECTION_FAILED in (chat_gaps | progress_gaps))
    tokens = history_page_tokens(page, messages, reads, partial)
    if uncertain:  # even the cursor's held rows can need lineage
        reads.projection_failed = partial = True
        arrival = {"latest_message": None}
        tokens.update(has_more=False, next_cursor=None)
        tokens.pop("continues_page", None)
    messages.extend(quiet)
    if rooms.index.direct_only:  # direct-address reads can miss rows a Project would inherit
        for gaps in stream_gaps.values():
            gaps.add("room_unclassified")
    unread = reads.failed and any(result_cache.get(tid) == {} and ("legacy_speaker", tid) not in result_cache
                                  for tid in (row.get("task_id") for row in messages))
    if reads.projection_failed or unread:  # a terminal projection cut short or a shown task unread: rows without truth
        for gaps in stream_gaps.values():
            gaps.add(PROJECTION_FAILED)
    if partial:  # a read that failed part-way is read whole again, never continued: no settlement is answered either
        tokens.pop("after_cursor", None)
    window = window_metadata(
            (
                (chat_quota_rows, n_human, selections["chat"][1] == 0),
                (progress_quota_rows, n_progress, selections["progress"][1] == 0),
            ),
            human_rows_dropped or review_overlays_truncated, lineage_truncated,
            stream_gaps, page["importing"],
        ) if recent else {"complete": False, "truncated_by": ["page", *(
            f"{source}_{gap}" for source in ("chat", "progress")
            for gap in (*sorted(stream_gaps[source]), *([IMPORTING] if source in page["importing"] else []))
        )]}
    if tokens["has_more"]:
        window["complete"] = False
        window["truncated_by"] = window["truncated_by"] or ["quota"]
    payload = {
        "messages": [short_gist(message) for message in messages],
        "window": {**window, **arrival, **({"teams": teams} if teams is not None else {})},
        "coverage": history_page_coverage(page, stream_gaps),
        **tokens, **({"profile_scope": profile_scope} if profile_scope else {}),  # the generation's frozen scope (#3294)
    }
    if thread_id == WEB_UI_CHAT_ID and not (cursor or around) and recovery_notice(data_dir):
        payload["project_registry"] = "restored"
    # Encode the whole structured page off the loop, keeping local filename bytes as JSON escapes.
    return json_dumps_utf8(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")


def make_chat_history_endpoint(data_dir):
    return make_history_endpoint(data_dir, lambda *args, **kwargs: _assemble_history_response(*args, **kwargs),
                                 (_DEFAULT_N_HUMAN, _MAX_N_HUMAN), (_DEFAULT_N_PROGRESS, _MAX_N_PROGRESS))

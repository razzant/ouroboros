"""Task completion facts frozen in the Main mirror and projected from recorded room history."""
from __future__ import annotations

import hashlib
import logging

from ouroboros.chat_references import origin_reply
from ouroboros.cost_projection import carry_cost_meta
from ouroboros.outcome_ending import recorded_phase
from ouroboros.outcomes import _merge_objective_warning, normalize_outcome_axes
from ouroboros.task_finalization import schedule_report_run

log = logging.getLogger(__name__)


def completion_facts(root, task_id: str, task: dict, result: dict, event: dict) -> dict:
    """Freeze these facts with the owed delivery, before live or history projection; ``place_origin`` too, the one its
    Main portal has once the census lists the work no more (``subagent_messages.place_origin``, by value)."""
    from ouroboros.subagent_messages import place_origin

    axes = {key: value for source in (event, result)
            for key, value in (source.get("outcome_axes") or {}).items() if isinstance(value, dict)}
    facts = {"outcome_axes": normalize_outcome_axes({**event, **result, "outcome_axes": axes})}
    metadata = {**task, **result}.get("metadata")
    if isinstance(metadata, dict) and (origin := place_origin(metadata)):
        facts["place_origin"] = origin
    reply = origin_reply(root, task_id, {**task, **result}, chat_id=1, binding_fallback=True)
    if reply:
        facts["reply_to"] = reply
    if isinstance(result.get("wake_summary"), str) and result["wake_summary"].strip():
        facts["wake_summary"] = result["wake_summary"]  # the root's own closing sentence, for its Main portal (DESIGN)
        if _sentence_gave_name(task, result, metadata):  # frozen: the only proof its portal's name has that origin
            facts["named_by_summary"] = True
    # Main is published once the answer is no longer owed (``terminal_projection._publication_inputs``), so its row
    # is saved by now; unknown now, the copy's read derives it from the whole answer it keeps (``copied_answer_row``).
    facts.update(answer_row(root, {**result, "task_id": task_id}))
    return facts


def _sentence_gave_name(task: dict, result: dict, metadata) -> bool:
    """The name this mirror presents is, whole and raw, the one ``task_finalization`` cut from the sentence: an untitled
    run its sentence names. It is the first name ``task_presentation_snapshot`` finds; presented forms are never compared."""
    from ouroboros.project_naming import summary_names_run
    from ouroboros.text_sentences import first_sentence

    names = [str(row["suggested_name"]) for row in (task, result) if str(row.get("suggested_name") or "").strip()]
    titled = any(str(row.get("title") or "").strip() for row in (task, result))
    return (bool(names) and not titled and names[0] == first_sentence(result["wake_summary"])
            and summary_names_run(metadata, {**task, **result}.get("task_contract")))


def answer_row(root, row: dict, *, answer: str = "") -> dict:
    """``{project_row_address}``: the saved row that delivered the answer of ``row``'s task, where its Main copy's
    door lands (DESIGN "Project completion mirror"; ``delivered_answer_address``), else ``{}``."""
    try:
        address = delivered_answer_address(root, row, answer=answer)
    except Exception:
        log.debug("Answer row of %s unknown", row.get("task_id"), exc_info=True)
        return {}
    return {"project_row_address": address} if address else {}


def copied_answer_row(root, entry: dict) -> dict:
    """A Main completion copy that did not name its answer's row: the row of the answer whose whole text it kept
    (``completion_answer``), derived when it is read, or delivered late (``events_chat_delivery``, a copy queued before
    or unknown when published). ``{}`` for every other row."""
    answer, tid = entry.get("completion_answer"), str(entry.get("task_id") or "")
    if (entry.get("system_type") or entry.get("type")) != "project_completion_summary" or entry.get("project_row_address"):
        return {}
    return answer_row(root, {"task_id": tid}, answer=answer) if tid and isinstance(answer, str) and answer else {}


def delivered_answer_address(root, row: dict, *, answer: str = "") -> str:
    """The saved address of the one chat row that delivered an authored answer of ``row``'s task, else ``""``: the row
    whose ``delivery_id`` is the answer's own id. The answer is the task's current one (``current_answer``) if the
    model wrote it, an adopted recovery too, whatever the status (a Stop receipt or host text is none), or ``answer``,
    the trimmed text a Main copy kept (``projects_registry.mirrored_answer``), by its bytes' id as the task's one final.
    Two saved rows leave it unknown; one, or none, while the store still imports raises."""
    from ouroboros import dialogue_store as ds
    from ouroboros.chat_chain import format_address, row_address
    from supervisor.terminal_delivery import delivery_id_for

    tid = str(row.get("task_id") or "")
    answer_id = tid and (answer or row.get("terminal_origin") == "model_final") and (
        delivery_id_for(tid, answer) if answer else current_answer(root, row, recorded_attempt(row))[0])
    if not answer_id or answer_id.startswith(("cancel:", "cascade:")):
        return ""
    key = f"final:{tid}:" if answer else answer_id  # a kept copy's: the task's finals, of which it must be the one
    with ds.transaction(root, write=False) as conn:
        # An answer's own rows only: its custody notice and retained work extend its id (``bundled_rows``).
        found = conn.execute("SELECT seq, json_extract(body, '$.delivery_id') FROM dialogue INDEXED BY dialogue_task WHERE "
                             "stream='chat' AND task_id=? AND substr(json_extract(body, '$.delivery_id'), 1, ?)=? "
                             "AND instr(substr(json_extract(body, '$.delivery_id'), ?), ':')=0 LIMIT 2",
                             (tid, len(key), key, len(key) + 1)).fetchall()
        # Judged in this same snapshot (``dialogue_store.owner_exchange``): another final, or this id's second
        # delivery, may wait in a pending segment. Two rows saved already are two whatever still imports.
        missing = "" if len(found) > 1 else ds._unimported(conn, root, "chat", 0, ds._bound(None))
    ds._raise_unimported(missing)
    seq = found[0][0] if len(found) == 1 and found[0][1] == answer_id else None
    return "" if seq is None else format_address(row_address(ds.rows_at(root, "chat", [seq])[seq].row))


def recorded_attempt(row):
    from ouroboros.terminal_time import execution_owner_attempt

    terminal = row.get("terminal_time")
    witness = terminal.get("attempt") if isinstance(terminal, dict) else None
    nested = row.get("task_outcome")
    if nested is None and row.get("type") == "task_summary" and not (row.get("status") or row.get("task_terminal_status")):
        nested = row.get("current_outcome")  # a saved summary whose only ending was nested
    for source in (row, witness, nested):
        if isinstance(source, dict):
            if source.get("task_id", row.get("task_id")) != row.get("task_id"):
                continue
            for key in ("task_attempt", "_attempt"):
                if type(source.get(key)) is int and source[key] >= 0:
                    return source[key]
    return execution_owner_attempt(row.get("task_id"), row.get("execution_owner"))


def matches_result_attempt(row, attempt):
    recorded = recorded_attempt(row)
    if row.get("summary_kind") == "host_task_facts":
        # A retained counter row is physical evidence, not an unbound current card.
        # The legacy path is still valid when neither side names an attempt.
        return recorded == attempt
    if row.get("executor_observation") or (recorded is not None and attempt is not None):
        return recorded is not None and recorded == attempt
    return True  # a legacy unnumbered carrier can still display the task's result


def _child_words(row) -> bool:
    """A child's own answer row, its end saved with it or not: no progress line, no host's notice."""
    return (row.get("role") == "assistant" and str(row.get("delegation_role") or "").lower() == "subagent"
            and not row.get("is_progress") and not row.get("system_type"))


def _child_report(row) -> bool:
    """A child's own final as it was saved with its end: its words, status and ordinal, or no ordinal, publish one
    attempt; its lineage says only who wrote it (CLIENT_CONTRACT §5, #4549). Words saved without an end are not one."""
    return _child_words(row) and bool(row.get("task_terminal_status"))


def matches_history_attempt(row, attempt):
    """Only the same attempt, or a wholly unnumbered legacy pair, shares a publication's facts: a summary's, or a child's
    saved report (``_child_report``); any other row keeps the result's legacy reading (``matches_result_attempt``)."""
    recorded = recorded_attempt(row)
    if (row.get("system_type") == "task_summary" or _child_report(row)) and (attempt is not None or recorded is not None):
        return recorded == attempt
    return matches_result_attempt(row, attempt)


def publication_for_attempt(row):
    """Read the Project marker for this attempt, including older markers with the ordinal in their witness."""
    from ouroboros.terminal_time import same_attempt_witness, task_attempt_witness

    marker = row.get("canonical_terminal_projection")
    if not isinstance(marker, dict) or not same_attempt_witness(task_attempt_witness(row), marker.get("attempt")):
        return {}
    if "answer_sent_to" in marker:
        ordinal = marker["task_attempt"] if "task_attempt" in marker else recorded_attempt(marker["attempt"])
        if ordinal != recorded_attempt(row) or (ordinal is not None and type(ordinal) is not int):
            return {}
        if ordinal is None and marker["answer_sent_to"]:
            return {**marker, "answer_sent_to": {}}
    return marker


def projected_delivery(row):
    """The current attempt's stored sending survives registry eviction, including a send confirmed before publication."""
    marker = publication_for_attempt(row)
    sent = marker.get("answer_sent_to")
    return {"state": "delivered", **sent} if isinstance(sent, dict) and sent else marker.get("terminal_delivery")


def _page_delivery(carriers, result):
    """The latest saved disposition belonging to this attempt, including a receipt on a different page row."""
    attempt, latest = recorded_attempt(result), None
    for row in carriers:
        for fact in (row, row.get("task_outcome"), row.get("current_outcome")):
            if not isinstance(fact, dict) or not isinstance(fact.get("terminal_delivery"), dict):
                continue
            source_attempt = recorded_attempt(fact)
            if source_attempt is None:
                source_attempt = recorded_attempt(row)
            when = str(fact.get("revision") or row.get("ts") or "")
            if source_attempt == attempt and (latest is None or when >= latest[0]):
                latest = (when, {**fact["terminal_delivery"], "revision": fact.get("revision")})
    return latest[1] if latest else None


def _separate_current_outcome(current, result, carriers):
    """Current presentation, without inheriting fields from the historical carrier."""
    from ouroboros.gateway.completion_gist import completion_line
    from ouroboros.project_naming import summary_name_word
    from ouroboros.task_finalization import terminal_host_notice_text

    labels = recorded_ending_labels(result)
    if labels.get("wake_summary"):
        labels = completion_line({**labels, **summary_name_word(result)})  # the word from the whole result
    view = {**labels, **current}
    rounds = ((result.get("loop_outcome") or {}).get("usage") or {}).get("total_rounds")
    if type(rounds) is int and rounds >= 0:
        view["rounds"] = rounds
    solve = result.get("model_execution")
    if isinstance(solve, dict):
        view["model_execution"] = dict(solve)
    if ("wake_silent" in result or result.get("owner_message_sent") or terminal_host_notice_text(result)
            or not isinstance(solve, dict) or solve.get("source") != "usable_solve_response" or not solve.get("llm_call_id")):
        return view
    # The same usable solve can corroborate a legacy publication's quiet flag, not its attempt or other facts.
    flags = {old["quiet_effective"] for row in carriers if (old := row.get("historical_terminal"))
             and recorded_attempt(old) is None and type(old.get("quiet_effective")) is bool
             and (old.get("status"), old.get("phase")) == (current.get("status"), current.get("outcome_phase"))
             and isinstance(source := old.get("model_execution"), dict)
             and (source.get("source"), source.get("llm_call_id")) == (solve["source"], solve["llm_call_id"])}
    if flags == {True}:
        view["quiet_effective"] = True
    return view


def _card_role_facts(result: dict, rooms, drive_root) -> dict:
    """Read-time ``initiator`` and ``card_role_meta`` for ``result``, fail-closed per task."""
    from ouroboros.project_placement import card_role_meta, is_main_room_record
    from ouroboros.subagent_messages import initiator_meta

    init = initiator_meta(result)
    tid = str(result.get("task_id") or "")
    role_root = drive_root if drive_root is not None else getattr(rooms, "root", None)
    cache = getattr(rooms, "role_cache", None) if rooms is not None else None
    cache_key = (
        tid, bool(result.get("project_id")), result.get("chat_id"),
        result.get("title"), result.get("suggested_name"), result.get("model_coined_name"),
        result.get("main_message_sent") is True,
        bool(result.get("owner_contacts")), bool(result.get("owner_quiz")),
    ) if (isinstance(cache, dict) and tid) else None
    if cache_key is not None and cache_key in cache:
        return dict(cache[cache_key])
    try:
        checked_strict = False
        bound = bool(result.get("project_id"))
        if not bound and rooms is not None and tid:
            if hasattr(rooms, "binding_chat") and getattr(rooms, "strict", True):
                checked_strict = True
                for candidate in (tid, result.get("parent_task_id"), result.get("root_task_id"), result.get("original_task_id")):
                    key = str(candidate or "").strip()
                    if key and rooms.binding_chat(key):
                        bound = True
                        break
            elif callable(rooms) and rooms(tid):
                bound = True
        chat = result.get("chat_id")
        if bound:
            main_room = False
        elif isinstance(chat, int) and not isinstance(chat, bool):
            if chat == 1:
                main_room = True
            else:
                reserved_chats = getattr(rooms, "reserved_chats", None) if rooms is not None else None
                if reserved_chats is None:
                    reserved_map = getattr(rooms, "reserved", None) if rooms is not None else None
                    if reserved_map is None and role_root is not None:
                        from ouroboros.project_admission import reserved_rooms

                        reserved_map = {str(p["id"]): p for p in reserved_rooms(role_root)}
                    reserved_chats = frozenset(
                        int(p["chat_id"]) for p in (reserved_map or {}).values() if p.get("chat_id") is not None
                    )
                main_room = is_main_room_record(result, drive_root=role_root, project_chat_ids=reserved_chats)
        else:
            main_room = None
        facts = {
            **init,
            **card_role_meta(
                result, bound=bound, main_room=main_room, drive_root=role_root,
                check_binding=not checked_strict,
            ),
        }
    except Exception:
        facts = {**init, "convertible_to_project": False}
    if cache_key is not None:
        cache[cache_key] = dict(facts)
    return facts


def _says_retry(fact) -> bool:
    execution = fact.get("model_execution") if isinstance(fact, dict) else None
    return isinstance(execution, dict) and execution.get("standard_retry") is True


def attach_current_outcomes(carriers, result, drive_root, *, offer, open_phase=None, rooms=None):
    """Join one task's page carriers to its current result. Each receipt keeps its own attempt and delivery; ``rooms``:
    the page's one strict resolver, which its stated sending (``with_stated_finish``) reads."""
    from ouroboros.late_review_marks import current_card_outcome, late_current_outcome
    from ouroboros.task_status import FINAL_STATUSES

    if open_phase:
        for carrier in carriers:
            if carrier.get("historical_terminal"):
                carrier.update(task_phase=open_phase, outcome_final=False)
        return {}
    if not carriers or result.get("status") not in FINAL_STATUSES:
        return {}
    attempt = recorded_attempt(result)
    delivery = result.get("terminal_delivery") or _page_delivery(carriers, result) or projected_delivery(result)
    if delivery:
        result = {**result, "terminal_delivery": delivery}
    current = late_current_outcome(drive_root, result, rooms=rooms)
    late = current is not None
    recovery = result.get("finalization_recovery")
    delivery_revised = isinstance(recovery, dict) and recovery.get("delivery_bound") is True
    if not late and (delivery_revised or isinstance(delivery, dict)):
        current = current_card_outcome(drive_root, result, rooms=rooms)
    name = str(result.get("suggested_name") or "").strip()
    title = str(result.get("title") or "").strip()
    vouched = title or (name and result.get("model_coined_name") == result.get("suggested_name"))
    backfill = _card_role_facts(result, rooms, drive_root)
    separate = None
    retried = attempt is not None and _says_retry(result)
    for carrier in carriers:
        recorded = carrier.get("historical_terminal") or carrier
        nested = carrier.get("current_outcome") or carrier.get("task_outcome")
        nested_attempt = recorded_attempt(nested) if isinstance(nested, dict) else None
        status = nested
        if isinstance(nested, dict):
            status = nested.get("task_terminal_status") or nested.get("status")
        if not status:
            status = recorded.get("status") if carrier.get("system_type") == "task_summary" else None
        publication_attempt = recorded_attempt(carrier)
        same_carrier_attempt = matches_history_attempt(carrier, attempt)
        if attempt is None or publication_attempt in (None, attempt):
            for key, value in backfill.items():
                if key == "convertible_to_project":
                    if not carrier.get("msg_type"):
                        carrier[key] = value
                elif key == "main_message_sent":
                    if same_carrier_attempt and not carrier.get("msg_type") and key not in carrier:
                        carrier[key] = value
                elif key not in carrier:
                    carrier[key] = value
            if isinstance(carrier.get("historical_terminal"), dict) and same_carrier_attempt and matches_history_attempt(
                {**carrier["historical_terminal"], "system_type": "task_summary"}, attempt
            ):
                for key, value in backfill.items():
                    if key == "convertible_to_project":
                        carrier["historical_terminal"][key] = value
                    elif key not in carrier["historical_terminal"]:
                        carrier["historical_terminal"][key] = value
        if (vouched and attempt is not None and attempt == publication_attempt
                and carrier.get("historical_terminal") and attempt == recorded_attempt(recorded)):
            # Only the display overlay changes. The frozen publication inside it still owns the original name and clock.
            carrier.update(suggested_name=name, title=title, named_by_summary=False)
        different = (attempt is not None or publication_attempt is not None or nested_attempt is not None) and (
            not matches_history_attempt(carrier, attempt) or nested_attempt not in (None, attempt)
        )
        revised = (nested and (delivery or result.get("reason_code") or result.get("outcome_axes"))
                   or current is not None and carrier.get("terminal_delivery")
                   and carrier["terminal_delivery"] != current.get("terminal_delivery"))
        # This very attempt's Standard retry its store took after the row was saved (``mark_standard_retry``): the row
        # takes that attempt's current outcome, as the ``task_outcome_updated`` a closed page missed would have brought.
        unsaid = retried and publication_attempt == attempt and not any(
            map(_says_retry, (carrier, carrier.get("historical_terminal"), nested)))
        if not (late or different or delivery_revised or revised or unsaid or (status and status != result["status"])):
            continue
        if current is None:
            current = current_card_outcome(drive_root, result, rooms=rooms)
        if (isinstance(carrier.get("current_outcome"), dict) and "task_outcome" not in carrier
                and (different or nested.get("terminal_delivery"))
                and (nested_attempt is None or publication_attempt in (None, nested_attempt))):
            carrier["task_outcome"] = nested
        if different and separate is None:
            separate = {**_separate_current_outcome(current, result, carriers), "continuation_offer": offer}
        carrier["current_outcome"] = dict(separate if different else current)
    return current or {}


# The row facts a root card states beside its author's finish without sign-off (``terminal_projection._project_row``): the
# sender's receipt of the stored answer in its room (``sent_room``), else that sending unconfirmed; the review says neither.
ANSWER_SENT, ANSWER_DELIVERY_UNCONFIRMED = "answer_sent", "answer_delivery_unconfirmed"
# They follow the card's decision sentence (``project_dialogue._completion_verdict``; twin: FINISH_DELIVERY).
FINISH_DELIVERY = (ANSWER_SENT, ANSWER_DELIVERY_UNCONFIRMED)


def finish_cause(cause: str, over) -> str:
    """An author's finish without sign-off named by what it went over (``review.author_finish_over``): the received FAIL
    of this very answer, an earlier version's verdict beside a revised answer (only a PASS or FAIL judged it; a wave
    proven to send nothing, ``unsent`` beside its NOT_DISPATCHED, is said apart from one that formed no verdict, which a
    NOT_DISPATCHED alone stays), or no verdict yet, whatever seats had answered; an older record keeps its stored reason,
    which never names a verdict. Twin: ``finishCause``."""
    kind = over.get("kind") if cause == "author_finish" and isinstance(over, dict) else None
    if kind == "earlier_version":
        verdict = over.get("verdict")
        return ("author_finish_revised" if verdict in ("PASS", "FAIL") else "author_finish_revised_unsent"
                if verdict == "NOT_DISPATCHED" and over.get("unsent") is True else "author_finish_revised_unjudged")
    return ("author_finish_over_fail" if kind == "same_answer" and over.get("verdict") == "FAIL"
            else "author_finish_pending" if kind == "before_verdict" else cause)


def finished_unsigned(row) -> bool:
    """Its author's own finish stands beside no reviewer's approval (``outcomes._review_axis``)."""
    axes = row.get("outcome_axes")
    review = axes.get("review") if isinstance(axes, dict) else None
    return isinstance(review, dict) and review.get("author_finish") in ("author_finish", "author_finish_pending")


def current_answer(root, row, attempt, *, rooms=None):
    """The adopted or Stop receipt, or the ordinary outbox key and the exact bytes it names: the answer identity
    a card's delivery (``terminal_projection.current_answer_delivery``) and its stated sending (``sent_room``) read.

    A history view keeps no words, and no address a row carries is read: only the page's own effective read
    (``rooms``, a ``PageRooms`` whose ``reads`` took the views) names the stored words of this attempt
    (``TaskReads.answer_pin``: the canonical view's or the lending replica's, at its own revision), read and hashed
    once for all its cards. A moved row, an unread revision, another attempt's view, an unreadable store or a reading
    outside a page names no answer."""
    from supervisor.terminal_delivery import delivery_id_for

    recovery = row.get("finalization_recovery")
    if row.get("reason_code") == "finalization_incomplete" and isinstance(recovery, dict):
        if recovery.get("attempt") is None or attempt is None or recovery["attempt"] == attempt:
            return recovery.get("delivery_id"), None
        return None, None
    cancel = row.get("cancel_receipt")
    origin = row.get("cancel_origin")
    if isinstance(cancel, dict) and cancel.get("settled_status") == row.get("status") and isinstance(origin, dict):
        episode = origin.get("request_id")
        if episode and cancel.get("delivery_id") in {f"{kind}:{row['task_id']}:{episode}" for kind in ("cancel", "cascade")}:
            return cancel["delivery_id"], None
    if row.get("wake_silent") is True:
        return None, None  # the internal answer and a host notice sent in its place are different subjects
    if row.get("status") != "completed" and row.get("terminal_origin") != "model_final":
        return None, None  # a supervisor's framed Stop/reap receipt can hash different bytes from the stored result
    text = row.get("result")
    if text is not None or not row.get("_result_text_present"):
        return (delivery_id_for(row["task_id"], text), text) if isinstance(text, str) and text else (None, None)
    page = rooms if isinstance(rooms, PageRooms) else None  # a bare ``RoomResolver`` keeps its own room memo
    pin = page.reads.answer_pin(row["task_id"], attempt) if page is not None and page.reads is not None else None
    if pin is None:
        return None, None
    key = (str(row["task_id"]), *map(str, pin))
    if key not in page.answer_ids:
        text = page.reads.answer_words_at(pin)
        page.answer_ids[key] = (delivery_id_for(row["task_id"], text), text) if isinstance(text, str) and text else (
            None, None)
    return page.answer_ids[key]


class PageRooms:
    """A history page's one strict room rule for the sendings its cards state (``answer_room``'s ``rooms``): a
    ``RoomResolver`` built at the first room a card asks, lent one strict snapshot of every reserved Project as Main
    decisions lend theirs, so distinct Project-bound tasks never read the registry once each; a page whose cards ask
    nothing reads neither. A failed snapshot builds nothing, and the next question reads again. ``reads`` (the page's
    ``TaskReads``) and ``answer_ids`` share each pinned answer's words and id among its cards (``current_answer``)."""

    __slots__ = ("root", "_resolve", "_reserved_chats", "reads", "answer_ids", "role_cache")

    def __init__(self, root) -> None:
        self.root, self._resolve, self._reserved_chats, self.reads, self.answer_ids, self.role_cache = (
            root, None, None, None, {}, {}
        )

    def _ensure_resolver(self):
        from ouroboros.project_admission import reserved_rooms
        from ouroboros.projects_registry import RoomResolver

        if self._resolve is None:
            reserved = {str(row["id"]): row for row in reserved_rooms(self.root)}
            self._resolve = RoomResolver(self.root, strict=True, reserved=reserved)
            self._reserved_chats = frozenset(
                int(p["chat_id"]) for p in reserved.values() if p.get("chat_id") is not None
            )
        return self._resolve

    @property
    def reserved(self):
        return self._ensure_resolver().reserved

    @property
    def reserved_chats(self):
        self._ensure_resolver()
        return self._reserved_chats

    def with_saved_publication(self, endings, result: dict) -> dict:
        """``result`` for a history read that lands between a publication's two saves (``terminal_projection._append_project``:
        the chat row, then the marker). The saved root row only shows that this attempt's card is published; its sending is
        proven again from the sender's receipt (``sent_room``: this attempt, the answer stored now, the room it has now),
        never copied from that row. A view for this page alone: nothing is written, and a saved marker is never replaced."""
        from ouroboros.terminal_time import same_attempt_witness, task_attempt_witness
        from supervisor.terminal_delivery import terminal_answer_receipts

        ready, attempt = result.get("canonical_terminal_projection_ready"), recorded_attempt(result)
        if (not finished_unsigned(result) or publication_for_attempt(result) or not isinstance(ready, dict)
                or not same_attempt_witness(task_attempt_witness(result), ready.get("attempt"))
                or not any(row.get("historical_terminal") and row.get("summary_kind") == "terminal_root_projection"
                           and matches_history_attempt(row, attempt) for row in endings)):
            return result
        sent = sent_room(self.root, result, terminal_answer_receipts(self.root, result["task_id"]), rooms=self)
        return result if sent is None else {**result, "canonical_terminal_projection": {
            "attempt": ready["attempt"], "task_attempt": attempt, "answer_sent_to": sent}}

    def binding_chat(self, task_id: str) -> int:
        return self._ensure_resolver().binding_chat(task_id)

    def __call__(self, task_id, parent_task_id="", root_task_id="") -> int:
        return self._ensure_resolver()(task_id, parent_task_id, root_task_id)


def answer_room(root, row, *, strict: bool = False, rooms=None) -> int | None:
    """The room a root's own final goes to by the room rule as it reads now (``RoomResolver``, strict; no Project: the
    task's own chat), 0 while unreadable (``strict``: ``OSError``, a reading to retry, never a different room).
    ``None``: its local sender owes none (a silent finish; a Presence root outside a Project, whose conversation has
    its own sender and destination, never this one's). ``rooms``: a page's one strict resolver (``PageRooms``), read
    once for all its rows."""
    from ouroboros.dialogue_provenance import is_presence_task
    from ouroboros.projects_registry import RoomResolver
    from ouroboros.store_hot_facts import admitted_chat

    if row.get("wake_silent") is True:
        return None
    try:
        resolve = rooms if rooms is not None else RoomResolver(root, strict=True)
        project = resolve(row.get("task_id"), row.get("parent_task_id"), row.get("root_task_id"))
        return int(project or 0) or (None if is_presence_task(row) else int(admitted_chat(row.get("chat_id")) or 0))
    except Exception as exc:
        if strict:
            raise OSError("the room rule is unreadable now") from exc
        log.debug("No room to confirm an answer in for %s", row.get("task_id"), exc_info=True)
        return 0


def sent_room(root, row, receipts, *, strict: bool = False, rooms=None) -> dict | None:
    """The room and answer this attempt's stored model final reached beside its author's finish without sign-off, else
    ``{}`` (unconfirmed, never denied); ``None`` where the card states neither (no such finish, or no local final owed:
    ``answer_room``). Only the native sender's own receipt proves it (``terminal_outbox.model_answer_receipt_identity``:
    this task, attempt and stored bytes, written and read in one room), in the room the rule names now, and its
    addressed source confirms it (``read_emitted_answer``). An adopted recovery binds its own way
    (``terminal_projection.bind_recovered_answer_delivery``); text, ids, times and host bytes prove nothing here.
    ``strict``: a reading that failed now (the room rule, the stored answer, a matching receipt's source) raises
    ``OSError`` instead of ``{}``, so a durable receipt is kept for the next pass; a checked mismatch is ``{}``.
    ``rooms``: a history page's one resolver, which also names the stored words its compact view omits."""
    from ouroboros.terminal_outbox import InvalidAnswerSource, model_answer_receipt_identity, read_emitted_answer

    if not finished_unsigned(row) or (room := answer_room(root, row, strict=strict, rooms=rooms)) is None:
        return None
    attempt, delivered = recorded_attempt(row), (receipts or {}).get("delivered") or ()
    if not room or attempt is None or row.get("terminal_origin") != "model_final" or row.get("finalization_recovery"):
        return {}
    try:
        answer_id, text = current_answer(root, row, attempt, rooms=rooms) if delivered else (None, None)
    except Exception as exc:
        if strict:
            raise OSError("the stored answer is unreadable now") from exc
        log.debug("Stored answer unavailable for %s", row.get("task_id"), exc_info=True)
        return {}
    if not isinstance(text, str) or not answer_id:
        return {}
    identity = (row["task_id"], answer_id, hashlib.sha256(text.encode("utf-8")).hexdigest(), attempt)
    unread = None
    for receipt in delivered:
        if model_answer_receipt_identity(receipt) == identity and receipt["chat_id"] == room:
            try:
                read_emitted_answer(root, row["task_id"], receipt)
            except InvalidAnswerSource:
                continue  # checked: this copy names other words or provenance
            except OSError as exc:
                unread = exc  # unconfirmed now; another exact receipt may still prove the send
                continue
            return {"chat_id": room, "delivery_id": answer_id}
    if strict and unread is not None:
        raise unread
    return {}


def stated_finish_delivery(drive_root, result: dict, *, rooms=None) -> str:
    """For a history read (#3418): the sending a published card states beside an unsigned finish, else "". Its marker
    keeps it for this attempt only, and it names the room it reached: a task whose room is another one now, or
    unreadable, or whose stored answer is another one, is not confirmed there. ``rooms``: the page's one resolver."""

    if not finished_unsigned(result):
        return ""
    sent = publication_for_attempt(result).get("answer_sent_to")
    if sent is None:
        return ""
    if (isinstance(sent, dict) and type(sent.get("chat_id")) is int and sent["chat_id"] != 0
            and result.get("terminal_origin") == "model_final" and not result.get("finalization_recovery")
            and sent["chat_id"] == answer_room(drive_root, result, rooms=rooms)):
        try:
            answer_id, _ = current_answer(drive_root, result, recorded_attempt(result), rooms=rooms)
        except Exception:
            log.debug("Stored answer unavailable for %s", result.get("task_id"), exc_info=True)
            answer_id = None
        if answer_id and answer_id == sent.get("delivery_id"):
            return ANSWER_SENT
    return ANSWER_DELIVERY_UNCONFIRMED


def with_stated_finish(drive_root, row: dict, *, rooms=None) -> dict:
    """``row`` with the sending its card states beside an unsigned finish (``stated_finish_delivery``) merged as the
    ending row merges it: a row-level objective warning, never a rewrite of the stored axes. One reading for a repaint
    and the live ``task_done`` (``late_review_marks.current_card_outcome``, where an exhausted or unknown delivery
    speaks instead) and a history read (``same_attempt_ending``)."""
    stated = stated_finish_delivery(drive_root, row, rooms=rooms)
    if not stated:
        return row
    axes = dict(row["outcome_axes"])
    objective = dict(axes.get("objective") or {}) if isinstance(axes.get("objective"), dict) else {}
    _merge_objective_warning(objective, stated)
    return {**row, "outcome_axes": {**axes, "objective": objective}}


def live_answer_held_ending(drive_root, frame: dict, result: dict) -> dict:
    """The reply can release this card's publication before its first live frame.

    Reuse the stored conclusion (or a recovered answer's binding that already
    repainted it); a receipt by itself does not settle any other hold.
    """
    from ouroboros.late_review_marks import current_card_outcome
    from ouroboros.store import StoreError, acquisition_budget
    from ouroboros.task_results import load_task_result
    from ouroboros.terminal_projection import _open, _publication_inputs, recovered_answer_identity

    tid, attempt = frame.get("task_id"), recorded_attempt(result)
    if not tid or attempt is None or recorded_attempt(frame) not in (None, attempt) or _open(result):
        return frame
    recovery = result.get("finalization_recovery")
    if isinstance(recovery, dict) and recovery.get("attempt") == attempt:
        frame = {**frame, "task_attempt": attempt, "revision": result.get("updated_at") or "",
                 "_result_text_present": bool(result.get("result"))}
    try:
        with acquisition_budget(0):
            latest = load_task_result(drive_root, tid, strict=True) or {}
            if (latest.get("task_id") != tid or recorded_attempt(latest) != attempt or _open(latest)
                    or latest.get("status") != result.get("status") or latest.get("reason_code") != result.get("reason_code")):
                return frame
            bound = latest.get("finalization_recovery")
            rebound = (isinstance(recovery, dict) and isinstance(bound, dict) and bound.get("delivery_bound") is True
                       and (identity := recovered_answer_identity(result, recovery)) is not None
                       and identity == recovered_answer_identity(latest, bound))
            if not rebound and (recovery != bound or latest.get("result") != result.get("result")):
                return frame
            marker, ready = publication_for_attempt(latest), latest.get("canonical_terminal_projection_ready")
            published = (marker.get("summary_id") == f"task-terminal:{tid}"
                         and (not isinstance(ready, dict) or marker.get("token") == ready.get("token")))
            if not published and (not rebound or _publication_inputs(drive_root, tid, None, latest)[0]):
                return frame
            outcome = current_card_outcome(drive_root, latest)
    except (OSError, StoreError):
        return frame  # cannot prove closure now; keep the held view

    ending = {**frame, "outcome_final": True}
    ending.pop("task_phase", None)
    ending.pop("terminal_delivery", None)
    ending.update({key: outcome[key] for key in (
        "task_attempt", "revision", "outcome_axes", "outcome_phase", "terminal_delivery", "completion_notice",
        "finalization_recovery", "terminal_origin", "_result_text_present") if key in outcome})
    return ending


def child_answer_debts(registry) -> frozenset:
    """``(task_id, attempt)`` of every child answer the outbox still owes. A Restart keeps the child's ``child_completion``
    on its pending, or retired but unreconciled, row, and its ending waits behind that answer. One pass over one registry
    snapshot, so a page asks it of all its children at once; an unreadable registry names none."""
    try:
        data = registry()
        rows = [*data.get("pending", {}).values(), *data.get("exhausted", {}).values()]
    except Exception:
        return frozenset()
    return frozenset((row.get("task_id"), done["task_attempt"]) for row in rows if isinstance(row, dict)
                     and isinstance(done := row.get("child_completion"), dict) and type(done.get("task_attempt")) is int)


def exhausted_delivery(root, tid: str, receipt: dict, exhausted, chat_id) -> dict:
    """One retained give-up (a row of ``terminal_answer_receipts(...)["exhausted"]``) as a card states its delivery. The
    saved copy is the path ``terminal_projection._answer_copy`` proves to hold this answer's bytes, None where a reused
    filename cannot be; at most that one file is read. Every exhausted disposition is built here, a child's Restart and
    retired endings included."""
    from ouroboros.terminal_outbox import FIRST_SEND_UNCONFIRMED
    from ouroboros.terminal_projection import _answer_copy

    return {"state": "exhausted", "delivery_id": receipt["delivery_id"], "chat_id": chat_id,
            **({"reason": FIRST_SEND_UNCONFIRMED} if receipt.get("reason") == FIRST_SEND_UNCONFIRMED else {}),
            "preserved_path": _answer_copy(root, tid, receipt, exhausted, receipt.get("text"))}


def detail_ending_facts(drive_root, task_id: str, row: dict, payload: dict) -> dict:
    """What a task detail says beside the stored axes, the reading a card closes from after a missed update:
    ``task_phase`` finalizing while the answer its card waits behind is held (``terminal_answer_page_view``), else the
    answer's delivery as ``current_card_outcome`` reads it now. Exhausted or unknown: the top-level
    ``terminal_delivery`` and the objective's ``terminal_delivery_<state>`` warning; else an unsigned finish's sending
    (``stated_finish_delivery``). A saved ``terminal_delivery`` is evidence for that reading only, so ``payload`` drops
    it. The stored result and the detail's review fields stay as they are; one registry snapshot."""
    from functools import cache

    from ouroboros.task_status import FINAL_STATUSES
    from ouroboros.terminal_projection import (
        current_answer_delivery, provider_completion_fields, terminal_answer_page_view, terminal_delivery_card_fields,
    )
    from supervisor.terminal_delivery import _read_registry, terminal_answer_receipts

    if payload.pop("terminal_delivery", None):  # its copy may be an earlier answer's: rebuild the notice without it
        payload.update(provider_completion_fields(payload))
    registry = cache(lambda: _read_registry(drive_root))
    if terminal_answer_page_view(drive_root, registry=registry)(task_id, row):
        return {"task_phase": "finalizing"}
    if row.get("status") not in FINAL_STATUSES:
        return {}
    try:
        delivery = current_answer_delivery(drive_root, {**row, "task_id": task_id}, row.get("terminal_delivery"),
                                           receipts=terminal_answer_receipts(drive_root, task_id, registry=registry))
    except Exception:  # the projection failed: unknown, as ``current_card_outcome`` states it
        delivery = {"state": "unknown"}
    delivery = terminal_delivery_card_fields(delivery)
    if delivery.get("state") in ("exhausted", "unknown"):
        shown, warning = {"terminal_delivery": delivery}, f"terminal_delivery_{delivery['state']}"
    else:
        shown, warning = {}, stated_finish_delivery(drive_root, {**row, "task_id": task_id})
    if not warning:
        return {}
    axes = payload["outcome_axes"]
    objective = dict(axes["objective"])
    _merge_objective_warning(objective, warning)
    shown["outcome_axes"] = {**axes, "objective": objective}
    return {**shown, **provider_completion_fields({**payload, **shown})}


def same_attempt_ending(result: dict, current: dict, offer, *, final: bool, rooms=None, drive_root=None) -> dict:
    """What a row of the stored result's own attempt, or of a wholly unnumbered legacy pair, shows of that result.

    ``current`` is ``attach_current_outcomes``'s answer for the page: a delivery warning there revises the
    axes and the phase. ``final`` is False while post-task finalization is open; a final row also carries the
    attempt's proven end (``terminal_time``), so a row shown before its ending row keeps the clock. A row of
    another attempt takes none of this; it carries the result separately as ``current_outcome``. ``rooms``: the page's
    one strict resolver; its root is the store whose stated sending (``stated_finish_delivery``) a row without one says.
    """
    from ouroboros.history_retention import retention_summary
    from ouroboros.project_dialogue import outcome_phase
    from ouroboros.project_naming import summary_name_word
    from ouroboros.terminal_projection import provider_completion_fields
    from ouroboros.terminal_time import terminal_time_fact

    axes = normalize_outcome_axes(result)
    phase = outcome_phase(result, {})
    if delivery := current.get("terminal_delivery"):
        _merge_objective_warning(axes["objective"], f"terminal_delivery_{delivery['state']}")
        phase = current["outcome_phase"]
    elif rooms is not None and (stated := stated_finish_delivery(rooms.root, result, rooms=rooms)):
        _merge_objective_warning(axes["objective"], stated)
    ending = {
        "outcome_axes": axes, "_is_direct_chat": bool(result.get("_is_direct_chat")),
        "outcome_phase": phase, "outcome_final": final,
        **({"terminal_delivery": delivery} if delivery else {}),
        **_card_role_facts(result, rooms, drive_root)}  # + the origin label and card role, from the persisted metadata
    if final:
        ending.update(provider_completion_fields({**result, "outcome_axes": axes, "terminal_delivery": delivery or {}}))
    for key in ("model_execution", "cancel_origin", "review_projection", "review_overrides", "finalization_recovery"):
        if isinstance(result.get(key), dict):
            ending[key] = dict(result[key])
    if isinstance(result.get("body_adoptions"), list):  # its settled adoptions, read beside its Reviews
        ending["body_adoptions"] = [dict(row) for row in result["body_adoptions"] if isinstance(row, dict)]
    ending.update(recorded_task_name(result))
    ending.update({key: str(result[key]) for key in ("wake_summary", "schedule_name", "terminal_origin") if result.get(key)})
    if schedule_report_run(result):
        ending.pop("wake_summary", None)
        ending["schedule_report_only"] = True
    else:
        ending.update(summary_name_word(result))
    if isinstance(result.get("delegated_runs_unreconciled"), list):  # the current debt (#1583)
        ending["delegated_runs_unreconciled"] = list(result["delegated_runs_unreconciled"])
    retention = retention_summary(result)
    rounds = ((result.get("loop_outcome") or {}).get("usage") or {}).get("total_rounds")
    if type(rounds) is int and rounds >= 0:
        ending["rounds"] = rounds
    if final and (ended := terminal_time_fact(result))["source"] != "unknown":
        ending["terminal_time"] = ended  # observed for this attempt; an unknown end is never shown as one
    if retention:
        ending["history_retention"] = retention
    if result.get("reason_code"):
        ending["reason_code"] = str(result.get("reason_code") or "")
    ending["continuation_offer"] = offer
    ending.update(carry_cost_meta(result))  # ABI-3 fields override the row fallback
    return ending


def apply_current_ending(row: dict, facts: dict) -> None:
    """Backfill current metadata without replacing a same-attempt publication's notice or an answer's own origin. A child's
    words saved before such rows named their author take none from its result, as their replay (``send_with_budget``)."""
    if isinstance(notice := row.get("completion_notice"), dict) and facts.get("completion_notice"):
        facts = {**facts, "completion_notice": {**facts["completion_notice"], **notice}}
    if _child_words(row) or (row.get("role") == "assistant" and row.get("terminal_origin")):
        # Who wrote these words, as their row was saved, whatever ended the attempt.
        facts = {key: value for key, value in facts.items() if key != "terminal_origin"}
    if facts.get("suggested_name") and not facts.get("own_time_title"):
        row.pop("own_time_title", None)  # absence in the selected name supersedes an earlier stamp
    if row.get("msg_type"):  # a links, media or card row owns its own heading and is never a convertible task card
        facts = {key: value for key, value in facts.items()
                 if key not in {"title", "convertible_to_project", "main_message_sent"}}
    row.update(facts)


def answer_ending(row: dict, truth: dict) -> dict:
    """``truth`` as an answer row reads it. One naming no attempt of its own (``recorded_attempt``, as it was saved)
    keeps its work's current ending without the Standard retry only that attempt's answer carries
    (``mark_standard_retry``): a task id does not lend it. Any other row or fact as it was."""
    execution = truth.get("model_execution")
    if (not isinstance(execution, dict) or execution.get("standard_retry") is not True or row.get("role") != "assistant"
            or row.get("is_progress") or row.get("system_type") or recorded_attempt(row) is not None):
        return truth
    return {**truth, "model_execution": {key: value for key, value in execution.items() if key != "standard_retry"}}


def recorded_task_name(row: dict) -> dict:
    """Project a name from one record. An authored title never inherits the clock's stamp."""
    name, title = (str(row.get(key) or "").strip() for key in ("suggested_name", "title"))
    return {**({"suggested_name": name} if name else {}), **({"title": title} if title else {}),
            **({"own_time_title": True} if name and not title and row.get("own_time_title") is True else {})}


def restate_copied_endings(endings, result: dict, truth: dict) -> dict:
    """``truth``, after each root receipt among ``endings`` that copies its publication's ending details
    (``remember_terminal``) for the stored result's own final attempt takes it as that attempt's summary does
    (``apply_current_ending``). Its sending beside an author's finish and its Continue offer are read now: a copy frozen
    at publication would outrank the carrier it duplicates and state neither. Unread or another attempt's: unchanged."""
    if truth.get("outcome_final") is True:
        attempt = recorded_attempt(result)
        for row in endings:
            if (row.get("historical_terminal") and row.get("summary_kind") == "terminal_root_projection"
                    and "outcome_axes" in row and matches_history_attempt(row, attempt)):
                apply_current_ending(row, truth)
    return truth


def recorded_ending_labels(row: dict) -> dict:
    """The names, place and quiet flags that survive on both a summary and its compact replay row."""
    report_only = row.get("schedule_report_only") is True or schedule_report_run(row)
    labels = recorded_task_name(row)
    labels.update({key: str(row[key]) for key in ("wake_summary", "schedule_name", "initiator", "continue_requester")
                   if row.get(key) and (key != "wake_summary" or not report_only)})
    if report_only:
        labels["schedule_report_only"] = True
    if isinstance(row.get("place_origin"), dict):
        labels["place_origin"] = dict(row["place_origin"])
    for key in ("wake_silent", "quiet_effective", "spoke_elsewhere", "schedule_report_only", "named_by_summary",
                "convertible_to_project", "main_message_sent"):
        if type(row.get(key)) is bool and (key != "named_by_summary" or "wake_summary" in labels):
            labels[key] = row[key]
    return labels


def recorded_ending_details(row: dict) -> dict:
    """Only the publication owns its explanation. Its small lifecycle stamp can also ride on narration."""
    keys = ("reason_code", "terminal_origin", "outcome_axes", "finalization_recovery", "cancel_origin",
            "delegated_runs_unreconciled", "review_projection", "review_overrides")
    details = {key: row[key] for key in keys if key in row}
    if type(row.get("_result_text_present")) is bool:
        details["_result_text_present"] = row["_result_text_present"]
    notice = row.get("completion_notice")
    if isinstance(notice, dict) and notice.get("review_gate"):
        details["completion_notice"] = dict(notice)
    return details


def completed_tool_metrics(row: dict) -> dict:
    observations = row.get("completion_observations")
    metrics = observations.get("tool_metrics") if isinstance(observations, dict) else None
    if not isinstance(metrics, dict) or recorded_attempt(metrics) != recorded_attempt(row):
        return {}
    return {key: metrics[key] for key in ("tool_calls", "tool_errors", "routing_tool_calls", "completion_tool_calls",
                                          "tool_call_counts", "wait_ended_invocation_ids") if key in metrics}


def remember_terminal(latest: dict, row: dict) -> dict:
    """The compact receipt of this publication and the newest such receipt represented on this page."""
    from ouroboros.project_dialogue import historical_terminal_projection

    frozen = historical_terminal_projection(row)
    if not frozen:
        return {}
    facts = recorded_ending_labels(row)
    for key in ("terminal_time", "terminal_delivery"):
        if isinstance(row.get(key), dict):
            facts[key] = dict(row[key])
    attempt = recorded_attempt(row)
    if attempt is not None:
        facts["task_attempt"] = attempt
    frozen.update(facts)
    task_id = str(row["task_id"])
    previous = latest.get(task_id, {})
    prior = previous.get("task_attempt")
    newer = frozen["ts"] >= previous.get("ts", "")
    if attempt is not None and prior is not None and attempt != prior:
        newer = attempt > prior
    if newer:
        latest[task_id] = frozen
    receipt = {**facts, "historical_terminal": frozen}
    # Roots already have their published phase and time. A nested card can have only
    # this receipt to explain its ending; a recovered answer also needs its custody facts;
    # and a root receipt with a material caveat/review override keeps its details on replay
    # so sparse receipt-only pages never fold a card with material warnings.
    material_ending = False
    if row.get("summary_kind") == "terminal_root_projection":
        notice = row.get("completion_notice")
        has_review_gate = isinstance(notice, dict) and bool(notice.get("review_gate"))
        if ((isinstance(row.get("review_overrides"), dict) and row["review_overrides"])
                or has_review_gate
                or (isinstance(row.get("delegated_runs_unreconciled"), list) and row["delegated_runs_unreconciled"])):
            material_ending = True
        elif row.get("outcome_axes") or row.get("reason_code"):
            from ouroboros import project_dialogue as dialogue

            exec_axis = (row.get("outcome_axes") or {}).get("execution") if isinstance(row.get("outcome_axes"), dict) else None
            material_ending = (
                bool(dialogue._completion_verdict(row, {}, include_review_details=False))
                or (isinstance(exec_axis, dict) and exec_axis.get("plan_review") == "awaiting")
            )
    if row.get("summary_kind") == "terminal_result_projection" or row.get("finalization_recovery") or material_ending:
        receipt.update(recorded_ending_details(row))
    _copy_recorded_outcomes(receipt, row)
    return receipt


def _copy_recorded_outcomes(rec: dict, entry: dict) -> None:
    """Some summaries carry their ending as a nested record. Only the facts the card reads travel with it."""
    for field in ("task_outcome", "current_outcome"):
        outcome = entry.get(field)
        if isinstance(outcome, str) and outcome and field == "task_outcome":
            rec[field] = outcome
        elif isinstance(outcome, dict) and outcome.get("task_id", entry.get("task_id")) == entry.get("task_id"):
            facts = recorded_ending_details(outcome)
            facts.update({k: outcome[k] for k in ("status", "task_terminal_status", "outcome_phase", "outcome_final",
                          "task_completion", "artifact_status", "terminal_delivery", "revision") if k in outcome})
            if "outcome_phase" in outcome:
                facts["outcome_phase"] = recorded_phase(outcome)
            if (isinstance(outcome.get("terminal_time"), dict)
                    and outcome["terminal_time"].get("source") in {"executor_terminal", "supervisor_cancel"}):
                facts["terminal_time"] = dict(outcome["terminal_time"])
            if isinstance(outcome.get("completion_notice"), dict):
                facts["completion_notice"] = dict(outcome["completion_notice"])
            for key, part in (("artifact_bundle", "status"), ("review_status", "status"), ("root_phase_checkpoint", "post_task_synthesis")):
                if isinstance(outcome.get(key), dict) and part in outcome[key]:
                    facts[key] = {part: outcome[key][part]}
            facts.update(recorded_ending_labels(outcome))
            if (attempt := recorded_attempt(outcome)) is not None:
                facts["task_attempt"] = attempt
            if facts:
                rec[field] = facts


def copy_task_summary_metadata(rec: dict, entry: dict) -> None:
    """Copy terminal chat facts for task summaries."""
    if entry.get("type") != "task_summary":
        return
    _copy_recorded_outcomes(rec, entry)
    rec.update(recorded_ending_labels(entry))
    for key in ("model_execution", "review_projection", "history_retention", "terminal_time", "cancel_origin",
                "terminal_delivery", "finalization_recovery", "completion_notice"):
        if isinstance(entry.get(key), dict):
            rec[key] = dict(entry[key])
    for key in ("summary_kind", "target_label", "terminal_origin", "status"):
        if entry.get(key): rec[key] = str(entry[key])
    for key in ("tool_calls", "rounds", "tool_errors", "routing_tool_calls", "completion_tool_calls"):
        if key in entry:
            rec[key] = None if entry[key] is None else int(entry[key])
    if "tool_call_counts" in entry:
        rec["tool_call_counts"] = dict(entry["tool_call_counts"]) if isinstance(entry["tool_call_counts"], dict) else None
    if isinstance(entry.get("wait_ended_invocation_ids"), list):  # which counted errors were waits (task_tool_metrics)
        rec["wait_ended_invocation_ids"] = [str(item) for item in entry["wait_ended_invocation_ids"]]
    # The row's own direct-turn fact (pruned-result fallback; the persisted
    # result overrides it) and the typed routing action as `addressing_only`.
    if "_is_direct_chat" in entry:
        rec["_is_direct_chat"] = bool(entry["_is_direct_chat"])
    if entry.get("typed_routing_action"):
        rec["addressing_only"] = str(entry["typed_routing_action"])
    # A summary can predate axes. Its lifecycle alone records no execution, file or review verdict.
    axes = entry.get("outcome_axes")
    recorded_axis = isinstance(axes, dict) and any(
        name != "lifecycle" and isinstance(value, dict) and value for name, value in axes.items()
    )
    bundle = entry.get("artifact_bundle")
    artifact_status = bundle.get("status") if isinstance(bundle, dict) else None
    if entry.get("result_status") or recorded_axis or artifact_status or entry.get("artifact_status"):
        rec["outcome_axes"] = normalize_outcome_axes(entry)
    elif isinstance(axes, dict) and axes:
        rec["outcome_axes"] = dict(axes)
    if "reason_code" in entry:
        rec["reason_code"] = str(entry.get("reason_code") or "")
    # Row cost is a fallback; persisted result truth overrides it. ABI-3
    # converts legacy pairs deprecated-wins, exposing only honest names.
    rec.update(carry_cost_meta(entry))
    # Live-card axes/origin are row fallbacks; persisted task_results override them.
    rec.update({key: entry[key] for key in ("outcome_final", "initiator", "continue_requester") if key in entry})
    if "outcome_phase" in entry:
        rec["outcome_phase"] = recorded_phase(entry)

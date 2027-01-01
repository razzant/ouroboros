"""Durable new-work intent before transport, and conservative boot reconciliation.

The task result is the existing receipt store. A prepared intent proves admission
has not begun. Once the supervisor claims admission, missing evidence is unknown;
recovery never emits an event or enqueues work. A start that did not land owes its
sender one letter (``start_letter``), handed over by ``supervisor.steering``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from ouroboros.obligations import SENT_NOTES
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.utils import read_json_strict, update_json_locked, utc_now_iso

log = logging.getLogger(__name__)


def start_retry(result: dict, *, reader: str = "", scope: str = "") -> str:
    """How to ask again for a start whose refusal is recorded: the explicit call from its saved assignment (``reader``: its
    id, whose own result prints that call, for a view with no room for it), or why there is none to repeat; "" otherwise.
    ``scope``: the ``presence_scope`` this read was allowed by, which a named reread needs as well."""
    intent, admission = result.get("promotion_intent") or {}, result.get("promotion_admission") or {}
    if not intent or admission.get("status") not in {"not_started", "rejected"}:
        return ""
    if intent.get("host_initiated"):
        return ("The host sent this start for my human's own card or message, so it has no call of mine to repeat: they "
                "choose again there. Nothing restarts automatically.")
    scoped = f", presence_scope={scope!r}" if scope else ""
    # Only a start still ``prepared`` surely left its note and source unused: a later refusal may have made its room.
    used = [] if admission.get("phase") == "prepared" else [key for key in ("claim_note", "source") if intent.get(key)]
    # control_routing keeps the system repository choice but not the path; workspace='none' alone would lose it.
    body = (intent.get("resource_intent") or {}).get("kind") == "system_repo"
    if used or body:
        return ((f"Check list_projects before retrying: {' and '.join(used)} may have taken effect. " if used else "")
                + ("Check manage_project_folder; send the source again only if it was never attached. " if "source" in used else "")
                + ("Check the claim with knowledge_read. For a new room, send its current revision. " if "claim_note" in used else "")
                + ("Reuse project_id only after verifying the room and its resources. " if used else "")
                + ("Send the exact repository path again as workspace_root for the Ouroboros repository. " if body else "")
                + f"authority_fields=['promotion_intent']{scoped} reads the saved assignment. Nothing restarts automatically.")
    if reader:
        return (f"An explicit retry is available: get_task_result({reader!r}{scoped}) prints its whole start_task call. "
                "Nothing restarts automatically.")
    by_name, name, room = (intent.get(key) for key in ("project_by_name", "project_name", "project_id"))
    unsaid, which = (("project_id",) if by_name else ()), ""  # the name chooses its id again
    if by_name is None and name and room:  # saved before a start said which of the two chose its room
        unsaid = ("project_name", "project_id")
        which = (f"This older record does not say whether project_name={json.dumps(name, ensure_ascii=False)} or "
                 f"project_id={json.dumps(room)} chose its room, so the call leaves both out. Add one: the name for the "
                 "Project called that now, or a new one; the id for that exact room under any name. ")
    inherited = any(intent.get(k) for k in ("client_message_id", "attachment_uploads", "source_ref", "origin_message_ref"))
    arguments = {key: intent[key] for key in (
        "objective", "title", "expected_output", "project_id", "project_name", "claim_note", "workspace_root",
        "workspace", "source", "context_requires_self_body_docs", "context_requires_development", "reasoning_effort",
        "destination", "owner_quote", "owner_source", "model", "model_scope", "model_as_typed", "owner_words",
        "review_answer",
    ) if key in intent and key not in unsaid} | (
        {"mine": True} if intent.get("own_declared") is True else {})  # the declaration too
    return (f"{which}An explicit retry is available: start_task({json.dumps(arguments, ensure_ascii=False)}). "
            "Nothing restarts automatically."
            + (" This call assumes the original message and files. In another turn, check "
               f"authority_fields=['promotion_intent']{scoped} and select the original owner_source if you still hold it."
               if inherited else ""))


def promotion_intent_notice(task_id: str, result: dict, *, compact: bool = False, scope: str = "") -> str:
    """The pending, held or not-started notice that is a reader's whole answer; a ``rejected`` start has its own result."""
    rejected = (result.get("promotion_admission") or {}).get("status") == "rejected"
    return "" if rejected else start_notice(task_id, result, compact=compact, scope=scope)


def start_notice(task_id: str, result: dict, *, compact: bool = False, scope: str = "") -> str:
    """What every reader shows of a start that is pending or held, or did not land: then its cause and how to ask again.
    ``compact`` names the reader of the whole call; ``scope``: see ``start_retry``."""
    admission = result.get("promotion_admission") or {}
    status = admission.get("status")
    if status in {"not_started", "rejected"}:
        # The record's own general text is no cause.
        detail = refusal_detail({**admission, "detail": ""} if admission.get("detail") == result.get("result") else admission)
        mine = (result.get("promotion_intent") or {}).get("own_declared") is True
        cause = refusal_words(admission.get("reason"), detail, mine=mine).lstrip(": ")
        return (f"Task {task_id}: {status}. " + (f"Cause: {cause}. " if cause else "")
                + ("No admission began. " if status == "not_started" and admission.get("phase") == "prepared" else "")
                + start_retry(result, reader=task_id if compact else "", scope=scope)).rstrip()
    if result.get("status") != "requested" or status not in {"emitted", "unconfirmed"}:
        return ""
    since = admission.get("prepared_at") or admission.get("emitted_at") or "unknown time"
    if status == "emitted" and admission.get("phase") == "prepared":  # nobody has taken it up
        return (f"Task {task_id}: queued since {since}, not started yet. Its whole assignment is saved. "
                "A new start_task creates a NEW task id.")
    return (f"Task {task_id}: admission pending since {since}. "
            + ("The complete intent is durable. " if result.get("promotion_intent") else "This is a legacy receipt. ")
            + ("Admission is held for reconciliation. " if status == "unconfirmed" else "No settled admission receipt exists yet. ")
            + ("Its project binding could not be read. " if admission.get("reason") == "project_binding_read_failed" else "")
            + f"Read get_task_result({task_id}) for its recorded outcome before an explicit retry; "
            "elapsed time alone cannot prove this work was not started. A new start_task creates a NEW task id.")


def start_held(record: dict) -> bool:
    """Whether the boot found this start cut in the middle of its admission: nobody admits it any more, nothing sends it
    again and nobody can tell what began. A start the running program still prepares is not held."""
    admission = record.get("promotion_admission") or {}
    return (record.get("status") == "requested" and admission.get("status") == "unconfirmed"
            and bool(admission.get("reconciled_at")))


def refusal_detail(facts: dict) -> str:
    """What a refusal says beyond its code: why the worker pool is closed, then its own detail."""
    return ": ".join(filter(None, (str(facts.get(key) or "") for key in ("worker_pool_disabled_reason", "detail"))))


def refusal_words(reason: Any, detail: Any = "", *, mine: bool = False) -> str:
    """``": <cause>[: <detail>][. <what own work may do instead>]"`` of a refused start: the words the owner's receipts
    read for its code (``project_dialogue.ROUTING_REFUSAL_CAUSES``), or the code itself where that table has none."""
    from ouroboros.project_dialogue import ROUTING_REFUSAL_CAUSES
    from ouroboros.tools.control_routing import MINE_WAY_FORWARD

    reason, detail = str(reason or "").strip(), str(detail or "").strip().rstrip(".")
    said = "".join(f": {part}" for part in (ROUTING_REFUSAL_CAUSES.get(reason, reason), detail) if part)
    return said + (f". {MINE_WAY_FORWARD.rstrip('.')}" if mine and reason.startswith("consciousness_") else "")


def named_work(tid: str, record: Any) -> str:
    """A work as an answer or a letter names it: its title and id, or the id alone where no title is known."""
    from ouroboros.projects_registry import task_presentation_name

    title = task_presentation_name(record, fallback="")
    return f'"{title}" ({tid})' if title else tid


def sender_name(root: Any, tid: str) -> str:
    """The work that sent an act, as the letter about it names it: whoever reads it may be its root or its room. A
    place's by its title alone: the request of an untitled one is somebody else's words."""
    from ouroboros.dialogue_provenance import presence_task_binding
    from ouroboros.owner_relay import work_display_name

    record = load_task_result(root, tid) or {}
    return named_work(tid, {"title": work_display_name(record)} if presence_task_binding(record) is not None else record)


def start_letter(root: Any, intent: dict, reason: Any = "", detail: Any = "", *, unknown: str = "") -> str:
    """What the sender of a start hears when it did not land, or when nobody can tell (``unknown``: how that came)."""
    tid, title = str(intent.get("task_id") or ""), str(intent.get("title") or "")
    named = (f'{tid} "{title}"' if title else tid) + f", sent by {sender_name(root, start_sender(intent))},"
    words = refusal_words(reason, detail, mine=intent.get("own_declared") is True)
    if unknown:
        if reason == "restart_admission_unconfirmed":  # the table's words deny a save that nobody could check
            said = f": {str(detail).strip().rstrip('.')}" if detail else ""
            words = (f" ({reason}): a restart met it while the queue was being saved, and a saved copy may still start"
                     f"{said}. Check it before you start this again")
        return (f"The program cannot tell whether task {named} started: {unknown}{words}. "
                f"get_task_result({tid!r}) shows what is recorded.")
    return (f"Task {named} did not start{words}. "
            f"Its whole assignment is kept: get_task_result({tid!r}, authority_fields=['promotion_intent'])."
            f" get_task_result({tid!r}) says how to ask again.")


ACT_REFUSED = "act_refused"  # task metadata of a turn such a letter opened, with the act's token: it owes nobody words
PICKER_DEBT = "picker_give_back"  # a refused or never-started New task whose card may still be owed back


def start_sender(intent: dict) -> str:
    """The work a start's letter goes back to; ``""`` for a start the host issued, which tells my human itself."""
    author = intent.get("objective_author")
    return "" if intent.get("host_initiated") or not isinstance(author, dict) else str(author.get("task_id") or "")


def letter_with_refusal(root: Any, event: dict, outcome: dict, reason: str, *, unknown: bool) -> Any:
    """The ``_last_word`` of a refused start's record: its sender is owed a letter in that same transaction, as with the
    boot's verdict, so a stop right after it loses nothing (``steering._read_rows``). A picker's claim instead owes
    the card back: before the refusal reaches the journal the process may already have stopped."""
    if not (teller := start_sender(event)):
        if not unknown and isinstance(event.get("picker_claim"), dict):
            def give_back(txn, current, document):
                claim = (current.get("promotion_admission") or {}).get("claim_id", "")
                txn.put_row(PICKER_DEBT, event["task_id"], {"claim_id": claim})
                return document
            return give_back
        return None
    row = {"teller": teller, "target": str(event.get("task_id") or ""), "ts": str(event.get("ts") or ""), "letter": start_letter(
        root, event, reason, refusal_detail(outcome), unknown="its admission could not be confirmed" if unknown else "")}

    def owe(txn: Any, _current: dict, document: dict) -> dict:
        txn.put_row(SENT_NOTES, str(event["routing_token"]), row)
        return document
    return owe


def scheduled_receipt(event: dict, admitted: dict, line: str) -> dict:
    """The record of a start the queue took, the same whether it is written at once or later. ``admitted``: what its
    admission set; ``line``: what became of its receipt under the owner's message."""
    from ouroboros.dialogue_provenance import presence_root_carrier

    # The admission record is the positive authority; the annotation is required only where a message exists to carry it.
    landed, room = line != "failed", str(admitted.get("project_id") or "")
    carrier = presence_root_carrier(event, task_contract=event.get("task_contract"))
    metadata = {**(admitted.get("_admitted_metadata") or {}), **carrier}
    return {
        "root_task_id": str(admitted["task_id"]),
        "delegation_role": "root",
        "task_contract": admitted.get("_admitted_task_contract"),
        # Room, folder, drive and title as admitted; Presence keeps its own.
        **({} if carrier else admitted.get("_admitted_record") or {}),
        **({"origin_message_ref": event["source_ref"],
            "origin_message_text": "" if (event.get("origin_message_snapshot") or {}).get("placeholder_text")
            else event.get("source_text")} if event.get("source_ref") else {}),
        **{key: value for key, value in admitted.items() if key == "_project_admission"},
        "project_id": room,
        "description": str(event.get("objective") or ""),
        "expected_output": str(event.get("expected_output") or ""),
        "suggested_name": str(admitted.get("_admitted_suggested_name") or ""),
        # The explicit starting effort is admission authority: a root interrupted
        # before its worker's first write is Continued from THIS row.
        **({"reasoning_effort": event["reasoning_effort"]} if event.get("reasoning_effort") else {}),
        "promotion_admission": {
            "status": "scheduled" if landed else "unconfirmed",
            "routing_token": str(event.get("routing_token") or ""),
            "reason": "" if landed else "routing_annotation_persist_failed",
            "confirmed_at": utc_now_iso(),
            "queue_snapshot_persisted": True,
            "routing_receipt_required": bool(str(event.get("client_message_id") or "")),
            "routing_receipt_status": line,
            "source_note": str(admitted.get("source_note") or ""),
            # The room it was bound to: its folder's scope, which its worker writes on this row later, is none.
            **({"project_id": room} if "_project_admission" in admitted else {}),
        },
        "result": ("Task accepted and durably scheduled." if landed else
                   "Task is scheduled, but its owner-facing routing receipt was not confirmed."),
        "attachment_manifest": list(admitted.get("attachment_manifest") or []),
        # Preserve start sources and Presence provenance even if this root never runs.
        **({"metadata": metadata} if metadata else {}),
        **({"source": "presence_promote"} if carrier else {}),
    }


def prepare_promotion_intent(root: Any, event: dict, *, claim_id: str = "") -> dict:
    """Commit the complete replayable event before any emission; fail closed. ``claim_id``: the picker claim this
    emission answers, kept in a new admission (outside the intent, whose identity a re-pick compares); a re-pick named
    its own claim in an existing one before exposing it (``routing_decision._owe_claim``)."""
    from ouroboros.dialogue_provenance import presence_root_carrier, presence_root_relation

    intent = json.loads(json.dumps(event, ensure_ascii=False, allow_nan=False))
    tid, token = str(intent.get("task_id") or ""), str(intent.get("routing_token") or "")
    if not tid or not token:
        raise ValueError("New work requires a task id and routing token")
    carrier = presence_root_carrier(intent, task_contract=intent.get("task_contract"))
    # The owner's related work is readable by its place while pending, as Presence work is.
    relation = {} if carrier else presence_root_relation(intent)
    stored = write_task_result(
        root, tid, "requested", create_only=True, strict_existing_dict=True,
        description=str(intent.get("objective") or ""),  # the candidate room lives only in the intent until admission
        expected_output=str(intent.get("expected_output") or ""), suggested_name=str(intent.get("title") or ""),
        promotion_intent=intent,
        promotion_admission={"status": "emitted", "phase": "prepared", "routing_token": token,
                             "prepared_at": utc_now_iso(), **({"claim_id": claim_id} if claim_id else {})},
        **({"metadata": carrier, "source": "presence_promote", "delegation_role": "root", "root_task_id": tid}
           if carrier else {"metadata": relation, "delegation_role": "root", "root_task_id": tid} if relation else {}),
    )
    saved = stored.get("promotion_intent") if isinstance(stored, dict) else None
    if (not isinstance(saved, dict) or {k: v for k, v in saved.items() if k != "ts"}
            != {k: v for k, v in intent.items() if k != "ts"}):
        raise RuntimeError("The complete new-work intent was not persisted")
    event.clear()
    event.update(saved)  # An explicit transport retry emits the original timestamp too.
    return stored


def claim_promotion_intent(root: Any, event: dict) -> None:
    """Before admission side effects, retire prepared's never-admitted proof."""
    tid, token = str(event.get("task_id") or ""), str(event.get("routing_token") or "")
    stored = load_task_result(root, tid, strict=True) or {}
    if not stored.get("promotion_intent"):
        return  # Historical host producers keep their existing admission contract.

    def claim(current, _incoming):
        admission = current.get("promotion_admission") or {}
        if (current.get("status") != "requested" or admission.get("status") != "emitted"
                or admission.get("routing_token") != token):
            return None
        return {"status": "requested", "promotion_admission": {
            **admission, "phase": "admitting", "admission_started_at": utc_now_iso(),
        }}

    stored = write_task_result(root, tid, "requested", _field_projector=claim, strict_existing_dict=True)
    admission = stored.get("promotion_admission") or {}
    if admission.get("phase") != "admitting" or admission.get("routing_token") != token:
        raise RuntimeError("The new-work admission claim was not persisted")


def refused_receipt(event: dict, outcome: dict) -> dict:
    """A refused start as it is kept beside a busy store: its ``id``, its ``refused`` cause and detail, and its ``room``.
    A sender's record already has the whole assignment; a host's button may have none, so what it will say is kept too."""
    return {"id": str(event.get("task_id") or ""), "room": str(outcome.get("project_id") or ""),
            "refused": [str(outcome.get("reason") or "admission_rejected"), refusal_detail(outcome)],
            **({} if start_sender(event) else {
                "objective": str(event.get("objective") or ""), "never_admitted": bool(outcome.get("never_admitted"))})}


def _names_its_start(token: str, entry: Any) -> bool:
    """Whether a kept receipt can be used: an accepted start's has its own token, a refused one's a cause and a detail."""
    if not (token and isinstance(entry, dict) and isinstance(entry.get("id"), str) and entry["id"]):
        return False
    refused = entry.get("refused")
    return (isinstance(refused, list) and [type(part) for part in refused] == [str, str] if "refused" in entry
            else entry.get("_admission_owner_token") == token)


def owed_receipts(root: Any) -> dict:
    """The decided starts whose record a busy store has not taken, by token: an accepted one's queue row, cut to what
    that record needs (``worker_promotion.receipt_row``), or a refused one (``refused_receipt``). A damaged file starts
    anew and a damaged entry is passed over: what it alone could prove stays unknown, and no other start waits for it."""
    entries = read_json_strict(Path(root) / "state" / "start_receipts.json", anew=True) or {}
    usable = {token: entry for token, entry in entries.items() if _names_its_start(token, entry)}
    if len(usable) < len(entries):
        log.warning("Saved start receipts that name no start are passed over: %s", sorted(entries.keys() - usable.keys()))
    return usable


def keep_receipts(root: Any, owed: Any = None, *, settled: Any = ()) -> bool:
    """Keep ``owed`` decisions beside that store and forget the ``settled`` ones, in one write, and none when nothing
    changes. False when it could not be written: this process's memory then has them alone."""
    from ouroboros.store import bounded_wait

    def change(current: dict) -> Any:
        kept = {token: entry for token, entry in {**current, **(owed or {})}.items()
                if token not in settled and _names_its_start(token, entry)}
        return kept if kept != current else None

    try:
        update_json_locked(Path(root) / "state" / "start_receipts.json", change, strict_existing_dict=False,
                           timeout_sec=bounded_wait(4.0))
    except Exception:
        log.warning("The receipts kept beside the task store were not updated", exc_info=True)
        return False
    return True


def _settled_refusals(root: Any, kept: dict) -> set:
    """Which ``kept`` refusals of the last process need no keeping now: their record says it, or their id has another act's
    record. A host's button may have prepared no record: the live writer makes the one it owed. What cannot be read or
    written now is kept for the next boot."""
    from types import SimpleNamespace
    from ouroboros.routing_wait import is_own_admission_stub
    from ouroboros.task_results import load_task_results
    from supervisor.events_project_routing import _persist_promote_rejection

    records, settled = load_task_results(root, [entry["id"] for entry in kept.values()]), set()
    for token, entry in kept.items():
        record = records.get(entry["id"]) or {}
        if "_unavailable" in records or "_refused" in record or is_own_admission_stub(record, token):
            continue
        try:
            if not record:
                _persist_promote_rejection(
                    SimpleNamespace(DRIVE_ROOT=root), {**entry, "task_id": entry["id"], "routing_token": token},
                    {**entry, "project_id": entry.get("room"), **dict(zip(("reason", "detail"), entry["refused"]))})
            settled.add(token)
        except Exception:
            log.warning("The refusal of start %s is still not recorded", entry["id"], exc_info=True)
    return settled


def reconcile_promotion_intents(root: Any, *, protected: set[str], debt: str = "", given_up: tuple = (),
                                room: str = "") -> dict:
    """At boot with prior workers proved gone: settle only proven unadmitted intent, a refusal the last process could not
    record (``owed_receipts``) among it. ``debt``: an obligation set that gets, in the same transaction, a row for each
    ``not_started`` picker intent (its claim id, empty if prepared before). A start another work sent owes that work a
    letter, written with the verdict as well (``obligations.SENT_NOTES``). ``given_up``: the id, token, outcome, reason
    and detail of the one start the running supervisor's handler has left: settled with that cause when it was refused, or
    its record still proves that its admission never began; ``room``: the Project that handler had bound it to.
    ``answered``: its record already says what that letter would call unknown; ``told``: its sender was owed the same before."""
    from ouroboros.projects_registry import project_binding_for_task
    from ouroboros.store import StoreError
    from ouroboros.task_results import list_task_results

    report = {"not_started": [], "held": []}
    only, its_token, decision, *original = given_up or ("", "", "", "the program restarted before it was admitted")
    refused = {} if only else {token: entry for token, entry in owed_receipts(root).items() if "refused" in entry}
    for row in ([load_task_result(root, only, strict=True) or {}] if only else
                list_task_results(root, statuses=["requested"], strict=True)):
        tid = str(row.get("task_id") or row.get("id") or "")
        admission = row.get("promotion_admission") or {}
        if only and its_token == admission.get("routing_token"):
            unknown = decision == "unknown"
            replay = unknown and original[0] == "task_id_lookup_failed"
            if (admission.get("status") == "scheduled" or admission.get("queue_snapshot_persisted")
                    or replay and admission.get("status") in {"rejected", "not_started", "unconfirmed"}
                    or unknown and admission.get("status") == "emitted" and row.get("status") != "requested"):
                return {**report, "answered": [tid]}
            report["told"] = unknown and bool(admission.get("letter"))
        if (not tid or tid in protected or admission.get("status") != "emitted"
                or only and admission.get("routing_token") != its_token):
            continue
        token, intent = admission.get("routing_token"), row.get("promotion_intent") or {}
        its = refused.get(token)
        if its and its["id"] != tid:
            its = None
        outcome, cause, project_id = ("refused", its["refused"], str(its.get("room") or "")) if its else (
            decision, original, room)
        # A prepared start was bound to nothing; its handler, live or gone, knew what it bound. At boot, any other
        # admitting start can name only its own verified binding, never an older provisional project id.
        binding_error = ""
        if not (only or its) and admission.get("phase") != "prepared":
            try:
                project_id = str((project_binding_for_task(root, tid, strict=True) or {}).get("project_id") or "")
            except (StoreError, ValueError) as exc:
                project_id = ""
                binding_error = f"Its project binding could not be read ({type(exc).__name__}: {exc})."
        letters = {"not_started": start_letter(root, intent, *cause),
                   "unconfirmed": start_letter(root, intent, detail=binding_error,
                                               unknown="it stopped in the middle of admitting it"),
                   "emitted": start_letter(root, intent, *cause, unknown="its admission could not be confirmed"),  # ``given_up``
                   } if start_sender(intent) else {}

        def reconcile(current, _incoming):
            actual = current.get("promotion_admission") or {}
            if (current.get("status") != "requested" or actual != admission
                    or current.get("_admission_owner_token", token) != token
                    or (current.get("promotion_intent") or {}).get("routing_token", token) != token):
                return None
            unadmitted = ((actual.get("phase") == "prepared" or outcome == "refused") and bool(current.get("promotion_intent"))
                          and not any(current.get(key) for key in (
                              "admitted_dispatch", "admitted_dispatch_mark", "execution_owner", "started_at")))
            if only and not unadmitted:  # it may still land: only a boot, with every worker gone, may hold it
                return {"promotion_admission": {**actual, "letter": True}} if letters else None
            status = "not_started" if unadmitted else "unconfirmed"
            text = ("This work was not started. Retry explicitly with start_task using the saved promotion_intent."
                    if unadmitted else "Admission may have started. This intent is held for reconciliation; no automatic retry.")
            if binding_error and not unadmitted:
                text += f" {binding_error}"
            return {"status": "failed" if unadmitted else "requested", "result": text, "project_id": project_id,
                    **({"admission_outcome": "never_admitted"} if unadmitted else {}),
                    "reason_code": "promotion_not_started" if unadmitted else "promotion_admission_unknown",
                    "promotion_admission": {**actual, "status": status, "retry_available": unadmitted,
                                            "reconciled_at": utc_now_iso(),
                                            "detail": "".join(cause[1:]) if unadmitted else text,
                                            **({"reason": cause[0]} if unadmitted else
                                               {"reason": "project_binding_read_failed"} if binding_error else {}),
                                            **({"letter": True} if letters else {})}}  # its sender hears it by that alone

        def owe(txn, current, document):
            admission = document.get("promotion_admission") or {}
            intent = document.get("promotion_intent") or {}
            picker = admission.get("claim_id") or (  # a picker intent prepared before claim ids (base 275a31a5)
                intent.get("type") == "promote_chat_to_task" and intent.get("host_initiated") is True
                and intent.get("routed_from_main") is True and intent.get("client_message_id")
                and intent.get("source_ref"))
            if debt and admission.get("status") == "not_started" and picker:
                txn.put_row(debt, tid, {"claim_id": str(admission.get("claim_id") or "")})
            elif (letter := letters.get(admission.get("status"))) and not (current.get("promotion_admission") or {}).get("letter"):
                txn.put_row(SENT_NOTES, str(token), {"teller": start_sender(intent), "target": tid, "letter": letter})
            return document

        stored = write_task_result(root, tid, "requested", _field_projector=reconcile, strict_existing_dict=True,
                                   _last_word=owe)
        settled = (stored.get("promotion_admission") or {}).get("status")
        if settled in {"not_started", "unconfirmed"}:
            report["not_started" if settled == "not_started" else "held"].append(tid)
    if kept := {token: entry for token, entry in refused.items() if entry["id"] not in protected}:
        keep_receipts(root, settled=_settled_refusals(root, kept))
    return report

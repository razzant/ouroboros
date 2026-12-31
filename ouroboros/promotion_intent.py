"""Durable new-work intent before transport, and conservative boot reconciliation.

The task result is the existing receipt store. A prepared intent proves admission
has not begun. Once the supervisor claims admission, missing evidence is unknown;
recovery never emits an event or enqueues work. A start that did not land owes its
sender one letter (``start_letter``), handed over by ``supervisor.steering``.
"""

from __future__ import annotations

import json
from typing import Any

from ouroboros.obligations import SENT_NOTES
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.utils import utc_now_iso


def promotion_intent_notice(task_id: str, result: dict) -> str:
    """Expose pending/held/not-started intent through the existing result reader."""
    admission = result.get("promotion_admission") or {}
    status = admission.get("status")
    if status == "not_started":
        intent = result.get("promotion_intent") or {}
        by_name, name, room = (intent.get(key) for key in ("project_by_name", "project_name", "project_id"))
        unsaid, which = (("project_id",) if by_name else ()), ""  # the name chooses its id again
        if by_name is None and name and room:  # saved before a start said which of the two chose its room
            unsaid = ("project_name", "project_id")
            which = (f"This older record does not say whether project_name={json.dumps(name, ensure_ascii=False)} or "
                     f"project_id={json.dumps(room)} chose its room, so the call leaves both out. Add one: the name for the "
                     "Project called that now, or a new one; the id for that exact room under any name. ")
        arguments = {key: intent[key] for key in (
            "objective", "title", "expected_output", "project_id", "project_name", "claim_note", "workspace_root",
            "workspace", "source", "context_requires_self_body_docs", "context_requires_development", "reasoning_effort",
            "destination", "owner_quote", "owner_source", "model", "model_scope", "model_as_typed", "owner_words",
            "review_answer",
        ) if key in intent and key not in unsaid} | (
            {"mine": True} if intent.get("own_declared") is True else {})  # the declaration too
        return (f"Task {task_id}: not_started. No admission began. {which}An explicit retry is available: "
                f"start_task({json.dumps(arguments, ensure_ascii=False)}). Nothing restarts automatically.")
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
        return (f"The program cannot tell whether task {named} started: {unknown}{words}. "
                f"get_task_result({tid!r}) shows what is recorded.")
    return (f"Task {named} did not start{words}. "
            f"Its whole assignment is kept: get_task_result({tid!r}, authority_fields=['promotion_intent']).")


ACT_REFUSED = "act_refused"  # task metadata of a turn such a letter opened, with the act's token: it owes nobody words


def start_sender(intent: dict) -> str:
    """The work a start's letter goes back to; ``""`` for a start the host issued, which tells my human itself."""
    author = intent.get("objective_author")
    return "" if intent.get("host_initiated") or not isinstance(author, dict) else str(author.get("task_id") or "")


def letter_with_refusal(root: Any, event: dict, outcome: dict, reason: str, *, unknown: bool) -> Any:
    """The ``_last_word`` of a refused start's record: its sender is owed a letter in that same transaction, as with the
    boot's verdict, so a stop right after it loses nothing (``steering._read_rows``). None for a start the host sent."""
    if not (teller := start_sender(event)):
        return None
    detail = ": ".join(filter(None, (str(outcome.get(key) or "") for key in ("worker_pool_disabled_reason", "detail"))))
    row = {"teller": teller, "target": str(event.get("task_id") or ""), "ts": str(event.get("ts") or ""), "letter": start_letter(
        root, event, reason, detail, unknown="its admission could not be confirmed" if unknown else "")}

    def owe(txn: Any, _current: dict, document: dict) -> dict:
        txn.put_row(SENT_NOTES, str(event["routing_token"]), row)
        return document
    return owe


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


def reconcile_promotion_intents(root: Any, *, protected: set[str], debt: str = "", given_up: tuple = (),
                                room: str = "") -> dict:
    """At boot with prior workers proved gone: settle only proven unadmitted intent. ``debt``: an obligation set that
    gets, in the same transaction, a row for each ``not_started`` picker intent (its claim id, empty if prepared before).
    A start another work sent owes that work a letter, written with the verdict as well (``obligations.SENT_NOTES``).
    ``given_up``: the id, token, outcome, reason and detail of the one start the running supervisor's handler has left:
    settled with that cause when it was refused, or its record still proves that its admission never began; ``room``:
    the Project that handler had bound it to."""
    from ouroboros.projects_registry import project_binding_for_task
    from ouroboros.store import StoreError
    from ouroboros.task_results import list_task_results

    report = {"not_started": [], "held": []}
    only, its_token, outcome, *cause = given_up or ("", "", "", "the program restarted before it was admitted")
    for row in ([load_task_result(root, only, strict=True) or {}] if only else
                list_task_results(root, statuses=["requested"], strict=True)):
        tid = str(row.get("task_id") or row.get("id") or "")
        admission = row.get("promotion_admission") or {}
        if (not tid or tid in protected or admission.get("status") != "emitted"
                or only and admission.get("routing_token") != its_token):
            continue
        token, intent = admission.get("routing_token"), row.get("promotion_intent") or {}
        # A prepared start was bound to nothing; a live handler already knows what it bound. At boot, an admitting
        # start can name only its own verified binding, never an older provisional project id.
        project_id, binding_error = room, ""
        if not only and admission.get("phase") != "prepared":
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
            if (current.get("status") != "requested" or actual.get("status") != "emitted"
                    or actual.get("routing_token") != token):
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
                    "reason_code": "promotion_not_started" if unadmitted else "promotion_admission_unknown",
                    "promotion_admission": {**actual, "status": status, "retry_available": unadmitted,
                                            "reconciled_at": utc_now_iso(), "detail": text,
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
    return report

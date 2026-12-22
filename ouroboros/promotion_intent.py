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


def promotion_intent_notice(task_id: str, result: dict, *, refused: bool = False) -> str:
    """Expose pending/held/not-started intent through the existing result reader; ``refused``: a refused start's too,
    whose own result says why but not what was asked."""
    admission = result.get("promotion_admission") or {}
    status = admission.get("status")
    if status == "not_started" or refused and status == "rejected" and result.get("promotion_intent"):
        intent = result.get("promotion_intent") or {}
        arguments = {key: intent[key] for key in (
            "objective", "title", "expected_output", "project_id", "project_name", "workspace_root",
            "workspace", "source", "context_requires_self_body_docs", "context_requires_development", "reasoning_effort",
            "destination", "owner_quote", "owner_source", "model", "model_scope", "model_as_typed", "owner_words",
            "review_answer",
        ) if key in intent} | ({"mine": True} if intent.get("own_declared") is True else {})  # the declaration too
        why = ("not_started. No admission began." if status == "not_started" else
               f"not started ({admission.get('reason') or 'refused'})"
               + _refusal_words(intent, admission.get("reason"), admission.get("detail")) + ".")
        return (f"Task {task_id}: {why} An explicit retry is available: "
                f"start_task({json.dumps(arguments, ensure_ascii=False)}). Nothing restarts automatically.")
    if result.get("status") != "requested" or status not in {"emitted", "unconfirmed"}:
        return ""
    since = admission.get("prepared_at") or admission.get("emitted_at") or "unknown time"
    saved = "Its whole assignment is saved. " if result.get("promotion_intent") else "This is a legacy receipt. "
    if status == "emitted":
        return (f"Task {task_id}: queued since {since}, not started yet. {saved}If it is refused, that comes back to the "
                "work that started it. A new start_task creates a NEW task id.")
    return (f"Task {task_id}: admission pending since {since}. {saved}Admission is held for reconciliation. "
            f"Read get_task_result({task_id}) for its recorded outcome before an explicit retry; "
            "elapsed time alone cannot prove this work was not started. A new start_task creates a NEW task id.")


def _refusal_words(intent: dict, reason: Any, detail: Any = "") -> str:
    """``": <cause>[: <detail>]"`` of a refused start, in the words every tool result reads for its code."""
    from ouroboros.tools.control_routing import _cause_words

    reason, detail = str(reason or "").strip(), str(detail or "").strip().rstrip(".")
    return (_cause_words(reason, mine=intent.get("own_declared") is True) or (f": {reason}" if reason else "")) + (
        f": {detail}" if detail else "")


def start_letter(intent: dict, reason: Any = "", detail: Any = "", *, unknown: bool = False) -> str:
    """What the sender of a start hears when it did not land, or when nobody can tell (``unknown``)."""
    tid, title = str(intent.get("task_id") or ""), str(intent.get("title") or "")
    named = f'{tid} "{title}"' if title else tid
    if unknown:
        return (f"The program cannot tell whether task {named} started: it stopped in the middle of admitting it. "
                f"get_task_result({tid!r}) shows what is recorded.")
    return (f"Task {named} did not start{_refusal_words(intent, reason, detail)}. Nothing of it runs. "
            f"Its whole assignment is kept: get_task_result({tid!r}).")


ACT_REFUSED = "act_refused"  # task metadata of a turn such a letter opened, with the act's token: it owes nobody words


def told_in_its_room(metadata: Any, contract: Any = None) -> bool:
    """Whether a refusal that comes back after this work ended is told in the room it lived in: my human's own work only,
    not a place's, my own, a linked Ouroboros's letter or a live call. One rule for the promise in the tool's answer and
    for the letter that keeps it (``supervisor.steering``)."""
    from types import SimpleNamespace

    from ouroboros.consciousness_authority import is_consciousness_origin
    from ouroboros.dialogue_provenance import presence_caller_binding
    from ouroboros.task_carrier import is_live_call

    metadata = metadata if isinstance(metadata, dict) else {}
    return (presence_caller_binding(SimpleNamespace(task_metadata=metadata, task_contract=contract)) is None
            and not is_consciousness_origin(metadata) and not metadata.get("peer_letter")
            and not is_live_call({"metadata": metadata}))


def start_sender(intent: dict) -> str:
    """The work a start's letter goes back to; ``""`` for a start the host issued, which tells my human itself."""
    author = intent.get("objective_author")
    return "" if intent.get("host_initiated") or not isinstance(author, dict) else str(author.get("task_id") or "")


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
        project_id=str(intent.get("project_id") or ""), description=str(intent.get("objective") or ""),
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


def reconcile_promotion_intents(root: Any, *, protected: set[str], debt: str = "") -> dict:
    """At boot with prior workers proved gone: settle only proven unadmitted intent. ``debt``: an obligation set that
    gets, in the same transaction, a row for each ``not_started`` picker intent (its claim id, empty if prepared before).
    A start another work sent owes that work a letter, written with the verdict as well (``obligations.SENT_NOTES``)."""
    from ouroboros.task_results import list_task_results

    report = {"not_started": [], "held": []}
    for row in list_task_results(root, statuses=["requested"], strict=True):
        tid = str(row.get("task_id") or row.get("id") or "")
        admission = row.get("promotion_admission") or {}
        if not tid or tid in protected or admission.get("status") != "emitted":
            continue
        token, intent = admission.get("routing_token"), row.get("promotion_intent") or {}
        letters = {status: start_letter(intent, "the program restarted before it was admitted", unknown=status != "not_started")
                   for status in ("not_started", "unconfirmed")} if start_sender(intent) else {}

        def reconcile(current, _incoming):
            actual = current.get("promotion_admission") or {}
            if (current.get("status") != "requested" or actual.get("status") != "emitted"
                    or actual.get("routing_token") != token):
                return None
            unadmitted = (actual.get("phase") == "prepared" and bool(current.get("promotion_intent"))
                          and not any(current.get(key) for key in (
                              "admitted_dispatch", "admitted_dispatch_mark", "execution_owner", "started_at")))
            status = "not_started" if unadmitted else "unconfirmed"
            text = ("This work was not started. Retry explicitly with start_task using the saved promotion_intent."
                    if unadmitted else "Admission may have started. This intent is held for reconciliation; no automatic retry.")
            return {"status": "failed" if unadmitted else "requested", "result": text,
                    "reason_code": "promotion_not_started" if unadmitted else "promotion_admission_unknown",
                    "promotion_admission": {**actual, "status": status, "retry_available": unadmitted,
                                            "reconciled_at": utc_now_iso(), "detail": text}}

        def owe(txn, _current, document):
            admission = document.get("promotion_admission") or {}
            intent = document.get("promotion_intent") or {}
            picker = admission.get("claim_id") or (  # a picker intent prepared before claim ids (base 275a31a5)
                intent.get("type") == "promote_chat_to_task" and intent.get("host_initiated") is True
                and intent.get("routed_from_main") is True and intent.get("client_message_id")
                and intent.get("source_ref"))
            if debt and admission.get("status") == "not_started" and picker:
                txn.put_row(debt, tid, {"claim_id": str(admission.get("claim_id") or "")})
            elif letter := letters.get(admission.get("status")):
                txn.put_row(SENT_NOTES, str(token), {"teller": start_sender(intent), "target": tid, "letter": letter})
            return document

        stored = write_task_result(root, tid, "requested", _field_projector=reconcile, strict_existing_dict=True,
                                   _last_word=owe)
        settled = (stored.get("promotion_admission") or {}).get("status")
        if settled in {"not_started", "unconfirmed"}:
            report["not_started" if settled == "not_started" else "held"].append(tid)
    return report

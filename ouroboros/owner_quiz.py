"""Durable owner-quiz lifecycle projection (#Q-2b, the answer half of the
escalation channel).

This module owns everything quiz-lifecycle-specific — the asked/answered
projection in the task result, the request-id idempotent answer write, and
the terminal reconciliation — so the pinned surfaces (the escalate tool, the
decision ingress, ``supervisor/queue_transitions``) keep thin dispatch only,
mirroring ``ouroboros/owner_hurry.py``.

Shape inside the current task-store record (canonical drive root, exactly
like the hurry projection):

    "owner_quiz": {
        "<quiz_id>": {
            "quiz_id", "question", "options": [label, ...], "stake",
            "option_details"?: [detail, ...], "recommended_index"?: int,
            "assumption", "state": open|answered|expired_terminal|closed,
            "asked_at", "answered_at"?, "answered_index"?, "request_id"?,
            "comment"?, "attachments"?, "_attachment_route"?,
            "reconciled_at"?, "chat_id"?, "max_wait_minutes"?, "wait_for_answer"?, "wait_ended_at"?,
            "answered_after_terminal"?, "host_facts"?, "materials"?,
            "publication_chat_id"?, "publication_bound_at"?,
            "closed_reason"?, "closed_at"?, "closed_by_task_id"?, "discharged_at"?,
            "secret_request"?, "secret_save"?, "secret_outcome"?,
        }, ...
    }

``secret_*`` are an integration-secret request's typed metadata (``ouroboros/secret_requests.py``):
its answer is the host's ``secret_outcome``, written only by the protected form's endpoint, never an
option or comment; while ``secret_save`` says ``writing`` no other path may close the question. A
save after the task ended is recorded like a late answer, but never forwarded as the owner's message.

Expiry stays STRUCTURAL: ``reconcile_terminal`` runs on the task-done seam and
flips every still-open block to ``expired_terminal``; there is no host TTL. What
changed (owner decision В17a=A, which explicitly retired 30=A's "a quiz dies
with its author") is the fate of a LATE answer: the ingress may still record it
on an expired block (``record_answered(allow_expired=True)``), first answer
still wins, and the block keeps ``answered_after_terminal`` for audit. The
stored ``publication_chat_id`` is bound before exposure, so the answer goes to
the published card's chat even if the ask-time ``chat_id`` became stale, as an
ordinary owner message once its author is gone. That accepted message carries
the host's exact answer snapshot before the canonical block can be discharged.
The writers mutate ``owner_quiz`` and its paired terminal ``owner_wait`` via ``patch_document``
(never ``write_task_result`` — its status-regression guard can drop the
write), so concurrent terminal writers merge around it.
"""

from __future__ import annotations

import datetime
from typing import Any, Callable, Dict, List, NamedTuple, Optional

from ouroboros.quiz_input_facts import (
    OWNER_CLOSE_REASON as OWNER_CLOSE_REASON,
    PUBLICATION_WITNESSES as _PUBLICATION_WITNESSES,
    STATE_ANSWERED as STATE_ANSWERED,
    late_answer_message_id as late_answer_message_id,
    late_answer_owner_text as late_answer_owner_text,
    late_answer_ref as late_answer_ref,
    proven_publication as proven_publication,
)
from ouroboros.utils import machine_json, utc_now_iso
from ouroboros.task_store import patch_document

STATE_OPEN = "open"
STATE_EXPIRED_TERMINAL = "expired_terminal"
STATE_CLOSED = "closed"

# Admission bounds OPEN questions only. Accepted unanswered questions and
# unsettled delivery debt never compete with the bounded discharged history.
_QUIZ_CAP = 16

# The explicit closure facts every card view copies beside the answer facts.
CLOSURE_FIELDS = ("closed_reason", "closed_at", "closed_by_task_id", "closed_actor", "closed_request_id")
# A secret request's typed metadata, copied by every card view beside its lifecycle (``secret_requests.py``).
SECRET_FIELDS = ("secret_request", "secret_outcome", "secret_save")
# A closure note no room can show: its card left no row in readable, stable history.
DELIVERY_NO_TARGET = "no_target"
# The host's own act when it delivers a late answer; a Project room's other live roots hear the words as the room's context.
LATE_ANSWER_ROUTE_FACT = "Host fact: delivered in this room only; the host sent it to no work in another room."

def current_question(block: Any) -> bool:
    """Unanswered remains current after its author finishes, until explicit closure."""
    return isinstance(block, dict) and str(block.get("state") or STATE_OPEN) in {
        STATE_OPEN, STATE_EXPIRED_TERMINAL,
    }


def quiz_needs_retention(block: Any, address: tuple[str, str] | None = None) -> bool:
    """Canonical question or answer/closure still owing durable delivery evidence; a debt the
    owner removed from current questions (``delivery_dismissed``) is no longer current."""
    return isinstance(block, dict) and (current_question(block) or
        (isinstance(block.get("delivery"), dict) and not question_delivery_settled(block)
         and not delivery_dismissed(block) and not legacy_answer_without_delivery(block, address)))


def legacy_delivery_diagnostic(block: dict, address: tuple[str, str] | None = None) -> bool:
    """Untyped old failure, or the exact fresh-head refusal before ingress could send."""
    delivery = block.get("delivery")
    if not isinstance(delivery, dict) or delivery.get("state") != "owed":
        return False
    fields = {"state", "reason_code", "failed_at"}
    retry = {"attempts", "last_attempt_at", "next_retry_at"}
    reason = delivery.get("reason_code")
    if reason == "publication_address_unknown":
        if (not address or not all(address) or block.get("quiz_id") != address[1]
                or delivery.keys() != fields | retry | {"route", "msg_id", "recipient_task_id"}
                or (delivery["route"], delivery["msg_id"], delivery["recipient_task_id"])
                != ("fresh_head", late_answer_message_id(*address), "")):
            return False
    elif reason != "quiz_delivery_failed" or delivery.keys() not in (fields, fields | retry):
        return False
    try:
        datetime.datetime.fromisoformat(delivery["failed_at"])
        if "attempts" in delivery:
            if type(delivery["attempts"]) is not int or delivery["attempts"] < 1:
                return False
            for key in ("last_attempt_at", "next_retry_at"):
                datetime.datetime.fromisoformat(delivery[key])
    except (TypeError, ValueError):
        return False
    return True


def legacy_answer_without_delivery(block: dict, address: tuple[str, str] | None = None) -> bool:
    """A recorded old answer, optionally with a failed duplicate's diagnostic, grants no replay."""
    if (block.get("state") != STATE_ANSWERED or not isinstance(block.get("request_id"), str)
            or not block["request_id"].strip()
            or ("delivery" in block and not legacy_delivery_diagnostic(block, address))):
        return False
    try:
        datetime.datetime.fromisoformat(block.get("answered_at"))
    except (TypeError, ValueError):
        return False
    if "answered_index" in block:
        index, options = block["answered_index"], block.get("options")
        return type(index) is int and isinstance(options, list) and 0 <= index < len(options)
    return isinstance(block.get("comment"), str) and bool(block["comment"].strip())


def accepted_telegram_surface(block: Dict[str, Any]) -> Dict[str, str]:
    """The winning answer's native bot and private chat, distinct from its card's publication room."""
    surface = block.get("answer_surface") if block.get("answer_source") == "skill:telegram" else None
    if not isinstance(surface, dict) or surface.get("kind") != "telegram":
        return {}
    chat, bot = (str(surface.get(key) or "") for key in ("conversation_id", "bot_id"))
    if not (bot.isdigit() and chat.lstrip("-").isdigit()):  # as recorded by gateway.task_decision._answer_surface
        return {}
    return {"kind": "telegram", "conversation_id": chat, "bot_id": bot}


def delivery_dismissed(block: Any) -> bool:
    """The owner removed an accepted answer of unknown delivery from current questions: nothing
    was delivered or resent, and the answer, its unknown outcome and its history stay."""
    return isinstance(block, dict) and bool((block.get("delivery") or {}).get("dismissed_at"))


def question_delivery_settled(block: Any) -> bool:
    """Typed delivery is authority; the old discharge stamp is a legacy fallback. A closure note
    owed nowhere (``retire_closure_owed_nowhere``) is settled and never called delivered."""
    if not isinstance(block, dict):
        return False
    if (block.get("delivery") or {}).get("state") == DELIVERY_NO_TARGET:
        return True
    delivery = question_delivery_projection(block)
    return delivery["state"] == "delivered" if delivery else bool(block.get("discharged_at"))


def _delivery_debt(task_id: str, quiz_id: str, kind: str) -> Dict[str, Any]:
    return {"kind": kind, "state": "owed", "logical_id": f"quiz_{kind}:{task_id}:{quiz_id}",
            "attempts": 0, "next_retry_at": ""}


def question_delivery_projection(block: Any) -> Dict[str, str]:
    """Small factual UI view, without retry mechanics or internal error details."""
    delivery = block.get("delivery") if isinstance(block, dict) else None
    if not isinstance(delivery, dict) or delivery.get("kind") not in {"publication", "answer", "closure"}:
        return {}
    if delivery.get("state") not in {"owed", "delivered"}:
        return {}
    view = {"kind": delivery["kind"], "state": delivery["state"]}
    if delivery.get("reason_code"):
        view["reason_code"] = str(delivery["reason_code"])
    if delivery.get("dismissed_at"):
        view["dismissed"] = True
    return view


def question_delivery_now(block: Any) -> Dict[str, Dict[str, str]]:
    """``{"question_delivery": ...}`` of a question's current record, ``{}`` when it states none: what an
    answer or closure row's snapshot (frozen when it was written) shows in its place, as its question row does."""
    delivery = question_delivery_projection(block)
    return {"question_delivery": delivery} if delivery else {}


def record_answer_delivery_after_terminal(drive_root: Any, task_id: str, quiz_id: str) -> Dict[str, Any]:
    """The author settled before its recorded answer could be delivered; preserve that distinction."""
    def mutate(quizzes: Dict[str, Dict[str, Any]]) -> Any:
        block = quizzes.get(str(quiz_id))
        if (not block or block.get("state") != STATE_ANSWERED or question_delivery_settled(block)
                or block.get("answered_after_terminal") or block.get("delivery_after_terminal")):
            return _KEEP
        block["delivery_after_terminal"] = True
        return True

    return dict(_mutate_projection(drive_root, task_id, mutate).get(str(quiz_id)) or {})


def _owed_delivery(block: Any) -> Dict[str, Any]:
    delivery = block.get("delivery") if isinstance(block, dict) else None
    if not isinstance(delivery, dict) or delivery.get("state") != "owed" or delivery.get("dismissed_at"):
        return {}
    kind = delivery.get("kind")
    if (kind == "publication" and current_question(block)
            or (block.get("state"), kind) in ((STATE_ANSWERED, "answer"), (STATE_CLOSED, "closure"))):
        return delivery
    return {}


def quiz_delivery_due(block: Any, *, now: Optional[str] = None) -> bool:
    """Current addressed debt only; the retained chat history is never polled. A debt waiting
    on a fact no retry supplies stays owed and current without automatic attempts: an answer or
    closure address only an import can bind (due again once bound), or an accepted late answer
    whose dispatch witness ended with its process (``late_answer_delivery_unknown``)."""
    if not (delivery := _owed_delivery(block)):
        return False
    reason = delivery.get("reason_code")
    if reason == "late_answer_delivery_unknown" or (
            reason == "publication_address_unknown" and delivery.get("kind") != "publication"
            and "publication_chat_id" not in block):
        return False
    after = str(delivery.get("next_retry_at") or "")
    try:
        return not after or datetime.datetime.fromisoformat(after) <= datetime.datetime.fromisoformat(now or utc_now_iso())
    except (TypeError, ValueError):
        return True  # a corrupt retry stamp cannot erase the underlying obligation


def question_waits(document: Any, *, now: str) -> tuple:
    """What a task's retained questions wait on when none is due at NOW: ``(waits, due_at)``.

    ``owner_answer`` for a current question (open or ``expired_terminal``: only the owner's
    answer or closure moves it, В17a=A), an owed delivery's own typed reason (``delivery_retry``
    without one), and the earliest persisted retry instant that alone keeps a debt from being due.
    """
    waits, due = set(), []
    quizzes = document.get("owner_quiz") if isinstance(document, dict) else None
    for quiz_id, block in quizzes.items() if isinstance(quizzes, dict) else ():
        if not quiz_needs_retention(block, (str(document.get("task_id") or ""), quiz_id)):
            continue
        if current_question(block):
            waits.add("owner_answer")
        delivery = block.get("delivery") if isinstance(block.get("delivery"), dict) else {}
        if (delivery and not legacy_delivery_diagnostic(block)
                and not question_delivery_settled(block) and not delivery_dismissed(block)):
            waits.add(str(delivery.get("reason_code") or "delivery_retry"))
            when = str(delivery.get("next_retry_at") or "")
            if when and quiz_delivery_due(block, now=when):
                due.append(when)
    return sorted(waits) or ["nothing_owed"], min(due, key=_utc) if due else None


def _utc(value: str) -> datetime.datetime:
    stamp = datetime.datetime.fromisoformat(value)
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=datetime.timezone.utc)


def claim_quiz_delivery(drive_root: Any, task_id: str, quiz_id: str, *, force: bool = False) -> Dict[str, Any]:
    """Persist a bounded retry window BEFORE effects, also surviving a worker crash.

    No retry-count ceiling erases debt. Automatic attempts back off from 30 seconds
    to one hour; a deliberate owner retry may request the same canonical effect now.
    """
    claimed: Dict[str, Any] = {}
    now = utc_now_iso()

    def mutate(quizzes: Dict[str, Dict[str, Any]]) -> Any:
        block = quizzes.get(str(quiz_id))
        delivery = _owed_delivery(block)
        if not delivery or (not force and not quiz_delivery_due(block, now=now)):
            return _KEEP
        attempts = max(0, int(delivery.get("attempts") or 0)) + 1
        delay = min(3600, 30 * 2 ** min(attempts - 1, 7))
        block["delivery"] = {**delivery, "attempts": attempts, "last_attempt_at": now,
                             "next_retry_at": (datetime.datetime.fromisoformat(now) + datetime.timedelta(seconds=delay)).isoformat()}
        claimed.update(block)
        return True

    _mutate_projection(drive_root, task_id, mutate)
    return claimed


def record_quiz_delivery_failure(drive_root: Any, task_id: str, quiz_id: str, reason: str) -> None:
    """Record a failure on existing typed debt; failure alone never authorizes delivery."""
    def mutate(quizzes: Dict[str, Dict[str, Any]]) -> Any:
        block = quizzes.get(str(quiz_id))
        if not (delivery := _owed_delivery(block)):
            return _KEEP
        block["delivery"] = {**delivery, "reason_code": str(reason), "failed_at": utc_now_iso()}
        return True

    _mutate_projection(drive_root, task_id, mutate)


def mark_quiz_history_written(drive_root: Any, task_id: str, quiz_id: str, receipt: str = "history_at",
                              source_row: Optional[dict] = None) -> None:
    """Strict history append receipt; retries no longer fold history to find this fact.
    ``mailbox_at``: the live author's mailbox holds the answer or closure, which neither a
    retry nor the late path repeats while the history row alone stays owed."""
    def mutate(quizzes: Dict[str, Dict[str, Any]]) -> Any:
        block = quizzes.get(str(quiz_id))
        if not block:
            return _KEEP
        delivery = dict(block.get("delivery") or {})
        if delivery.get(receipt):
            return _KEEP
        delivery[receipt] = utc_now_iso()
        if source_row is not None:
            delivery["answer_row"] = dict(source_row)
        block["delivery"] = delivery
        return True

    _mutate_projection(drive_root, task_id, mutate)


def mark_published(drive_root: Any, task_id: str, quiz_id: str) -> None:
    """Only the strict publication writer records that the ask reached durable chat."""
    def mutate(quizzes: Dict[str, Dict[str, Any]]) -> Any:
        block = quizzes.get(str(quiz_id))
        if not block or block.get("published_at"):
            return _KEEP
        stamp = utc_now_iso()
        block["published_at"] = stamp
        delivery = dict(block.get("delivery") or {})
        if delivery.get("kind") == "publication":
            delivery.update(state="delivered", delivered_at=stamp)
            delivery.pop("reason_code", None)
            block["delivery"] = delivery
        return True

    _mutate_projection(drive_root, task_id, mutate)


_KEEP = object()


def _projection(raw: Any) -> Dict[str, Dict[str, Any]]:
    """The ``owner_quiz`` map as its writer reads it: only object entries are questions."""
    return {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)} if isinstance(raw, dict) else {}


def asked_or_full(drive_root: Any, task_id: str, quiz_id: str) -> bool:
    """Whether ``record_asked`` would keep no new words for ``quiz_id``, read as its transaction reads the row: a row
    another schema owns refuses (``require_writable_task_result_schema``), it meets the id as already asked, or the
    open questions are at their cap (``open_quiz_cap``). An unreadable or refused record raises before anything is
    repaired or registered: a store's error is the ask's own refusal (``QUIZ_MEMBERSHIP_UNAVAILABLE``), so a retry
    reads again."""
    from ouroboros.task_results import require_writable_task_result_schema
    from ouroboros.task_store import read_document

    document = read_document(drive_root, str(task_id)) or {}
    require_writable_task_result_schema(document)
    quizzes = _projection(document.get("owner_quiz"))
    return bool(quizzes.get(str(quiz_id))) or sum(
        1 for row in quizzes.values() if str(row.get("state") or STATE_OPEN) == STATE_OPEN) >= _QUIZ_CAP


# A queue put can outlive its worker. Only the receiving stack and the server
# holding its receipt can settle the question before the card write lands.
_DELIVERED: dict[str, dict] = {}


def delivered_wait(token: str, receipt: dict | None) -> None:
    if receipt:
        _DELIVERED[token] = receipt
    else:
        _DELIVERED.pop(token, None)


def request_quiz_wait(ctx, quiz_id, bound=None):
    """Required cards in one batch share the last one's wait and absolute bound."""
    from ouroboros.deadline_utils import utc_now

    minutes = int(bound or 0)
    deadline = (utc_now() + datetime.timedelta(minutes=minutes)).isoformat() if minutes else ""
    batch = getattr(ctx, "_waiting_questions", {})
    batch.pop(quiz_id, None)
    batch[quiz_id] = (deadline, minutes)
    ctx._waiting_questions = batch
    ctx._owner_wait_requested = quiz_id
    ctx._owner_wait_deadline_at, ctx._owner_wait_max_minutes = batch[quiz_id]


def withdraw_quiz_wait(ctx, quiz_id):
    """A question withdrawn within the batch cannot erase another question's wait."""
    batch = getattr(ctx, "_waiting_questions", {})
    batch.pop(quiz_id, None)
    if getattr(ctx, "_owner_wait_requested", "") == quiz_id:
        ctx._owner_wait_requested = next(reversed(batch), "")
        ctx._owner_wait_deadline_at, ctx._owner_wait_max_minutes = batch.get(ctx._owner_wait_requested, ("", 0))


def wait_questions(wait):
    """Only cards named by this park. Older parks name one."""
    return tuple(wait.get("quiz_ids") or ([wait["quiz_id"]] if wait.get("quiz_id") else []))


def quiz_grant(wait, token):
    """The address of one grant, independent of its cause and of the lifetime clock."""
    return {"wait_id": wait["wait_id"], "resume_grant_id": token,
            "source_ref": wait.get("source_ref"), "task_attempt": wait.get("task_attempt"),
            "quiz_ids": list(wait_questions(wait))}


def matches_quiz_grant(wait, receipt):
    return bool(isinstance(receipt, dict) and wait.get("state") == "resumed" and wait.get("wait_ended_at")
                and not receipt.get("paused") and not str(wait.get("resume_reason") or "").startswith("control:")
                and wait.get("quiz_id") and wait.get("wait_id") == receipt.get("wait_id")
                and wait.get("resume_grant_id") and wait["resume_grant_id"] == receipt.get("resume_grant_id")
                and all(receipt[key] == wait.get(key) for key in ("task_attempt", "source_ref") if key in receipt)
                and ("quiz_ids" not in receipt or receipt["quiz_ids"] == list(wait_questions(wait))))


def wait_for_display(wait, quizzes, *, quiz_id=None):
    """A pooled grant prevents replay immediately. Only its question's matching
    end proves a return to readers of that snapshot, even in another process.
    Direct and older waits have no grant token. A control alone proves no return."""
    public = {key: value for key, value in wait.items() if key not in ("resume_grant_id", "quiz_ids")}
    cards = quizzes if isinstance(quizzes, dict) else {}
    ids = (quiz_id,) if quiz_id else wait_questions(wait)
    # The last card sets the bound, but an answer can leave an earlier card waiting.
    if not quiz_id and len(ids) > 1:
        for qid in reversed(ids):
            if isinstance(card := cards.get(qid), dict) and card.get("state") == STATE_OPEN:
                public["quiz_id"] = qid
                if qid != wait.get("quiz_id"):
                    public.pop("resume_reason", None)  # the other card's answer is not this one's
                break
    if (not wait.get("quiz_id") or wait.get("state") != "resumed"
            or "resume_grant_id" not in wait and not str(wait.get("resume_reason") or "").startswith("control:")):
        return public
    ended = wait.get("wait_ended_at")
    if ended and any(isinstance(card := cards.get(qid), dict) and card.get("wait_ended_at") == ended
                     and card.get("reconciled_at") != ended for qid in ids):
        return public
    block = cards.get(quiz_id or public["quiz_id"])
    for key in ("state", "resume_reason", "wait_ended_at"):
        public.pop(key, None)
    if isinstance(block, dict) and block.get("state") == STATE_OPEN:
        public["state"] = "waiting"
    return public


def project_wait_end(quizzes, wait, received_grant=None):
    """Carry the granted end into its still-open question before a decision
    or another park can overtake the announcement. Both share one task row."""
    if not isinstance(wait, dict) or wait.get("state") != "resumed" or not wait.get("wait_ended_at"):
        return
    token = wait.get("resume_grant_id")
    if (matches_quiz_grant(wait, received_grant)
            or isinstance(token, str) and matches_quiz_grant(wait, _DELIVERED.get(token))
            or "resume_grant_id" not in wait and not str(wait.get("resume_reason") or "").startswith("control:")):
        return end_open_questions(quizzes, wait_questions(wait), wait["wait_ended_at"])


def end_open_questions(quizzes, ids, stamp):
    return [qid for qid in ids if _end_wait(quizzes.get(qid), stamp)]


def _end_wait(block, stamp):
    if isinstance(block, dict) and block.get("state") == STATE_OPEN and block.pop("wait_for_answer", None):
        block["wait_ended_at"] = stamp
        return True
    return False


def _mutate_projection(
    drive_root: Any, task_id: str,
    mutator: Callable[[Dict[str, Dict[str, Any]]], Any], *, last_word=None, settle_wait=False, received_grant=None,
    expected_grant_id="",
) -> Dict[str, Dict[str, Any]]:
    """Locked writer for the ``owner_quiz`` key only (hurry idiom).

    ``mutator(quizzes)`` mutates the dict in place and returns ``_KEEP`` to
    abort (file untouched) or anything else to commit. Returns the post-write
    (or pre-write, on abort) quizzes view.
    """
    from ouroboros.task_results import (
        require_writable_task_result_schema,
        stamp_task_result_schema,
    )

    view: Dict[str, Dict[str, Any]] = {}

    def _mutate(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        view.clear()
        # ABI 7.0 (hurry idiom): never write over a row another schema owns;
        # every write stamps the row (stamp-on-write, not a converter).
        require_writable_task_result_schema(current)
        if expected_grant_id:
            wait = current.get("owner_wait")
            if (not isinstance(wait, dict) or wait.get("state") != "resumed"
                    or wait.get("resume_grant_id") != expected_grant_id
                    or expected_grant_id in _DELIVERED and not matches_quiz_grant(wait, _DELIVERED.get(expected_grant_id))):
                return None
        raw = current.get("owner_quiz")
        quizzes = _projection(raw)
        if settle_wait:
            project_wait_end(quizzes, current.get("owner_wait"), received_grant)
        outcome = mutator(quizzes)
        if outcome is _KEEP:
            view.update(quizzes)
            return None
        if len(quizzes) > _QUIZ_CAP:
            from ouroboros.secret_requests import keep_allow_card  # D09 -> D14 stays lazy (domains.toml)

            wait = current.get("owner_wait") or {}
            paired_wait = str(wait.get("quiz_id") or "") if wait.get("state") == "waiting" else ""
            discharged = sorted(
                (key for key, block in quizzes.items()
                 if key != paired_wait and not (
                     quiz_needs_retention(block, (task_id, key)) or keep_allow_card(block) or block.get("computer_offer"))),
                key=lambda key: str(quizzes[key].get("asked_at") or ""),
            )
            for key in discharged[:max(0, len(quizzes) - _QUIZ_CAP)]:
                quizzes.pop(key, None)
        opaque = {key: value for key, value in raw.items() if not isinstance(value, dict)} if isinstance(raw, dict) else {}
        view.update(quizzes)
        return stamp_task_result_schema({**current, "owner_quiz": {**opaque, **quizzes}})

    patch_document(drive_root, str(task_id), _mutate, last_word=last_word)
    return view


class ComputerOffer(NamedTuple):
    """A host-authored operation address; JSON tool arguments cannot construct it."""
    fingerprint: str


def record_asked(
    drive_root: Any, task_id: str, *,
    quiz_id: str, question: str, options: List[str],
    stake: str = "", assumption: str = "",
    wait_for_answer: bool = False,
    option_details: Optional[List[str]] = None,
    recommended_index: Optional[int] = None,
    chat_id: Optional[int] = None,
    max_wait_minutes: Optional[int] = None,
    host_facts: str = "",
    materials: Optional[List[Dict[str, Any]]] = None,
    reply_to: Optional[Dict[str, Any]] = None,
    presence_contact: Optional[Dict[str, Any]] = None,
    request_fingerprint: str = "",
    received_grant: Optional[dict] = None,
    secret_request: Optional[Dict[str, Any]] = None,
    _computer_offer: Optional[ComputerOffer] = None,
) -> Dict[str, Any]:
    """Worker-side projection write at ask time.

    The stored option labels are the ingress's validation authority: an
    ``option_index`` outside this list is refused, and the answer echoes the
    verbatim label back to the asking task.

    ``chat_id`` is the asker's proposed chat. Before exposure the publication
    writer binds ``publication_chat_id`` and its evidence; only that proven
    address can receive a late answer, including after Project conversion.
    ``max_wait_minutes`` records the bound a
    waiting asker chose, so replay can say what the task waited for.
    ``host_facts`` is the host-written sentence the card shows under the
    question (asking task, how its run started, the owner's last message in
    the chat); stored only when non-empty. ``secret_request`` (metadata only) makes the
    question an integration-secret request answered through its protected form alone."""
    if option_details is not None and (
        not isinstance(option_details, list) or len(option_details) != len(options)
        or not all(isinstance(value, str) for value in option_details)
    ):
        raise ValueError("option_details must preserve the labels' length and order")
    from ouroboros.delegate_reply import normalize_reply_to

    reply_to = normalize_reply_to(reply_to)
    stamp = utc_now_iso()
    block = {
        "quiz_id": str(quiz_id), "question": str(question or ""),
        "options": [str(label) for label in options],
        **({"option_details": list(option_details)} if option_details is not None else {}),
        **({"recommended_index": int(recommended_index)} if isinstance(recommended_index, int) else {}),
        "stake": str(stake or ""), "assumption": str(assumption or ""),
        "state": STATE_OPEN, "asked_at": stamp,
        "delivery": _delivery_debt(task_id, quiz_id, "publication"),
        **({"wait_for_answer": True} if wait_for_answer else {}),
        **({"chat_id": int(chat_id)} if isinstance(chat_id, int) and not isinstance(chat_id, bool) else {}),
        **({"max_wait_minutes": int(max_wait_minutes)}
           if isinstance(max_wait_minutes, int) and not isinstance(max_wait_minutes, bool) else {}),
        **({"host_facts": str(host_facts)} if str(host_facts or "") else {}),
        **({"materials": [dict(ref) for ref in materials]} if materials else {}),
        **({"reply_to": reply_to} if reply_to else {}),
        **({"presence_contact": dict(presence_contact)} if presence_contact else {}),
        **({"request_fingerprint": request_fingerprint} if request_fingerprint else {}),
        **({"secret_request": dict(secret_request)} if secret_request else {}),
        **({"computer_offer": _computer_offer.fingerprint} if type(_computer_offer) is ComputerOffer else {}),
    }

    refused: Dict[str, str] = {}

    def _mutator(quizzes: Dict[str, Dict[str, Any]]) -> Any:
        if prior := quizzes.get(str(quiz_id)):
            if (request_fingerprint and prior.get("request_fingerprint") != request_fingerprint
                    or prior.get("computer_offer") != block.get("computer_offer")):
                refused["reason"] = "request_id_conflict"
            elif wait_for_answer and prior.get("wait_ended_at") and prior.get("state") == STATE_OPEN:
                refused["reason"] = "wait_ended"
            return _KEEP  # asked once; a redelivery never resets an answer
        open_count = sum(
            1 for row in quizzes.values()
            if str(row.get("state") or STATE_OPEN) == STATE_OPEN
        )
        if open_count >= _QUIZ_CAP:
            # Refuse the ask instead of letting the cap evict an OPEN block:
            # an evicted open card would stay clickable in chat but 404 on
            # answer. The asker already carries an assumption to proceed on.
            refused["reason"] = "open_quiz_cap"
            return _KEEP
        quizzes[str(quiz_id)] = block
        return True

    from ouroboros.store import StoreError
    try:
        # The ask and its ``owner_questions`` flag commit in one store transaction.
        view = _mutate_projection(drive_root, task_id, _mutator, settle_wait=True, received_grant=received_grant)
    except StoreError:
        return {"refused": "owner_questions_unavailable"}
    if refused:
        return {"refused": refused["reason"]}
    return dict(view.get(str(quiz_id)) or block)


def record_publication(drive_root: Any, task_id: str, quiz_id: str, chat_id: int, *, evidence: str = "pre_exposure",
                       expected_block: Optional[dict] = None) -> Dict[str, Any]:
    """Bind the final publication destination before exposing any card.

    The first durable address wins across stale queued events and task rebinding.
    The original ``chat_id`` remains ask-time provenance, never delivery authority.
    """
    if not isinstance(chat_id, int) or isinstance(chat_id, bool):
        raise ValueError("quiz publication requires an integer chat_id")
    if evidence not in _PUBLICATION_WITNESSES:
        raise ValueError("quiz publication requires a strict pre-exposure or exact history witness")

    def mutate(quizzes: Dict[str, Dict[str, Any]]) -> Any:
        block = quizzes.get(str(quiz_id))
        if (block is None or "publication_chat_id" in block
                or (expected_block is not None and machine_json(block) != machine_json(expected_block))):
            return _KEEP
        block.update(publication_chat_id=chat_id, publication_bound_at=utc_now_iso(),
                     publication_evidence=evidence)
        return True

    return dict(_mutate_projection(drive_root, task_id, mutate).get(str(quiz_id)) or {})


def dismiss_unknown_delivery(drive_root: Any, task_id: str, *, quiz_id: str, request_id: str) -> Dict[str, Any]:
    """The owner removes an accepted late answer whose dispatch witness was lost
    (``late_answer_delivery_unknown``) from current questions. The record keeps the answer, the
    unknown outcome and the removal (time, request); it is never marked delivered, never an
    approval, and nothing is resent. Idempotent: an already removed debt answers as a duplicate."""
    outcome: Dict[str, Any] = {}

    def mutate(quizzes: Dict[str, Dict[str, Any]]) -> Any:
        block = quizzes.get(str(quiz_id))
        if not block:
            outcome.update(ok=False, error="quiz_not_found")
            return _KEEP
        delivery = dict(block.get("delivery") or {})
        if delivery.get("dismissed_at"):
            outcome.update(ok=True, duplicate=True, state=block.get("state"), block=dict(block))
            return _KEEP
        if (block.get("state") != STATE_ANSWERED or question_delivery_settled(block)
                or delivery.get("state") != "owed" or delivery.get("reason_code") != "late_answer_delivery_unknown"):
            outcome.update(ok=False, error="delivery_not_unknown", state=block.get("state"), block=dict(block))
            return _KEEP
        delivery.update(dismissed_at=utc_now_iso(), dismissed_request_id=str(request_id))
        block["delivery"] = delivery
        outcome.update(ok=True, duplicate=False, state=STATE_ANSWERED, block=dict(block))
        return True

    _mutate_projection(drive_root, task_id, mutate)
    return outcome


def retire_closure_owed_nowhere(drive_root: Any, task_id: str, quiz_id: str, *, verdict: dict,
                                expected_block: dict) -> bool:
    """An explicit closure whose card no room shows (the publication import found no witness in
    readable, stable history) owes its note nowhere: the debt becomes ``no_target`` with
    ``no_publication_target``, never ``delivered`` and never a guessed room; the closed record
    stays. Only a closure whose attempt already found no address qualifies, once its author's letter is
    settled: none is owed (the owner did not close it), it was written (``mailbox_at``), or no work can
    ever hold it (the author's result is truly terminal, a status that never turns back). An answer keeps
    its debt."""
    from ouroboros.obligations import gap_holds
    from ouroboros.task_result_schema import task_result_schema_refusal

    key = f"question:{task_id}:{quiz_id}"
    retired: List[str] = []
    letter_owed: List[bool] = []

    def mutate(quizzes: Dict[str, Dict[str, Any]], author_gone: bool = False) -> Any:
        block = quizzes.get(str(quiz_id))
        delivery = (block or {}).get("delivery")
        if (not block or block.get("state") != STATE_CLOSED or "publication_chat_id" in block
                or not isinstance(delivery, dict) or delivery.get("publication_pending")
                or machine_json(block) != machine_json(expected_block)
                or (delivery.get("kind"), delivery.get("state"), delivery.get("reason_code"))
                != ("closure", "owed", "publication_address_unknown")):
            return _KEEP
        if not (author_gone or block.get("closed_actor") != "owner" or delivery.get("mailbox_at")):
            letter_owed.append(True)
            return _KEEP
        block["delivery"] = {**delivery, "state": DELIVERY_NO_TARGET,
                             "reason_code": "no_publication_target", "retired_at": utc_now_iso()}
        return True

    def last_word(txn, current, updated):
        if (current.get("task_id") != task_id or task_result_schema_refusal(current)
                or not gap_holds(txn, key, verdict)):
            return None
        txn.delete_row("unknowns", key)  # same transaction as the current closure's no_target fact
        retired.append(quiz_id)
        return updated

    _mutate_projection(drive_root, task_id, mutate, last_word=last_word)
    if letter_owed and _result_truly_terminal(drive_root, task_id):
        _mutate_projection(drive_root, task_id, lambda quizzes: mutate(quizzes, author_gone=True), last_word=last_word)
    return bool(retired)


def _result_truly_terminal(drive_root: Any, task_id: str) -> bool:
    """A truly terminal result never runs again, so no closure letter can reach it; an unreadable one keeps the debt."""
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, load_task_result

    try:
        result = load_task_result(drive_root, task_id, strict=True) or {}
    except Exception:
        return False
    return str(result.get("status") or "") in _TRULY_TERMINAL_STATUSES


def mark_discharged(drive_root: Any, task_id: str, quiz_id: str) -> Dict[str, Any]:
    """After durable answer delivery or closure evidence, permit bounded history GC."""
    discharged: Dict[str, Any] = {}
    def mutate(quizzes: Dict[str, Dict[str, Any]]) -> Any:
        block = quizzes.get(str(quiz_id))
        if not block or current_question(block) or question_delivery_settled(block):
            return _KEEP
        block["discharged_at"] = utc_now_iso()
        delivery = dict(block.get("delivery") or {})
        delivery.update(state="delivered", delivered_at=block["discharged_at"])
        delivery.pop("reason_code", None)
        block["delivery"] = delivery
        discharged.update(block)
        return True

    _mutate_projection(drive_root, task_id, mutate)
    return discharged


def record_closed(
    drive_root: Any, task_id: str, *, quiz_id: str, reason: str, actor_task_id: str = "",
    actor: str = "model", request_id: str = "", secret_outcome: Optional[Dict[str, Any]] = None,
    mail_route: Optional[Dict[str, str]] = None, received_grant: Optional[dict] = None,
) -> Dict[str, Any]:
    """The owner closes any unanswered question; a model closes its own, a recorded Continue/retry
    predecessor's, or a question whose task already finished (``expired_terminal``), always with
    its own explanation. A question a live task still owns stays its own line's or the owner's.

    Same Project membership, shared folders and prose never grant this authority.
    Closure is not an owner answer and never carries an answer index or approval.

    A secret request's save claim (``secret_save.state == writing``) refuses every closure but the
    owner's cancel, which passes its typed ``secret_outcome`` from under the settings lock.

    ``mail_route`` (``question_answers.closure_route``): the one admitted Continue reading now and its mail store,
    pinned in this winning close's ``delivery`` before any letter goes there, when the owner closes a card shown in
    chat. Only the first win pins; a repeat, a model's closure, a secret request and an older record carry none.
    """
    reason = str(reason or "")
    if actor == "owner" and not reason.strip():
        reason = OWNER_CLOSE_REASON
    if not reason.strip():
        return {"ok": False, "error": "close_reason_required"}
    if actor not in {"owner", "model"}:
        return {"ok": False, "error": "close_actor_invalid"}
    # Authority beyond the author's line covers only a finished task's question (checked under the lock).
    own_line = actor != "model" or question_task_owned_by(drive_root, task_id, actor_task_id)
    request_id = str(request_id or (f"model-close:{actor_task_id}:{quiz_id}" if actor == "model" else ""))
    if not request_id:
        return {"ok": False, "error": "request_id_required"}
    outcome: Dict[str, Any] = {}
    route = {key: str(mail_route[key]) for key in ("recipient_task_id", "recipient_drive")
             if isinstance(mail_route, dict) and mail_route.get(key)}

    def mutate(quizzes: Dict[str, Dict[str, Any]]) -> Any:
        block = quizzes.get(str(quiz_id))
        if not block:
            outcome.update(ok=False, error="quiz_not_found")
            return _KEEP
        if block.get("state") == STATE_CLOSED:
            duplicate = block.get("closed_request_id") == request_id and block.get("closed_actor", "model") == actor
            outcome.update(ok=duplicate, duplicate=duplicate, state=STATE_CLOSED, block=dict(block),
                           **({} if duplicate else {"error": "quiz_closed"}))
            return _KEEP
        if not current_question(block):
            outcome.update(ok=False, error="quiz_already_answered", state=block.get("state"), block=dict(block))
            return _KEEP
        if not own_line and block.get("state") != STATE_EXPIRED_TERMINAL:
            outcome.update(ok=False, error="question_not_owned", state=block.get("state"), block=dict(block))
            return _KEEP
        if (block.get("secret_save") or {}).get("state") == "writing" and secret_outcome is None:
            outcome.update(ok=False, error="secret_save_in_progress", state=block.get("state"), block=dict(block))
            return _KEEP
        delivery = block.get("delivery") or {}
        pending_publication = delivery.get("kind") == "publication" and delivery.get("state") == "owed"
        block.update(state=STATE_CLOSED, closed_at=utc_now_iso(), closed_reason=reason,
                     closed_actor=actor, closed_request_id=request_id,
                     delivery=_delivery_debt(task_id, quiz_id, "closure"))
        if pending_publication and "publication_chat_id" not in block:
            block["delivery"]["publication_pending"] = True
        if actor == "model":
            block["closed_by_task_id"] = str(actor_task_id)
        if secret_outcome is not None:
            block["secret_outcome"] = dict(secret_outcome)
        if (len(route) == 2 and actor == "owner" and secret_outcome is None and not block.get("secret_request")
                and block.get("published_at")):
            block["delivery"].update(route)  # pinned by this first win, before any letter goes there
        outcome.update(ok=True, state=STATE_CLOSED, duplicate=False, block=dict(block))
        return True

    _mutate_projection(drive_root, task_id, mutate, settle_wait=True, received_grant=received_grant)
    return outcome


def question_task_owned_by(drive_root: Any, task_id: str, actor_task_id: str) -> bool:
    """Author authority through recorded Continue claims and host retry attempts."""
    from ouroboros.owner_continue import recorded_continuation
    from ouroboros.task_results import load_task_result, resolve_task_lineage

    current, seen = str(actor_task_id or ""), set()
    while current and current not in seen:
        seen.add(current)
        if current == task_id or recorded_continuation(drive_root, task_id, current):
            return True
        try:
            row = load_task_result(drive_root, current, strict=True) or {}
        except (OSError, ValueError):
            return False
        lineage = resolve_task_lineage(
            current, metadata=row.get("metadata"), root_task_id=row.get("root_task_id"),
            parent_task_id=row.get("parent_task_id"), delegation_role=row.get("delegation_role"),
            original_task_id=row.get("original_task_id"), timeout_retry_from=row.get("timeout_retry_from"),
        )
        if not lineage["is_retry_root_attempt"]:
            return False
        current = lineage["original_task_id"]
    return False


def record_answered(
    drive_root: Any, task_id: str, *,
    quiz_id: str, option_index: Optional[int], request_id: str, comment: str = "",
    allow_expired: bool = False, attachments: Optional[List[Dict[str, Any]]] = None,
    attachment_route: Optional[Dict[str, Any]] = None, reply_excerpt: Optional[Dict[str, Any]] = None,
    answer_source: str = "web", answer_surface: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Ingress-side answer write — request-id idempotent, first answer wins (``answer_surface``: the Telegram bot and
    chat the bundled bridge relayed it from, where its late answer's turn replies; ``chat_references``).

    ``option_index=None`` is the owner's OWN answer: none of the offered
    options was taken, so no ``answered_index`` is written at all (a stored 0
    would read as "chose the first option" on every later replay) and the
    verbatim ``comment`` carries the answer. ``attachments``: the measured refs of the
    file the bundled bridge's Reply carried (``chat_uploads``), stored with this winner only;
    a file alone is an answer without words. ``attachment_route``: the native recipient that
    acceptance confirmed for it (``vision_media_recipient``), host-only and kept beside it: every
    delivery and retry restores this one and none resolves another. ``reply_excerpt``: the part of the
    card their Reply quotes (``answer_facts.quoted_part``); alone it answers nothing.

    ``allow_expired`` admits the LATE answer (В17a=A): a structurally expired
    card of a finished task is still answerable, and the accepted block carries
    ``answered_after_terminal`` so replay can tell it from an answer the asking
    task itself received. First-wins is untouched — an already ``answered``
    block stays a refusal on any other ``request_id``.

    The answer frame keeps a required wait distinct from proceeding under an
    assumption. Terminal reconciliation retires the live flag, so its matching
    wait-ended/reconciled stamps preserve that distinction for late answers.
    Every surface settles the card on ``answered`` regardless of wait facts.

    Returns ``{"ok", "state", "duplicate", "error", "block"}``:
    - unknown quiz_id → ``error="quiz_not_found"``;
    - open (or expired with ``allow_expired``) + valid index (or no index +
      comment) → answered (``ok=True``);
    - same ``request_id`` replay → the recorded confirmation, ``duplicate``;
    - already answered, or expired without ``allow_expired``, under a different
      ``request_id`` → refusal with the truthful current ``state``;
    - out-of-range index → ``error="option_out_of_range"``;
    - no index and no comment → ``error="answer_empty"`` (an answer that says
      nothing is not an answer).
    """
    # Take the shared chat stream coordinate *before* the decision, outside the task write. Both the card's room
    # and a separately bound answer surface use this coordinate. Forwarding can be delayed; provider times can differ.
    from ouroboros.dialogue_store import stream_end
    from ouroboros.store import StoreError

    try:
        chat_start = stream_end(drive_root, "chat")
    except (OSError, StoreError):
        chat_start = None  # keep the answer; a deferred first turn must report the gap, never guess a position
    stamp = utc_now_iso()
    outcome: Dict[str, Any] = {}

    def _mutator(quizzes: Dict[str, Dict[str, Any]]) -> Any:
        block = quizzes.get(str(quiz_id))
        if not isinstance(block, dict):
            outcome.update({"ok": False, "error": "quiz_not_found", "state": ""})
            return _KEEP
        state = str(block.get("state") or STATE_OPEN)
        if str(block.get("request_id") or "") and str(block.get("request_id")) == str(request_id or ""):
            outcome.update({"ok": True, "state": state, "duplicate": True, "block": dict(block)})
            return _KEEP
        if block.get("secret_request"):
            # Values reach Settings only through the protected form; an option or comment here
            # would be the owner's words framed as an answer, or a forged ``secret_filled``.
            outcome.update({"ok": False, "error": "secret_request_form_only", "state": state})
            return _KEEP
        late = allow_expired and state == STATE_EXPIRED_TERMINAL
        if state != STATE_OPEN and not late:
            outcome.update({"ok": False, "error": "quiz_closed", "state": state, "block": dict(block)})
            return _KEEP
        options = block.get("options") if isinstance(block.get("options"), list) else []
        if option_index is None:
            if not str(comment or "").strip() and not attachments:
                outcome.update({"ok": False, "error": "answer_empty", "state": state})
                return _KEEP
        elif not isinstance(option_index, int) or not (0 <= option_index < len(options)):
            outcome.update({"ok": False, "error": "option_out_of_range", "state": state})
            return _KEEP
        block.update({
            "state": STATE_ANSWERED, "answered_at": stamp, "answer_chat_start": chat_start,
            "request_id": str(request_id or ""),
            "answer_source": str(answer_source or "web"), **({"answer_surface": dict(answer_surface)} if answer_surface else {}),
            "delivery": _delivery_debt(task_id, quiz_id, "answer"),
            # Audit only: the card was answered after its author finished.
            **({"answered_after_terminal": True} if late else {}),
            # No index key at all for an own answer — see the docstring.
            **({"answered_index": int(option_index)} if option_index is not None else {}),
            **({"comment": str(comment)} if str(comment or "").strip() else {}),
            **({"reply_excerpt": dict(reply_excerpt)} if reply_excerpt else {}),
            **({"attachments": [dict(ref) for ref in attachments]} if attachments else {}),
            **({"_attachment_route": dict(attachment_route)} if attachments and attachment_route else {}),
        })
        quizzes[str(quiz_id)] = block
        outcome.update({"ok": True, "state": STATE_ANSWERED, "duplicate": False, "block": dict(block)})
        return True

    _mutate_projection(drive_root, task_id, _mutator, settle_wait=True)
    return outcome


def mark_wait_ended(drive_root: Any, task_id: str, quiz_id: str, *, ended_at: str = "", grant_id: str = "",
                    quiz_ids=()) -> bool:
    """The wait behind an OPEN card ended and the task resumed: the block stops
    saying ``wait_for_answer`` (replay renders the truth) and keeps the instant for audit.
    The card stays open and answerable. Returns whether a block changed — and it
    changes ONLY an open, still-waiting block (F10): a card answered a second before
    the wake is never rolled back, and the callers announce nothing unless this is True."""
    changed: List[bool] = []

    def _mutator(quizzes: Dict[str, Dict[str, Any]]) -> Any:
        if not end_open_questions(quizzes, quiz_ids or (str(quiz_id),), ended_at or utc_now_iso()):
            return _KEEP
        changed.append(True)
        return True

    _mutate_projection(drive_root, task_id, _mutator, expected_grant_id=grant_id)
    return bool(changed)


def reconcile_terminal(drive_root: Any, task_id: str) -> List[str]:
    """Task-done reconciliation: every still-open quiz expires structurally.

    Returns the quiz ids that flipped to ``expired_terminal`` so the caller
    can emit their ``quiz_state`` frames. Never resurrects or rewrites an
    answered block."""
    stamp = utc_now_iso()
    expired: List[str] = []
    terminal_quizzes: List[str] = []

    def _mutator(quizzes: Dict[str, Dict[str, Any]]) -> Any:
        for key, block in quizzes.items():
            state = str(block.get("state") or STATE_OPEN)
            if state == STATE_OPEN:
                block.update({"state": STATE_EXPIRED_TERMINAL, "reconciled_at": stamp})
                if block.pop("wait_for_answer", None):
                    block.setdefault("wait_ended_at", stamp)
                expired.append(str(key))
                terminal_quizzes.append(str(key))
            elif state in (STATE_EXPIRED_TERMINAL, STATE_ANSWERED, STATE_CLOSED):
                # A previous call may have committed quiz expiry before the
                # paired task-result repair failed. Keep the second pass
                # idempotent; an accepted answer can also await worker capacity
                # when the task ends. Neither case rewrites the quiz's answer.
                terminal_quizzes.append(str(key))
        return True if expired else _KEEP

    _mutate_projection(drive_root, task_id, _mutator, settle_wait=True)
    if terminal_quizzes:
        from ouroboros.task_results import (
            require_writable_task_result_schema,
            stamp_task_result_schema,
        )

        def _close_owner_wait(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
            require_writable_task_result_schema(current)
            wait = current.get("owner_wait")
            if not isinstance(wait, dict) or str(wait.get("state") or "") != "waiting":
                return None
            quiz_id = str(wait.get("quiz_id") or "")
            if quiz_id not in terminal_quizzes:
                return None
            updated = dict(current)
            updated["owner_wait"] = {
                **wait,
                "state": STATE_EXPIRED_TERMINAL,
                "reconciled_at": stamp,
            }
            return stamp_task_result_schema(updated)

        # The quiz and its waiting continuation share the same task-result
        # authority. Close the paired wait after the quiz projection so a
        # terminal task cannot replay as both expired and still waiting.
        patch_document(drive_root, str(task_id), _close_owner_wait)
    return expired


def quiz_states(drive_root: Any, task_id: str, *, strict: bool = False) -> Dict[str, Dict[str, Any]]:
    """Read the projection; an unreadable record raises in strict mode."""
    try:
        from ouroboros.task_store import read_document

        raw = read_document(drive_root, str(task_id))
    except Exception:
        if strict:
            raise
        return {}
    quizzes = raw.get("owner_quiz") if isinstance(raw, dict) else None
    if not isinstance(quizzes, dict):
        return {}
    return {str(k): dict(v) for k, v in quizzes.items() if isinstance(v, dict)}


# What an answer's frame says in place of the owner's words when the same message has just quoted them whole under
# its own line (``quiz_answer_frame(words_above=True)``): the host's pointer, never the owner's words.
ANSWER_WORDS_ABOVE = ("[Host reference: those words are the owner's words quoted verbatim above, under this message's "
                      "own line; the host does not repeat them here.]")
# The one line of an answer's kept frame that speaks to its asker. Stored frames hold it, so it is not reworded.
YOU_WENT_ON = "You continued under the assumption: "


def quiz_answer_frame(
    block: Dict[str, Any], option_index: Optional[int], comment: str, *, asker: str = "", reader: str = "",
    words_above: bool = False, model_input: bool = False,
) -> str:
    """Host-authored structural frame around the owner's VERBATIM answer.

    The default frame is kept in history, relay envelopes and mailbox letters, where its bytes are part of the
    record. ``model_input`` projects that same typed answer at delivery, including the selected detail and its author;
    a ``reader`` other than the ``asker`` (or unknown) reads there which task asked and went on, never "you".

    The asked/answered timestamps ride inside so the MODEL judges freshness
    itself (owner decision 30=A — no host staleness verdict). With no
    ``option_index`` the owner took none of the offered options and wrote
    their own answer — say exactly that, without calling it a rejection the
    owner never stated, so the model never reads the free answer as a gloss on
    a chosen option. A press is the owner's act on an offered label. For model input,
    ``answer_facts.option_answer`` names program-written labels and the selected terms.
    ``words_above``: the message carrying this frame has just quoted ``comment`` whole under its own line (a helper's
    live frame, ``owner_relay._quote_body``): the frame keeps the question, the act, the route, the times, the files and
    the assumption, and names those words by the host's pointer (``ANSWER_WORDS_ABOVE``) instead of printing them twice.
    A saved secret request has no owner words at all: its frame is the
    host's metadata-only ``secret_filled``/``secret_replaced`` message."""
    if secret_outcome_block(block) is block:
        from ouroboros.secret_requests import answer_frame

        return answer_frame(block)
    if model_input and block.get("secret_request"):
        return "[Host record: protected form outcome unavailable.]"
    other = model_input and (not asker or reader != asker)
    of = f" of task {asker}" if asker else ""
    lines = [
        f"[Owner quiz answer] quiz {block.get('quiz_id')}{of if other else ''} — asked {block.get('asked_at')}, "
        f"answered {block.get('answered_at')}.",
        f"Question was: {block.get('question')}",
    ]
    from ouroboros.answer_facts import option_answer, quoted_part

    route, source_context = quiz_answer_route(block)
    lines += filter(None, (quoted_part(block), route))
    above = words_above and bool(str(comment or "").strip())
    if option_index is None and not comment and block.get("attachments"):
        lines.append("The owner answered with an attachment and no words, without choosing an offered option.")
    elif option_index is None:
        lines.append(
            "The owner answered in their own words without choosing an offered "
            + (f"option. {ANSWER_WORDS_ABOVE}" if above else f"option. Verbatim: {comment}")
        )
    else:
        lines.append(option_answer(block, option_index, comment, asker=asker, reader=reader, model_input=model_input,
                                   words_reference=ANSWER_WORDS_ABOVE if above else ""))
    from ouroboros.chat_uploads import retained_attachments_note  # the host names the files, never in owner words

    lines += [note] if (note := retained_attachments_note(block.get("attachments"))) else []
    if went_on := asker_went_on(block, asker):
        lines.append(
            went_on if other else
            f"{YOU_WENT_ON}{block.get('assumption')} — judge yourself whether work has moved past the answered fork."
        )
    return "\n".join(lines) + source_context


def _continued_under_assumption(block: Dict[str, Any]) -> bool:
    """Whether the asking task went on under the card's assumption instead of waiting (a wait that ended only at its
    terminal reconciliation did not go on)."""
    ended_at_terminal = bool(block.get("wait_ended_at")) and block.get("wait_ended_at") == block.get("reconciled_at")
    return bool(str(block.get("assumption") or "")) and not block.get("wait_for_answer") and not ended_at_terminal


def asker_went_on(block: Dict[str, Any], asker: Any) -> str:
    """The card's assumption for a reader other than the asking task, which went on under it; "" when it waited."""
    return (f"{f'Task {asker}' if asker else 'The asking task'} did not wait for this answer: it went on under the "
            f"assumption: {block.get('assumption')} — judge whether its work has moved past the answered fork."
            if _continued_under_assumption(block) else "")


def kept_frame_reader(frame: Any, asker: Any = "") -> str:
    """Whom an answer's kept frame calls "you", for anyone else who reads those unchanged bytes; "" for a frame
    without that line."""
    if f"\n{YOU_WENT_ON}" not in str(frame or ""):
        return ""
    return "the host's \"you\" is " + (f"task {asker}, which asked" if asker else "the task that asked")


def relayed_answer_reader(quote: Any, message_id: Any) -> str:
    """That fact after the address of a relayed quiz answer; ``message_id``, the answer row's own id, is the one place
    where a quote names the task that asked. "" for a living card, whose frame is another text."""
    form, *names = str(message_id or "").split(":")
    asker = names[0] if form in ("quiz_answer", "quiz_late_answer") and len(names) == 2 else ""
    who = "" if quote.get("card_id") else kept_frame_reader(quote.get("question_frame"), asker)
    return f"; {who}" if who else ""


def answer_row_reader(row: Any) -> str:
    """That fact as the line under the kept frame of a room's own answer row; "" where the card's asker waited."""
    quiz = row.get("quiz") if row.get("type") == "quiz_answer" and isinstance(row.get("quiz"), dict) else {}
    who = kept_frame_reader(row.get("text"), row.get("task_id")) if _continued_under_assumption(quiz) else ""
    return f"\n[{who}]" if who else ""


def answer_card_facts(block: Any, asker: str) -> str:
    """What an answer's frame (``quiz_answer_frame``) gives beyond its card (``answer_facts.answered_card_reply``) and
    words, for a reader of the card alone: the host's record of when it was asked and answered, the address the answer
    returns to (a session's question, ``quiz_answer_route``), that the asking task ``asker`` went on under the card's
    assumption, and an outside contact's linked work; "" when the block records none. The address grants no permission."""
    block = block if isinstance(block, dict) else {}
    route, source_context = quiz_answer_route(block)
    continued = _continued_under_assumption(block)
    times = ", ".join(f"{word} {block[key]}" for word, key in (("asked", "asked_at"), ("answered", "answered_at"))
                      if str(block.get(key) or "").strip())
    lines = [f"(host record: {times})"] if times else []
    lines += [route] if route else []
    lines += [f"(host record: task {asker} did not wait for this answer: it went on under the assumption above; judge "
              "whether its work has moved past the answered fork)"] if continued else []
    return "\n".join(lines) + source_context


def quiz_answer_route(block: Any) -> tuple[str, str]:
    """What an answer's frame says beyond its card and words (``answer_facts.answered_card_reply``): the address the
    answer returns to (a session's question its starter raised) and the source work of an outside contact; "" for each
    the block has not."""
    from ouroboros.delegate_reply import reply_instruction
    from ouroboros.presence_owner_contact import answer_source_context

    block = block if isinstance(block, dict) else {}
    return reply_instruction(block.get("reply_to") or None), answer_source_context(block)


def recorded_answer_frame(block: Dict[str, Any], *, asker: str = "", reader: str = "", words_above: bool = False,
                          model_input: bool = False) -> str:
    """An ANSWERED block as the record keeps it or as a model reads it (``quiz_answer_frame``)."""
    index = block.get("answered_index")
    return quiz_answer_frame(
        block, index if isinstance(index, int) and not isinstance(index, bool) else None,
        str(block.get("comment") or ""), asker=asker, reader=reader, words_above=words_above, model_input=model_input,
    )


def _chose_option_frame(block: Dict[str, Any], route: str) -> str:
    """A press its asker did not wait for, as typed letters worded it from the first writer (e9f2c027dd2, 16 October
    2026) until 7.11.1, through the line that says "you": their fixed wording, built apart from today's frame, with the
    answer's return address (``route``) that later ones put after the question. "" for an own answer, whose wording is
    still today's, and for a card whose asker waited: that letter calls nobody "you"."""
    from ouroboros.answer_facts import pressed_index

    index, assumption = pressed_index(block), str(block.get("assumption") or "")
    if index is None or not assumption or block.get("wait_for_answer"):
        return ""
    options, comment = block.get("options"), str(block.get("comment") or "")
    label = options[index] if isinstance(options, list) and 0 <= index < len(options) else ""
    return "\n".join((
        f"[Owner quiz answer] quiz {block.get('quiz_id')} — asked {block.get('asked_at')}, "
        f"answered {block.get('answered_at')}.",
        f"Question was: {block.get('question')}", *([route] if route else []),
        f"The owner chose option {index + 1}: {label}",
        *([f"Owner comment (verbatim): {comment}"] if comment else []),
        f"{YOU_WENT_ON}{assumption} — judge yourself whether work has moved past the answered fork."))


def mailbox_answer_model_text(entry: dict, reader: str) -> str:
    """Project the answer in its own mailbox letter, keeping the writer's route and file suffix intact.

    Replace only a complete frame proved by this letter's bound snapshot. An outside contact's link after it, reworded
    since 7.9.0, belongs to that suffix. A letter that opens with a press in its earlier wording, proved by its id too,
    keeps its bytes under one line: whom it calls "you", for any task but the asker. Other older or inconsistent letters
    stay as written. Neither the letter nor its snapshot is modified, and an already-read transcript is never rewritten.
    """
    text = str(entry.get("text") or "")
    delivery = entry.get("quiz_delivery")
    if (not isinstance(delivery, dict) or not isinstance(block := delivery.get("answer_snapshot"), dict)
            or block.get("state") != STATE_ANSWERED or not (asker := delivery.get("task_id"))
            or not block.get("quiz_id") or block["quiz_id"] != delivery.get("quiz_id")):
        return text
    route, link = quiz_answer_route(block)
    kept = recorded_answer_frame(block, asker=asker, reader=reader).removesuffix(link)
    suffix = text.removeprefix(kept)
    if suffix == text or suffix and not suffix.startswith("\n"):
        from ouroboros.question_answers import answer_message_id

        pressed = _chose_option_frame(block, route)
        proved = (pressed and (text == pressed or text.startswith(pressed + "\n"))
                  and entry.get("msg_id") == answer_message_id(asker, block["quiz_id"]))
        who = kept_frame_reader(text, asker) if proved and reader != asker else ""
        return f"[{who}]\n{text}" if who else text
    return recorded_answer_frame(block, asker=asker, reader=reader, model_input=True).removesuffix(link) + suffix


# A secret request's outcome reaches the model as a typed host row, never as owner words.
SECRET_OUTCOME_ROW_KIND = "secret_request_outcome"


def secret_outcome_block(value: Any) -> Optional[Dict[str, Any]]:
    """The block of an integration-secret request whose host outcome is recorded, as carried by
    the block itself, a dialogue row's ``quiz`` or a mailbox entry's existing ``quiz_delivery``
    snapshot; else ``None``. Its frames and rows are host metadata (``secret_requests``)."""
    if not isinstance(value, dict):
        return None
    delivery = value.get("quiz_delivery") if isinstance(value.get("quiz_delivery"), dict) else {}
    for block in (value, value.get("quiz"), delivery.get("answer_snapshot")):
        if isinstance(block, dict) and block.get("secret_request") and isinstance(block.get("secret_outcome"), dict):
            return block
    return None


def secret_outcome_summary(block: Dict[str, Any]) -> str:
    """``{event}: {plugin}, {field ids}``: how a reader that lists rows names a recorded secret outcome."""
    outcome = block.get("secret_outcome") if isinstance(block.get("secret_outcome"), dict) else {}
    return f"{outcome.get('event')}: {outcome.get('pluginName')}, {', '.join(outcome.get('fields') or [])}"


def secret_facts(*views: Any) -> Dict[str, Dict[str, Any]]:
    """A secret request's typed metadata (``SECRET_FIELDS``) from views of one question, a later view
    winning per field: what a mirror of the card copies so it keeps the protected form."""
    return {key: dict(view[key]) for view in views if isinstance(view, dict)
            for key in SECRET_FIELDS if isinstance(view.get(key), dict)}


def resolved_late_quiz(drive_root: Any, ref: dict, *, strict: bool = False) -> dict:
    """The accepted answer carried by this message, or its canonical quiz before snapshots were stored."""
    if snapshot := ref.get("answer_snapshot"):
        return snapshot["quiz"]
    if drive_root:
        try:
            block = quiz_states(drive_root, ref["task_id"], strict=strict).get(ref["quiz_id"]) or {}
        except (OSError, ValueError, TypeError, RuntimeError):
            if strict:
                raise
            return {}
        if block.get("state") == STATE_ANSWERED:
            return block
    return {}


def late_telegram_surface(drive_root: Any, late: Any, *, strict: bool = False) -> dict:
    """The accepted late answer's bot and chat, if recorded, without a message anchor."""
    ref = late_answer_ref(late)
    return accepted_telegram_surface(resolved_late_quiz(drive_root, ref, strict=strict)) if ref else {}


def late_answer_model_text(drive_root: Any, late_answer: Any, owner_text: str) -> str:
    """The model-facing delivery of a LATE quiz answer (owner message ``owner_text``).

    The owner's chat row carries only their own words; the receiving model
    needs the card they answered. Its first line names the asking task, which
    had finished (a late answer is only accepted after it did; TZ-2 B3); the
    frame uses the accepted message's matching host-written snapshot, including
    its delivery-time source-work facts. Legacy messages without that snapshot
    read the canonical block on ``drive_root``.
    When neither authority can be read, the displayed answer is delivered with
    one host line saying so — disclosed, never a silent loss of the card's
    context. Either form ends with the host's fact of its own route (this room
    only); a secret request's outcome never comes here, since it is never
    forwarded as an owner turn. A message with no valid ``late_answer``
    provenance is returned unchanged."""
    ref = late_answer_ref(late_answer)
    if ref is None:
        return owner_text
    block = resolved_late_quiz(drive_root, ref)
    state = "which had finished" if block.get("answered_after_terminal") or block.get("delivery_after_terminal") else "which is not reading"
    head = f"[Late answer to a question asked by task {ref['task_id']}, {state}]\n"
    fact = "\n" + LATE_ANSWER_ROUTE_FACT
    if isinstance(block, dict) and str(block.get("state") or "") == STATE_ANSWERED:
        return head + recorded_answer_frame(block, asker=ref["task_id"], model_input=True) + fact
    return (
        f"{head}{owner_text}\n"
        f"[Host note] This owner message answers quiz {ref['quiz_id']}; that card "
        "could not be read. The displayed answer may include the asking task's label." + fact
    )


def late_answer_name(late_answer: Any) -> Optional[str]:
    """What names the head a LATE answer starts: the question it answers, as the accepted
    message's host-written snapshot holds it (never the frame above, whose first line is host
    wording around a task id). ``""`` for a message an older intake accepted without that
    snapshot: the name is never re-read from the block. ``None`` without valid provenance."""
    ref = late_answer_ref(late_answer)
    if ref is None:
        return None
    snapshot = ref.get("answer_snapshot")
    return str(snapshot["quiz"].get("question") or "") if isinstance(snapshot, dict) else ""

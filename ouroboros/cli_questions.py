"""Question cards, local drafts and decision receipts for the ordinary terminal client.

The tape in a terminal can outlive a question's current room and form. Read the exact
card before a press; keep an unconfirmed press independent of today's open choices.
The gateway owns first-winner, late routing and delivery; no auto-resend here.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from ouroboros import cli_interactive_wire as wire
from ouroboros.cli_interactive_view import RestoreDraft, answer_input, answer_words, clip, one
from ouroboros.cli_rooms import MAIN_CHAT_ID

QuizKey = tuple[str, str]
_SETTLED = {"answered", "closed", "superseded"}
_LIFECYCLE = wire.ANSWERABLE | _SETTLED
_POINTER = "project_question_pointer"
_OWED_ERRORS = {"quiz_history_write_failed", "mailbox_write_failed", "late_answer_not_delivered", "quiz_delivery_failed"}
_READ_ONLY_DELIVERY = {"awaiting_recipient_read", "late_answer_delivery_unknown", "publication_address_unknown",
                       "hidden_chat", "a2a_chat"}
_LIFECYCLE_FIELDS = ("state", "answered_index", "comment", "attachments", "closed_reason", "question_delivery",
                     "wait_for_answer", "secret_outcome", "secret_save")


@dataclass(frozen=True)
class Draft:
    command: str
    target: tuple | None


@dataclass(frozen=True)
class PendingAnswer:
    quiz: dict  # the proof and form under which the user chose this exact body
    body: dict


def question_key(row: dict) -> QuizKey | None:
    task, quiz = row.get("task_id"), row.get("quiz_id")
    return (task, quiz) if isinstance(task, str) and task and isinstance(quiz, str) and quiz else None


def questions(view: Any, state: dict, *, secret: bool = False) -> dict[QuizKey, dict]:
    known = {} if state.get("current_questions_complete") is True else view.questions.copy()
    room = wire.mapping(wire.mapping(state.get("rooms")).get(str(view.chat)))
    refs = [row for row in wire.rows(room.get("turn")) if row.get("kind") in {"question", "open_question"}
            and row.get("code") != "delivery_unknown"]
    refs.extend(row for row in wire.rows(state.get("current_questions")) if wire.visible(row, view.chat)
                or wire.chat_id(row.get("project_chat_id")) == view.chat)
    for row in refs:
        if key := question_key(row):
            old = view.questions.get(key, {})
            candidate = {**old, **known.get(key, {}), **row}
            candidate["state"] = row.get("quiz_state") or candidate.get("state") or "open"
            if row.get("native") is True:
                # A new native projection cannot authorize the previously shown Project copy.
                for field in ("system_type", "project_id", "project_name", "project_chat_id"):
                    candidate.pop(field, None)
            known[key] = candidate
    return {key: row for key, row in known.items() if (secret or not row.get("secret_request"))
            and row.get("state", "open") in wire.ANSWERABLE
            and view.questions.get(key, {}).get("state") not in _SETTLED}


def _project(quiz: dict) -> tuple[int | None, str] | None:
    if quiz.get("system_type") == _POINTER:
        return wire.chat_id(quiz.get("project_chat_id")), str(quiz.get("project_id") or "")
    return None


def _form(view: Any, quiz: dict) -> tuple:
    return (_project(quiz) or (view.chat, view.room.project_id), quiz.get("state", "open"),
            *(quiz.get(k) or "" for k in ("question", "stake", "assumption", "host_facts")),
            tuple((opt.get("label"), opt.get("detail") or "") for opt in wire.option_rows(quiz)))


def answer_target(view: Any, state: dict) -> tuple:
    if view.answers:  # The chooser, not a typed option number, distinguishes retries from new presses.
        return ()
    offered = questions(view, state)
    if len(offered) == 1:
        key, ref = next(iter(offered.items()))
        shown = view.questions.get(key, {})
        if shown.get("question") and _form(view, shown) == _form(view, ref):
            return key, _form(view, shown)
    return ()


def _label(key: QuizKey, quiz: dict) -> str:
    name = quiz.get("project_name") or (_project(quiz) or (None, ""))[1]
    question = clip(quiz.get("question"), 65) or f"Question [{one(key[0])}/{one(key[1])}]"
    return (f"Project {clip(name, 40)} · " if name else "") + question


def _identity(key: QuizKey) -> str:
    return f"{one(key[0])}/{one(key[1])}"


def _decision_choices(view: Any, state: dict) -> list[tuple[str, tuple]]:
    rows = [(key, quiz, None) for key, quiz in questions(view, state).items() if key not in view.answers]
    rows += [(key, pending.quiz, pending) for key, pending in view.answers.items()]
    labels = Counter(_label(key, quiz) for key, quiz, _ in rows)
    choices = []
    for key, quiz, pending in rows:
        label = _label(key, quiz)
        if labels[label] > 1:
            quiz = {**quiz, "choice_identity": _identity(key)}
            label += f" [{quiz['choice_identity']}]"
        if pending is not None:
            label = "Retry answer: " + label
        elif quiz.get("stake"):
            label += f" · At stake: {clip(quiz['stake'], 56)}"
        choices.append((label, (key, quiz, pending)))
    return choices


def _regresses(before: Any, after: Any) -> bool:
    return ((before in _SETTLED and after not in _SETTLED)
            or before == "expired_terminal" and after == "open")


def observe(session: Any, view: Any, quiz: dict, *, show: bool, earlier: bool = False) -> None:
    key = question_key(quiz)
    if key is None:
        return
    old = view.questions.get(key, {})
    state = quiz.get("state") or old.get("state") or "open"
    prior = old.get("state")
    if _regresses(prior, state):
        quiz, state = {**quiz, **old}, prior
    else:
        quiz = {**old, **quiz, "state": state}
    new_delivery = wire.mapping(quiz.get("question_delivery"))
    old_delivery = wire.mapping(old.get("question_delivery"))
    if (new_delivery.get("kind") == old_delivery.get("kind") and new_delivery.get("state") == "owed"
            and (old_delivery.get("state") == "delivered" or old_delivery.get("dismissed") is True)):
        quiz["question_delivery"] = old_delivery  # an older owed observation cannot reopen a settled delivery
    if not earlier:
        view.questions[key] = quiz
        if state in {"closed", "superseded"}:
            view.answers.pop(key, None)
        if old and not show and ((prior != state and state in _SETTLED) or
                                 old.get("secret_outcome") != quiz.get("secret_outcome")):
            if quiz.get("secret_request"):
                session.term.show_secret_request(quiz)
            else:
                session.term.say(f"Question {state}: {_label(key, quiz)}")
                if state == "answered" and key not in view.answers:
                    session.term.say(f"Recorded answer: {answer_words(quiz)}{_delivery_note(quiz)}")
    if show and (earlier or not old.get("question")):
        session.term.say("\nOuroboros asks:", "mind")
        session.term.show_question(quiz, session.gateway.base_url)
    session.term.refresh()


def frame(session: Any, view: Any, event: dict) -> bool:
    # A lifecycle frame's address may be the publication chat, not this copy's room.
    # Match an existing card/offer by exact identity; this frame cannot introduce one.
    key = question_key(event)
    if key and (key in view.questions or key in view.answers or key in questions(view, session.state, secret=True)):
        session.observe_question(view, {"task_id": key[0], "quiz_id": key[1],
                                       **{k: event[k] for k in _LIFECYCLE_FIELDS if k in event}}, show=False)
        return True
    return False


async def _read_question(session: Any, view: Any, ws: Any, key: QuizKey, ref: dict) -> dict:
    task, quiz = key
    prior = view.questions.get(key)
    detail = await session.gateway.call("GET", wire.task_path(task))
    if not session.same(view, ws):
        raise wire.WireError("The room connection changed. No answer sent.")
    home = wire.mapping(wire.mapping(detail.get("question_rooms")).get(quiz))
    block = wire.mapping(wire.mapping(detail.get("owner_quiz")).get(quiz))
    room = (wire.chat_id(home.get("chat_id")), str(home.get("project_id") or ""))
    project = _project(ref)
    mirror = project if view.chat == MAIN_CHAT_ID else None
    visible = (room == mirror and room[0] is not None and bool(room[1])) if mirror is not None else (
        room == (view.chat, view.room.project_id)
        or (room == (MAIN_CHAT_ID, "") and view.room.project_id
            and view.room.project_id in (home.get("also_project_ids") or ())))
    if (detail.get("task_id") != task or home.get("state") != "known" or block.get("quiz_id") != quiz or not visible
            or block.get("state") not in _LIFECYCLE):
        raise wire.WireError("The question is no longer confirmed in this room. Open its card in the app.")
    # Keep the named Project, stake and host facts of the shown pointer. A task's
    # contextual project_id and original delivery address prove neither of these.
    options = wire.option_rows(block) if isinstance(block.get("options"), list) else None
    from_project = project == room and bool(room[1])
    quiz_row = {**ref, **block, "task_id": task, "options": options,
                "question_delivery": _detail_delivery(block),
                "system_type": _POINTER if from_project else "", "project_id": room[1] if from_project else "",
                "project_chat_id": room[0] if from_project else None,
                "project_name": (ref.get("project_name") or room[1]) if from_project else ""}
    for field in ("question", "stake", "assumption", "host_facts", "materials"):
        if not quiz_row.get(field) and ref.get(field):
            quiz_row[field] = ref[field]
    latest = view.questions.get(key)
    if (latest is not None and latest is not prior and latest.get("state") in _LIFECYCLE
            and not _regresses(block["state"], latest["state"])):
        # A frame received while this detail was outstanding wins, unless it would undo a recorded settlement.
        quiz_row.update({k: latest[k] for k in _LIFECYCLE_FIELDS if k in latest})
    session.observe_question(view, quiz_row, show=False)
    return view.questions[key]


def _detail_delivery(block: dict) -> dict:
    delivery = wire.mapping(block.get("delivery"))
    if not delivery:
        return wire.mapping(block.get("question_delivery"))
    return {k: delivery[k] for k in ("kind", "state", "reason_code") if k in delivery} | (
        {"dismissed": True} if delivery.get("dismissed_at") else {})


def _delivery_note(quiz: dict) -> str:
    delivery = wire.mapping(quiz.get("question_delivery"))
    reason = quiz.get("reason_code") or delivery.get("reason_code")
    if quiz.get("forwarded") is True:
        return "; forwarded to the original room"
    if reason == "late_answer_delivery_unknown":
        return "; delivery to the original room is unknown"
    if reason == "publication_address_unknown":
        return "; original room could not be confirmed"
    if reason in {"hidden_chat", "a2a_chat"}:
        return "; the original conversation has no owner turn"
    if reason == "awaiting_recipient_read":
        return "; waiting for the task to read it"
    if delivery.get("state") == "owed" or quiz.get("forwarded") is False:
        return "; delivery is not confirmed"
    return ""


def _can_retry(quiz: dict, pending: PendingAnswer) -> bool:
    if quiz.get("secret_request"):
        return False
    if quiz.get("state") in wire.ANSWERABLE:
        return True  # Same exact identity and previously submitted body; not a fresh selection.
    delivery = wire.mapping(quiz.get("question_delivery"))
    return (quiz.get("state") == "answered" and quiz.get("request_id") == pending.body["request_id"]
            and delivery.get("state") == "owed" and delivery.get("dismissed") is not True
            and delivery.get("reason_code") not in _READ_ONLY_DELIVERY)


async def _post(session: Any, view: Any, key: QuizKey, pending: PendingAnswer, *, retry: bool = False) -> bool:
    """True means a request owns the draft or recorded outcome; False is a definite refusal."""
    body, quiz = pending.body, pending.quiz
    refused = False
    try:
        receipt = await session.gateway.call("POST", "/api/decisions", body)
    except wire.WireError as exc:
        receipt = exc.payload
        refused = 400 <= exc.status < 500
        if exc.status != 409 or receipt.get("state") not in _SETTLED:
            if refused:
                if not retry:  # A refusal of this retry cannot disprove the earlier press.
                    view.answers.pop(key, None)
                session.term.say(f"Answer refused: {one(exc)}", "system")
                return False
            if receipt.get("state") == "answered" and receipt.get("reason_code") in _OWED_ERRORS:
                session.observe_question(view, {**quiz, **receipt}, show=False)
                session.term.say(f"Answer recorded; delivery remains pending: {_label(key, quiz)}. "
                                 "Use /answer and select Retry answer.")
            else:
                session.term.say(f"Answer not confirmed: {one(exc)}. Use /answer and select Retry answer.", "system")
            return True
    finally:
        session.refresh_state()
    state = receipt.get("state")
    if receipt.get("decision_id", body["decision_id"]) != body["decision_id"] or (
            not refused and not (receipt.get("ok") is True and state == "answered")):
        session.term.say("Answer not confirmed. Use /answer and select Retry answer.", "system")
        return True
    outcome = {**quiz, **receipt}
    session.observe_question(view, outcome, show=False)
    delivery = wire.mapping(receipt.get("question_delivery"))
    reason = receipt.get("reason_code") or delivery.get("reason_code")
    if refused or delivery.get("state") != "owed" or reason in _READ_ONLY_DELIVERY:
        view.answers.pop(key, None)
    label = f"Already {state}" if refused else "Answer recorded"
    session.term.say(f"{label}{_delivery_note(receipt)}: {answer_words(outcome)}")
    return not refused


async def _retry(session: Any, view: Any, ws: Any, key: QuizKey, quiz: dict, pending: PendingAnswer) -> None:
    if not _can_retry(quiz, pending):
        view.answers.pop(key, None)
        return  # The canonical state (including a different winner) was already shown.
    own = {**pending.quiz, "answered_index": pending.body.get("option_index"), "comment": pending.body.get("comment")}
    session.term.say(f"Previous answer: {answer_words(own)}")
    yes = await session.term.ask("Retry this exact answer? [y/N] ")
    if (yes or "").strip().lower() not in {"y", "yes"} or not session.same(view, ws):
        return
    current = await _read_question(session, view, ws, key, pending.quiz)
    if _can_retry(current, pending):
        await _post(session, view, key, pending, retry=True)
    else:
        view.answers.pop(key, None)
        session.term.show_question(current, session.gateway.base_url, hint=False)


def _keep(session: Any, view: Any, draft: Draft, restore: RestoreDraft | None) -> None:
    if restore and restore(draft.command, draft.target):
        session.term.say("Answer draft kept in the editor.")
    elif view is not None:
        if draft not in view.answer_drafts:
            view.answer_drafts.append(draft)
        session.term.say(f"Answer draft kept in {one(view.room.title)}. Use /answer there to recover it.")


async def _choose(session: Any, view: Any, ws: Any, state: dict) -> tuple | None:
    choices = _decision_choices(view, state) if state else []
    for index, draft in enumerate(view.answer_drafts, 1):
        key = draft.target[0] if draft.target else None
        label = _label(key, view.questions.get(key, {})) if key else "unbound draft"
        choices.append((f"Recover unsent draft {index}: {label}", (draft,)))
    if not choices:
        session.term.say("No answerable question found in this room. For a secret, use /secret." if state else
                         "The room's current questions could not be confirmed. No answer sent.")
        return None
    if not (picked := choices[0][1] if len(choices) == 1 else await session.pick("Which question or answer?", choices)):
        return None
    if len(picked) == 1:
        draft = picked[0]
        if session.view is view and session.term.restore_answer_draft(draft.command, draft.target):
            view.answer_drafts.remove(draft)
        else:
            session.term.say("Clear the editor before reopening a kept answer draft.")
        return None
    return picked if session.same(view, ws) else None


async def _send_new(session: Any, view: Any, key: QuizKey, quiz: dict, words: str, nonce: str) -> bool:
    if not quiz.get("question") or not isinstance(quiz.get("options"), list) or quiz.get("secret_request"):
        raise wire.WireError("The question form is unavailable. No answer sent.")
    fields = answer_input(words, quiz)
    pending = PendingAnswer(quiz, {"decision_id": f"quiz:{key[0]}:{key[1]}", "request_id": nonce, **fields})
    view.answers[key] = pending
    return await _post(session, view, key, pending)


async def answer(session: Any, arg: str, draft: Draft | None, restore: RestoreDraft | None, nonce: str) -> None:
    view, ws = session.view, session.ws
    keep = draft
    try:
        state = await session.read_state() if session.ready and view is not None else {}
        if keep and not keep.target and view and state and not questions(view, state) and any(
                row.get("secret_request") for row in questions(view, state, secret=True).values()):
            keep = None  # A paste intended for a protected form is never retained as an ordinary answer draft.
        if view is None or not (picked := await _choose(session, view, ws, state)):
            return
        key, ref, pending = picked
        quiz = await _read_question(session, view, ws, key, ref)
        session.term.show_question(quiz, session.gateway.base_url, hint=False)
        if pending is not None:
            await _retry(session, view, ws, key, quiz, pending)
        elif not quiz.get("secret_request") and quiz.get("state") in wire.ANSWERABLE:
            binding = key, _form(view, quiz)
            if arg and draft is not None and draft.target == binding:
                if await _send_new(session, view, key, quiz, arg, nonce):
                    keep = None
                return
            if keep is not None:
                _keep(session, view, keep, restore)
                keep = None
                session.term.say("The kept draft is not an answer to this form. Choose an answer below.")
            restore = session.term.restore_slot()
            words = await session.term.ask("Option number or your own words: ")
            if words and words.strip():
                keep = Draft(f"/answer {words}", binding)
                current = await _read_question(session, view, ws, key, ref) if session.same(view, ws) else {}
                if current and binding == (key, _form(view, current)) and not current.get("secret_request"):
                    if await _send_new(session, view, key, current, words.strip(), nonce):
                        keep = None
                else:
                    session.term.say("The question or its room changed. No answer sent.", "system")
    finally:
        owned = (view.answers.get(keep.target[0]) if view and keep and keep.target else None)
        if keep is not None and not (owned and owned.body["request_id"] == nonce):
            _keep(session, view, keep, restore)


async def secret(session: Any) -> None:
    view, ws = session.view, session.ws
    state = await session.read_state() if session.ready and view is not None else {}
    current = questions(view, state, secret=True) if state and session.same(view, ws) else {}
    requests = [(key, quiz) for key, quiz in current.items() if quiz.get("secret_request")]
    if not requests:
        session.term.say("No open secret request is confirmed in this room. Check its card in the app.")
        return
    picked = requests[0] if len(requests) == 1 else await session.pick(
        "Which protected form?", [(_label(key, quiz), (key, quiz)) for key, quiz in requests])
    if not picked or not session.same(view, ws):
        return
    quiz = await _read_question(session, view, ws, *picked)
    if quiz.get("secret_request") and quiz.get("state") in wire.ANSWERABLE:
        title = f"Project {one(quiz['project_name'])}" if quiz.get("project_name") else one(view.room.title)
        session.term.say(f"Open {session.gateway.base_url}/ in a browser or the app, select {title}, and open the "
                         "secret request’s protected form. Do not paste the value in this terminal or in chat.")
    else:
        session.term.show_question(quiz, session.gateway.base_url, hint=False)

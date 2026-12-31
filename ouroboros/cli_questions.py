"""Question cards, local drafts and decision receipts for the ordinary terminal client.

The tape in a terminal can outlive a question's current room and form. Read the exact
card before a press; keep an unconfirmed press independent of today's open choices.
The gateway owns first-winner, late routing and delivery; no auto-resend here.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from typing import Any, Iterator
from urllib.parse import urlencode

from ouroboros import cli_interactive_wire as wire
from ouroboros.cli_interactive_view import (
    PromptContext,
    RestoreDraft,
    answer_delivery,
    answer_input,
    answer_record,
    answer_words,
    clip,
    one,
    presence_source,
    question_lines,
)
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
                or wire.chat_id(row.get("project_chat_id")) == view.chat or _private_copy(view, row))
    for row in refs:
        if key := question_key(row):
            old = view.questions.get(key, {})
            candidate = {**old, **known.get(key, {}), **row}
            candidate["state"] = row.get("quiz_state") or candidate.get("state") or "open"
            if row.get("native") is True or (view.chat != MAIN_CHAT_ID and _project(candidate) is not None):
                # A Main pointer names its copy, not the native question in either room.
                for field in ("system_type", "project_id", "project_name", "project_chat_id"):
                    candidate.pop(field, None)
            known[key] = candidate
    return {key: row for key, row in known.items() if (secret or not row.get("secret_request"))
            and row.get("state", "open") in wire.ANSWERABLE
            and view.questions.get(key, {}).get("state") not in _SETTLED}


def _private_copy(view: Any, row: dict) -> bool:
    # The census names the native Main card, not each room where the same row appeared.
    # Join only a private contact already shown in this view. Detail still proves current membership.
    return (bool(view.room.project_id) and row.get("native") is True and wire.chat_id(row.get("chat_id")) == MAIN_CHAT_ID
            and bool(presence_source(view.questions.get(question_key(row), {}))))


def _project(quiz: dict) -> tuple[int | None, str] | None:
    if quiz.get("system_type") == _POINTER:
        return wire.chat_id(quiz.get("project_chat_id")), str(quiz.get("project_id") or "")
    return None


def _form(view: Any, quiz: dict) -> tuple:
    source = presence_source(quiz)
    return (_project(quiz) or (view.chat, view.room.project_id), quiz.get("state", "open"),
            source.get("binding_id"), source.get("source_event_id"),
            *(quiz.get(k) or "" for k in ("question", "stake", "assumption", "host_facts")),
            tuple((opt.get("label"), opt.get("detail") or "") for opt in wire.option_rows(quiz)))


def answer_target(view: Any, state: dict) -> tuple:
    if view.answers:  # The chooser, not a typed option number, distinguishes retries from new presses.
        return ()
    offered = questions(view, state)
    if len(offered) == 1:
        key, ref = next(iter(offered.items()))
        shown = view.questions.get(key, {})
        # A complete census is only a snapshot. A second visible form may have arrived
        # after it was taken; the editor must not bind bare input to one of them.
        if (shown.get("question") and _form(view, shown) == _form(view, ref)
                and questions(view, {}).keys() == {key}):
            return key, _form(view, shown)
    return ()


def _label(key: QuizKey, quiz: dict) -> str:
    name = quiz.get("project_name") or (_project(quiz) or (None, ""))[1]
    source = presence_source(quiz)
    origin = f"Private · {clip(source.get('label') or 'Presence', 40)} · " if source else ""
    question = clip(quiz.get("question"), 65) or f"Question [{one(key[0])}/{one(key[1])}]"
    return origin + (f"Project {clip(name, 40)} · " if name else "") + question


def _identity(key: QuizKey) -> str:
    return f"{one(key[0])}/{one(key[1])}"


def delivery_actions(view: Any, state: dict, origin: str, read_order: int) -> Iterator[str]:
    rooms = wire.mapping(state.get("rooms"))
    waiting = {(wire.chat_id(chat), question_key(item)) for chat, room in rooms.items()
               if view.chat in (MAIN_CHAT_ID, wire.chat_id(chat))
               for item in wire.rows(wire.mapping(room).get("turn")) if item.get("code") == "delivery_unknown"}
    for row in wire.rows(state.get("current_questions")):
        key, project_chat = question_key(row), wire.chat_id(row.get("project_chat_id"))
        if not key or not row.get("project_id") or project_chat is None or (project_chat, key) not in waiting:
            continue
        seen = view.questions.get(key, {})
        prior = seen.get("question_delivery")
        delivery = (wire.mapping(prior) if seen.get("_delivery_order", 0) > read_order
                    else _merge_delivery(prior, row.get("question_delivery")))
        if (row.get("quiz_state") == "answered" and seen.get("state") not in {"closed", "superseded"}
                and delivery.get("reason_code") == "late_answer_delivery_unknown" and delivery.get("state") == "owed"
                and delivery.get("dismissed") is not True):
            yield (f"Answer delivery unknown: {_label(key, row)} [{_identity(key)}]. Do not resend. "
                   f"Open Main at {origin}/, find this question under work waiting for you, "
                   "and use Remove from pending on its card.")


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


def _merge_delivery(previous: Any, incoming: Any) -> dict:
    old, new = wire.mapping(previous), wire.mapping(incoming)
    if (old.get("kind") == new.get("kind") and new.get("state") == "owed"
            and (old.get("state") == "delivered" or old.get("dismissed") is True
                 or (old.get("reason_code") == "late_answer_delivery_unknown"
                     and new.get("dismissed") is not True))):
        return old  # a stale owed observation cannot reopen delivery or enable retry
    return new or old


def observe(session: Any, view: Any, quiz: dict, *, show: bool, earlier: bool = False, announce: bool = True,
            reread: bool = False, read_order: int | None = None, arrival_order: int | None = None) -> None:
    key = question_key(quiz)
    if key is None:
        return
    old = view.questions.get(key, {})
    prior = old.get("state")
    state = quiz.get("state")
    if state not in _LIFECYCLE:
        state = prior or state or "open"
    promotes = state in _SETTLED and prior not in _SETTLED
    regresses = _regresses(prior, state) or (prior in _SETTLED and prior != state)
    old_delivery = wire.mapping(old.get("question_delivery"))
    delivery = wire.mapping(quiz.get("question_delivery"))
    request_id = quiz.get("request_id")
    observed_order = read_order if read_order is not None else arrival_order
    if observed_order is None:
        observed_order = session.next_observation()
    # Rows from the same read can share an ordinal; distinct observations cannot tie.
    updates_delivery = (not regresses and observed_order >= old.get("_delivery_order", 0)
                        and (bool(delivery) or read_order is not None))
    if regresses or earlier:
        quiz = {**quiz, **old, **({field: quiz[field] for field in _LIFECYCLE_FIELDS if field in quiz} if promotes else {}),
                "state": state if promotes else prior or state}
    else:
        quiz = {**old, **quiz, "state": state}
    state = quiz["state"]
    # Evidence can settle an old card; delivery is a separate observation with its own read barrier.
    if updates_delivery:
        quiz["_delivery_order"] = observed_order
        if delivery or old_delivery.get("state") != "owed" or old_delivery.get("dismissed") is True:
            delivery = _merge_delivery(old_delivery, delivery)
    else:
        if "_delivery_order" in old:
            quiz["_delivery_order"] = old["_delivery_order"]
        delivery = old_delivery
    if delivery and (state != "closed" or delivery.get("kind") == "closure"):
        quiz["question_delivery"] = delivery
    else:
        quiz.pop("question_delivery", None)
    # A form actually shown by /history counts towards ambiguity at the moment of typing.
    # It changes neither a newer observation nor the need to prove the current form before writing.
    if not earlier or old or promotes or (show and state in wire.ANSWERABLE) or quiz.get("secret_request") or presence_source(quiz):
        view.questions[key] = quiz
    if pending := view.answers.get(key):
        other_winner = bool(request_id) and request_id != pending.body["request_id"]
        settled_read = updates_delivery and read_order is not None and (delivery.get("kind") != "answer" or other_winner)
        if (quiz.get("secret_request") or state in {"closed", "superseded"}
                or (state == "answered" and (_no_retry(delivery) or settled_read))):
            del view.answers[key]
        elif _can_retry(view, key, old, pending) and not _can_retry(view, key, quiz, pending):
            # Retire any confirmation bound to this object, not the attempt it can read back.
            view.answers[key] = replace(pending)
    if announce and not show and (not earlier or old) and (old or state == "closed"):
        _announce_change(session, key, old, quiz)
    if show and (reread or earlier or not old.get("question")):
        session.term.say("\nOuroboros asks:", "mind")
        session.term.show_question(quiz, session.gateway.base_url)
        if state in wire.ANSWERABLE and quiz.get("question") and not quiz.get("secret_request"):
            # History may show the only remaining form before the next census confirms it.
            replace_shown = not earlier or questions(view, {}).keys() == {key}
            session.term.note_question_display((key, _form(view, quiz)), replace_shown=replace_shown)
    session.term.refresh()


def _announce_change(session: Any, key: QuizKey, old: dict, quiz: dict) -> None:
    state = quiz.get("state")
    settled = old.get("state") != state and state in _SETTLED
    if quiz.get("secret_request"):
        if settled or old.get("secret_outcome") != quiz.get("secret_outcome"):
            session.term.show_secret_request(quiz)
        return
    if state == "closed":
        # All three transports describe the same close. Repeat neither its reason nor its delivery
        # when the other fact is learned later; a card being closed is not a delivery receipt.
        before = {} if settled else old
        title = f"Question closed: {_label(key, quiz)}" if settled else ""
        reason = quiz.get("closed_reason")
        detail = (answer_record({"state": "closed", "closed_reason": reason}, "Reason")
                  if reason and reason != before.get("closed_reason") else "")
        note = answer_delivery(quiz, confirmed=True)
        if note == answer_delivery(before, confirmed=True):
            note = ""
        if line := "\n".join(filter(None, (title, detail, note))):
            session.term.say(line)
        return
    delivery_changed = answer_delivery(old, confirmed=True) != answer_delivery(quiz, confirmed=True)
    if settled:
        session.term.say(f"Question {state}: {_label(key, quiz)}")
    if state == "answered" and (delivery_changed or settled):
        session.term.say(answer_record(quiz, "Recorded answer", confirmed=delivery_changed))


def _ordinary_closure(quiz: dict) -> bool:
    return quiz.get("state") == "closed" and not quiz.get("secret_request")


def frame(session: Any, view: Any, event: dict, *, arrival_order: int) -> bool:
    # A lifecycle frame's address may be the publication chat, not this copy's room.
    # Match an existing card/offer by exact identity; this frame cannot introduce one.
    key = question_key(event)
    if key and (key in view.questions or key in view.answers or key in questions(view, session.state, secret=True)):
        observe(session, view, {"task_id": key[0], "quiz_id": key[1],
                               **{k: event[k] for k in _LIFECYCLE_FIELDS if k in event}}, show=False, arrival_order=arrival_order)
        return True
    return False


async def _read_question(session: Any, view: Any, ws: Any, key: QuizKey, ref: dict, *, protected_only: bool = False,
                         announce: bool = False) -> dict:
    task, quiz = key
    prior = view.questions.get(key)
    read_order = session.next_observation()
    # Older servers ignore quiz_id and can return a physical retry's full detail. Verify both ids below.
    detail = await session.gateway.call("GET", wire.task_path(task) + "?" + urlencode({"quiz_id": quiz}))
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
            and isinstance(home.get("also_project_ids"), list) and view.room.project_id in home["also_project_ids"]))
    if (detail.get("task_id") != task or home.get("state") != "known" or block.get("quiz_id") != quiz or not visible
            or block.get("state") not in _LIFECYCLE):
        raise wire.WireError("The question is no longer confirmed in this room. Open its card in the app.")
    # Keep the named Project, stake and host facts of the shown pointer. A task's
    # contextual project_id and original delivery address prove neither of these.
    options = wire.option_rows(block) if isinstance(block.get("options"), list) else None
    from_project = mirror is not None and mirror == room
    quiz_row = {**ref, **block, "task_id": task, "options": options,
                "system_type": _POINTER if from_project else "", "project_id": room[1] if from_project else "",
                "project_chat_id": room[0] if from_project else None,
                "project_name": (ref.get("project_name") or room[1]) if from_project else ""}
    quiz_row["question_delivery"] = _detail_delivery(block)  # Never reuse the ref's delivery as detail evidence.
    for field in ("question", "stake", "assumption", "host_facts", "materials"):
        if not quiz_row.get(field) and ref.get(field):
            quiz_row[field] = ref[field]
    latest = view.questions.get(key)
    if (latest is not None and latest is not prior and latest.get("state") in _LIFECYCLE
            and (block["state"] not in _SETTLED or block["state"] == latest["state"])
            and not _regresses(block["state"], latest["state"])):
        # A frame received while this detail was outstanding wins, unless it would undo a recorded settlement.
        quiz_row.update({k: latest[k] for k in _LIFECYCLE_FIELDS if k != "question_delivery" and k in latest})
        if quiz_row["state"] != block["state"]:
            # Detail about another state cannot vouch for the newer answer's identity or delivery.
            quiz_row.pop("request_id", None)
            quiz_row.pop("question_delivery", None)
            read_order = None
    if protected_only and not quiz_row.get("secret_request"):
        return quiz_row  # A /secret classification read has not shown this ordinary form to the owner.
    observe(session, view, quiz_row, show=False, read_order=read_order,
            announce=_ordinary_closure(quiz_row) or (announce and quiz_row["state"] == "answered"))
    return view.questions[key]


def _detail_delivery(block: dict) -> dict:
    delivery = wire.mapping(block.get("delivery"))
    if not delivery:
        return wire.mapping(block.get("question_delivery"))
    return {k: delivery[k] for k in ("kind", "state", "reason_code") if k in delivery} | (
        {"dismissed": True} if delivery.get("dismissed_at") else {})


def _no_retry(value: Any) -> bool:
    delivery = wire.mapping(value)
    return (delivery.get("state") == "delivered" or delivery.get("dismissed") is True
            or delivery.get("reason_code") in _READ_ONLY_DELIVERY)


def _can_retry(view: Any, key: QuizKey, quiz: dict, pending: PendingAnswer) -> bool:
    if view.answers.get(key) is not pending or quiz.get("secret_request"):
        return False
    if quiz.get("state") in wire.ANSWERABLE:
        return True  # Same exact identity and previously submitted body; not a fresh selection.
    delivery = wire.mapping(quiz.get("question_delivery"))
    return (quiz.get("state") == "answered" and quiz.get("request_id") == pending.body["request_id"]
            and delivery.get("state") == "owed" and not _no_retry(delivery))


async def _post(session: Any, view: Any, ws: Any, key: QuizKey, pending: PendingAnswer, *, retry: bool = False) -> bool:
    """True means a request owns the draft; False leaves it with the editor."""
    body, quiz = pending.body, pending.quiz
    refused = False
    saved_pending = False
    try:
        receipt = await session.gateway.call("POST", "/api/decisions", body)
    except wire.WireError as exc:
        if session.profile_lost(exc, view, ws):
            # The local binding check precedes the write. Only an earlier press can still be outstanding.
            if not retry:
                view.answers.pop(key, None)
            return False
        receipt = exc.payload
        refused = 400 <= exc.status < 500
        saved_pending = not refused and receipt.get("state") == "answered" and receipt.get("reason_code") in _OWED_ERRORS
        if not saved_pending and (exc.status != 409 or receipt.get("state") not in _SETTLED):
            if view.questions.get(key, {}).get("state") in _SETTLED:
                return _check_recorded_delivery(session, view, key)
            if refused:
                if not retry:  # A refusal of this retry cannot disprove the earlier press.
                    view.answers.pop(key, None)
                session.term.say(f"Answer refused: {one(exc)}", "system")
                return False
            _unconfirmed(session, view, key, f"Answer not confirmed: {one(exc)}.")
            return True
    finally:
        if session.same(view, ws):
            session.refresh_state()
    state = receipt.get("state")
    if (receipt.get("task_id", key[0]) != key[0]
            or receipt.get("decision_id", body["decision_id"]) != body["decision_id"]) or (
            not (refused or saved_pending) and not (receipt.get("ok") is True and state == "answered")):
        if view.questions.get(key, {}).get("state") in _SETTLED:
            return _check_recorded_delivery(session, view, key)
        _unconfirmed(session, view, key, "Answer not confirmed.")
        return True
    previous = view.questions.get(key, {})
    observe(session, view, {"task_id": key[0], "quiz_id": key[1],
                            **{field: receipt[field] for field in _LIFECYCLE_FIELDS if field in receipt}},
            show=False, announce=False)
    outcome = {**quiz, **view.questions[key], **{k: receipt[k] for k in ("reason_code", "forwarded") if k in receipt}}
    delivery = wire.mapping(outcome.get("question_delivery"))
    if (refused or outcome.get("forwarded") is True or _no_retry(delivery)
            or (not saved_pending and delivery.get("state") != "owed")):
        view.answers.pop(key, None)
    # A live frame can report the canonical answer before the HTTP receipt arrives.
    if _ordinary_closure(outcome):
        _announce_change(session, key, previous, outcome)
    elif (previous.get("state") != outcome.get("state")
          or answer_record(previous, "", confirmed=True) != answer_record(outcome, "", confirmed=True)):
        session.term.say(answer_record(outcome, f"Already {state}" if refused else "Answer recorded"))
    if saved_pending and key in view.answers:
        session.term.say("Use /answer to check this attempt or retry the same request.")
    return not refused


def _leaving(session: Any) -> bool:
    return bool(session.panic_task) or session.term.ending is True


def _check_recorded_delivery(session: Any, view: Any, key: QuizKey) -> bool:
    # The winner is known, even when attribution of this HTTP attempt is not.
    # Only an owed attempt remains recoverable; detail checks its exact request id.
    if key in view.answers:
        if not _leaving(session):
            session.term.say("Use /answer to check delivery of this attempt.")
        return True
    return False


def _unconfirmed(session: Any, view: Any, key: QuizKey, message: str) -> None:
    retry = " Use /answer to check this attempt or retry the same request." if key in view.answers and not _leaving(session) else ""
    session.term.say(message + retry, "system")


async def _ask_answer(session: Any, view: Any, key: QuizKey, quiz: dict, pending: PendingAnswer | None = None) -> str | None:
    original = {**(pending.quiz if pending else quiz), "choice_identity": _identity(key)}
    origin = session.gateway.base_url
    form = _form(view, quiz)
    previous = quiz

    def presentation(current: dict) -> tuple[str, PromptContext, tuple]:
        if pending:
            available = _can_retry(view, key, current, pending)
            prompt = "Retry this exact answer? [y/N] " if available else "Retry is no longer offered here. Esc goes back."
        else:
            available = (current.get("state") in wire.ANSWERABLE and not current.get("secret_request")
                         and _form(view, current) == form)
            prompt = "Option number or your own words: " if available else "This form is no longer current. Esc goes back."
        lines = tuple(question_lines(original, origin, hint=False, current=current, show_form=available))
        if pending:
            own = {**pending.quiz, "answered_index": pending.body.get("option_index"), "comment": pending.body.get("comment")}
            lines += ((f"Previous answer: {answer_words(own)}", ""),)
        return prompt, lines, (key, form) if available and pending is None else ()

    def update() -> tuple[str, PromptContext, tuple] | None:
        # Only observe() replaces this exact row; the modal never reads the server for a repaint.
        nonlocal previous
        current = view.questions.get(key, previous)
        if current is previous:
            return None
        previous = current
        return presentation(current)

    prompt, context, target = presentation(quiz)
    return await session.term.ask(prompt, context=context, update=update, target=target)


async def _retry(session: Any, view: Any, ws: Any, key: QuizKey, quiz: dict, pending: PendingAnswer) -> None:
    if not _can_retry(view, key, quiz, pending):
        if not _ordinary_closure(quiz):
            session.term.show_question(quiz, session.gateway.base_url, hint=False)
        return
    yes = await _ask_answer(session, view, key, quiz, pending)
    if (yes or "").strip().lower() not in {"y", "yes"} or not session.same(view, ws):
        return
    if not _can_retry(view, key, view.questions.get(key, quiz), pending):
        # A later /answer can read back the attempt; a withdrawn confirmation cannot resume it.
        session.term.say("Retry is no longer offered. Nothing was resent.")
        return
    current = await _read_question(session, view, ws, key, pending.quiz, announce=True)
    if _can_retry(view, key, current, pending):
        await _post(session, view, ws, key, pending, retry=True)
        return
    if current.get("state") != "answered" and not _ordinary_closure(current):
        session.term.show_question(current, session.gateway.base_url, hint=False)
    if key in view.answers:
        session.term.say("Retry is no longer offered. Nothing was resent.")


def _keep(session: Any, view: Any, draft: Draft, restore: RestoreDraft | None, *, attempted: bool = False) -> None:
    if _leaving(session):
        note = "The terminal did not save this answer draft." if attempted else (
            "Answer draft was not sent. The terminal did not save it.")
        session.term.say(note, "system")
    elif restore and restore(draft.command, draft.target):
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


def _new_answer(key: QuizKey, quiz: dict, words: str, nonce: str) -> PendingAnswer:
    if not quiz.get("question") or not isinstance(quiz.get("options"), list) or quiz.get("secret_request"):
        raise wire.WireError("The question form is unavailable. No answer sent.")
    fields = answer_input(words, quiz)
    return PendingAnswer(quiz, {"decision_id": f"quiz:{key[0]}:{key[1]}", "request_id": nonce, **fields})


async def answer(session: Any, arg: str, draft: Draft | None, restore: RestoreDraft | None, nonce: str) -> None:
    view, ws = session.view, session.ws
    keep = draft
    attempted = False
    try:
        state = await session.read_state() if session.ready and view is not None else {}
        if keep and not keep.target and view and state and not questions(view, state) and any(
                row.get("secret_request") for row in questions(view, state, secret=True).values()):
            keep = None  # A paste intended for a protected form is never retained as an ordinary answer draft.
        if view is None or not (picked := await _choose(session, view, ws, state)):
            return
        key, ref, pending = picked
        announce = pending is None and bool(view.questions.get(key, {}).get("question"))
        quiz = await _read_question(session, view, ws, key, ref, announce=announce)
        if quiz.get("secret_request") and keep and not keep.target:
            keep = None  # An unclassified identity just resolved to a protected form, not an ordinary draft.
        if pending is not None:
            await _retry(session, view, ws, key, quiz, pending)
        elif not quiz.get("secret_request") and quiz.get("state") in wire.ANSWERABLE:
            binding = key, _form(view, quiz)
            words = arg if draft is not None and draft.target == binding else ""
            if words:
                session.term.show_question(quiz, session.gateway.base_url, hint=False)
            else:
                if keep is not None:
                    _keep(session, view, keep, restore)
                    keep = None
                    session.term.say("The kept draft is not an answer to this form. Choose an answer below.")
                restore = session.term.restore_slot()
                words = await _ask_answer(session, view, key, quiz)
                if not words or not words.strip():
                    return
                keep = Draft(f"/answer {words}", binding)
                quiz = await _read_question(session, view, ws, key, ref, announce=True) if session.same(view, ws) else {}
                if _ordinary_closure(quiz):
                    return  # Its reason was just rendered; the kept draft was never submitted.
                if not quiz or binding != (key, _form(view, quiz)) or quiz.get("secret_request"):
                    session.term.say("The question or its room changed. No answer sent.", "system")
                    return
            view.answers[key] = _new_answer(key, quiz, words.strip(), nonce)
            submitted, keep = keep, None
            attempted = True
            try:
                if not await _post(session, view, ws, key, view.answers[key]):
                    keep = submitted
            except wire.WriteNotStarted:
                # Only a verified pre-handoff cancellation returns custody of the unsent draft.
                view.answers.pop(key, None)
                keep, attempted = submitted, False
                raise
        elif not _ordinary_closure(quiz) and (not announce or quiz.get("state") != "answered"):
            session.term.show_question(quiz, session.gateway.base_url, hint=False)
    finally:
        if keep is not None:
            _keep(session, view, keep, restore, attempted=attempted)


async def secret(session: Any) -> None:
    view, ws = session.view, session.ws
    state = await session.read_state() if session.ready and view is not None else {}
    current = questions(view, state, secret=True) if state and session.same(view, ws) else {}
    requests = [(key, quiz) for key, quiz in current.items() if quiz.get("secret_request")
                or (quiz.get("native") is True and not quiz.get("question"))]
    if not requests:
        session.term.say("No open secret request is confirmed in this room. Check its card in the app.")
        return
    picked = requests[0] if len(requests) == 1 else await session.pick("Find a protected form:", [
        (f"{_label(key, quiz)} [{_identity(key)}]" if quiz.get("secret_request") else f"Check question [{_identity(key)}]",
         (key, quiz)) for key, quiz in requests])
    if not picked or not session.same(view, ws):
        return
    quiz = await _read_question(session, view, ws, *picked, protected_only=True)
    if quiz.get("secret_request") and quiz.get("state") in wire.ANSWERABLE:
        title = f"Project {one(quiz['project_name'])}" if quiz.get("project_name") else one(view.room.title)
        session.term.say(f"Open {session.gateway.base_url}/ in a browser or the app, select {title}, and open the "
                         "secret request’s protected form. Do not paste the value in this terminal or in chat.")
    elif quiz.get("secret_request"):
        session.term.show_question(quiz, session.gateway.base_url, hint=False)
    else:
        session.term.say("This question is not a protected form.")

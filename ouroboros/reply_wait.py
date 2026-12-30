"""What a task's readers and the chat that asked it hear while it waits for its model.

The wait lease carries model_request_facts to the queue. A helper's first loss also reaches its parent in the tree ledger.

The app shows such a wait on the work's card. A messenger has no card: its typing cue goes dark and nothing says why.
So each work keeps one fact, what that chat was told last (``ReplyWait``, on its ``TaskModelWait``), and both kinds of
wait share it: a wait for access, told from here (``on_access``: a spent quota, a lost sign-in, a connection turned
off), and an outage, told by its own notes (``on_connection``; ``loop_transport`` writes them) or, while a send still
waits for its Claudexor engine, from here (``on_engine``). Its callers bring only calls whose answer the owner awaits.
The chat hears what the reply waits for and what its owner can do, again when either changes, and once that the model
answers. A line needs the exact bot and chat that took the question and carries that address with it; without that proof
only the card and ordinary progress tell of it, and no room binding or saved chat stands in for it.

The fact of a messenger's question is one operation row of its work, written before the line it is about: whichever
copy of the work goes on after a Pause, a restart or a lost process reads it there, however old its checkpoint is. So
a line that may have gone out is never said again, and one that the work's own queue refused was not told. A question
from the app is remembered by its process alone.
"""

from __future__ import annotations

import functools
import logging
import math
import sqlite3
import time
from typing import Any, Callable, NamedTuple

from ouroboros._usage_wait import ACQUISITION_SLICE_SEC
from ouroboros.config import NETWORK_WAIT_BACKOFF_MAX_SEC
from ouroboros.deadline_utils import parse_deadline_ts
from ouroboros.host_notice import clause, composed
from ouroboros.store import StoreError, acquisition_budget
from ouroboros.task_store import handoff_row, patch_handoff

log = logging.getLogger(__name__)

KIND = "reply_waits"  # the work's operation rows of this fact (``store.ROW_BACKED_FIELDS``), one for each question
_UNREADABLE = (StoreError, sqlite3.Error, OSError, ValueError, TypeError)  # what a store that cannot say now raises
CONNECTION = "connection"  # what an outage waits for; an access wait names the access its row lacks
ENGINE = "the local Claudexor engine"  # that outage's cause while nothing was sent; the other causes are its notes' words
ENGINE_SENT = "the local Claudexor engine, for a request it may have"
AUTOMATIC = "retry_self"  # the step (``host_notice.STEPS``) of a wait that needs nothing from the owner
_LASTING_SEC = NETWORK_WAIT_BACKOFF_MAX_SEC  # a wait the quick retries end is over before anyone asks
_SAME_FORECAST_SEC = 300.0  # a reset that moves later, or runs over, by less is still the one that was told

REPLY_WAIT_NOTICE_TEMPLATES = {
    "quota": "The reply is waiting: {service} has no quota left.",
    "auth": "The reply is waiting: {service} needs a new sign-in.",
    "auth_account": "The reply is waiting: the {service} account {account} needs a new sign-in.",
    "auth_quota": "The reply is waiting: some {service} accounts need a new sign-in, the others have no quota left.",
    "unavailable": "The reply is waiting: no {service} account can take it now.",
    "connection_unavailable": "The reply is waiting: the connection to {service} is turned off or removed.",
    "": "The reply is waiting for access to {service}.",
    "reset_at": "The reset is expected at {at}.",
    "reset_passed": "The expected reset time has passed.",
    "reset_unknown": "The reset time is not known.",
    ENGINE: "The reply is waiting for the Claudexor engine. This request was not sent ($0).",
    ENGINE_SENT: "The reply is waiting for the Claudexor engine. It may already have the request, "
                 "so no second one is started.",
    "answered": "The model answers again. The reply continues.",
}


class Waits(NamedTuple):
    """What a reply waits for, as its chat is told. Plain facts: its row keeps them as a list."""

    what: str  # ``CONNECTION``, or the source, connection or model whose access is missing
    cause: str = ""
    account: str = ""  # the one to sign in to, where the line names it
    step: str = AUTOMATIC
    reset: float | None = None  # when access is expected back, only while that is still ahead


class ReplyWait:
    """One work's fact. The wait owner's lock keeps it one across the calls that wait at once."""

    def __init__(self, owner: Any):
        self.owner = owner
        self.emit_progress: Callable[..., Any] | None = None  # the work's typed progress path, bound by its agent
        self.told: Waits | None = None  # what the chat heard last, until the model answers
        self.before: Waits | None = None  # what ``told`` replaced: the fact again when the line about it is refused
        self.read = False  # an earlier execution's row was looked for
        self.open: dict[str, Waits] = {}  # this work's calls that wait for access now
        self.since: dict[str, float] = {}  # monotonic, by what is waited for: since when the chat has not heard of it
        self.outage = ""  # the cause of the outage at its last look
        self.declined: tuple[Waits | None, float] = (None, 0.0)  # a line the queue refused; monotonic: not offered before

    def _question(self) -> dict:
        """The owner message this work answers, by reference."""
        task = self.owner.task
        metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
        return task.get("origin_message_ref") or metadata.get("origin_message_ref") or {}

    @functools.cached_property
    def chat(self) -> dict | None:
        """The bot and chat that took the question; ``{}`` when it was asked for in the app, whose row is not even read;
        ``None`` when a messenger took it and its row proves neither. Kept once read: a wait looks several times a second."""
        from ouroboros.chat_references import (
            TELEGRAM_SOURCE,
            proven_address,
            reply_transport_from_metadata,
            telegram_chat_row,
        )
        from ouroboros.project_dialogue import resolve_owner_message_source

        root, metadata, ref = self.owner.canonical_root, self.owner.task.get("metadata"), self._question()
        address = reply_transport_from_metadata(root, metadata if isinstance(metadata, dict) else {}, anchor=False, strict=True)
        if address or not telegram_chat_row(TELEGRAM_SOURCE, ref.get("chat_id"), ref.get("client_message_id")):
            return address
        return proven_address(resolve_owner_message_source(root, ref) or {}) or None

    def _asked(self) -> dict | None:
        """``chat``, with what an earlier execution told it, or ``None`` while the store cannot say: a wait can last for
        days, so its next look asks again."""
        try:
            with acquisition_budget(ACQUISITION_SLICE_SEC):
                if self.chat and not self.read:
                    self._recall()
                return self.chat
        except _UNREADABLE:
            return None

    def _recall(self) -> None:
        """The row of this work, else of the one it retries, outranks what a checkpoint says: it was written later."""
        task = self.owner.task
        earlier = task.get("timeout_retry_from") or (task.get("_working_recovery") or {}).get("source_task_id")
        for task_id in filter(None, (self.owner.task_id, earlier)):
            if (row := handoff_row(self.owner.canonical_root, task_id, self._op_id())) is not None:
                self.told = Waits(*row["told"][:len(Waits._fields)]) if row["told"] else None
                break
        self.read = True

    def _op_id(self) -> str:
        return f"{KIND}:{self._question().get('client_message_id') or ''}"

    def _keep(self, told: Waits | None) -> bool:
        """Record ``told`` before its line goes out. ``False``: the store cannot take it now, or a newer execution of this
        work holds the row; then nothing is said."""
        if self.chat:
            facts = {"told": told, "task_attempt": self.owner.attempt}
            try:
                with acquisition_budget(ACQUISITION_SLICE_SEC):
                    kept = patch_handoff(self.owner.canonical_root, self.owner.task_id, KIND, self._op_id(),
                                         lambda row: None if row and row["task_attempt"] > self.owner.attempt else facts)
                if kept is not facts:
                    return False
            except LookupError:
                pass  # a work without a record of its own has no later copy either
            except _UNREADABLE:
                log.debug("What the chat of %s is told cannot be recorded now", self.owner.task_id, exc_info=True)
                return False
        self.before, self.told = self.told, told
        return True

    def refused(self) -> None:
        """The work's own queue did not take the line just recorded: nobody heard it, so the fact before it stands again,
        and the same line is due again in a minute."""
        with self.owner.lock:
            now = time.monotonic()
            self.declined = self.told, now + _LASTING_SEC
            if self.told is not None:
                self.since[self.told.what] = now
            if not self._keep(before := self.before):
                self.told = before

    def on_access(self, row: dict, *, checked: bool) -> None:
        """Tell of a call's wait for access when the chat has not heard it. At once, unless this look found access back
        (not ``checked``): of another service, when the owner can act or the reset is a while away; of the same one, when
        there is a new step to take or Auto was switched. Else once it lasts: a pool can turn from one cause, signed-out
        account or forecast to another at every try."""
        with self.owner.lock:
            if self.emit_progress is None or not (chat := self._asked()):
                return
            cause, step = _access(row)
            # As on the card, the one account to sign in to; only in the owner's private chat (a group's id is negative).
            account = row["credential_profile_id"] if cause == "auth" and int(chat["conversation_id"]) > 0 else ""
            reset, now = parse_deadline_ts(row["reset_at"]), time.time()
            ahead = reset.timestamp() if reset is not None and reset.timestamp() > now else None
            waits = Waits(row["source"] or row.get("connection") or row["model"], cause, account, step, ahead)
            self.open[row["wait_id"]] = waits
            if (told := self.told) is None or told.what != waits.what:
                soon = step != AUTOMATIC or ahead is not None and ahead - now >= _LASTING_SEC
            else:
                soon = told.step != step and (step != AUTOMATIC or told[:3] == waits[:3])
            if self._news(waits, 0.0, checked and soon):
                self._say(waits, row)

    def left(self, wait_id: str) -> None:
        with self.owner.lock:
            self.open.pop(wait_id, None)

    def on_connection(self, waited: float, pause: float, cause: str = "", *, confirm: bool) -> dict | None:
        """The facts of an outage's note when that note is to tell the chat, else ``None``. ``{}``: asked for in the app,
        where it stays ordinary progress. ``confirm``: what is missing is the owner's word to send there, told at once.
        Of an outage a messenger's chat knows, another ``cause`` is news once it alone has lasted, or when its next try is
        further off than any quick retry: one that turns at every try is none. The app reads each cause as it comes."""
        with self.owner.lock:
            chat, soon = self._asked(), pause >= _LASTING_SEC
            waits = Waits(CONNECTION, cause if chat and not confirm else "", step="confirm" if confirm else AUTOMATIC)
            if chat and self.told is not None and self.told.what == CONNECTION:
                waited, soon = 0.0, pause > _LASTING_SEC
                if self.outage != waits.cause:
                    self.since.pop(CONNECTION, None)
            self.outage = waits.cause
            return None if chat is None or not self._news(waits, waited, confirm or soon) else self._facts(_mark(waits))

    def on_engine(self, waited: float, *, sent: bool) -> None:
        """Tell the messenger's chat of a send that has waited this long for its Claudexor engine: no note of an outage is
        written before that send ends, which can take the call's whole time. ``sent``: the engine may have the request."""
        with self.owner.lock:
            waits = Waits(CONNECTION, ENGINE_SENT if sent else ENGINE)
            if self.emit_progress and self._asked() and self.on_connection(waited, 0.0, waits.cause, confirm=False):
                self._say(waits)

    def engine_answers(self) -> None:
        """The engine is back: its next silence counts from its own start. What the chat was told stands until the model
        answers, and an outage of the provider behind that engine goes on counting."""
        with self.owner.lock:
            if self.outage in (ENGINE, ENGINE_SENT):
                self.since.pop(CONNECTION, None)

    def answered(self, *, outage: bool, lost: bool) -> tuple[str, dict | None]:
        """The model answered a round and no call of this work waits: the only proof that a told wait is over. One note
        says so: its words and facts here, or, without words, the facts for the closing note of the outage or of the
        ``lost`` answers, which says more. ``None``: the chat is owed nothing now. No later round may come to say it, so
        a store that is busy is asked twice."""
        from ouroboros.owner_wait import fresh_input

        with self.owner.lock:
            if self.open:
                return "", None
            self.since.clear()
            if self.told is None and (self.read or fresh_input(self.owner.task)):
                return "", None
            chat, told = self._asked() or self._asked(), self.told
            if chat is None or told is None or not (self._keep(None) or self._keep(None)):
                return "", None
            if not chat:
                return "", {} if outage else None
            if lost or outage and told.what == CONNECTION:
                return "", self._facts("recovered")
            text, meta = composed("reply_wait", [clause(REPLY_WAIT_NOTICE_TEMPLATES["answered"])])
            return text, {**self._facts("recovered"), **meta}

    def _facts(self, mark: str) -> dict:
        """What makes a line of progress one for the chat that asked: that chat's address, proven before the line was
        recorded as told, so its delivery reads none. ``{}``: asked for in the app."""
        from ouroboros.chat_references import ADDRESS, REPLY_ADDRESS

        return {"transport": {**self.chat, ADDRESS: REPLY_ADDRESS, "reply_wait": mark}} if self.chat else {}

    def _heard(self, waits: Waits) -> bool:
        return self.told is not None and self.told[:-1] == waits[:-1]  # all but the forecast

    def _news(self, waits: Waits, waited: float, soon: bool) -> bool:
        """Whether the chat is to hear of this wait now, which then is recorded as told. Of the calls that wait at once one
        speaks: a wait only the owner can end, else the one already told. What the chat has not heard counts from its
        first look, across the calls' retries, and never from the wait for something else."""
        speaks = min((waits, *self.open.values()), key=lambda other: (other.step == AUTOMATIC, not self._heard(other)))
        if speaks[:-1] != waits[:-1]:
            return False
        now, told = time.monotonic(), self.told
        if (self._heard(waits) and time.time() < (told.reset or math.inf) + _SAME_FORECAST_SEC
                and (waits.reset or 0.0) <= (told.reset or 0.0) + _SAME_FORECAST_SEC):
            self.since.clear()
            return False
        start = self.since[waits.what] = min(now - waited, self.since.get(waits.what, now))
        line, until = self.declined
        if (line is not None and line[:-1] == waits[:-1] and now < until
                or not soon and now - start < _LASTING_SEC or not self._keep(waits)):
            return False
        self.since.clear()
        return True

    def _say(self, waits: Waits, row: dict | None = None) -> None:
        """One typed line on the work's own progress path, about the access ``row`` lacks or, without one, its engine.
        A failure can follow a line that went out, so it is logged and not repeated: it never ends or holds up the wait."""
        try:
            parts = _access_line(row, waits) if row else [clause(REPLY_WAIT_NOTICE_TEMPLATES[waits.cause])]
            text, meta = composed("reply_wait", parts, step=waits.step)
            if self.emit_progress(text, incident={**self._facts(_mark(waits)), **meta}) is False:
                self.refused()
        except Exception:
            log.warning("The chat of %s may not have heard that its reply waits", self.owner.task_id, exc_info=True)


def model_request_facts(usage: dict, round_idx: int | None, losses: dict, waiting_for: str, *,
                        waited_sec: float, left_sec: float, ends: bool) -> dict:
    """Facts for supervisor.task_model_wait and the parent alert. The round's oldest loss identifies the alert.
    A lost answer leaves receipt, outcome and any unreported cost unknown. The latest attempt may have ended differently."""
    from ouroboros.peer_roster import iso_from_epoch
    from ouroboros.transport_custody import _unsent_call, lost_answer_id, mixed_call, received_terminal_failure, round_call_tail

    now = time.time()
    row = next(round_call_tail(usage, round_idx), {})
    pending = usage.get("_pending_transport_outcome") or {}
    ended = ("earlier_variant_sent" if mixed_call(row) else "not_sent" if _unsent_call(row) else
             "answer_lost" if lost_answer_id(row) else "refused" if received_terminal_failure(row) else "unknown")
    cause = pending.get("transport_cause_type") if pending.get("physical_attempt_id") == row.get("physical_attempt_id") else ""
    return {"round_id": row.get("round_id") or "", "loss_id": next(reversed(losses), ""), "lost_answers": len(losses),
            "last_ended_request": ended, "cause": cause or row.get("failure_code") or "", "waiting_for": waiting_for,
            "since": iso_from_epoch(round(now - waited_sec)),
            "wait_ends_at" if ends else "next_try_at": iso_from_epoch(round(now + left_sec))}


def outage_facts(waited: float, pause: float, cause: str = "", *, confirm: bool = False) -> dict | None:
    """What the current call's outage note carries as its ``incident`` (``ReplyWait.on_connection``)."""
    from ouroboros.model_wait import current_model_wait, owner_awaits_current_call

    waiter = current_model_wait()
    return (waiter.reply_wait.on_connection(waited, pause, cause, confirm=confirm)
            if waiter is not None and owner_awaits_current_call(any_root=True) else None)


def engine_wait(waited: float | None, *, sent: bool = False) -> None:
    """The current send has waited this long for its engine (``ReplyWait.on_engine``); ``None``: the engine answers it."""
    from ouroboros.model_wait import current_model_wait

    waiter = current_model_wait()
    if waiter is None or not waiter.author_call_awaited():
        return
    if waited is None:
        waiter.reply_wait.engine_answers()
    else:
        waiter.reply_wait.on_engine(waited, sent=sent)


def say(emit_progress: Callable[..., Any], text: str, facts: dict | None) -> None:
    """An outage's note with those facts. An explicit ``False`` of the work's queue proves that nothing went out and that
    chat was told nothing; the end of its wait is offered once more at once, since no later round may come to say it."""
    from ouroboros.model_wait import current_model_wait

    offers = 2 if facts and facts["transport"]["reply_wait"] == "recovered" else 1
    if all(emit_progress(text, incident=facts) is False for _ in range(offers)) and facts:
        current_model_wait().reply_wait.refused()


def _mark(waits: Waits) -> str:
    return "entered" if waits.step == AUTOMATIC else "action_required"


def _access(row: dict) -> tuple[str, str]:
    """``(cause, step)`` as the wait's card reads its row: a refusal that confirmed no cause names none, and a direct
    route's ``auth`` is about its key, not a sign-in. A step says that the reply goes on by itself only where it does."""
    cause = row.get("access_reason", row["reason"])
    if cause == "connection_unavailable" and (row["auto_continue"] or not row["source"]):
        return cause, "restore_access"
    if cause == "auth" and row["source"]:
        return cause, "sign_in_again" if row["auto_continue"] else "sign_in_then_retry"
    return "" if cause == "auth" else cause, "try_on_card" if row["requires_owner_action"] else AUTOMATIC


def _access_line(row: dict, waits: Waits) -> list[dict]:
    """The cause and, where a quota can be behind it, the engine's reset in the install's own time zone; one that cannot
    be read or shown is not known. The service is named; the provider's words and codes stay on the card."""
    from ouroboros.consciousness_view import clock_at
    from ouroboros.route_health import connection_display_for_route

    words = REPLY_WAIT_NOTICE_TEMPLATES
    service = row["source"].capitalize() or connection_display_for_route(row["model"]) or row["model"]
    parts = [clause(words["auth_account"], service=service, account=waits.account) if waits.account else
             clause(words.get(waits.cause, words[""]), service=service)]
    if waits.cause in ("quota", "auth_quota", "unavailable"):
        try:
            parts.append(clause(words["reset_at"], at=clock_at(waits.reset)) if waits.reset is not None else
                         clause(words["reset_passed" if parse_deadline_ts(row["reset_at"]) else "reset_unknown"]))
        except (OverflowError, ValueError, OSError):  # a date no local clock can show
            parts.append(clause(words["reset_unknown"]))
    return parts

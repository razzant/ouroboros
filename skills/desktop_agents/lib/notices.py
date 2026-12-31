"""Room notices the skill owes: settings changes, late delivery facts, letters whose watch ended untaken, and kept
answers waiting to be read.

Each is one passive line through the host's keyed ``POST /project-notice`` (no model turn, no mirror). It is written
down before it is sent, with its key, text and room exactly as decided (``Outbox.owe_notice``; a letter's line in the
write that ended it, ``Outbox.transition``), and stays owed until
the host acknowledges that key or refuses the line for good. A host that cannot be reached, is busy (429) or could
not confirm (5xx) is asked again by the watcher with the same key and text, which the host answers with the row it
first wrote, so the line appears once however often it is asked. A retry sends the line alone, never again the
settings change or the letter it tells of. A room's line goes only to the room it was written for, in that
incarnation: closed, reopened or moved, it gets none, and nothing goes to Main in its place. The skill asks the host's
placement before each attempt and the host compares the Project's identity again as it writes
(``expected_incarnation``); a placement that cannot be read or proved is not a move, so the line waits, as it does
through Panic. A line still owed after the outbox's 30 days goes unsent.
"""
from __future__ import annotations

import threading
from typing import Callable, Optional

from . import common as c
from . import connect
from .authority import _over
from .store import REPLIED, answer_line, unproved_reply

RETRY_SEC = 30  # how long a line waits when the host names no time; the host's own ``retry_after_s`` up to 300 s
_OWED = "kept and tried again until the host takes it"


class Notices:
    """The owed notices of a ``Service``: uses its ``outbox``, ``notify``, ``_room_still``, Panic and admission."""

    def watch_once(self, live: Optional[threading.Event] = None) -> int:
        """The watcher's pass, then one attempt at each owed line that is due. A kept answer's pointer writes how it
        ended into its letter's record."""
        waiting = super().watch_once(live)
        if _over(live) or not self._host_ok():
            return waiting
        for row in self.outbox.due_notices():
            if _over(live) or not self._host_ok():
                break
            corr_id = row.get("corr_id")
            reply = corr_id and row["key"] == f"peer-reply:{corr_id}"
            if reply:
                record = self.outbox.get(corr_id)
                if not (record and record.get("reply_text")) or unproved_reply(record):
                    if not self._host_ok() or _over(live):
                        break
                    self.outbox.end_notice(row["key"])
                    continue
            done, why = self._post(row, live)
            if done is not None and reply:
                self.outbox.transition(corr_id, states={REPLIED},
                                       pointer="noted" if done else f"not noted: {why}")
        return waiting

    def _owe(self, key: str, text: str, where: dict, task_id: str, live: Optional[threading.Event] = None,
             then: Optional[Callable[[], None]] = None, **more) -> tuple[Optional[bool], str]:
        """Write one line down for the room ``where`` (``{}``: this installation's own Main, with no room to ask
        about), run ``then`` once it is written down, then try it once."""
        row = self.outbox.owe_notice(key, RETRY_SEC, text=text, return_to=where,
                                     origin_task_id=task_id if where else "", **more)
        if then is not None:
            then()
        return self._post(row, live)

    def _destination(self, row: dict) -> Optional[bool]:
        still = self._room_still(row)
        if still and row["key"].startswith(("peer-placement:", "peer-untaken:")):
            # Busy or held (including sleep and unreadable controls) waits. Gone, including Stop,
            # failure or a passed deadline, retires the notice.
            source = self._source_state(row)
            return False if source == "gone" else None if source else True
        return still

    def _post(self, row: dict, live: Optional[threading.Event] = None) -> tuple[Optional[bool], str]:
        """One attempt at an owed line: ``(True, "")`` once the host has it, ``(False, why)`` when the host refuses it
        for good or its room is no longer that room (either way it is owed no more), ``(None, "")`` while it stays
        owed: Panic, a watcher run that ended, a placement that cannot be read, a host that cannot be reached or asks
        to wait. No lock of the outbox is held while the host is asked. A refusal that comes while this skill is not
        the one switched on is Off's, not the room's, so the line stays owed to the next run."""
        key, where = str(row["key"]), row.get("return_to") or {}
        if not self._host_ok() or _over(live):
            return None, ""
        still = self._destination(row)
        if still and (ref := row.get("corr_id")) and key == f"peer-untaken:{ref}":
            record = self.outbox.get(ref)
            if not self._host_ok() or _over(live):
                return None, ""
            moot = not record or c.letter_taken(record) or self._late_take(record)
            if not self._host_ok() or _over(live):
                return None, ""
            if moot:
                self.outbox.end_notice(key)
                return False, "no outstanding take to report"
            still = self._destination(row)  # the transcript read can outlast a deadline or a change of room
        if not self._host_ok() or _over(live):
            return None, ""
        if still is None:
            self.outbox.end_notice(key, wait=RETRY_SEC)
            return None, ""
        why = "" if still else "the room that sent the letter closed or changed"
        if still:
            try:  # a Project line names the room's identity as it was written down; the host compares as it writes
                code, body = self.notify(where.get("project_id"), key, str(row["text"]),
                                         str(where.get("incarnation") or ""))
            except Exception as exc:  # an unreachable host: the same line later
                code, body = 0, {"error": str(exc)}
            if code in (0, 429) or code >= 500:
                self.outbox.end_notice(key, wait=max(1.0, min(float(body.get("retry_after_s") or RETRY_SEC), 300.0)))
                return None, ""
            if not (code == 200 and body.get("ok") is True):
                if _over(live) or not self._skill_ok():
                    return None, ""
                why = f"{code} {body.get('error') or ''}".strip()[:200]
        self.outbox.end_notice(key)
        return not why, why

    def _settings_room(self, origin: dict) -> dict:
        """Where the owner is told that another program's settings changed: the Project or Main that asked. Work
        whose room takes no passive notice (a scheduled or API run, a Presence conversation) changed the owner's
        settings all the same, so that is told once in Main as this installation's own notice (``{}``, with no work
        to ask about)."""
        where = origin["return_to"]
        own = "local" in where or not where
        return {"return_to": {} if own else where, "origin_task_id": "" if own else str(origin.get("task_id") or "")}

    def _notice(self, origin: dict, key: str, text: str) -> str:
        """The settings line, in ``_settings_room``: ``text`` is only the setting and how to take it out, and names no
        work, room, chat or message. The change marked ``key`` and that room on its record before it wrote; the mark
        leaves once the line is written down here, before the host is asked (``connect.settle_notice``). Returns what
        the result says."""
        room = self._settings_room(origin)
        if not self.notify:
            return "shown here only (no host notice is available)"
        done, why = self._owe(key, text, room["return_to"], room["origin_task_id"],
                              then=lambda: connect.settle_notice(self.state_dir, key))
        own = not room["return_to"]
        if done:
            return "noted in Main (this room takes no passive notice)" if own else "noted in this room"
        place = "Main" if own else "room"
        return f"{place} notice is {_OWED}" if done is None else f"{place} notice failed: {why}"

    def _keep(self, kept: dict, why: str = "", live: Optional[threading.Event] = None) -> dict:
        """The answer stays readable in the room that asked, which gets a one-line pointer from the look that ended
        the letter so (``kept`` is that look's own write; ``live`` is that look's latch)."""
        return self.outbox.transition(kept["corr_id"], states={REPLIED}, pointer=self._pointer(kept, live),
                                      **({"late_delivery": why} if why else {})) or kept

    def _pointer(self, record: dict, live: Optional[threading.Event] = None) -> str:
        """One passive line in the Project or Main room that asked: that an answer is kept, for which letter, and what
        the owner does next, in their words (the call that reads it is in the model's own results, never here). It
        carries no answer text and wakes no work; other rooms get none. The write that kept the answer already owes
        it (``Outbox.transition``); during Panic, or once the look's run ended, the watcher sends it later."""
        where = record.get("return_to") or {}
        if "local" in where or not where or not self.notify:
            return "none"
        corr_id = str(record["corr_id"])
        done, why = self._owe(f"peer-reply:{corr_id}", answer_line(record), where,
                              str(record.get("origin_task_id") or ""), live, corr_id=corr_id)
        return "noted" if done else f"not noted yet: {_OWED}" if done is None else f"not noted: {why}"

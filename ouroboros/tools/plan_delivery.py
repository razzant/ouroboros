"""What one participant is told about the council (``plan_ask.participant_content``), and what the critics of a change
are told about the plan of its work (``plan_of_work_section``).

Selection over the plan record: the asks since the one this seat last answered in the
conversation its next turn goes on (a thread holds only what was sent into it), and the
replies to EARLIER asks that the materials of that ask did not hold — a late settlement
is never lost to the ask index or to a clock (scope R1, F2). Hydration from the retained
sources: prose a reply or a revision lost to the record index's bound (``plan_record._fit``)
is read back when it fits one attachment, otherwise the omission is named with the source's
address. Pure selection plus bounded reads; nothing here writes.
"""
from __future__ import annotations

import copy
import json
from itertools import dropwhile, takewhile
from typing import Any, Dict, List, Mapping, Optional

from ouroboros import plan_record


def _conversation(row: Mapping[str, Any]) -> str:
    """Where an answered row's turn went: its thread (named only as the prior one when no receipt confirmed the turn),
    ``api_chat``, or "" for an older row that names neither."""
    receipt, slot = row.get("review_thread_receipt") or {}, row.get("slot") or {}
    thread = str(row.get("review_thread_id") or receipt.get("prior_thread_id") or "")
    return thread or ("api_chat" if (slot.get("route") or row.get("route")) == "api_chat" else "")


def last_answer_row(record: Mapping[str, Any], seat_id: str,
                    conversation: Optional[str] = None) -> tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """``(ask, participant_row)`` of this seat's latest answered ask; with ``conversation`` (the thread its next turn goes
    into, "" when none is named, or ``api_chat``), of the latest it answered THERE: what it was told elsewhere is not in
    that conversation. A last answer whose row names no conversation counts, as it did before rows named one."""
    answers = [(ask, row) for ask in record.get("asks") or [] for row in ask.get("participants") or []
               if str(row.get("seat_id") or "") == seat_id and row.get("status") == "answered"]
    if conversation is not None and answers and _conversation(answers[-1][1]):
        answers = [found for found in answers if conversation and _conversation(found[1]) == conversation]
    return answers[-1] if answers else (None, None)


def reading_seats(record: Mapping[str, Any], participants: Any) -> Dict[str, str]:
    """Only a new writable turn rebuilds the copy; any earlier pending reader of that copy holds the seat.

    The thread area is keyed by task, surface and seat id, not the catalog row's current route. Another ask at
    that id neither settles a pending reader nor proves which copy it was given. A read-only turn reads the copy
    when it continues the copy's thread: the ``continued_thread`` its row kept when the ask was prepared, or the
    thread its reply reports; no later reply changes that choice. A continued row recorded before that field may
    have taken the copy's thread, so it holds while the seat has one.
    """
    from ouroboros.review_checking import writable_seat

    checking_threads: Dict[str, set[str]] = {p.seat_id: set() for p in participants if writable_seat(p.slot)}
    reading: Dict[str, str] = {}
    if not checking_threads:
        return reading
    for ask in record.get("asks") or []:
        for row in ask.get("participants") or []:
            seat_id = str(row.get("seat_id") or "")
            status = row.get("status")
            if seat_id not in checking_threads or status not in ("pending", "answered"):
                continue
            frozen = row.get("slot")
            slot = frozen if isinstance(frozen, Mapping) else {}
            if (slot.get("route") or row.get("route")) == "api_chat":
                continue  # packet and native API routes never own the checking copy
            # An explicitly frozen empty access meant readonly; missing legacy access is not proof of readonly.
            may_hold = slot.get("session_access") not in ("", "readonly")
            thread_id = str(row.get("review_thread_id") or "")
            threads = checking_threads[seat_id]
            if status == "answered":
                # Settled turns don't hold the copy, but a later read-only turn may reuse their bound thread.
                if may_hold and thread_id:
                    threads.add(thread_id)
            elif may_hold or threads & {thread_id, str(row.get("continued_thread") or "")} or (
                    "continued_thread" not in row and row.get("continued") and threads):
                asked = ask.get("ask_id") or "an earlier ask"
                reading[seat_id] = (
                    f"its reply to {asked} returned but was not linked yet, so this ask skipped it" if row.get("settlement_deferred")
                    else f"may still be reading {asked} in its checking copy (reply not settled"
                    + ("; outcome unknown" if row.get("unresolved") else "")
                    + "); a new turn would rebuild that copy, so this ask skipped it")
    return reading


def _named_own(row: Mapping[str, Any], seat_id: str) -> Mapping[str, Any]:
    """This seat's own answer, told beside its peers' and named as its own; any other row unchanged."""
    own = row.get("seat_id") == seat_id and row.get("status") == "answered"
    return {**row, "seat_id": f"{seat_id}, your own seat"} if own else row


def asks_since(record: Mapping[str, Any], seat_id: str, anchor: Optional[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """The asks from ``anchor`` (``last_answer_row``) on, every ask without one. This seat's own answers after it are not
    known to be in the conversation that goes on, so they are told beside its peers', named as its own."""
    at = (anchor or {}).get("ask_id")
    out: List[Dict[str, Any]] = []
    for ask in dropwhile(lambda ask: anchor and ask.get("ask_id") != at, record.get("asks") or []):
        rows = ask.get("participants") or []
        if ask.get("ask_id") != at:
            rows = [_named_own(row, seat_id) for row in rows]
        out.append({**ask, "participants": rows})
    return out


def _address(ask: Mapping[str, Any], participant: Mapping[str, Any]) -> str:
    return f"{ask.get('ask_id')}:{participant.get('seat_id')}"  # an answered seat is never reopened: one answer, for good


def new_replies(record: Mapping[str, Any]) -> List[str]:
    """The answers (``<ask_id>:<seat_id>``) new to the materials of an ask prepared from ``record``: recorded
    in it and named by no earlier ask. The ask's row keeps them, so the rows up to an ask name every answer
    its materials could tell, and each answer is named once, however long the council runs."""
    asks = record.get("asks") or []
    named = {address for ask in asks for address in ask.get("new_replies") or ()}
    answered = [_address(ask, p) for ask in asks for p in ask.get("participants") or [] if p.get("status") == "answered"]
    return [address for address in answered if address not in named]


def late_peer_replies(record: Mapping[str, Any], seat_id: str, anchor: Optional[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Copies of the asks BEFORE ``anchor`` (``last_answer_row``: the ask its conversation goes on from) carrying only
    the replies the anchor's materials did not hold: those no row up to it names (``new_replies``).
    Dates cannot tell: an ask is stamped after its materials were read, and a reply is recorded after
    its own ``answered_at``. An anchor recorded before rows named them still compares the two. The
    ask's head and the attribution are kept; what that conversation holds is not repeated. This seat's
    own answer is among them only where its row and the anchor's name two different conversations. Without
    an anchor the whole record is new to it, so nothing is late."""
    if anchor is None:
        return []
    earlier = list(takewhile(lambda ask: ask.get("ask_id") != anchor.get("ask_id"), record.get("asks") or []))
    named = {address for ask in (*earlier, anchor) for address in ask.get("new_replies") or ()}
    exact, since = "new_replies" in anchor, str(anchor.get("ts") or "")
    here = next((_conversation(p) for p in anchor.get("participants") or [] if p.get("seat_id") == seat_id), "")
    out: List[Dict[str, Any]] = []
    for ask in earlier:
        late = [_named_own(p, seat_id) for p in ask.get("participants") or [] if p.get("status") == "answered"
                and (str(p.get("seat_id") or "") != seat_id or (here and _conversation(p) not in ("", here)))
                and (_address(ask, p) not in named if exact else str(p.get("answered_at") or "") >= since)]
        if late:
            out.append({**{k: ask.get(k) for k in ("ask_id", "ts", "revision", "message")},
                        "participants": copy.deepcopy(late), "late_replies": True})
    return out


def delivered_asks(state_root: Any, task_id: str, asks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The council's asks as a participant is told them, every answer's prose present: prose the
    index moved out (``plan_record._fit``) is read back from the retained reply source when it fits
    one attachment (``EVIDENCE_PER_ITEM_BYTES``), else the omission is named with the source's address."""
    from ouroboros.review_ledger import read_source
    from ouroboros.tools import plan_evidence

    out = copy.deepcopy(list(asks))
    for participant in (p for ask in out for p in ask.get("participants") or []):
        reply = participant.get("reply")
        if not isinstance(reply, dict) or reply.get("prose_inline", True):
            continue
        ref = participant.get("reply_ref") if isinstance(participant.get("reply_ref"), dict) else {}
        inner = ref.get("ref") if isinstance(ref.get("ref"), dict) else {}
        chars, retained = int(ref.get("chars") or 0), ref.get("status") == "retained"
        parsed = None
        if retained and chars <= plan_evidence.EVIDENCE_PER_ITEM_BYTES:
            try:
                parsed, _error = plan_record.parse_reply(read_source(state_root, task_id, ref).decode("utf-8"))
            except (OSError, ValueError, KeyError, TypeError):
                parsed = None
        if parsed is not None:
            reply.update(prose=str(parsed.get("prose") or ""), prose_inline=True)
            continue
        reply["prose_omitted"] = {"chars": chars, "address": str(inner.get("path") or ""),
                                  "reason": ("unreadable" if retained and chars <= plan_evidence.EVIDENCE_PER_ITEM_BYTES
                                             else "too_large" if retained else "not_retained")}
    return out


def delivered_revision(state_root: Any, task_id: str, revision: Mapping[str, Any]) -> Dict[str, Any]:
    """A revision with its prose present: text the index moved out is read back from the
    revision's retained source (``text_ref``), so a repeat participant's delta diffs the text it
    saw, never a blank. When the source cannot be read the copy says so (``plan_unavailable``
    names the address) instead of standing in as an empty plan."""
    out = dict(revision)
    if revision.get("plan_inline", True) or not isinstance(revision.get("text_ref"), dict):
        return out
    from ouroboros.artifacts import read_actor_source_bytes

    try:
        payload = json.loads(read_actor_source_bytes(state_root, task_id, revision["text_ref"]).decode("utf-8"))
        out.update(plan=str(payload.get("plan") or ""), plan_inline=True)
    except (OSError, ValueError, KeyError, TypeError):
        out["plan_unavailable"] = str(revision["text_ref"].get("path") or "")
    return out


_WORK_PLAN = ("## The plan of the work that asks for this review\n\n"
              "Its author's account: neither the owner's words nor law for the change.\n\n")
_UNREAD_PLAN = "The plan record of work {} could not be read: {}"
_UNREAD_LINE = "No plan was found; a work before {} could not be read."
_OF_ITS_WORK = "It is the plan of work {}, which this one belongs to; the change may be one part of it.\n\n"
_OF_EARLIER_WORK = "It is the plan of work {}, an earlier one that this work continues: it may be about something else or already done.\n\n"


def plan_of_work_section(ctx: Any) -> str:
    """The plan of the work that asks for a review, for the critics of its change: the revision a council seat last
    answered about, whole, and what its author wrote afterwards. It is the plan of the reviewing task, else of the
    nearest work it belongs to (its parent, its root, then the works that root continues), named. Empty for a work
    without a plan; what could not be read is said and never fails the review. The host compares nothing with the diff."""
    task_id = str(getattr(ctx, "task_id", "") or "")
    root = getattr(ctx, "budget_drive_root", None) or getattr(ctx, "drive_root", None)
    owner, gaps = task_id, []
    try:
        for owner, whose in _line_of_work(ctx, root, gaps) if task_id and root else ():
            record = plan_record.load_plan_record(root, owner)
            if plan_record.latest_revision(record) is not None:
                return _work_plan(record, lambda row, of=owner: delivered_revision(root, of, row), whose.format(owner))
    except Exception as exc:  # optional context: its reader's failure is a fact for the critic, not for the wave
        return _WORK_PLAN + _UNREAD_PLAN.format(owner, f"{type(exc).__name__}: {exc}")
    return _WORK_PLAN + _UNREAD_LINE.format(gaps[0]) if gaps else ""


def _line_of_work(ctx: Any, root: Any, gaps: List[str]) -> Any:
    from ouroboros.tools.commit_gate import resolve_root_task_id
    from supervisor.continuation_admission import continuation_ancestry

    task, tree, metadata = str(ctx.task_id), resolve_root_task_id(ctx), getattr(ctx, "task_metadata", None)
    parent = str((metadata if isinstance(metadata, dict) else {}).get("parent_task_id") or "")
    yield task, ""
    yield from ((name, _OF_ITS_WORK) for name in dict.fromkeys((parent, tree)) if name and name != task)
    yield from ((name, _OF_EARLIER_WORK) for name in continuation_ancestry(root, tree, gaps)[1:])


def _work_plan(record: Mapping[str, Any], whole: Any, whose: str = "") -> str:
    from ouroboros.tools.plan_packet import render_delta, render_revision

    head = f"{_WORK_PLAN}{whose}"
    latest = plan_record.latest_revision(record)
    answered = {ask.get("revision") for ask in record["asks"] if any(p.get("status") == "answered" for p in ask["participants"])}
    seen = next((row for row in reversed(record["revisions"]) if row["n"] in answered), None)
    if seen is None:
        return f"{head}No council seat has answered about it.\n\n{render_revision(whole(latest))}"
    seen, latest = whole(seen), whole(latest)
    if seen["n"] == latest["n"]:
        return f"{head}The council answered about this text.\n\n{render_revision(seen)}"
    head += (f"The council last answered about revision {seen['n']}. Its author has written {latest['n'] - seen['n']} more "
             "since; no seat has answered about them.\n\n")
    delta, tail = plan_record.revision_delta(seen, latest), ""
    if lost := seen.get("plan_unavailable"):  # its prose cannot be compared: the latest text stands whole beside the rest
        delta["plan_previous_unavailable"], tail = lost, f"\nThe latest text, whole:\n\n{render_revision(latest)}"
    elif seen.get("goal") != latest.get("goal"):
        tail = f"\nThe goal now reads:\n\n{latest.get('goal') or '(none stated)'}\n"
    return f"{head}{render_revision(seen)}\n{render_delta(delta, reader='')}{tail}"


def without_plan(text: str, plan: str) -> str:
    """``text`` of a packet that cannot hold the plan beside the change: its place says so (no tool reads it there)."""
    return text.replace(plan, f"{_WORK_PLAN}Left out: its {len(plan):,} characters do not fit this packet. Judge by the goal above.") if plan else text


def plan_of_work_material() -> List[str]:
    """Review-contract material (``commit_gate.commit_review_contract_fingerprint``): the section's own words over
    fixed placeholders, in each of its forms. The plan is data."""
    def row(n: int, *bars: tuple) -> Dict[str, Any]:
        return {"n": n, "goal": f"⟨goal {n}⟩", "plan": f"⟨plan {n}⟩", "affected_paths": [f"⟨path {n}⟩"], "body": n == 2,
                "done_when": [{"id": i, **{key: f"⟨{key} {n}⟩" for key in ("claim", "support", "surface")}} for i in bars]}
    rows = [row(1, "kept", "gone"), row(2, "kept", "new")]
    asks = [[{"revision": n, "participants": [{"status": "answered"}]}] for n in (2, 1)]
    forms = [_work_plan({"revisions": rows, "asks": ask}, dict, whose.format("⟨work⟩"))
             for ask, whose in zip(([], *asks), (_OF_ITS_WORK, _OF_EARLIER_WORK, ""))]
    return [*forms, _work_plan({"revisions": rows, "asks": asks[1]}, lambda r: {**r, "plan": "", "plan_unavailable": "⟨path⟩"}),
            _WORK_PLAN + _UNREAD_PLAN.format("⟨work⟩", "⟨why⟩"), _WORK_PLAN + _UNREAD_LINE.format("⟨work⟩"), without_plan("⟨plan⟩", "⟨plan⟩")]

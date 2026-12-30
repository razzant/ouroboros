"""The per-task plan record: the mind's revisions, its asks to the council and
each participant's own replies, with every projection the host derives from them.

One intention, one record, three kinds of fact the mind writes through ``plan_task``:

* a REVISION — goal, ``done_when`` (the acceptance claim grammar: id / claim /
  support), ``affected_paths`` and the plan prose; omitted fields carry over,
  identical content creates no revision; the body flag is computed at write;
* an ASK — the revision it carried (``None``: a reading of the request before any
  plan), the mind's message, the attachments, the participants it was dispatched to
  (each with the recorded fact whether it was an owner-marked reviewer OF THAT ASK)
  and the review-ledger record that retains the exact texts;
* a REPLY — one participant's parsed ``{prose, objections, withdrawn}``, or its
  typed absence (pending, failed, not dispatched, unparseable).

Everything else is derived here and never stored: the open objections (a fold over
EACH SEAT'S OWN replies to stored revisions — an objection stands until the same seat
lists it under ``withdrawn``; omission keeps it and flags ``not_adjudicated``; a reply
whose object is broken withdraws nothing; a reading's reply is advice and moves no objection),
who last saw which revision, the gate projection
(``gate_projection``), the claims view (``acceptance_view``) and the review
history the context views read (``record_history``). There is no cycle counter, no
quorum, no aggregate and no fingerprint routing for plans.

Durable form: the task result's ``plan_record`` key (schema 3). The exact text of
every revision is retained once in the task's artifact store (``retain_revision``);
the index keeps the prose inline while it fits and names the exact source otherwise.
Finished v1/v2 ``plan_review_state`` records are never rewritten:
``import_legacy_v2`` reads them (open blocking findings of an in-flight task become
open objections of their seats; a closed wave's or an Advisory author's selected
claims become ``done_when`` with legacy provenance).
"""

from __future__ import annotations

import copy
import difflib
import json
import re
from hashlib import sha256
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

from ouroboros.review_execution_projection import plan_reply_model, plan_request_model, seat_marks
from ouroboros.store import StoreError
from ouroboros.task_result_schema import require_writable_task_result_schema, stamp_task_result_schema
from ouroboros.task_store import patch_document, read_document
from ouroboros.utils import utc_now_iso

PLAN_RECORD_KEY = "plan_record"
PLAN_RECORD_VERSION = 3
# The bounded hot index: past it, the oldest prose moves out to its exact source.
_PLAN_RECORD_MAX_BYTES = 1_000_000
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")
PARTICIPANT_STATUSES = frozenset({"pending", "answered", "unparseable", "failed", "not_dispatched"})
HELD_BEFORE_SEND = "held_before_send"  # Plan's interpretation of a released worker's pre-send refusal
LEGACY_ASK_ID = "legacy"
_DONE_WHEN_KEYS = ("id", "claim", "support", "surface")


class PlanRecordInvalid(ValueError):
    """The durable plan record cannot be read as written."""


# ------------------------------------------------------------------ record shape

def empty_record() -> Dict[str, Any]:
    return {"schema_version": PLAN_RECORD_VERSION, "revisions": [], "asks": []}


def _as_text(value: Any) -> str:
    return str(value if value is not None else "").strip()


def normalize_done_when(raw: Any) -> List[Dict[str, str]]:
    """``done_when`` rows in the acceptance claim grammar (``normalize_acceptance_claims``
    mints ids, dedups them and drops empty claims); the stored row keeps id / claim /
    support (+ surface when given) and no priority."""
    from ouroboros.contracts.task_contract import normalize_acceptance_claims

    rows = []
    for row in normalize_acceptance_claims(raw if isinstance(raw, list) else []):
        kept = {key: str(row.get(key) or "") for key in _DONE_WHEN_KEYS if key != "surface"}
        if str(row.get("surface") or ""):
            kept["surface"] = str(row["surface"])
        rows.append(kept)
    return rows


def content_sha256(fields: Mapping[str, Any]) -> str:
    """Identity of a revision's content (provenance only, never routing)."""
    payload = {
        "goal": _as_text(fields.get("goal")), "plan": str(fields.get("plan") or ""),
        "done_when": [dict(row) for row in fields.get("done_when") or []],
        "affected_paths": [str(p) for p in fields.get("affected_paths") or []],
    }
    return sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def compose_revision(latest: Optional[Mapping[str, Any]], *, goal: Any = None, plan: Any = None,
                     done_when: Any = None, affected_paths: Any = None) -> Dict[str, Any]:
    """The next revision's content: the given fields over the latest revision's
    (omitted fields carry over). ``done_when`` is normalized; paths are stripped."""
    base = latest or {}
    fields = {
        "goal": _as_text(goal) if goal is not None else str(base.get("goal") or ""),
        "plan": str(plan) if plan is not None else str(base.get("plan") or ""),
        "done_when": normalize_done_when(done_when) if done_when is not None else [dict(r) for r in base.get("done_when") or []],
        "affected_paths": ([_as_text(p) for p in affected_paths if _as_text(p)] if affected_paths is not None
                           else [str(p) for p in base.get("affected_paths") or []]),
    }
    fields["content_sha256"] = content_sha256(fields)
    return fields


def latest_revision(record: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    revisions = record.get("revisions") or []
    return revisions[-1] if revisions else None


def revision_by_number(record: Mapping[str, Any], n: Any) -> Optional[Dict[str, Any]]:
    return next((r for r in record.get("revisions") or [] if r.get("n") == n), None)


READING_SUBJECT = "the reading of the request"


def ask_subject(revision: Any, *, plan: bool = False) -> str:
    """What an ask was about, as every reader names it: ``revision N`` (``plan revision N``),
    or the reading of the request an ask before any plan carries (``revision: None``)."""
    return READING_SUBJECT if revision is None else f"{'plan ' if plan else ''}revision {revision}"


def revision_delta(previous: Optional[Mapping[str, Any]], current: Mapping[str, Any]) -> Dict[str, Any]:
    """What changed between two revisions: field flags, ``done_when`` by id (added /
    removed / reworded with both texts) and a unified diff of the plan prose."""
    if previous is None:
        return {"first": True}
    before = {str(r.get("id") or ""): r for r in previous.get("done_when") or []}
    after = {str(r.get("id") or ""): r for r in current.get("done_when") or []}
    reworded = [{"id": key, "before": before[key], "after": after[key]}
                for key in after if key in before and after[key] != before[key]]
    prose_before, prose_after = str(previous.get("plan") or ""), str(current.get("plan") or "")
    diff = list(difflib.unified_diff(prose_before.splitlines(), prose_after.splitlines(),
                                     fromfile=f"revision {previous.get('n')}", tofile=f"revision {current.get('n')}",
                                     lineterm="", n=2)) if prose_before != prose_after else []
    return {
        "first": False, "from": previous.get("n"), "to": current.get("n"),
        "goal_changed": str(previous.get("goal") or "") != str(current.get("goal") or ""),
        "plan_changed": prose_before != prose_after,
        "done_when_added": [dict(after[k]) for k in after if k not in before],
        "done_when_removed": [dict(before[k]) for k in before if k not in after],
        "done_when_reworded": reworded,
        "affected_paths_added": [p for p in current.get("affected_paths") or [] if p not in (previous.get("affected_paths") or [])],
        "affected_paths_removed": [p for p in previous.get("affected_paths") or [] if p not in (current.get("affected_paths") or [])],
        "body_changed": bool(previous.get("body")) != bool(current.get("body")),
        "plan_diff": diff,
    }


def validate_record(value: Any) -> Dict[str, Any]:
    """The stored record, validated; absent → empty; malformed → ``PlanRecordInvalid``."""
    if value in (None, {}):
        return empty_record()
    if not isinstance(value, dict) or value.get("schema_version") != PLAN_RECORD_VERSION:
        raise PlanRecordInvalid("PLAN_RECORD_INVALID: unsupported or malformed schema")
    revisions, asks = value.get("revisions"), value.get("asks")
    if not isinstance(revisions, list) or not isinstance(asks, list) or not isinstance(value.get("attempts", []), list):
        raise PlanRecordInvalid("PLAN_RECORD_INVALID: revisions, asks and attempts must be lists")
    for index, revision in enumerate(revisions, start=1):
        if not isinstance(revision, dict) or revision.get("n") != index:
            raise PlanRecordInvalid("PLAN_RECORD_INVALID: revisions must be numbered 1..N in order")
        if not isinstance(revision.get("done_when"), list) or not isinstance(revision.get("affected_paths"), list):
            raise PlanRecordInvalid("PLAN_RECORD_INVALID: revision done_when and affected_paths must be lists")
    seen: set = set()
    for ask in asks:
        if not isinstance(ask, dict) or not _ID_RE.fullmatch(str(ask.get("ask_id") or "")) or ask["ask_id"] in seen:
            raise PlanRecordInvalid("PLAN_RECORD_INVALID: ask ids must be unique")
        seen.add(ask["ask_id"])
        # ``revision: None`` is a reading of the request before any plan; anything else must be
        # the number of a stored revision (a bool is not one, though ``True == 1``).
        if "revision" not in ask or (ask["revision"] is not None and (
                isinstance(ask["revision"], bool) or not isinstance(ask["revision"], int)
                or revision_by_number(value, ask["revision"]) is None)):
            raise PlanRecordInvalid("PLAN_RECORD_INVALID: an ask names a revision the record does not hold")
        if not isinstance(ask.get("participants"), list):
            raise PlanRecordInvalid("PLAN_RECORD_INVALID: ask participants must be a list")
        for participant in ask["participants"]:
            if not isinstance(participant, dict) or not str(participant.get("seat_id") or ""):
                raise PlanRecordInvalid("PLAN_RECORD_INVALID: a participant needs a seat id")
            if str(participant.get("status") or "") not in PARTICIPANT_STATUSES:
                raise PlanRecordInvalid("PLAN_RECORD_INVALID: unknown participant status")
    return {**empty_record(), **copy.deepcopy(value)}


# ------------------------------------------------------------------ reply parsing

_REPLY_KEYS = ("prose", "objections", "withdrawn")
_LONE_SURROGATE = re.compile(r"[\ud800-\udfff]")
_REPLY_START = re.compile(r'\{\s*"(?:prose|objections|withdrawn)"\s*:')
_OBJECTIONS = re.compile(r'"objections"\s*:')
_FENCE_AND_BLANKS = "` \r\n\t"  # what may follow the reply object
_UNSAID = re.compile(r"\A\s*# Answer\s|```\w*")  # around the reply object and no words of its author: the engine's heading, a fence


def _reply_object(text: str) -> tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], bool]:
    """The reply object in a participant's text, the different ones that stand before it, and whether the participant
    wrote any words around: scanning every ``{``, the last JSON object that carries at least one of ``prose`` /
    ``objections`` / ``withdrawn`` (the contract: nothing after it). A quoted ``done_when`` row, a fenced example or
    any other object is not a reply; nesting deeper than the decoder can follow is no object either, never a crash.
    Once a reply object has broken, only one that ends the text is the reply: any other may be a quote inside it."""
    raw, decoder = str(text or ""), json.JSONDecoder()
    start, broken, found, around, read_to = raw.find("{"), False, [], "", 0
    while start >= 0:
        try:
            value, end = decoder.raw_decode(raw, start)
        except (ValueError, RecursionError):
            value, end, broken = None, start, broken or bool(_REPLY_START.match(raw, start))
        if isinstance(value, dict) and any(key in value for key in _REPLY_KEYS):
            found.append(value)
            around, read_to = around + raw[read_to:start], end
            start = end - 1  # an object inside a reply is a part of it
        start = raw.find("{", start + 1)
    if not found or (broken and raw[read_to:].strip(_FENCE_AND_BLANKS)):
        return None, [], False
    return found[-1], [value for value in found if value != found[-1]], bool(_UNSAID.sub("", around + raw[read_to:]).strip())


def _own_id(value: Any) -> str:
    """A participant's id for its objection as it wrote it, outer blanks off and inner ones one space: two ids it
    wrote differently are two objections, in any alphabet; empty when it wrote none."""
    return " ".join(_as_text(value).split())


def parse_reply(text: str) -> tuple[Optional[Dict[str, Any]], str]:
    """A participant's reply → ``({prose, objections[{id,text}], withdrawn[{id,why}]}, "")``
    or ``(None, error)``: no reply object at all. One it began and broke is still read (``_damaged_reply``). Of
    several different ones the host cannot tell the reply from a quote or a draft: everybody reads the whole text,
    every objection in it stands (of one id the last wording) and nothing in it withdraws one. Words around the one
    object reach everybody too, in the text as written; without any prose of its own it may be a quoted sample there,
    and it withdraws nothing."""
    raw = str(text or "")
    payload, others, words = _reply_object(raw)
    if others:  # before the last one is checked: a list it mistyped costs no objection that stands beside it
        listed = [item for value in (*others, payload) if isinstance(value.get("objections"), list) for item in value["objections"]]
        return _told_whole(raw, listed, ["withdrawn"], "the text holds several reply objects; read it")
    reply, error = _read_reply(payload) if payload is not None else (
        None, "no reply object found (no JSON object carrying prose, objections or withdrawn)")
    if reply is None:
        return _damaged_reply(raw, error)
    if words:
        if reply["withdrawn"] and not reply["prose"].strip():
            reply.update(withdrawn=[], ignored=[*reply.get("ignored", []), {"key": "withdrawn", "index": "all", "id": "", "reason": (
                "the object stands among other words and has none of its own; read them")}])
        reply["prose"] = raw.encode("utf-8", "replace").decode("utf-8")
    return reply, ""


def _told_whole(raw: str, listed: Any, lost: List[str], reason: str) -> tuple[Dict[str, Any], str]:
    """The text itself as the prose, the objections that stand, and what of the reply was not taken, with why."""
    reply, _ = _read_reply({"prose": raw.encode("utf-8", "replace").decode("utf-8"), "objections": listed})
    return {**reply, "ignored": [*reply.get("ignored", []), *(
        {"key": key, "index": "all", "id": "", "reason": reason} for key in lost)]}, ""


def _damaged_reply(text: str, error: str) -> tuple[Optional[Dict[str, Any]], str]:
    """One bare quote in a long prose breaks the object around it. Everybody still reads the text, whole and as
    written. Its objections stand when the text from their key to its end still reads as the rest of the object, so
    a list the prose quotes raises nothing. Nothing in it withdraws an objection. ``ignored`` names what was not taken."""
    raw = text.encode("utf-8", "replace").decode("utf-8")
    if not (start := _REPLY_START.search(raw)):
        return None, error
    listed, lost = None, ["objections", "withdrawn"]
    for key in _OBJECTIONS.finditer(raw, start.start()):
        rest = "{" + raw[key.start():]
        try:
            value, end = json.JSONDecoder(strict=False).raw_decode(rest)
        except (ValueError, RecursionError):
            continue
        if isinstance(value["objections"], (list, type(None))) and not rest[end:].strip(_FENCE_AND_BLANKS):
            listed, lost = value["objections"], ["withdrawn"]
            break
    return _told_whole(raw, listed, lost, "the reply object is broken; read its text")


def not_taken(reply: Any) -> List[str]:
    """What a reply said and the record did not take, each with its reason."""
    return [f"{i.get('key')}[{i.get('index')}]: {i.get('reason')}" for i in (reply or {}).get("ignored") or []]


def _read_reply(payload: Mapping[str, Any]) -> tuple[Optional[Dict[str, Any]], str]:
    """The reply object by its contract. A missing list is an empty list (an omitted ``withdrawn`` keeps
    every objection). A malformed ITEM — not an object, no id, a body that is not
    text — is skipped and NAMED under ``ignored`` while the valid items act: one bad id never
    voids the withdrawal beside it. A list that is not a list, or prose that is not text, is
    an error for the whole object. An id stays its writer's (``_own_id``)."""
    prose = payload.get("prose", "")
    if prose is not None and not isinstance(prose, str):
        return None, "prose must be text"
    if _LONE_SURROGATE.search(prose or ""):
        return None, "prose is not valid Unicode text"
    reply: Dict[str, Any] = {"prose": str(prose or ""), "objections": [], "withdrawn": []}
    ignored: List[Dict[str, Any]] = []
    for key, text_key in (("objections", "text"), ("withdrawn", "why")):
        items = payload.get(key)
        if items is None:
            continue
        if not isinstance(items, list):
            return None, f"{key} must be an array"
        by_id: Dict[str, Dict[str, str]] = {}
        for index, item in enumerate(items):
            if not isinstance(item, dict):
                ignored.append({"key": key, "index": index, "id": "", "reason": "not an object"})
                continue
            raw_id, body = _as_text(item.get("id")), item.get(text_key, "")
            item_id = _own_id(raw_id)
            if _LONE_SURROGATE.search(raw_id):
                ignored.append({"key": key, "index": index, "id": "", "reason": "id is not valid Unicode text"})
            elif not item_id:
                ignored.append({"key": key, "index": index, "id": raw_id, "reason": "no id"})
            elif body is not None and not isinstance(body, str):
                ignored.append({"key": key, "index": index, "id": item_id, "reason": f"{text_key} must be text"})
            elif _LONE_SURROGATE.search(body or ""):
                ignored.append({"key": key, "index": index, "id": item_id, "reason": f"{text_key} is not valid Unicode text"})
            else:
                by_id[item_id] = {"id": item_id, text_key: str(body or "")}
        reply[key] = list(by_id.values())
    if ignored:
        reply["ignored"] = ignored
    return reply, ""


# ------------------------------------------------------------------ folds

def _reply_rows(record: Mapping[str, Any], legacy: Optional[Mapping[str, Any]] = None) -> Iterable[Dict[str, Any]]:
    """Every participant row that carries a reply to a stored revision, in ask order, legacy
    first. A reading of the request (an ask before any plan, ``revision: None``) is not among
    them, whenever it settles: its reply is advice that raises, restates and withdraws no
    standing objection, and its replies, history and panel rows keep showing it."""
    for objection in (legacy or {}).get("open_objections") or []:
        yield {"ask_id": LEGACY_ASK_ID, "revision": 0, "seat_id": str(objection.get("seat_id") or ""),
               "owner_marked": bool(objection.get("owner_marked", True)),
               "reply": {"objections": [{"id": str(objection.get("id") or ""), "text": str(objection.get("text") or "")}],
                         "withdrawn": []}, "legacy": True}
    for ask in record.get("asks") or []:
        if ask.get("revision") is None:
            continue
        for participant in ask.get("participants") or []:
            if participant.get("status") == "answered" and isinstance(participant.get("reply"), dict):
                yield {"ask_id": ask.get("ask_id"), "revision": ask.get("revision"),
                       "seat_id": str(participant.get("seat_id") or ""),
                       "owner_marked": bool(participant.get("owner_marked")),
                       "reply": participant["reply"], "legacy": False}


def fold_objections(record: Mapping[str, Any], legacy: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Any]]:
    """Every objection ever raised, with its current standing: the fold over each seat's
    OWN replies. Raising or restating sets the text and the ask it answered in (and the
    owner-marked fact OF THAT ASK); only the same seat's ``withdrawn`` closes it; a reply
    that mentions neither leaves it open and flags ``not_adjudicated`` until the seat
    speaks to it again. A withdrawal of an id the seat never raised is recorded as
    ``unknown_withdrawal`` and changes nothing."""
    objections: Dict[tuple, Dict[str, Any]] = {}
    for row in _reply_rows(record, legacy):
        seat = row["seat_id"]
        reply = row["reply"]
        mentioned: set = set()
        for item in reply.get("objections") or []:
            key = (seat, str(item.get("id") or ""))
            mentioned.add(key)
            current = objections.get(key)
            if current is None:
                objections[key] = current = {"seat_id": seat, "id": key[1], "raised_in": row["ask_id"],
                                             "raised_revision": row["revision"], "legacy": row["legacy"]}
            current.update(text=str(item.get("text") or ""), ask_id=row["ask_id"], revision=row["revision"],
                           owner_marked=row["owner_marked"], open=True, not_adjudicated=False,
                           withdrawn_in="", why="")
        for item in reply.get("withdrawn") or []:
            key = (seat, str(item.get("id") or ""))
            mentioned.add(key)
            current = objections.get(key)
            if current is None or not current.get("open"):
                objections.setdefault(("unknown", f"{seat}:{key[1]}:{row['ask_id']}"), {
                    "seat_id": seat, "id": key[1], "unknown_withdrawal": True, "ask_id": row["ask_id"],
                    "open": False, "why": str(item.get("why") or "")})
                continue
            current.update(open=False, not_adjudicated=False, withdrawn_in=row["ask_id"], why=str(item.get("why") or ""))
        for key, current in objections.items():
            if key[0] == seat and current.get("open") and key not in mentioned and not current.get("unknown_withdrawal"):
                current["not_adjudicated"] = True
    return list(objections.values())


def open_objections(record: Mapping[str, Any], legacy: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Any]]:
    return [o for o in fold_objections(record, legacy) if o.get("open")]


def participant_views(record: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Per seat: its last offered revision (the newest ask marked dispatched), the ask
    it last answered, and its latest prose (``reply_ref`` names its exact source once ``_fit`` moved it out)."""
    views: Dict[str, Dict[str, Any]] = {}
    for ask in record.get("asks") or []:
        for participant in ask.get("participants") or []:
            seat = str(participant.get("seat_id") or "")
            view = views.setdefault(seat, {"seat_id": seat, "model": str(participant.get("model") or ""),
                                           "owner_marked": bool(participant.get("owner_marked")),
                                           "last_seen_revision": None, "last_seen_ask": "", "last_answered_ask": "",
                                           "latest_prose": "", "prose_inline": True, "reply_ref": None, "status": ""})
            view["model"] = str(participant.get("model") or view["model"])
            view["request_model"] = plan_request_model(participant)
            view["status"] = str(participant.get("status") or "")
            if participant.get("dispatched") and not (awaits_dispatch(participant) or participant.get("unresolved")):
                view["last_seen_revision"], view["last_seen_ask"] = ask.get("revision"), str(ask.get("ask_id") or "")
            if participant.get("status") == "answered" and isinstance(participant.get("reply"), dict):
                view["last_answered_ask"] = str(ask.get("ask_id") or "")
                view["latest_prose"] = str(participant["reply"].get("prose") or "")
                view["prose_inline"], view["reply_ref"] = participant["reply"].get("prose_inline", True), participant.get("reply_ref")
                view["reply_model"] = plan_reply_model(participant.get("route"), participant)
    return views


def pending_asks(record: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Asks with a counted participant pending; advisers retain their own custody only."""
    return [ask for ask in record.get("asks") or []
            if any(p.get("owner_marked") and p.get("status") == "pending" for p in ask.get("participants") or [])]


def asks_dispatched(record: Mapping[str, Any]) -> int:
    """Asks that reached a participant counted by that ask."""
    return sum(1 for ask in record.get("asks") or []
               if any(p.get("dispatched") and p.get("owner_marked") for p in ask.get("participants") or []))


def engaged(record: Mapping[str, Any]) -> bool:
    return bool(record.get("revisions") or record.get("asks"))


def unroutable_asks(record: Mapping[str, Any]) -> int:
    """How many asks the mind made that POSITIVELY reached nobody: the recorded attempts (refused
    before any row was written) plus the recorded asks whose every participant carries a typed
    pre-dispatch refusal (``not_dispatched``). An ask whose dispatch outcome is unknown (an
    exception after the hand-off) is never counted here: missing state proves no "no send"."""
    refused = sum(1 for ask in record.get("asks") or []
                  if ask.get("participants") and all(p.get("status") == "not_dispatched" for p in ask["participants"]))
    return len(record.get("attempts") or []) + refused


def awaits_dispatch(participant: Mapping[str, Any]) -> bool:
    """A released wait, without a receipt for this operation, is not a start."""
    return participant.get("status") == "pending" and not (participant.get("unresolved") or participant.get("settlement_deferred")) and not (
        participant.get("operation_id") and participant.get("delegated_run_id"))


def unbound_choice(participant: Mapping[str, Any]) -> bool:
    """Only a successor's missing start receipt, never a gap reading its answer."""
    from ouroboros.delegate_invocation import QUEUED_WITHOUT_RUN_ID
    from ouroboros.review_session_custody import REVIEW_START_LOOKUP_ONLY

    return bool(participant.get("superseded_operation_ids") and participant.get("unresolved")
                and participant.get("pending_invocation_id") and participant.get("failure_code") in {
                    "provider_outcome_unknown", "accepted_start_unbound", REVIEW_START_LOOKUP_ONLY, QUEUED_WITHOUT_RUN_ID})


def recorded_send_hold(participant: Mapping[str, Any]) -> bool:
    """The last recorded refusal was before submission; this does not observe a later retry's handoff."""
    return participant.get(HELD_BEFORE_SEND) is True and awaits_dispatch(participant)


def unknown_outcome_asks(record: Mapping[str, Any]) -> List[str]:
    """Asks with a seat whose outcome is unknown (pending and unresolved: custody lost, or the
    dispatch lost after the hand-off) — a new ask to them may pay twice."""
    return [str(a.get("ask_id") or "") for a in record.get("asks") or []
            if any(p.get("status") == "pending" and p.get("unresolved") for p in a.get("participants") or [])]


# ------------------------------------------------------------------ gate

def gate_projection(record: Mapping[str, Any], *, cyber_pro: bool,
                    hard_rail: str = "", legacy: Optional[Mapping[str, Any]] = None,
                    unreadable: bool = False) -> Dict[str, Any]:
    """The ONE finalization decision over the plan record (pure).

    No objection holds the final answer: open ones are disclosed with it. Outside Cyber Pro
    an unreadable record holds it — engaged, never absent — until it can be read or the
    author stops. Silence, pending asks and refusals never hold.
    """
    legacy_engaged = bool((legacy or {}).get("engaged"))
    if not unreadable and not engaged(record) and not legacy_engaged:
        return {"required": False, "allow": True, "status": "not_required",
                "open_objections": [], "pending_asks": [], "revision": 0}
    objections = open_objections(record, legacy)
    pending = [str(a.get("ask_id") or "") for a in pending_asks(record)] + [str(x) for x in (legacy or {}).get("pending_asks") or []]
    dispatched = asks_dispatched(record) + int((legacy or {}).get("asks_dispatched") or 0)
    latest = latest_revision(record)
    decision: Dict[str, Any] = {
        "required": True,
        "open_objections": [{k: o.get(k) for k in ("seat_id", "id", "text", "not_adjudicated", "ask_id",
                                                     "revision", "owner_marked", "legacy")} for o in objections],
        "pending_asks": pending, "asks_dispatched": dispatched, "asks_unroutable": unroutable_asks(record),
        "unknown_outcome": unknown_outcome_asks(record),
        "revision": int(latest.get("n") or 0) if latest else 0,
        "unreadable": bool(unreadable), "reason": str(hard_rail or ""),
        "source": "legacy_v2" if (legacy_engaged and not engaged(record)) else "plan_record",
    }
    if cyber_pro:
        decision["decision_authority"] = "cyber_pro"
    if hard_rail:
        status, allow = "rail_degraded", True
    elif unreadable and not cyber_pro:
        status, allow = "unreadable", False  # a gate that cannot read its authority is engaged, not absent
    else:
        status, allow = ("objections_open" if objections else "awaiting" if pending else "clear"), True
    decision.update(status=status, allow=allow, review_only_awaited=status == "awaiting")
    return decision


# ------------------------------------------------------------------ claims view

def acceptance_view(record: Mapping[str, Any], ingress_claims: List[Dict[str, Any]], *,
                    legacy: Optional[Mapping[str, Any]] = None) -> tuple[List[Dict[str, str]], str, Dict[str, Any]]:
    """``(claims, source, exhibit)`` — the claims a task's result is held to (result
    review, plan facts): ingress claims win; otherwise the LATEST revision's
    ``done_when`` binds, open objections or not (legacy selected claims when the task
    only has a v1/v2 record). The exhibit carries the ACTUAL text
    of every revision's ``done_when``, which revisions the council saw, and the
    objections open now — and, when ingress wins, the adopted promises stay visible."""
    from ouroboros.contracts.task_contract import normalize_acceptance_claims

    revisions = list(record.get("revisions") or [])
    seen_by: Dict[int, List[str]] = {}
    for ask in record.get("asks") or []:
        if any(p.get("dispatched") for p in ask.get("participants") or []):
            seen_by.setdefault(int(ask.get("revision") or 0), []).append(str(ask.get("ask_id") or ""))
    history = [{
        "n": r.get("n"), "ts": r.get("ts"), "goal": r.get("goal"), "done_when": [dict(x) for x in r.get("done_when") or []],
        "affected_paths": list(r.get("affected_paths") or []), "body": bool(r.get("body")),
        "seen_by_asks": seen_by.get(int(r.get("n") or 0), []),
    } for r in revisions]
    objections = [{k: o.get(k) for k in ("seat_id", "id", "text", "not_adjudicated", "ask_id", "revision")}
                  for o in open_objections(record, legacy)]
    latest = latest_revision(record)
    exhibit: Dict[str, Any] = {"revisions": history, "open_objections": objections}
    if not revisions and legacy:
        exhibit["legacy"] = {k: legacy.get(k) for k in ("done_when_source", "fingerprint") if legacy.get(k)}
    if ingress_claims:
        exhibit["binding"] = "ingress_contract"
        if latest:
            exhibit["adopted_promises"] = [dict(x) for x in latest.get("done_when") or []]
        return ingress_claims, "ingress_contract", exhibit
    if latest is not None:
        exhibit["binding"] = f"latest_revision:{latest.get('n')}"
        return normalize_acceptance_claims(latest.get("done_when") or []), "plan_review", exhibit
    legacy_claims = normalize_acceptance_claims((legacy or {}).get("done_when") or [])
    if legacy_claims:
        exhibit["binding"] = str((legacy or {}).get("done_when_source") or "legacy")
        return legacy_claims, "plan_review", exhibit
    exhibit["binding"] = "none"
    return [], "", exhibit


# ------------------------------------------------------------------ legacy import

def import_legacy_v2(state: Any, *, author_plan: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Read-only projection of a v1/v2 ``plan_review_state``: ``engaged`` (the task once
    entered the old gate), the OPEN blocking findings of the current open wave as
    objections of their seats (pool rows of that wave were owner-marked), and the
    claims the old organ had selected (a CLOSED current wave's spec claims, or an
    Advisory author ``finish`` selection) as ``done_when`` with legacy provenance, and
    an open wave whose reviewers had not all answered as one pending ask (``legacy wave
    <fingerprint>``: silence never holds, but the final answer discloses it).
    Malformed attempts and waves are history, never new objections or promises."""
    if not isinstance(state, dict):
        return {"engaged": False, "open_objections": [], "done_when": [], "done_when_source": "", "asks_dispatched": 0,
                "pending_asks": []}
    waves = [w for w in state.get("waves") or [] if isinstance(w, dict)]
    attempt = state.get("current_attempt") if isinstance(state.get("current_attempt"), dict) else {}
    legacy_v1 = state.get("legacy_v1_projection") if isinstance(state.get("legacy_v1_projection"), dict) else {}
    engaged_fact = bool(waves or attempt or legacy_v1.get("status") not in (None, "", "absent"))
    fingerprint = str(attempt.get("fingerprint") or "")
    matched = next((w for w in waves if str(w.get("request_fingerprint") or "") == fingerprint), None) if fingerprint else None
    # Claims come only from the wave the attempt still points at; objections and owed answers come
    # from the LATEST wave even when the author moved on (a changed spec at the cap, an author plan):
    # a reviewer's standing objection is withdrawn by its raiser, never by a revision (DESIGN §8).
    current = matched if matched is not None else (waves[-1] if waves else None)
    objections: List[Dict[str, Any]] = []
    done_when: List[Dict[str, Any]] = []
    source = ""
    pending: List[str] = []
    pending_wave: Dict[str, Any] = {}
    if isinstance(current, dict) and not current.get("closed"):
        actors = [a for a in current.get("actors") or [] if isinstance(a, dict)]
        owed = [a for a in actors if a.get("late_result_pending")
                or str(a.get("operation_state") or "") in ("pending_dispatch", "in_flight")]
        if current.get("custody_pending") or owed:
            wave_fp = str(current.get("request_fingerprint") or fingerprint)
            pending.append(f"legacy wave {wave_fp[:12] or '?'}")
            # The rows a reader may still collect, read-only, through the shared collector (03 D7):
            # paid before the upgrade, never re-sent, never written back into this state.
            pending_wave = {"fingerprint": wave_fp, "retry_key": str(current.get("retry_key") or ""), "actors": copy.deepcopy(owed)}
        for finding in current.get("findings") or []:
            if not isinstance(finding, dict) or str(finding.get("class") or "") != "blocking":
                continue
            seat = str(finding.get("slot") or "")
            fid = str(finding.get("finding_id") or finding.get("id") or "")
            if seat and fid:
                objections.append({"seat_id": seat, "id": fid, "owner_marked": True,
                                   "text": str(finding.get("summary") or ""), "fingerprint": str(current.get("request_fingerprint") or fingerprint)})
    author = (author_plan or {}).get("author_disposition") if isinstance(author_plan, Mapping) else None
    if isinstance(author, Mapping) and str(author.get("action") or "finish") == "finish" and str(author.get("enforcement") or "") == "advisory":
        spec = author_plan.get("spec") if isinstance(author_plan.get("spec"), Mapping) else {}
        done_when, source = normalize_done_when(spec.get("acceptance_claims")), "legacy_author_plan"
    elif isinstance(matched, dict) and matched.get("closed"):
        spec = matched.get("spec") if isinstance(matched.get("spec"), Mapping) else {}
        done_when, source = normalize_done_when(spec.get("acceptance_claims") or matched.get("acceptance_claims")), "legacy_closed_wave"
    elif legacy_v1.get("status") == "closed":
        done_when, source = normalize_done_when(legacy_v1.get("acceptance_claims")), "legacy_closed_wave"
    return {"engaged": engaged_fact, "open_objections": objections, "done_when": done_when, "done_when_source": source,
            "fingerprint": fingerprint, "pending_asks": pending, "pending_wave": pending_wave,
            # a wave reached its reviewers unless the old engine marked it unpaid with nothing to show
            # for it (a free replay, an all-skipped dispatch); roster rows, findings or owed custody prove the send
            "asks_dispatched": sum(1 for w in waves if w.get("paid") is not False or w.get("actors") or w.get("findings")
                                   or w.get("custody_pending"))}


def legacy_facts(root: Any, task_id: str) -> tuple[Dict[str, Any], Dict[str, str]]:
    """``(legacy, error)`` — the ONE loader of the earlier-schema ``plan_review_state`` behind
    ``import_legacy_v2``: the state, the author plan its current attempt names, the projection.
    ``error`` is ``{}`` or names the read that failed (``source`` = ``plan_review_state`` or
    ``author_plan``, plus the message); the projection is then built without that piece. Each
    caller chooses its policy in one line: the gate holds as unreadable, the tool's read says
    so, the claims binder refuses to bind without the bar, the task detail names it."""
    from ouroboros.task_results import load_plan_review_state

    try:
        state = load_plan_review_state(root, task_id)
    except (OSError, TimeoutError, ValueError, StoreError) as exc:
        return import_legacy_v2(None), {"source": "plan_review_state", "error": f"{type(exc).__name__}: {exc}"}
    author_plan, error = None, {}
    if state.get("current_attempt"):
        from ouroboros.tools.plan_review_artifacts import current_author_plan

        try:
            author_plan = current_author_plan(root, task_id, state)
        except (OSError, ValueError) as exc:
            error = {"source": "author_plan", "error": f"{type(exc).__name__}: {exc}"}
    return import_legacy_v2(state, author_plan=author_plan), error


# ------------------------------------------------------------------ read view

def earlier_report_hint(participant: Mapping[str, Any]) -> str:
    """The existing masked actor response, for the plan author to inspect as evidence, not a second reply (a reply that
    could never be read whole included: its earlier report stays evidence and never becomes the reply)."""
    if participant.get("status") not in ("answered", "unparseable", "failed") or not participant.get("earlier_report"):
        return ""
    from ouroboros.review_verdict_extraction import earlier_session_report_hint

    return earlier_session_report_hint(
        participant.get("response_ref") if participant["earlier_report"] == "observed" else None,
        gap=str(participant.get("earlier_report_gap") or ""))


def read_view(record: Mapping[str, Any], legacy: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The free state the mind reads: the current revision, open objections per
    participant (with ``not_adjudicated``), who last saw which revision, the latest
    contributions and the pending asks."""
    latest = latest_revision(record)
    objections = fold_objections(record, legacy)
    by_seat: Dict[str, List[Dict[str, Any]]] = {}
    for objection in objections:
        if objection.get("open"):
            by_seat.setdefault(objection["seat_id"], []).append(objection)
    views = participant_views(record)
    return {
        "revision": copy.deepcopy(latest) if latest else None,
        "revisions": len(record.get("revisions") or []),
        "asks": [{"ask_id": a.get("ask_id"), "ts": a.get("ts"), "revision": a.get("revision"), "message": a.get("message"),
                  "participants": [{**{k: p.get(k) for k in ("seat_id", "model", "route", "resolved_model", "reported_model",
                                                               "owner_marked", "status", "dispatched", "executions",
                                                               "not_dispatched_reason", "error", "parse_error",
                                                               "failure_code", "reported_cause", "reset_at", "unresolved",
                                                               "room_delivery", "room_read_coverage", "books_left_out")},
                                    "request_model": plan_request_model(p),
                                    "awaits_dispatch": awaits_dispatch(p), **seat_marks(p),
                                    **({HELD_BEFORE_SEND: True, "repeats_choice": (p.get("superseded_operation_ids") or [None])[-1]}
                                       if recorded_send_hold(p) else {}),
                                    **({"settlement_deferred": True} if p.get("settlement_deferred") else {}),
                                    **({"earlier_report_hint": hint} if (hint := earlier_report_hint(p)) else {}),
                                    "ignored_items": not_taken(p.get("reply"))}
                                   for p in a.get("participants") or []],
                  "record_id": a.get("record_id")} for a in record.get("asks") or []],
        "participants": views,
        "open_objections": {seat: [{k: o.get(k) for k in ("id", "text", "ask_id", "revision", "not_adjudicated", "legacy")}
                                   for o in rows] for seat, rows in by_seat.items()},
        "withdrawn": [{k: o.get(k) for k in ("seat_id", "id", "withdrawn_in", "why")}
                      for o in objections if not o.get("open") and not o.get("unknown_withdrawal")],
        "unknown_withdrawals": [{k: o.get(k) for k in ("seat_id", "id", "ask_id", "why")} for o in objections if o.get("unknown_withdrawal")],
        "pending_asks": [str(a.get("ask_id") or "") for a in pending_asks(record)],
        "attempts": [{k: a.get(k) for k in ("ts", "revision", "kind", "ask", "not_sendable")} for a in record.get("attempts") or []],
    }


# ------------------------------------------------------------------ review history

RECORD_HISTORY_RULE = (
    "An objection stands until the participant that raised it withdraws it: a revision or the author's "
    "answer does not close it and nobody votes. Each reply is its participant's own words from its "
    "retained source; silence is neither agreement nor an objection."
)


# Reasons ``plan_evidence.resolve_evidence`` records BESIDE content that still attached: a head cut at the per-item
# bound, a chat range whose history has a gap. Any other reason on an attached locator (``duplicate_locator``,
# ``source_unretained:*``) is a note on content that went whole; on a locator that did not attach, it says why.
_PART_REASONS = ("truncated_to_", "chat_history_gap:")


def ask_evidence(ask: Mapping[str, Any]) -> Dict[str, Any]:
    """One ask's evidence as its row recorded it (``attach``, ``attached``, ``omissions``), one item per locator in
    declared order: ``whole`` or ``part`` when it attached — prepared for the participants, which proves neither that
    one was sent it (its own status says that) nor that one read it — ``not_attached`` otherwise, each with every
    reason recorded for it. A field an older writer did not record is not recorded, never an empty list: without
    ``attached`` an item's state is ``unknown``; without ``omissions`` an attached item's completeness is unknown."""
    declared = ask.get("attach") if isinstance(ask.get("attach"), list) else None
    attached = ask.get("attached") if isinstance(ask.get("attached"), list) else None
    omissions = ask.get("omissions") if isinstance(ask.get("omissions"), list) else None
    rows = {str(row.get("locator") or ""): row for row in attached or [] if isinstance(row, Mapping)}
    reasons: Dict[str, List[str]] = {}
    for row in omissions or []:
        if isinstance(row, Mapping):
            reasons.setdefault(str(row.get("locator") or ""), []).append(str(row.get("reason") or ""))
    items = []
    for locator in dict.fromkeys([*(str(raw or "").strip() for raw in declared or []), *rows, *reasons]):
        row, why = rows.get(locator), reasons.get(locator, [])
        if not locator:
            continue
        state = "unknown"  # a declared locator alone proves neither attachment nor omission
        if row is not None:
            state = "attached_unknown" if omissions is None else "part" if any(reason.startswith(_PART_REASONS) for reason in why) else "whole"
        elif attached is not None and (why or omissions is None):
            state = "not_attached"
        items.append({"locator": locator, "state": state, "reasons": why,
                      **({key: copy.deepcopy(row[key]) for key in ("bytes", "sha256", "ref") if row.get(key) is not None}
                         if row is not None else {})})
    return {"recorded": {"attach": declared is not None, "attached": attached is not None, "omissions": omissions is not None},
            "items": items, "counts": {state: sum(1 for item in items if item["state"] == state)
                                       for state in ("whole", "part", "attached_unknown", "not_attached", "unknown")}}


def operative_revision(record: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The latest revision as the plan family's current subject (``None`` before the first)."""
    latest = latest_revision(record)
    return {"kind": "plan_revision", **copy.deepcopy(latest)} if latest else None


def record_history(drive_root: Any, task_id: str, record: Mapping[str, Any]) -> Dict[str, Any]:
    """The plan record as review history for the context views (the resident review index,
    compaction, a Continue's predecessor view), read-only: one round per ask whose
    participants carry their exact reply read from its retained source (a selectable body),
    one decision row per objection with its standing now, and a gap for every source that
    cannot be read. A reply with no retained source keeps its typed projection inline."""
    from ouroboros.review_history import _gap, _source_text

    gaps: List[Dict[str, Any]] = []
    seen: Dict[str, Any] = {}
    replies: Dict[tuple, Any] = {}
    rounds = []
    for ask in record.get("asks") or []:
        reviewers = []
        for participant in ask.get("participants") or []:
            seat = {key: copy.deepcopy(participant[key]) for key in (
                "seat_id", "model", "route", "resolved_model", "reported_model", "executions", "owner_marked", "host_added", "status", "error", "parse_error",
                "not_dispatched_reason") if participant.get(key) not in (None, "")}
            if requested := plan_request_model(participant):
                seat["request_model"] = requested
            source = participant.get("reply_ref")
            if isinstance(source, dict) and source.get("status") == "retained":
                seat["response"] = _source_text(drive_root, task_id, source, seen, gaps)
                replies[(str(ask.get("ask_id") or ""), str(participant.get("seat_id") or ""))] = source
            elif isinstance(participant.get("reply"), dict):
                seat["reply"] = {key: copy.deepcopy(participant["reply"].get(key)) for key in ("prose", "objections", "withdrawn")}
                gaps.append(_gap("reply has no retained source; its typed projection is shown",
                                 plan_ask=ask.get("ask_id"), seat_id=participant.get("seat_id")))
            reviewers.append(seat)
        # The ask's evidence as recorded: what it declared, attached and named cut or absent, apart (``ask_evidence``);
        # a field an older writer did not record stays absent, never an empty list.
        rounds.append({"plan_ask": ask.get("ask_id"), "revision": ask.get("revision"), "ts": ask.get("ts"),
                       "message": ask.get("message"), "review_record_id": ask.get("record_id"),
                       **{key: copy.deepcopy(ask[key]) for key in ("attach", "attached", "omissions") if isinstance(ask.get(key), list)},
                       "reviewers": reviewers})
    decision_rows = [{
        "decision_kind": "plan_objection", "plan_ask": objection.get("raised_in"),
        "seat_id": objection.get("seat_id"), "objection_id": objection.get("id"), "remark": objection.get("text"),
        "status": {"open": bool(objection.get("open")), "owner_marked": bool(objection.get("owner_marked")),
                   "not_adjudicated": bool(objection.get("not_adjudicated")),
                   "last_restated_in": objection.get("ask_id"), "withdrawn_in": objection.get("withdrawn_in") or ""},
        "reason": objection.get("why") or "", "history_role": "open" if objection.get("open") else "historical",
        "source": replies.get((str(objection.get("withdrawn_in") or objection.get("ask_id") or ""),
                               str(objection.get("seat_id") or ""))),
    } for objection in fold_objections(record) if not objection.get("unknown_withdrawal")]
    from ouroboros.review_history_view import canonical_decision_projection

    # A row with a retained source is a bound decision the view addresses (an actor's note,
    # a group of withdrawn ones); without one it stays full.
    return canonical_decision_projection({"status": "source_unavailable" if gaps else "complete",
                                          "rule": RECORD_HISTORY_RULE, "rounds": rounds,
                                          "decision_rows": decision_rows, "gaps": gaps})


# ------------------------------------------------------------------ durable index

def load_plan_record(root: Any, task_id: str) -> Dict[str, Any]:
    """The task's plan record (empty when the task has none); malformed → ``PlanRecordInvalid``."""
    from ouroboros.task_results import validate_task_id

    document = read_document(root, validate_task_id(task_id))
    return validate_record(document.get(PLAN_RECORD_KEY) if document is not None else None)


def read_reply_source(root: Any, task_id: str, ask_id: str, seat_id: str, *,
                      role: str, part: str, sha256: str) -> bytes:
    """Exact physical task/ask/seat reply; retry aliases never redirect a saved selection."""
    from ouroboros.review_ledger import ReviewSourceChanged, read_source

    record = load_plan_record(root, task_id)
    if role == "response" and not part:
        for ask in record["asks"]:
            for seat in (p for p in ask["participants"] if ask["ask_id"] == ask_id and p["seat_id"] == seat_id):
                for operation in [seat, *(seat.get("prior_operations") or [])]:
                    source = operation.get("reply_ref") if isinstance(operation, dict) else None
                    ref = source.get("ref", source) if isinstance(source, dict) else None
                    if isinstance(ref, dict) and ref.get("sha256") == sha256 and source.get("status", "retained") == "retained":
                        return read_source(root, task_id, source)
    raise ReviewSourceChanged("The selected saved plan reply changed or is unavailable.")


def _size(record: Mapping[str, Any]) -> int:
    return len(json.dumps(record, ensure_ascii=False, default=str).encode("utf-8"))


def _fit(record: Dict[str, Any]) -> Dict[str, Any]:
    """Move the oldest inline prose out to its exact source while the index is over
    its bound; the latest revision and the newest ask stay whole."""
    if _size(record) <= _PLAN_RECORD_MAX_BYTES:
        return record
    for revision in record.get("revisions", [])[:-1]:
        if revision.get("plan_inline", True) and revision.get("text_ref"):
            revision.update(plan="", plan_inline=False)
            if _size(record) <= _PLAN_RECORD_MAX_BYTES:
                return record
    replies = (seat.get("reply") for ask in record.get("asks", [])[:-1] for seat in ask.get("participants") or [])
    for reply in replies:
        if isinstance(reply, dict) and reply.get("prose_inline", True) and reply.get("prose"):
            reply.update(prose="", prose_inline=False)
            if _size(record) <= _PLAN_RECORD_MAX_BYTES:
                return record
    return record


def _update_plan_record(root: Any, task_id: str, mutator: Callable[[Dict[str, Any]], Optional[Dict[str, Any]]], *,
                        last_word: Any = None) -> Dict[str, Any]:
    """Strict transactional update without fallback; a mutator returning None leaves the task unwritten."""
    from ouroboros.task_results import STATUS_RUNNING, validate_task_id

    path = f"task:{validate_task_id(task_id)}"

    def _merge(existing: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        require_writable_task_result_schema(existing, path)
        if (record := mutator(validate_record(existing.get(PLAN_RECORD_KEY)))) is None:
            return None
        now = utc_now_iso()
        return stamp_task_result_schema({
            **existing, PLAN_RECORD_KEY: validate_record(_fit(record)), "task_id": task_id,
            "status": str(existing.get("status") or STATUS_RUNNING),
            "ts": str(existing.get("ts") or now), "updated_at": now,
        })

    try:
        updated = patch_document(root, task_id, _merge, last_word=last_word)
    except StoreError as exc:
        raise PlanRecordInvalid(f"PLAN_RECORD_UNAVAILABLE: {exc}") from exc
    return validate_record(updated.get(PLAN_RECORD_KEY))


def retain_revision(root: Any, task_id: str, fields: Mapping[str, Any], *, n: int, ts: str) -> Dict[str, Any]:
    """The exact text of one revision as a task source (write-once by content)."""
    from ouroboros.artifacts import store_actor_source_bytes

    payload = {"kind": "plan_revision", "task_id": str(task_id), "n": int(n), "ts": ts,
               **{key: fields.get(key) for key in ("goal", "plan", "done_when", "affected_paths", "content_sha256", "body", "body_note")}}
    return store_actor_source_bytes(
        root, task_id, category="context_checkpoints", source_id=f"plan-revision-{int(n):04d}",
        data=json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8"),
        extension="json")


def append_revision(root: Any, task_id: str, fields: Mapping[str, Any], *, body: bool, body_note: str = "") -> tuple[Dict[str, Any], Dict[str, Any], bool]:
    """Record revision N+1 with the given CONTENT (``compose_revision`` output) unless it
    is byte-identical to the latest → ``(record, revision, created)``."""
    current = load_plan_record(root, task_id)
    latest = latest_revision(current)
    if latest is not None and str(latest.get("content_sha256") or "") == str(fields.get("content_sha256") or ""):
        return current, latest, False
    n, ts = (int(latest.get("n") or 0) if latest else 0) + 1, utc_now_iso()
    revision = {"n": n, "ts": ts, "goal": str(fields.get("goal") or ""), "plan": str(fields.get("plan") or ""),
                "plan_inline": True, "done_when": [dict(r) for r in fields.get("done_when") or []],
                "affected_paths": [str(p) for p in fields.get("affected_paths") or []],
                "body": bool(body), "body_note": str(body_note or ""),
                "content_sha256": str(fields.get("content_sha256") or content_sha256(fields))}
    revision["text_ref"] = retain_revision(root, task_id, revision, n=n, ts=ts)

    def _append(record: Dict[str, Any]) -> Dict[str, Any]:
        head = latest_revision(record)
        if head is not None and str(head.get("content_sha256") or "") == revision["content_sha256"]:
            return record  # a concurrent identical write landed first
        record["revisions"] = [*record.get("revisions", []), {**revision, "n": (int(head.get("n") or 0) if head else 0) + 1}]
        return record

    record = _update_plan_record(root, task_id, _append)
    stored = latest_revision(record) or revision
    return record, stored, stored.get("content_sha256") == revision["content_sha256"] and stored.get("ts") == ts


def next_ask_id(record: Mapping[str, Any]) -> str:
    used = {str(a.get("ask_id") or "") for a in record.get("asks") or []}
    n = len(used) + 1
    while f"a{n}" in used:
        n += 1
    return f"a{n}"


def same_dispatch(ask: Mapping[str, Any], retry_key: str) -> bool:
    """Is a callback's request (its ``retry_key``) this ask row's own dispatch? After a lost record a later
    ask reuses the number (``next_ask_id``); its key names its own ledger record. An empty side proves nothing."""
    recorded = str(ask.get("retry_key") or "")
    return not retry_key or not recorded or recorded == retry_key


def append_attempt(root: Any, task_id: str, attempt: Mapping[str, Any]) -> Dict[str, Any]:
    """Record one ask that could reach nobody (typed, $0): the mind asked and every named
    route was unavailable, so no participant was called. Not an ask — it dispatches nobody,
    raises no objection and holds nothing; the record shows it as asked, with no route."""
    def _append(record: Dict[str, Any]) -> Dict[str, Any]:
        record["attempts"] = [*record.get("attempts", []), {"ts": utc_now_iso(), **copy.deepcopy(dict(attempt))}]
        return record

    return _update_plan_record(root, task_id, _append)


def _ask_panel_outcomes(ask: Dict[str, Any]) -> None:
    from ouroboros.review_ledger import panel_not_reached
    from ouroboros.review_session_usage import plan_seat_cash

    rows = ask.get("participants") or []
    for row in rows:
        row.update(plan_seat_cash(row, route=str(row.get("route") or ""), model=plan_request_model(row) or str(row.get("model") or "")))
    if "panel" in ask:
        ask["panel"]["not_reached"] = panel_not_reached(rows)


def append_ask(root: Any, task_id: str, ask: Mapping[str, Any]) -> Dict[str, Any]:
    """Record one dispatched ask (participants with their typed dispatch state)."""
    def _append(record: Dict[str, Any]) -> Dict[str, Any]:
        if any(str(a.get("ask_id") or "") == str(ask.get("ask_id") or "") for a in record.get("asks", [])):
            raise PlanRecordInvalid(f"PLAN_RECORD_INVALID: ask {ask.get('ask_id')!r} is already recorded")
        record["asks"] = [*record.get("asks", []), copy.deepcopy(dict(ask))]
        _ask_panel_outcomes(record["asks"][-1])
        return record

    return _update_plan_record(root, task_id, _append)


_PARTICIPANT_ADDRESS = ("operation_id", "pending_invocation_id")


def _paged_room(participant: Mapping[str, Any], paged: Any) -> Dict[str, Any]:
    # Paging the prompt changes the inline count, not custody or what the reviewer read.
    room = participant.get("room_delivery") or {}
    if paged is True and (inline := room.get("conversation_inline_rows")):
        return {"room_delivery": {**room, "prepared_inline_rows": inline, "conversation_inline_rows": 0}}
    return {}


def observes_bound_run(participant: Mapping[str, Any], run_id: Any) -> bool:
    """A roster snapshot can account for a bound seat only with evidence of that run."""
    return not (bound := participant.get("delegated_run_id")) or bound == run_id


def read_choice_start(root: Any, task_id: str, participant: Mapping[str, Any], *, txn=None) -> Mapping[str, Any]:
    """Read the exact START of this Plan operation, not a sibling's projection of it."""
    from ouroboros.delegate_invocation import read
    from ouroboros.review_dispatch import invocation_mismatch, recorded_invocation_tokens

    tokens = recorded_invocation_tokens(dict(participant))
    if len(tokens) != 1 or not (operation := participant.get("operation_id")):
        return {}
    expected = {"task_id": task_id, "surface": "plan_review", "slot_id": participant.get("seat_id"), "operation_id": operation}
    if root_task_id := (participant.get("recovery_binding") or {}).get("root_task_id"):
        expected["root_task_id"] = root_task_id
    start = read(root, next(iter(tokens)), lambda _root, row: {key: row.get(key) for key in expected},
                 **({"txn": txn} if txn is not None else {}))
    return start if start and not invocation_mismatch(start, expected, set()) else {}


def participant_patch(participant: Mapping[str, Any], facts: Mapping[str, Any]) -> Mapping[str, Any]:
    """Reduce one seat observation the same way in the free reader and under the record lock."""
    if participant.get("superseded_operation_ids") and str(facts.get("operation_id") or "") != str(participant.get("operation_id") or ""):
        return {}  # only the successor can update a reopened seat
    if participant["status"] == "answered" and facts.get("status") is not None:
        return {}  # the recorded answer stands unless explicitly reopened; a stale observation cannot retract it
    room = _paged_room(participant, facts.get("prompt_paged"))
    same_operation = bool(facts.get("operation_id")) and facts["operation_id"] == participant.get("operation_id")
    room_observation = {"prompt_paged": True, **room} if room and same_operation else {}
    pending = facts.get("status") == "pending"
    if "cost" in facts and (not pending or facts.get("delivery_only")):
        from ouroboros.review_session_usage import plan_seat_cash

        cash = plan_seat_cash(facts, route=str(participant.get("route") or ""),
                              model=plan_request_model(participant), prior=participant)
        facts = {**facts, "cost": cash["cost_usd"], "cost_kind": cash["cost_kind"],
                 "cost_incomplete": cash["cost_usd"] is None and facts.get("cost_incomplete") is True}
    if facts.get("delivery_only"):
        if not same_operation or participant["status"] != "pending":
            return {}
        if run := facts.get("delegated_run_id"):
            if not observes_bound_run(participant, run):
                return {}
            room_observation.update({k: facts[k] for k in ("cost", "cost_kind", "cost_incomplete")
                                     if k in facts and (k not in participant or facts[k] != participant[k])})
            if unbound_choice(participant) and not (participant.get("delegated_run_id") or participant.get("settlement_deferred")):
                return {**room_observation, "delegated_run_id": run, "operation_state": "in_flight",
                        "late_result_pending": True, "unresolved": False, "error": "", "failure_code": ""}
            if awaits_dispatch(participant):
                cleared = {"error": ""} if participant.get("error") else {}
                return {**room_observation, "delegated_run_id": run, **cleared}
        if awaits_dispatch(participant) and facts.get("error") and participant.get("error") != facts["error"]:
            return {**room_observation, "error": facts["error"]}
        return room_observation
    if room:
        facts = {**facts, **room}
    if pending or facts.get("continuation_return_lost"):
        from ouroboros.review_seat_outcome import UNREAD_OUTCOME

        observed_run = facts.get("delegated_run_id")
        held, bound, unresolved = participant.get(HELD_BEFORE_SEND), participant.get("delegated_run_id"), participant.get("unresolved")
        waiting_echo = not observed_run and (facts.get("operation_state") == "pending_dispatch"
                        or (facts.get("operation_state") == "in_flight" and not facts.get("failure_code")))
        had_read_gap = participant.get("failure_code") == UNREAD_OUTCOME
        read_gap = facts.get("failure_code") == UNREAD_OUTCOME
        # A gap on this operation can be recorded without replacing its run binding.
        same_read_gap = pending and read_gap and same_operation
        if (participant["status"] != "pending" or (bound and not observed_run and not same_read_gap)
                or (waiting_echo and (unresolved or held)) or (facts.get(HELD_BEFORE_SEND) and (bound or (unresolved and not had_read_gap)))
                or (read_gap and (held or (unresolved and not had_read_gap)))):
            return room_observation if participant["status"] == "pending" else {}
        if participant.get("settlement_deferred") and not facts.get("settlement_deferred"):
            return room_observation  # delivery alone cannot retract the returned operation
    if participant.get(HELD_BEFORE_SEND) and facts.get("status") is not None and not facts.get(HELD_BEFORE_SEND):
        facts = {**facts, HELD_BEFORE_SEND: False}
    if same_operation and facts.get("status") in {"pending", "not_dispatched", "failed"}:
        facts = {**facts, **{key: participant[key] for key in ("http_status", "transport_status")
                            if participant.get(key) and not facts.get(key)}}
    if not pending:
        return {**facts, "settlement_deferred": False} if participant.get("settlement_deferred") else facts
    observed = {k: v for k, v in facts.items() if v or k not in _PARTICIPANT_ADDRESS}
    return observed if any(participant.get(k) != v for k, v in observed.items()) else {}


def update_participant(root: Any, task_id: str, *, ask_id: str, seat_id: str, facts: Mapping[str, Any], checkpoint: bool = False,
                       retry_key: str = "", on_reply: Any = None, expected: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Merge observations under the record lock; a checkpoint binds the start compare-and-set.
    A replaced dispatch or changed ``expected`` seat writes nothing. ``on_reply(txn, current)`` stages the duty
    in the same write that accepts a pending seat's retained reply."""
    accepted = False

    def _merge(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        nonlocal accepted
        ask = next((a for a in record.get("asks", []) if str(a.get("ask_id") or "") == str(ask_id)), None)
        if retry_key and (ask is None or not same_dispatch(ask, retry_key)):
            if checkpoint:
                raise PlanRecordInvalid(f"PLAN_RECORD_INVALID: ask {ask_id!r} no longer holds this dispatch; seat {seat_id!r} is not bound")
            return None
        ask = ask or {}
        participant = next((p for p in ask.get("participants") or [] if str(p.get("seat_id") or "") == str(seat_id)), None)
        if expected is not None and participant != expected:
            return None  # a reader of the ledger cannot replace newer custody or a settled Plan row
        if participant is None:
            raise PlanRecordInvalid(f"PLAN_RECORD_INVALID: no participant {seat_id!r} in ask {ask_id!r}")
        if checkpoint and (participant["status"] != "pending" or participant.get("route") != "agent_session" or participant.get("superseded_operation_ids")
                           or any(not facts.get(k) or participant.get(k) not in (None, "", facts[k]) for k in _PARTICIPANT_ADDRESS)):
            raise PlanRecordInvalid(f"PLAN_RECORD_INVALID: invocation conflicts with seat {seat_id!r} in ask {ask_id!r}")
        if not (updates := {**facts, **_paged_room(participant, facts.get("prompt_paged"))} if checkpoint
                else participant_patch(participant, facts)):
            return None  # includes another collector winning after the unlocked read
        if (ref := updates.get("reply_ref")) and ref == participant.get("reply_ref"):
            updates = {k: v for k, v in updates.items() if k != "answered_at"}  # one acceptance date for the same source
        accepted = bool(on_reply is not None and participant["status"] == "pending" and updates.get("reply_ref"))
        # cost_unread qualifies this observation only. The row keeps the resulting price and kind.
        participant.update(copy.deepcopy({key: value for key, value in updates.items() if key != "cost_unread"}))
        _ask_panel_outcomes(ask)
        return record

    def owe(txn, current, updated):
        if accepted:
            on_reply(txn, current)
        return updated

    return _update_plan_record(root, task_id, _merge, last_word=owe if on_reply is not None else None)


_STOPPED_FACT_KEYS = ("reply", "parse_error", "error", "failure_code", "reset_at", "http_status", "transport_status",
                      "reported_cause", "failure_details", "answered_at", "reply_ref", "delegated_run_id", "response_ref",
                      "earlier_report", "earlier_report_gap", "not_dispatched_reason", "review_controller", "unresolved", "cost", "cost_incomplete", "cost_kind", "cost_usd",
                      "model", "resolved_model", "reported_model", "execution", "executions", "prompt_ref", "operation_state",
                      "applied_profile", "auth_route_receipt", "profile_continuity_receipt", "room_read_coverage",
                      "host_file_read_attestation", "capability_delta", "continuation_return_lost", "settlement_deferred",
                      "review_turn_id", "review_thread_receipt", "ledger_owed", HELD_BEFORE_SEND)


def reopen_participant(root: Any, task_id: str, *, ask_id: str, seat_id: str, supersedes: str,
                       facts: Mapping[str, Any]) -> Dict[str, Any]:
    """The projection of an explicit continuation (``review_continuation``): the stopped participant of the
    SAME ask turns pending under its successor operation (or takes ``facts["status"]``, a successor settled
    as never sent); its stopped facts move to ``prior_operations`` and a pending one lets the ask announce
    its completion again. Repeating it is a no-op; any other state refuses."""
    def _reopen(record: Dict[str, Any]) -> Dict[str, Any]:
        ask = next((a for a in record.get("asks", []) if str(a.get("ask_id") or "") == str(ask_id)), {})
        participant = next((p for p in ask.get("participants") or [] if str(p.get("seat_id") or "") == str(seat_id)), None)
        current = str((participant or {}).get("operation_id") or "")
        if participant is not None and current == str(facts.get("operation_id") or ""):
            return record
        if participant is None or current != supersedes or participant.get("status") == "pending":
            raise PlanRecordInvalid(f"PLAN_CONTINUATION_CONFLICT: seat {seat_id!r} of ask {ask_id!r} is no longer {supersedes}")
        prior = {key: participant.pop(key) for key in _STOPPED_FACT_KEYS if key in participant}
        participant["prior_operations"] = [*(participant.get("prior_operations") or []), {
            "operation_id": current, "status": participant.get("status"), **prior}]
        participant.update(copy.deepcopy(dict(facts)), status=str(facts.get("status") or "pending"), model=plan_request_model(participant))
        if participant["status"] == "pending":
            ask.pop("completion_announced", None)
        _ask_panel_outcomes(ask)
        return record

    return _update_plan_record(root, task_id, _reopen)


def claim_ask_completion(root: Any, task_id: str, ask_id: str, custody: Mapping[str, str],
                         retry_key: str = "", operations: Optional[Mapping[str, str]] = None,
                         runs: Optional[Mapping[str, str]] = None) -> Optional[Dict[str, Any]]:
    """Claim this ask's one completion frame under the record lock, using ask-time standing.

    An adviser-only consultation still announces its own completion. A council with
    counted participants announces when those finish, retaining every adviser's row.
    Another dispatch's callback (``retry_key``) claims nothing and writes nothing; neither does a missing ask or
    a claim not taken, so a lost record is never recreated under the lock.
    """
    from ouroboros.delegate_invocation import QUEUED_WITHOUT_RUN_ID

    def accounted(seat: Mapping[str, Any]) -> bool:
        sid, operation = str(seat.get("seat_id") or ""), seat.get("operation_id")
        if not observes_bound_run(seat, (runs or {}).get(sid)):
            return False  # the same operation key's unbound outcome cannot account for its accepted run
        # A sibling callback may carry a snapshot from before the resumed worker was released.
        # The recorded producer's unknown outcome takes precedence; a missing reader does not.
        if (not seat.get("delegated_run_id") and seat.get("unresolved") and seat.get("operation_state") == "custody_lost"
                and seat.get("failure_code") in {"provider_outcome_unknown", QUEUED_WITHOUT_RUN_ID}):
            return True
        state = custody.get(sid)
        if not state or state == HELD_BEFORE_SEND:
            return False
        # An exact released outcome can supersede the same key's recorded hold before its Plan link lands.
        exact = (operations or {}).get(sid)
        return (not seat.get(HELD_BEFORE_SEND) or exact == operation) and (not operation or exact is None or exact == operation)

    claimed = False
    bound_since_snapshot = {}

    def claim(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        nonlocal claimed
        claimed = False
        ask = next((a for a in record.get("asks", []) if a.get("ask_id") == ask_id), None)
        if ask is None or not same_dispatch(ask, retry_key):
            return None
        participants = ask.get("participants") or []
        counted = [p for p in participants if p.get("owner_marked")] or participants
        if counted and not ask.get("completion_announced") and not any(
                p.get("status") == "pending" and not accounted(p) for p in counted):
            ask["completion_announced"] = claimed = True
        return record if claimed else None

    def confirm_starts(txn, _current, updated):
        from ouroboros.review_custody import RELEASED_UNRESOLVED

        # STARTED and the completion claim commit on the same store. A callback's old unknown outcome
        # cannot claim completion merely because the accepted run has not reached the Plan row yet.
        ask = next(a for a in updated[PLAN_RECORD_KEY]["asks"] if a["ask_id"] == ask_id)
        participants = ask["participants"]
        counted = [p for p in participants if p.get("owner_marked")] or participants
        for p in participants:
            sid = p["seat_id"]
            if (p["status"] != "pending" or p.get("delegated_run_id") or not p.get("superseded_operation_ids")
                    or (runs or {}).get(sid) or not (p.get("unresolved") or custody.get(sid) == RELEASED_UNRESOLVED)):
                continue
            start = read_choice_start(root, task_id, p, txn=txn)
            if start.get("state") == "started" and (run_id := start.get("run_id")):
                if p in counted:
                    return None
                bound_since_snapshot[sid] = run_id
        return updated

    record = _update_plan_record(root, task_id, claim, last_word=confirm_starts)
    ask = next((a for a in record.get("asks", []) if a["ask_id"] == ask_id), {})
    if not claimed or not ask.get("completion_announced"):
        return None
    for p in ask["participants"]:
        if run_id := bound_since_snapshot.get(p["seat_id"]):
            # Only the notice's view changes; the original collector still owns the reply.
            p.update(delegated_run_id=run_id, unresolved=False, **{HELD_BEFORE_SEND: False})
    return record


def release_ask_completion(root: Any, task_id: str, ask_id: str, retry_key: str = "", *, claimed_operations=None) -> None:
    """Release an undelivered frame's claim under the record lock for the next callback; never the claim of
    another dispatch (``retry_key``) now holding the number. Nothing to release writes nothing."""
    def release(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        ask = next((a for a in record.get("asks", []) if a.get("ask_id") == ask_id), None)
        if ask is None or not same_dispatch(ask, retry_key) or "completion_announced" not in ask:
            return None
        if claimed_operations is not None and claimed_operations != [p.get("operation_id") for p in ask.get("participants") or ()]:
            return None  # another operation can already own a new claim of this same ask
        ask.pop("completion_announced")
        return record
    _update_plan_record(root, task_id, release)


def reply_pending(value: Any) -> bool:
    """A seat's reply may still arrive: what holds an ended task's drive and reviewer threads.
    Unknown record/participant shapes count. Body-only, not a plan verdict or a loose-reader
    proof: no sources or liveness are read here."""
    if value is None or value == {}:
        return False
    if not isinstance(value, dict) or value.get("schema_version") != PLAN_RECORD_VERSION:
        return True
    return not isinstance(asks := value.get("asks"), list) or any(
        not isinstance(ask, dict) or not isinstance(ask.get("participants"), list)
        or any(not isinstance(p, dict) or not isinstance(status := p.get("status"), str)
               or status == "pending" or status not in PARTICIPANT_STATUSES for p in ask["participants"])
        for ask in asks
    )


def collection_pending(value: Any) -> bool:
    """Body-only collection selector: a reply still pending, or a revision owed to the intention ledger
    (``ledger_owed``). That debt alone holds no resource: its repair needs only this row, and a ledger
    without the ask's record may never take it. The collector validates the record and checks its task's end."""
    return reply_pending(value) or any(owed_participants(value or {}))


def pending_participants(record: Mapping[str, Any]) -> Iterable[tuple[Dict[str, Any], Dict[str, Any]]]:
    """``(ask, participant)`` pairs still pending, oldest first."""
    for ask in record.get("asks") or []:
        for participant in ask.get("participants") or []:
            if participant.get("status") == "pending":
                yield ask, participant


def owed_participants(record: Mapping[str, Any]) -> Iterable[tuple[Dict[str, Any], Dict[str, Any]]]:
    """``(ask, participant)`` pairs a free collection still has work for, oldest first: a pending seat, or a settled one
    whose outcome the intention ledger refused (``ledger_owed``)."""
    return ((ask, p) for ask in record.get("asks") or [] for p in ask.get("participants") or []
            if p.get("status") == "pending" or p.get("ledger_owed"))

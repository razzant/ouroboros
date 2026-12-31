"""What each chronicle record must satisfy before it is appended: typed refusals, never exceptions.

``RecordRules._rules`` checks one record against the index as it stands inside the publication transaction (the
batch's earlier records included) and answers a ``PublishResult`` refusal or None. A refusal names ids
(``conflict_ids``), the current revision or room head and a short ``detail``; it never carries record text.

The class holds no state and reads the journal's projection only through the store that inherits it, which
supplies ``_head``, ``_get``, ``_status``, ``_revisions``, ``_unfolded``, ``_by_sequence``, ``_interpret``,
``_source_version`` and ``_holders`` over the same connection. The vocabulary the rules check lives here: the
record kinds, the author kinds, which focus roles are delegated, and what marks a late review.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Iterable, Mapping, NamedTuple, Optional, Tuple

from ouroboros.recorded_text import has_surrogate, recorded_json
from ouroboros.utils import json_dumps_utf8

KINDS = frozenset({"page", "part", "note", "correction", "decision", "mark", "mark_view", "mark_release",
                   "mark_place", "legacy", "gap", "activation", "account", "selection", "telling"})
AUTHOR_KINDS = frozenset({"mind", "helper", "host", "legacy_helper", "source_author"})
CORRECTABLE = frozenset({"page", "part", "note", "legacy", "gap", "account", "telling"})
# An account or its selection changes the common view, not what one room's story says: neither moves a room head.
# A telling moves its home room's, as a page does (a conversation page's too, whose rows lie in other rooms).
HEAD_KINDS = ("page", "part", "note", "correction", "decision", "legacy", "gap", "telling")
DRAFTABLE = ("page", "part", "telling")  # written by the mind or drafted by a helper; a decision accepts or withdraws one
_FOLDABLE = frozenset({"page", "part", "legacy"})
# What a telling stands over by id (``over.tellings``); rows and notes go by ref, each in its room (``over.rooms``).
_HOLDABLE = frozenset({"page", "part", "legacy", "account", "telling"})
_TEXT_KINDS = frozenset({"page", "part", "note", "correction", "mark", "account", "telling"})
_CHUNK = 500


def index_json(value: Any) -> str:
    """The tail and its heads must encode each stored fact identically, even for archived words."""
    return recorded_json(value, sort_keys=True, separators=(",", ":"))


def journal_record(record: dict, *, verified: bool) -> str:
    """Check a new publication before the append. Replay only needs ``index_json``.

    The dedicated publishers verify quotes and take conversation keys from the
    host's expanded coverage. Only those strings may copy POSIX name bytes.
    """
    text = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if not has_surrogate(text):
        return text
    outside, kind = dict(record), record.get("kind") if verified else None
    if kind == "mark" and isinstance(record.get("quote"), str):
        outside.pop("quote")
    elif kind in (*DRAFTABLE, "account") and record.get("quotes"):
        outside["quotes"] = [{**quote, "text": ""} if isinstance(quote.get("text"), str) else quote
                             for quote in record["quotes"]]
    if kind == "page" and isinstance(mapping(record.get("covers")).get("conversation"), str):
        outside["covers"] = {**record["covers"], "conversation": ""}
    elif kind == "telling":
        over = mapping(record.get("over"))
        scope = mapping(over.get("scope"))
        keys = scope.get("conversations")
        if isinstance(keys, list) and all(isinstance(key, str) for key in keys):
            outside["over"] = {**over, "scope": {**scope, "conversations": []}}
    json.dumps(outside, ensure_ascii=False).encode("utf-8")
    encoded = json_dumps_utf8(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    encoded.encode("utf-8")  # refuse any other half before even trying the append
    return encoded


class PublishResult(NamedTuple):
    """Outcome of one publication; ``reason`` is ``saved``, ``unchanged`` or a typed refusal.

    Refusals: ``revision_required``, ``revision_conflict``, ``already_sealed``, ``already_folded``,
    ``already_held``, ``quote_mismatch``, ``target_missing``, ``not_integrator``, ``invalid``. A
    refusal names ids (``conflict_ids``), the current revision or room head, and
    a short ``detail``; it never carries record text.
    """
    ok: bool
    reason: str
    record: Optional[Dict[str, Any]] = None
    current_revision: Optional[str] = None
    current_head: Optional[int] = None
    conflict_ids: Tuple[str, ...] = ()
    detail: str = ""


class ChronicleBusy(TimeoutError):
    """A reader or another publisher held a chronicle lock past the wait, known before anything was appended: the one
    failure a publication may try again (``ChronicleStore._publish``)."""


class ChronicleWriteUnconfirmed(OSError):
    """Publication may have left journal rows. The store can check them by id."""

    def __init__(self, records):
        self.activation = any(record["kind"] == "activation" for record in records)
        what = "The legacy memory import" if self.activation else "Chronicle write"
        super().__init__(f"{what} was not confirmed. Check its record ids with memory_read(node_id=…) before retrying."
                         + (" The requested action did not start." if self.activation else ""))
        self.record_ids = tuple(record["id"] for record in records)


def refuse(reason: str, detail: str = "", **fields: Any) -> PublishResult:
    return PublishResult(False, reason, detail=detail, **fields)


def _latest_correction(db, ident: str, *, after: int = 0) -> Optional[str]:
    """Only the id is needed under the publication lock. Seek by (target, sequence)."""
    row = db.execute("SELECT id FROM records WHERE target=? AND sequence>? AND kind='correction' "
                     "ORDER BY sequence DESC LIMIT 1", (ident, after)).fetchone()
    return row[0] if row else None


def current_revision(db, ident: str) -> str:
    """The newest correction, or the original."""
    return _latest_correction(db, ident) or ident


def seal_rooms(record: Mapping[str, Any]) -> Mapping[str, Iterable[str]]:
    """The row and note refs a page or telling claims in each room."""
    if record["kind"] == "telling":
        return record["over"]["rooms"]
    covers = record["covers"]
    return covers["rooms"] if isinstance(covers.get("rooms"), dict) else {record["room_id"]: covers["rows"]}


def mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def nonblank(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


# A host-signed mark that keeps late reviewer feedback in view in its room (``late_review_marks``). The
# feedback waits for the integrating mind: a delegated child or nanny is a helper, so only another
# focus releases it, with a reason (``_rule_mark_change``); a first show, a page seal or a read never does.
LATE_REVIEW_OPERATION = "late_review"
DELEGATED_FOCUS_ROLES = frozenset({"child", "nanny"})


def is_late_review_mark(mark: Any) -> bool:
    author = mark.get("author") if isinstance(mark, Mapping) else None
    return isinstance(author, Mapping) and author.get("kind") == "host" and author.get("operation") == LATE_REVIEW_OPERATION


def own_draft(author: Any, record: Any) -> bool:
    """Whether a helper's focus signed this record itself: its own draft, the one kind of record it may fold into a
    part (``memory_coverage.foldable``) or stand over at once (``offers``), decided by the mind or not yet."""
    signer = mapping(mapping(record).get("author"))
    return signer.get("kind") == "helper" and isinstance(signer.get("focus"), dict) and (
        str(signer.get("task_id") or "") == str(mapping(author).get("task_id") or ""))


def offers(author: Any, members: Iterable[Any]) -> bool:
    """A delegated child's or nanny's telling over a record that is neither a legacy section nor its own draft is an
    offer (``metadata.candidate``): it takes nothing until an integrating focus accepts it. The mind's records and
    other writers' are the integrating mind's to place, another helper's draft the mind accepted included: its
    signer stays a helper, and the mind's decision is not undone by a draft the mind has not met. Over rows, notes,
    legacy sections and the drafts it signed it acts at once, as its pages and parts do; so does a helper without a
    delegated focus (the Light writer) over any record, as its parts do."""
    return (mapping(author).get("kind") == "helper"
            and mapping(mapping(author).get("focus")).get("role") in DELEGATED_FOCUS_ROLES
            and any(mapping(member).get("kind") != "legacy" and not own_draft(author, member) for member in members))


def _author_problem(author: Any, kind: Any = None) -> str:
    if not isinstance(author, dict) or author.get("kind") not in AUTHOR_KINDS:
        return "author.kind is one of " + ", ".join(sorted(AUTHOR_KINDS))
    if author["kind"] == "source_author" and kind != "legacy":
        return "a source_author signs only legacy records: the words of a transfer (chronicle_import)"
    if author["kind"] == "mind":
        focus = author.get("focus")
        if not isinstance(focus, dict) or not nonblank(focus.get("role")) or not nonblank(author.get("task_id")):
            return "a mind author carries focus.role and task_id"
    return ""


class RecordRules:
    """The preconditions of every record kind, dispatched by kind (``_rule_<kind>``)."""

    def _head_refusal(self, db, room, expected) -> Optional[PublishResult]:
        if expected is None:
            return None
        head = self._head(db, room)
        if type(expected) is not int or expected < 0:
            return refuse("invalid", "expected_sequence is the room head (an integer) the text is based on",
                          current_head=head)
        if expected == head:
            return None
        newer = tuple(rid for (rid,) in db.execute(
            "SELECT id FROM records WHERE room=? AND sequence>? AND kind IN (%s) ORDER BY sequence"
            % ",".join("?" * len(HEAD_KINDS)), (room, expected, *HEAD_KINDS)))
        return refuse("revision_conflict", "the room changed since that head", current_head=head, conflict_ids=newer)

    def _correction_refusal(self, db, target, expected_sequence, expected_revision):
        refusal = self._head_refusal(db, target["room_id"], expected_sequence)
        if refusal is not None or target["kind"] not in CORRECTABLE:
            return refusal
        current = current_revision(db, target["id"])
        if expected_revision is None:
            if current != target["id"]:
                return refuse("revision_required", "the target already has a correction: pass expected_revision",
                              current_revision=current)
        elif expected_revision != current:
            return refuse("revision_conflict", current_revision=current)
        return None

    def _rules(self, db, record, quotes_verified) -> Optional[PublishResult]:
        kind = record.get("kind")
        if kind not in KINDS:
            return refuse("invalid", f"unknown record kind {kind!r}")
        problem = _author_problem(record.get("author"), kind)
        if problem:
            return refuse("invalid", problem)
        if kind != "legacy" and mapping(record.get("metadata")).get("transfer") is not None:
            return refuse("invalid", "metadata.transfer is only valid on legacy records")
        if kind in _TEXT_KINDS and not nonblank(record.get("text")):
            return refuse("invalid", f"a {kind} needs text")
        if kind in DRAFTABLE and record["author"]["kind"] not in ("mind", "helper"):
            return refuse("invalid", f"a {kind} is written by the mind, or drafted by a helper")
        if kind in (*DRAFTABLE, "account") and record.get("quotes") and not quotes_verified:
            return refuse("quote_mismatch", "quotes are verified by the record's own publisher (publish_page, "
                          "publish_part, publish_account, publish_telling)")
        policy = "mark_change" if kind in ("mark_view", "mark_release", "mark_place") else kind
        rule = getattr(self, "_rule_" + policy, None)
        return rule(db, record) if rule else None

    def _rule_page(self, db, record):
        if record.get("metadata", {}).get("candidate") and record.get("author", {}).get("kind") != "helper":
            return refuse("invalid", "a candidate is a signed helper draft awaiting the mind's decision")
        covers, room = record.get("covers"), record["room_id"]
        rows = covers.get("rows") if isinstance(covers, dict) else None
        if (not isinstance(rows, list) or not rows or not all(nonblank(r) for r in rows)
                or len(set(rows)) != len(rows)):
            return refuse("invalid", "covers.rows is the page's non-empty set of distinct row refs")
        if str(covers.get("room_id", room)) != room:
            return refuse("invalid", "covers.room_id is the page's room")
        span = covers.get("stream_span")
        if not (isinstance(span, list) and len(span) == 2 and all(type(v) is int for v in span)):
            return refuse("invalid", "covers.stream_span is [first, last] stream position; it orders pages")
        rooms = covers.get("rooms")
        if rooms is not None and not (isinstance(rooms, dict) and rooms and all(
                isinstance(refs, list) and refs and all(nonblank(ref) for ref in refs) for refs in rooms.values())
                and {ref for refs in rooms.values() for ref in refs} == set(rows)):
            return refuse("invalid", "covers.rooms maps each room of a conversation page to its refs, together its rows")
        sealed = self._sealers(db, rooms or {room: rows})
        if sealed:
            return refuse("already_sealed", "the page's set intersects rows another page of this room seals",
                          conflict_ids=self._by_sequence(db, sealed))
        return None

    @staticmethod
    def _sealers(db, rooms) -> set:
        """Ids of the acting records that seal any of these refs, each in its room (``page_rows``)."""
        sealed = set()
        for room, refs in rooms.items():
            for start in range(0, len(refs), _CHUNK):
                chunk = refs[start:start + _CHUNK]
                sealed.update(page for (page,) in db.execute(
                    "SELECT DISTINCT page_id FROM page_rows WHERE room=? AND row_ref IN (%s)" % ",".join("?" * len(chunk)),
                    (str(room), *chunk)))
        return sealed

    def _rule_part(self, db, record):
        covers, room = record.get("covers"), record["room_id"]
        ids = covers.get("member_ids") if isinstance(covers, dict) else None
        if not isinstance(ids, list) or not ids or not all(nonblank(i) for i in ids) or len(set(ids)) != len(ids):
            return refuse("invalid", "member_ids is a non-empty list of distinct record ids")
        members = [self._get(db, i) for i in ids]
        missing = tuple(i for i, m in zip(ids, members) if m is None)
        if missing:
            return refuse("target_missing", conflict_ids=missing)
        kinds = {m["kind"] for m in members}
        if len(kinds) != 1 or not kinds <= _FOLDABLE or any(m["room_id"] != room for m in members):
            return refuse("invalid", "members are all pages, all legacy sections or all parts of the part's room")
        if any(self._status(db, m) in ("rejected", "candidate") for m in members):
            return refuse("invalid", "a rejected or pending candidate draft does not act and cannot be folded")
        holders = {part for (part,) in db.execute(
            "SELECT part_id FROM folded WHERE member_id IN (%s)" % ",".join("?" * len(ids)), ids)}
        if holders:
            return refuse("already_folded", "a member is already folded into a part",
                          conflict_ids=self._by_sequence(db, holders))
        holders = {telling for (telling,) in db.execute(
            "SELECT holder_id FROM held_by WHERE member_id IN (%s)" % ",".join("?" * len(ids)), ids)}
        if holders:
            return refuse("already_held", "a member stands under a telling: it is no longer its room's to fold",
                          conflict_ids=self._by_sequence(db, holders))
        run = self._unfolded(db, room, kinds.pop())
        places = sorted(run.index(i) for i in ids)
        if places != list(range(places[0], places[0] + len(places))):
            between = [i for i in run[places[0]:places[-1] + 1] if i not in ids]  # the count and its ends, not the list
            return refuse("invalid", "members are adjacent in their room's order of unfolded records; "
                          f"records of that kind between them: {len(between)}, from {between[0]} to {between[-1]}")
        return None

    def _rule_legacy(self, db, record):
        from ouroboros.chronicle_import import transfer_problem  # the legacy format's owner (lazy: it imports this)
        return refuse("invalid", problem) if (problem := transfer_problem(record)) else None

    def _rule_note(self, db, record):
        if record["author"]["kind"] != "mind" or not nonblank(record.get("task_id")):
            return refuse("invalid", "a note is the mind's, with its task_id")
        return None

    def _rule_correction(self, db, record):
        if record["author"]["kind"] != "mind":
            return refuse("invalid", "only the mind corrects a record")
        target = self._get(db, record.get("target_id", ""))
        if target is None:
            return refuse("target_missing", conflict_ids=(str(record.get("target_id", "")),))
        if target["kind"] not in CORRECTABLE or target["room_id"] != record["room_id"]:
            return refuse("invalid", "a correction targets a page, part, telling, account, note, legacy or gap "
                          "record of its room")
        return None

    def _rule_decision(self, db, record):
        if mapping(record["author"].get("focus")).get("role") in DELEGATED_FOCUS_ROLES:
            return refuse("not_integrator", "only the integrating mind decides or withdraws a page, part or telling")
        if record["author"]["kind"] != "mind" or not nonblank(record.get("reason")):
            return refuse("invalid", "a decision is the mind's, with a reason")
        if not isinstance(record.get("accepted"), bool):
            return refuse("invalid", "accepted is true or false")
        target = self._get(db, record.get("target_id", ""))
        if target is None:
            return refuse("target_missing", conflict_ids=(str(record.get("target_id", "")),))
        if (target["kind"] not in DRAFTABLE or target.get("author", {}).get("kind") not in ("mind", "helper")
                or target["room_id"] != record["room_id"]):
            return refuse("invalid", "a decision targets a mind's or helper's page, part or telling of its room")
        status = self._status(db, target)
        if status == "rejected" or record["accepted"] and status not in ("draft", "candidate"):
            prior = db.execute("SELECT id FROM records WHERE target=? AND kind='decision' ORDER BY sequence DESC LIMIT 1",
                               (target["id"],)).fetchone()
            return refuse("invalid", "only an undecided draft can be accepted; a withdrawn record stays withdrawn",
                          conflict_ids=(prior[0],) if prior else ())
        if record["accepted"] and status == "candidate":
            refusal = self._telling_claims(db, target) if target["kind"] == "telling" else self._rule_page(db, target)
            if refusal is not None:
                return refusal
            # A note seal carries only its id. The offer cannot cover corrections made after it was written.
            notes = (ref[5:] for refs in seal_rooms(target).values() for ref in refs if ref.startswith("note:"))
            for ident in notes:
                if revision := _latest_correction(db, ident, after=target["sequence"]):
                    return refuse("revision_conflict", "A note changed after this offer. Nothing was written. "
                                  f"Read it with memory_read(node_id='{ident}') before retelling it.",
                                  current_revision=revision, conflict_ids=(ident,))
            return None
        holder = db.execute("SELECT part_id FROM folded WHERE member_id=?", (target["id"],)).fetchone()
        if holder and not record["accepted"]:
            return refuse("already_folded", "the record is folded into a part: withdraw that part first",
                          conflict_ids=(holder[0],))
        return None

    def _rule_account(self, db, record):
        if record["author"]["kind"] != "mind":
            return refuse("invalid", "an account is the mind's own text")
        refs = record.get("sources")
        if not isinstance(refs, list) or not refs or len({str(mapping(r).get("id")) for r in refs}) != len(refs):
            return refuse("invalid", "sources is a non-empty list of distinct source versions (publish_account fills them)")
        return self._unfrozen(db, refs)

    def _unfrozen(self, db, refs) -> Optional[PublishResult]:
        """A source reference that is not the record's own frozen version: a hand-made one is checked, never trusted."""
        for ref in refs:
            frozen, refusal = self._source_version(db, ref)
            if refusal is not None:
                return refusal
            if {key: mapping(ref).get(key) for key in frozen} != frozen:
                return refuse("invalid", f"source {frozen['id']}: kind, room, sha256 and status are the record's own")
        return None

    def _rule_telling(self, db, record):
        """A telling stands over rows (``over.rooms``: each ref in its room, as a conversation page's) and over records
        (``over.tellings``: frozen as an account's sources are), and may cite records it leaves in place (``cite``)."""
        author, over, cite = record["author"], record.get("over"), record.get("cite", [])
        rooms, held = (over.get("rooms"), over.get("tellings")) if isinstance(over, dict) else (None, None)
        if not (isinstance(rooms, dict) and all(isinstance(refs, list) and refs and all(nonblank(ref) for ref in refs)
                                                and len(set(refs)) == len(refs) for refs in rooms.values())):
            return refuse("invalid", "over.rooms maps each room to its non-empty list of distinct row refs")
        if not isinstance(held, list) or not isinstance(cite, list) or "cite" in record and not cite:
            return refuse("invalid", "over.tellings and cite are lists of source versions (publish_telling fills "
                          "them); a telling that cites nothing carries no cite")
        ids = [str(mapping(ref).get("id")) for ref in (*held, *cite)]
        if len(set(ids)) != len(ids):
            return refuse("invalid", "over.tellings and cite name distinct records: one is stood over or cited, not both")
        if not (rooms or held or cite or mapping(mapping(record.get("metadata")).get("told")).get("open")):
            return refuse("invalid", "a telling stands over rows or records, or beside what it cites or leaves open")
        if any(not isinstance(over.get(key, {}), dict) for key in ("left", "through_gist", "scope")):
            return refuse("invalid", "over.left (what was left where it stood, and why), over.through_gist (the works "
                          "taken through their own gist) and over.scope (the conversations stood over) are objects")
        if (refusal := self._unfrozen(db, (*held, *cite))) is not None:
            return refusal
        candidate = mapping(record.get("metadata")).get("candidate")
        if candidate and author["kind"] != "helper":
            return refuse("invalid", "a candidate is a signed helper draft awaiting the mind's decision")
        if not candidate and offers(author, [self._get(db, ident) for ident in ids[:len(held)]]):
            return refuse("not_integrator", "a delegated helper's telling over a record that is neither a legacy "
                          "section nor its own draft is an offer the integrating mind takes or leaves: it carries "
                          "metadata.candidate and takes nothing")
        return self._telling_claims(db, record)

    def _telling_claims(self, db, record) -> Optional[PublishResult]:
        """What a telling takes is free and acts: one holder at a time, for a row and for a record. Checked when the
        telling is published and again when an offer is accepted, as a candidate page's rows are."""
        over = record["over"]
        sealed = self._sealers(db, over["rooms"])
        if sealed:
            return refuse("already_sealed", "the telling names rows another acting record seals",
                          conflict_ids=self._by_sequence(db, sealed))
        ids = [str(ref["id"]) for ref in over["tellings"]]
        members = [self._get(db, ident) for ident in ids]
        if any(member["kind"] not in _HOLDABLE for member in members):
            return refuse("invalid", "a telling stands over pages, parts, legacy sections, accounts and tellings by id; "
                          "rows and notes go by ref in over.rooms")
        if any(self._status(db, member) in ("rejected", "candidate") for member in members):
            return refuse("invalid", "a withdrawn record or a pending offer does not act and cannot be stood over")
        holders = {holder for ident in ids for holder in self._holders(db, ident)}
        if holders:
            return refuse("already_held", "a record stands under another acting record: to take it, stand over its holder",
                          conflict_ids=self._by_sequence(db, holders))
        # An offer the account it would hold is already shown in place of (a selection from before that was refused):
        # taken, each would stand under the other and neither at the top.
        tellers = set(self._holders(db, str(record.get("id") or ""))) & set(ids)
        if tellers:
            return refuse("already_held", "an account this telling would hold is shown in place of it: show that "
                          "account without it, or hide it, first", conflict_ids=self._by_sequence(db, tellers))
        return None

    def _rule_selection(self, db, record):
        if record["author"]["kind"] != "mind" or not nonblank(record.get("reason")):
            return refuse("invalid", "a selection is the mind's, with a reason")
        if not isinstance(record.get("shown"), bool):
            return refuse("invalid", "shown is true or false")
        target = self._get(db, record.get("target_id", ""))
        if target is None:
            return refuse("target_missing", conflict_ids=(str(record.get("target_id", "")),))
        if target["kind"] != "account":
            return refuse("invalid", "a selection chooses the common view of an account")
        ids = record.get("replaces")
        if not isinstance(ids, list) or len(set(map(str, ids))) != len(ids) or target["id"] in map(str, ids):
            return refuse("invalid", "replaces is a list of distinct record ids other than the account itself")
        missing = tuple(str(i) for i in ids if self._get(db, i) is None)
        if missing:
            return refuse("target_missing", "replaces names records of this chronicle", conflict_ids=missing)
        if not record["shown"]:  # hiding an account takes nothing and is never refused
            return None
        # A pending offer does not act and stands nowhere: there is nothing of it to show the account in place of,
        # and an account shown over the offer that would hold it leaves neither at the top once the offer is taken.
        pending = tuple(str(i) for i in ids if self._status(db, self._get(db, i)) == "candidate")
        if pending:
            return refuse("invalid", "replaces names a pending offer, which does not act: accept it first, or leave "
                          "it out", conflict_ids=pending)

        def holders(named):
            return {telling for (telling,) in db.execute(
                "SELECT holder_id FROM held_by WHERE member_id IN (%s)" % ",".join("?" * len(named)), named)} if named else set()

        # The account itself: shown again while a telling holds it, it would stay under that telling and take the
        # records it replaces under itself, that telling among them, so nothing of the branch would stand at the top.
        over = holders([target["id"]])
        if over:
            return refuse("already_held", "the account stands under a telling and cannot be shown in its place: "
                          "withdraw that telling, or stand over it", conflict_ids=self._by_sequence(db, over))
        taken = holders([str(i) for i in ids])
        if taken:
            return refuse("already_held", "a record it would replace stands under a telling: to take it, stand over "
                          "that telling", conflict_ids=self._by_sequence(db, taken))
        return None

    def _rule_mark(self, db, record):
        if record.get("scope", "room") not in ("room", "global"):
            return refuse("invalid", "scope is room or global")
        if "anchor" in record:
            from ouroboros.mark_anchors import anchor_problem

            if problem := anchor_problem(record["anchor"]):
                return refuse("invalid", problem)
        target = record.get("target_ref")
        if not isinstance(target, dict) or not target:
            return refuse("invalid", "target_ref names a chronicle record, chat row, task or retained source")
        if target.get("kind") == "chronicle":
            found = self._get(db, target.get("id", ""))
            if found is None:
                return refuse("target_missing", conflict_ids=(str(target.get("id", "")),))
            quote = record.get("quote")
            texts = (found.get("text", ""), self._interpret(db, found)["current_text"])
            if quote and not any(quote in str(text) for text in texts):
                return refuse("quote_mismatch", "the quote is not an exact substring of the marked record")
        return None

    def _rule_mark_change(self, db, record):
        kind = record["kind"]
        target = record.get("target_id", None if kind == "mark_place" else "")
        active = db.execute("SELECT room,body FROM active_marks WHERE id=?", (target,)).fetchone()
        if kind == "mark_place":
            if not active or active[0] or not is_late_review_mark(mark := json.loads(active[1])):
                return refuse("target_missing", "no active late review without a room has this id")
            text = record.get("text")
            preview = (mark.get("review") or {}).get("placement_text") or {}
            if (mark["author"] != record["author"] or not record["room_id"].isdigit() or record["room_id"] == "0"
                    or not isinstance(text, str) or hashlib.sha256(text.encode()).hexdigest() != preview.get("sha256")):
                return refuse("invalid", "only the late-review producer can place the mark in its proven room")
            return None
        if active is None:
            return refuse("target_missing", "no active mark has this id", conflict_ids=(str(record.get("target_id")),))
        reason = nonblank(record.get("reason"))
        if kind == "mark_view":
            return None if reason and record.get("visibility") in ("full", "meaning") else refuse(
                "invalid", "a mark view is full or meaning, with a reason")
        if not reason:
            return refuse("invalid", "a mark release needs an explicit reason")
        author = record["author"]
        if is_late_review_mark(json.loads(active[1])) and (
                author["kind"] != "mind" or author["focus"]["role"] in DELEGATED_FOCUS_ROLES):
            return refuse("not_integrator", "late review feedback the host keeps in view is released by the "
                          "integrating mind with its reason; a delegated helper reports it instead",
                          conflict_ids=(str(record["target_id"]),))
        return None

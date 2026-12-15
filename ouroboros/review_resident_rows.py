"""The resident ``[Current review decisions]`` rows in a transcript: their display, identity and standing.

``review_history_view`` writes these rows from a projected review history (``review_index_view``, ``_index_message``);
this leaf owns what a written row is. Repeated deliveries leave its display without changing what it says
(``_display_view``): a review record's repeated subject once (``record_subjects``), and a review part's remark that
is a field of its own reason named by ``remark_field``, the rows so named listed in the marker ``display``. A row so
written names its root ``checkout`` in the display envelope (``display: 1``), not ``repo_root``, so a reader from
before the display, which rebuilds bindings from the visible decisions, recognizes none; a row with nothing to leave
out is written as that reader wrote it. The envelope alone decides how a row is read (``_resident_view``). Both
shapes are one identity (family, root) (``_review_index_identity``), and every copy but the newest of an identity is
superseded host state (``obsolete_review_index_positions``) that the host retires at its rewrite boundaries.

The change family is the task's one dispute (owner 6A, 09.10) kept as parts (``change_parts``): one row per review
record and one task accounts row, each in an envelope (``contribution``, no ``repo_root``, no ``checkout``) that no
reader from before parts recognizes, so a rolled-back reader never retires records as copies of one row. A
whole-checkout change row written before parts is superseded once the parts standing after it represent what it holds,
or, wherever it stands (an older binary's row after a rollback), once the standing parts show all of it the same way.
Under physical pressure a record part whose change the task accounts name concluded may be shown as its decision list
(``decision_list_row``, ``display: 2``): the record's standing copy here, an unknown row to every reader before it.
The rows compare decisions by their exact source bindings (``_binding``, ``_note_bindings``) and tell one family's
author group from the other's (``_foreign_group``), so those primitives live here too. Transcript identity only:
nothing here reads producer state, so the renewal, the physical cut, the departure and the facts row read rows
without the projection. The projection's own pure parts of an author's choice of a concluded change's answers stand
beside them (``concluded_answer``, a finding's address and account, ``said_once``); ``own_reach`` alone asks the actor's
reader.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from typing import Any, Mapping, Sequence

REVIEW_CONTEXT_INDEX_KEY = "_review_context_index"
REVIEW_HISTORY_MESSAGE_KEY = "_review_history_source"
BODY_KIND = "review_history_body"
_HEX = frozenset("0123456789abcdef")
# A review part's remark is the first of these fields of its answer (``review_history.review_dispute_history``).
_REMARK_FIELDS = ("items", "findings", "summary")
# The view keys of the display; a producer view that already has one is shown whole.
_DISPLAY_KEYS = ("display", "record_subjects")


def _bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _sha(value: Any) -> str:
    return hashlib.sha256(_bytes(value)).hexdigest()


def _hash(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= _HEX


def _immutable_ref(value: Any) -> dict | None:
    """Identity only: display readers/absolute aliases do not change the source."""
    if not isinstance(value, Mapping) or not _hash(value.get("sha256")):
        return None
    if not isinstance(value.get("path"), str) or not value["path"]:
        return None
    size = value.get("size", value.get("bytes"))
    if type(size) is not int or size < 0:
        return None
    return {"kind": value.get("kind", "legacy_wave"), "root": value.get("root", ""),
            "path": value["path"], "size": size, "sha256": value["sha256"]}


def _decision_ref(source: Any) -> dict | None:
    if not isinstance(source, Mapping):
        return None
    return _immutable_ref(source.get("source_ref") or source.get("ref") or source)


def body_binding(source: Mapping[str, Any], field: str, value: Any) -> dict | None:
    """Bind a logical field to its immutable wave/supplement AND its exact value.

    ``source`` is C's {source_ref, field, read, file} address or a bare source ref.
    The returned object can ride the existing unit/capsule ``source_refs`` list.
    Unbound legacy inline material remains full; a cycle id is never a source.
    """
    ref = _immutable_ref(source.get("source_ref", source)) if isinstance(source, Mapping) else None
    if ref is None or not isinstance(field, str) or not field:
        return None
    return {"kind": BODY_KIND, "source_ref": ref, "field": field, "content_sha256": _sha(value)}


def repeated_bodies(waves: Sequence[Any], bodies: Sequence[dict], sent: set, known: set,
                    fresh: set = frozenset()) -> list[dict]:
    """The bodies a record shown now (``sent``), or a decision new in its part (``fresh``: record and source digest, a
    late reviewer's letter), owes in its own name: a seat's answer or the author's rebuttal whose bytes an earlier
    carrier holds (``same_content_as``) while that carrier's body is neither resident nor sent (``known``: a cut took
    it). The new reviewer or author gets its own attributed copy, never the cut one's (Astra RA4D G6, RA5F F8)."""
    first = {}
    for body in bodies:
        first.setdefault((body["binding"].get("source_ref") or {}).get("sha256"), body)
    owed = []
    for at, wave in enumerate(waves):
        if not isinstance(wave, Mapping) or (wave.get("review_record_id") not in sent and not any(
                record == wave.get("review_record_id") for record, _sha_ in fresh)):
            continue
        for path, carrier in [*((["reviewers", j, "response"], seat.get("response")) for j, seat in enumerate(
                wave.get("reviewers") or []) if isinstance(seat, Mapping)), (["author_rebuttal"], wave.get("author_rebuttal"))]:
            if not isinstance(carrier, Mapping) or "same_content_as" not in carrier:
                continue
            ref = (carrier.get("source") or {}).get("ref") or {}
            if wave.get("review_record_id") not in sent and (wave.get("review_record_id"), ref.get("sha256")) not in fresh:
                continue  # only the late letter itself, not the record's other carriers
            shared = first.get(ref.get("sha256"))
            bound = shared and _sha(shared["binding"]) not in known and body_binding({"source_ref": ref}, "text",
                                                                                         shared["value"])
            if bound and _sha(bound) not in known:
                owed.append({"path": ["rounds", at, *path, "text"], "binding": bound, "value": shared["value"]})
                known.add(_sha(bound))
    return owed


def _binding(value: Any) -> dict:
    if not isinstance(value, Mapping) or value.get("kind") != BODY_KIND:
        raise ValueError("Invalid review body binding")
    ref = _immutable_ref(value.get("source_ref"))
    if ref is None or not isinstance(value.get("field"), str) or not value["field"] or not _hash(value.get("content_sha256")):
        raise ValueError("Incomplete review body source identity")
    return {"kind": BODY_KIND, "source_ref": ref, "field": value["field"],
            "content_sha256": value["content_sha256"]}


def _note_bindings(note: dict) -> list[dict]:
    if not isinstance(note, dict) or ("bound_decision" in note) == ("bound_decisions" in note):
        raise ValueError("Name one bound_decision or a group of bound_decisions")
    values = note.get("bound_decisions") if "bound_decisions" in note else [note["bound_decision"]]
    if not isinstance(values, list) or not values:
        raise ValueError("Decision group needs exact source bindings")
    bindings = [_binding(value) for value in values]
    return list({_sha(binding): binding for binding in bindings}.values())


def note_key(note: dict) -> str:
    return _sha(sorted(_sha(binding) for binding in _note_bindings(note)))


# A finding of one settled seat answer is addressed inside its decision: the decision's own binding (its exact source
# and whole content) with ``#n`` on its field, ``n`` the position in that answer's ``findings``. A changed answer is
# another content, so no position outlives the answer it counts in.
_FINDING_FIELD = re.compile(r"(decision:review_part)#(0|[1-9][0-9]*)")


def finding_binding(decision: Mapping[str, Any], number: int) -> dict:
    return {**_binding(decision), "field": f"{decision['field']}#{number}"}


def finding_decision(binding: Mapping[str, Any]) -> tuple[dict, int] | tuple[None, None]:
    """``(the decision's binding, n)`` of a finding's binding; ``(None, None)`` for any other binding."""
    found = _FINDING_FIELD.fullmatch(binding["field"])
    return ({**binding, "field": found[1]}, int(found[2])) if found else (None, None)


def withdraws(note: dict, held: Any) -> bool:
    """Whether the author's account ``held`` rests wholly on what ``note`` names: those decisions, or findings of them."""
    named = {_sha(binding) for binding in _note_bindings(note)}
    try:
        return all(_sha(binding) in named or (decision := finding_decision(binding)[0]) is not None
                   and _sha(decision) in named for binding in _note_bindings(held))
    except (ValueError, TypeError, AttributeError):
        return False


# The decision kinds each family's producers name: the plan's, and a change review's (``review_dispute_history``).
_FAMILY_KINDS = {"plan": frozenset({"plan_objection", "plan_finding", "plan_author", "plan_closure"}),
                 "commit": frozenset({"review_part", "author_decision"})}
_DECISION_KINDS = _FAMILY_KINDS["plan"] | _FAMILY_KINDS["commit"]


def _foreign_group(note: Any, family: str) -> bool:
    """A group that is wholly the other family's account: every member's decision kind (its binding's
    ``decision:<kind>`` field) is that family's, as plan objections beside a change review or change decisions beside
    the plan. Any other group is this family's, so a stale or unresolved one (a member reopened on a newer source, a
    record unreadable now) stays a gap; an unreadable group is never proven foreign."""
    try:
        other = _FAMILY_KINDS["commit" if family == "plan" else "plan"] if family in _FAMILY_KINDS else None
        return bool(other) and all(binding["field"] in {"decision:" + kind for kind in other}
                                   for binding in _note_bindings(note))
    except (ValueError, TypeError, AttributeError):
        return False


def _same_json(left: Any, right: Any) -> bool:
    """Canonical JSON equality, as source bindings compare (``true`` is not ``1``); no canonical form equals nothing."""
    try:
        return _bytes(left) == _bytes(right)
    except (TypeError, ValueError):
        return False


def _display_view(view: Mapping[str, Any]) -> dict:
    """A view without repeated deliveries (BIBLE P1): the subject of a review record (a non-empty string id whose
    two or more rows all carry one canonical subject) once in ``record_subjects``, and a review part's remark that is
    canonically a field of its own ``reason`` named by ``remark_field``, the rows so named listed in the marker
    ``display``. ``_expanded_view`` is its exact inverse for a row the writer put in the display envelope
    (``_resident_view``), so nothing a decision says, its source binding or a saved note changes. A row with its own
    ``remark_field``, another kind or any other shape stays whole; a view that already has a display key, or has
    nothing to leave out, is returned whole."""
    rows = view.get("decision_rows")
    if any(key in view for key in _DISPLAY_KEYS) or not isinstance(rows, list):
        return dict(view)
    members: dict = {}
    for row in rows:
        rid = row.get("review_record_id") if isinstance(row, Mapping) else None
        if isinstance(rid, str) and rid:
            members.setdefault(rid, []).append(row)
    subjects = {rid: group[0]["subject"] for rid, group in members.items() if len(group) > 1  # a repeat, or inline
                and all("subject" in row and _same_json(row["subject"], group[0]["subject"]) for row in group)}
    compact, aliased = [], []
    for index, row in enumerate(rows):
        if isinstance(row, Mapping):
            rid, reason = row.get("review_record_id"), row.get("reason")
            row = {key: value for key, value in row.items()
                   if not (key == "subject" and isinstance(rid, str) and rid in subjects)}
            if (row.get("decision_kind") == "review_part" and "remark" in row and "remark_field" not in row
                    and isinstance(reason, Mapping)):
                field = next((name for name in _REMARK_FIELDS if name in reason
                              and _same_json(reason[name], row["remark"])), None)
                if field is not None:
                    del row["remark"]
                    row["remark_field"] = field
                    aliased.append(index)
        compact.append(row)
    if not subjects and not aliased:
        return dict(view)
    return {**view, "decision_rows": compact, **({"record_subjects": subjects} if subjects else {}),
            "display": {"version": 1, "remark_rows": aliased}}


def _expanded_view(current: Mapping[str, Any]) -> Mapping[str, Any]:
    """The view exactly as its producer wrote it: a display under the marker ``display`` (``_display_view``) is
    restored, and only when displaying the restored view gives back the same canonical bytes; else it is verbatim."""
    if not isinstance(current.get("display"), Mapping) or current["display"].get("version") != 1:
        return current
    view = {key: value for key, value in current.items() if key not in _DISPLAY_KEYS}
    try:  # any shape the display did not write fails here or in the check below and is read verbatim
        subjects = current.get("record_subjects") or {}
        view["decision_rows"] = rows = [dict(row) if isinstance(row, Mapping) else row
                                        for row in current["decision_rows"]]
        for row in rows:
            rid = row.get("review_record_id") if isinstance(row, dict) else None
            if isinstance(rid, str) and rid in subjects and "subject" not in row:
                row["subject"] = copy.deepcopy(subjects[rid])
        for index in current["display"]["remark_rows"]:
            rows[index]["remark"] = copy.deepcopy(rows[index]["reason"][rows[index].pop("remark_field")])
    except (KeyError, IndexError, TypeError, AttributeError):
        return current
    return view if _same_json(_display_view(view), current) else current


def _compact_envelope(meta: Any) -> bool:
    """The writer put this row in the display envelope: its meta ``display`` is exactly the integer 1."""
    return isinstance(meta, Mapping) and type(meta.get("display")) is int and meta["display"] == 1


def _listed_envelope(meta: Any) -> bool:
    """A physical cut wrote this row as a concluded record's decision list (``decision_list_row``): ``display`` is
    exactly the integer 2."""
    return isinstance(meta, Mapping) and type(meta.get("display")) is int and meta["display"] == 2


def _index_bindings(current: Mapping[str, Any]) -> dict:
    """``decision_ref`` -> exact binding, rebuilt from a resident row's decisions (``_resident_view``) and its address
    table."""
    bindings, addresses = {}, current.get("addresses") or {}
    for row in current.get("decision_rows") or []:
        if not isinstance(row, Mapping):
            continue
        authored = row.get("authored_view") if isinstance(row.get("authored_view"), Mapping) else {}
        try:
            if authored.get("bound_decision"):
                binding = _binding(authored["bound_decision"])
            else:
                kind, source = row.get("decision_kind"), addresses.get(row.get("source")) if isinstance(row.get("source"), str) else None
                ref = _immutable_ref((source or {}).get("source_ref"))
                if kind not in _DECISION_KINDS or ref is None:
                    continue
                binding = body_binding({"source_ref": ref}, "decision:" + kind, {
                    key: value for key, value in row.items() if key not in {"source", "revision", "history_role", "decision_ref"}})
        except (ValueError, TypeError):
            continue
        bindings["decision:" + _sha(binding)] = binding
    return bindings


def _resident_view(row: Mapping[str, Any]) -> Mapping[str, Any]:
    """A resident row's view as its producer wrote it. The envelope decides: a row in the display envelope is
    expanded (``_expanded_view``); any other row is read verbatim, whatever its content looks like."""
    current = json.loads(row["content"].partition("\n")[2])["current"]
    return _expanded_view(current) if _compact_envelope(row.get(REVIEW_CONTEXT_INDEX_KEY)) else current


def change_parts(mandatory: Mapping[str, Any]) -> list[tuple[str, dict]]:
    """The task's change dispute as resident parts, in the producer's order: ``(record id, part)`` for each review
    record (its round, its own decisions and ``grouped_in``, the author groups holding some of them), then
    ``("", accounts)``: every other field (task-wide status and gaps, author groups with their members, rounds and
    decisions no record owns, unknown fields). Nothing is dropped: the parts together hold the mandatory part."""
    rounds: dict = {}
    for wave in mandatory.get("rounds") or []:
        rid = wave.get("review_record_id") if isinstance(wave, Mapping) else None
        rounds.setdefault(rid if isinstance(rid, str) and rid else "", []).append(wave)
    rows: dict = {}
    for row in mandatory.get("decision_rows") or []:
        rid = row.get("review_record_id") if isinstance(row, Mapping) else None
        own = isinstance(rid, str) and rid and rid in rounds and row.get("decision_kind") != "actor_history_group"
        rows.setdefault(rid if own else "", []).append(row)
    accounts = {key: value for key, value in mandatory.items() if key not in ("rounds", "decision_rows")}
    accounts.update(rounds=rounds.pop("", []), decision_rows=rows.pop("", []))
    grouped: dict = {}  # record -> the author groups holding some of its decisions (the groups' validated members)
    for row in accounts["decision_rows"]:
        if isinstance(row, Mapping) and row.get("decision_kind") == "actor_history_group":
            for member in row.get("members") or []:
                if isinstance(member, Mapping):
                    grouped.setdefault(member.get("review_record_id"), set()).add(row.get("group_ref"))
    return [*((rid, {"rounds": waves, "decision_rows": rows.get(rid, []),
                     **({"grouped_in": sorted(grouped[rid])} if grouped.get(rid) else {})})
              for rid, waves in rounds.items()), ("", accounts)]


def _without(value: Any, *keys: str) -> Any:
    return {key: item for key, item in value.items() if key not in keys} if isinstance(value, Mapping) else value


def content_identity(view: Mapping[str, Any]) -> str:
    """A part's 6A identity: the hash of every fact it shows except custody, which churns while the facts stand (the
    address table, each decision's and attachment's address key, the record revision). So a new or repaired gap, an
    obligation opened or resolved, a pending record settling (``review_record``: its state and aggregate verdict,
    with or without decisions), a standing that moved or an author group's change appends the part, and a receipt,
    address or revision churning alone appends nothing. Read before the writer's display (``_index_message``), so a
    ``display`` or ``record_subjects`` here is the producer's own field and counts like any other (Astra RA2)."""
    facts = {key: value for key, value in view.items() if key != "addresses"}
    facts["decision_rows"] = [_without(row, "source", "revision") for row in view.get("decision_rows") or []]
    if isinstance(view.get("attachments"), list):
        facts["attachments"] = [_without(item, "source") for item in view["attachments"]]
    if "review_record" in view:
        facts["review_record"] = _without(view["review_record"], "revision")
    return _sha(facts)


def _review_index_identity(row: dict) -> tuple[str, str] | None:
    """``(family, root)`` of a valid resident row, in either shape: the ``repo_root`` a row without the display
    names, or the ``checkout`` of a row in the display envelope (``_compact_envelope``), so the two shapes supersede
    each other; ``("commit", "record:<id>")`` and ``("commit", "accounts")`` for the change dispute's parts
    (``contribution``), a record's decision list (``_listed_envelope``) being that record's standing copy too; any
    other tag is an unknown row, never retired (as every reader before the list holds the list)."""
    meta, text = row.get(REVIEW_CONTEXT_INDEX_KEY), row.get("content")
    if (not isinstance(meta, dict) or meta.get("family") not in {"plan", "commit"} or not _hash(meta.get("sha256"))
            or not isinstance(text, str)
            or meta.get("visible_sha256") != hashlib.sha256(text.encode("utf-8")).hexdigest()):
        return None
    listed = _listed_envelope(meta) and meta.get("contribution") == "record"
    if "display" in meta and not (_compact_envelope(meta) or listed):  # a tag no writer emits: unknown, never retired
        return None
    part = meta.get("contribution")
    if part is not None:
        record = meta.get("record")
        if meta["family"] == "commit" and part == "record" and isinstance(record, str) and record:
            return "commit", "record:" + record
        return ("commit", "accounts") if meta["family"] == "commit" and part == "accounts" else None
    root = meta.get("checkout") if _compact_envelope(meta) else meta.get("repo_root")
    return (meta["family"], root) if isinstance(root, str) else None


def _whole_checkout(identity: tuple[str, str]) -> bool:
    """A change row written before parts: one checkout's whole dispute."""
    return identity[0] == "commit" and identity[1] != "accounts" and not identity[1].startswith("record:")


def _comparable(item: Any, checkout: Any = None) -> Any:
    """An item as rows compare it: a whole-checkout row's item names inside (its ``subject`` or ``source``) the
    checkout its row's identity states, as the task's dispute names it on each item, so an equal item of another
    checkout is another fact (Astra RA3: two attempt-1 gates of two checkouts)."""
    if not isinstance(item, Mapping) or not checkout:
        return item
    return {key: {**value, "checkout": value.get("checkout", checkout)} if key in ("subject", "source")
            and isinstance(value, Mapping) else value for key, value in item.items()}


# The accounts' own state: the latest reading states it whole, as a newer accounts copy supersedes an older one, so a
# whole-checkout row's earlier value of it is no item the parts must hold (a gap repaired, an obligation resolved, an
# author group applied since), and an ordinary turn sends the accounts whenever their value differs from what the
# standing rows say (``shown_by``).
_ACCOUNT_STATE = frozenset({"gaps", "open_obligations", "unapplied_review_groups", "unapplied_attachment_transfers",
                            "concluded"})


def row_facts(view: Mapping[str, Any], checkout: Any = None) -> dict:
    """What a change-family row shows (a producer's view, ``_resident_view``), by kind of fact: its bound decisions
    (``decision_ref`` -> its words and standing), the decisions with no binding, the review records it names (its
    ``review_record`` or a ledger reader in its address table, with the reader's account of the record but its
    revision: ``lines``), the author groups (``group_ref`` -> the account, and its members) and the groups its record
    is in, the fields it holds (``keys``) with every field's items, and whether a source is unavailable. A seat's
    answer to one part of one record has a place (``places``: ``decision_ref`` -> record, seat, part) and the record
    revision that answered it (``revisions``), which only a later revision's answer in that place takes over. A gap a
    row states for an author group of the plan's decisions (``_foreign_group``) is the plan's fact."""
    facts: dict = {"decisions": {}, "places": {}, "revisions": {}, "unbound": set(), "records": set(), "lines": {},
                   "record_revisions": {},
                   "groups": {}, "group_members": {}, "members": set(), "grouped": set(view.get("grouped_in") or []),
                   "keys": set(), "other": {}, "unavailable": view.get("status") == "source_unavailable"}
    for row in view.get("decision_rows") or []:
        if isinstance(row, Mapping) and row.get("decision_kind") == "actor_history_group":
            ref = str(row.get("group_ref"))
            facts["groups"][ref] = _sha(_without(row, "source", "members"))
            facts["group_members"][ref] = {str(m.get("decision_ref")) for m in row.get("members") or []
                                           if isinstance(m, Mapping)}
            facts["members"] |= facts["group_members"][ref]
        elif isinstance(row, Mapping) and isinstance(row.get("decision_ref"), str):
            facts["decisions"][row["decision_ref"]] = _sha(_without(row, "source", "revision"))
            if row.get("decision_kind") == "review_part":
                facts["places"][row["decision_ref"]] = (row.get("review_record_id"), row.get("seat_id"), row.get("part"))
                facts["revisions"][row["decision_ref"]] = row.get("revision")
        else:
            facts["unbound"].add(_sha(_comparable(_without(row, "source", "revision"), checkout)))
    for entry in (view.get("addresses") or {}).values():
        read = entry.get("read") if isinstance(entry, Mapping) else None
        arguments = read.get("arguments") if isinstance(read, Mapping) else None
        if isinstance(arguments, Mapping) and read.get("tool") == "query_data" and arguments.get("kind") == "review_ledger":
            for rid in arguments.get("ids") or []:
                facts["records"].add(str(rid))
                facts["lines"][str(rid)] = _record_line(entry.get("what"), str(rid))
                number = str(entry.get("what") or "").partition(", revision ")[2].partition(",")[0]
                facts["record_revisions"][str(rid)] = int(number) if number.isdigit() else None
    if isinstance(view.get("review_record"), Mapping):
        facts["records"].add(str(view["review_record"].get("review_record_id")))
        facts["record_revisions"][str(view["review_record"].get("review_record_id"))] = view["review_record"].get("revision")
    for key, value in view.items():
        if key in ("decision_rows", "addresses", "review_record", "grouped_in", "status"):
            continue  # a display key left after ``_resident_view`` is the producer's own field: a fact like others
        facts["keys"].add(key)
        items = value if isinstance(value, list) else [value]
        if key == "unapplied_review_groups":
            items = [gap for gap in items if not (isinstance(gap, Mapping) and _foreign_group(gap.get("selection"), "commit"))]
        facts["other"][key] = {_sha(_comparable(_without(item, "source") if key == "attachments" else item, checkout))
                               for item in items}
    return facts


def _record_line(what: Any, rid: str) -> Any:
    """The account a ledger reader gives of its record (``review_history_view.review_index_view``: surface, revision,
    state, aggregate verdict, seats) without the revision, which custody churns while the record stands."""
    head = f"review record {rid} ("
    if not isinstance(what, str) or not what.startswith(head) or ", revision " not in what:
        return what
    surface, _, rest = what[len(head):].partition(", revision ")
    return head + surface + ", " + rest.partition(", ")[2]


_FACTS: dict = {}  # (visible sha256, bound checkout) -> ``row_facts``: a bound row's text never changes, read once
_FACTS_HELD = 512


def _row_facts(row: Mapping[str, Any]) -> dict | None:
    """``row_facts`` of a valid resident row, memoized by its visible hash and the checkout its envelope binds (two
    old rows of equal text on two checkouts are two sets of facts, Astra RA4D); None when its view cannot be read."""
    try:
        identity = _review_index_identity(dict(row))
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    checkout = identity[1] if identity and _whole_checkout(identity) else None
    key = (row[REVIEW_CONTEXT_INDEX_KEY]["visible_sha256"], checkout)
    if key not in _FACTS:
        try:
            facts = row_facts(_resident_view(row), checkout)
        except (ValueError, KeyError, TypeError, AttributeError):
            return None
        while len(_FACTS) >= _FACTS_HELD:
            _FACTS.pop(next(iter(_FACTS)))
        _FACTS[key] = facts
    return _FACTS[key]


def _union(rows: Sequence[dict]) -> dict:
    union: dict = {"decisions": {}, "places": {}, "unbound": set(), "records": set(), "lines": {}, "groups": {},
                   "record_revisions": {},
                   "members": set(), "grouped": set(), "keys": set(), "other": {},
                   "unavailable": any(row["unavailable"] for row in rows)}
    for row in rows:
        for key in ("decisions", "groups", "lines"):
            union[key].update(row[key])
        for rid, revision in row["record_revisions"].items():  # each record's latest shown revision
            held = union["record_revisions"].get(rid, -1)
            union["record_revisions"][rid] = max(revision, held) if type(revision) is int and type(held) is int else None
        for ref, place in row["places"].items():  # each place's latest answered revision
            revision, held = row["revisions"].get(ref), union["places"].get(place, -1)
            union["places"][place] = max(revision, held) if type(revision) is int and type(held) is int else None
        for key in ("unbound", "records", "members", "grouped", "keys"):
            union[key] |= row[key]
        for key, items in row["other"].items():
            union["other"].setdefault(key, set()).update(items)
    return union


def represented(old: dict, later: Sequence[dict]) -> bool:
    """Whether the parts standing after a whole-checkout row (``later``, their ``row_facts``) represent every fact the
    row holds: each bound decision (held by a part, a member of a group a part holds, or a seat's answer whose same or
    later revision a part holds in its place), each decision with no binding, each review record (a part of its
    own), each author group (held, or every member of it held: the author's newer selection replaced or dissolved
    it), each field it holds and every item of the fields that are not the accounts' own state (``_ACCOUNT_STATE``:
    the latest accounts state it): legacy rounds, attachments, subjects, unknown fields. A fact nothing after it shows
    is not represented, so the row and its exact reader stay."""
    union = _union(later)
    held = set(union["decisions"]) | union["members"]

    def placed(ref: str) -> bool:
        revision, latest = old["revisions"].get(ref), union["places"].get(old["places"].get(ref))
        return type(revision) is int and type(latest) is int and latest >= revision

    return (all(ref in held or placed(ref) for ref in old["decisions"])
            and old["unbound"] <= union["unbound"] and old["records"] <= union["records"]
            and all(type(r) is not int or type(union["record_revisions"].get(rid)) is int  # the same record at its
                    and union["record_revisions"][rid] >= r for rid, r in old["record_revisions"].items())  # revision
            and all(ref in union["groups"] or bool(members) and members <= held
                    for ref, members in old["group_members"].items())
            and old["keys"] - _ACCOUNT_STATE <= union["keys"]
            and all(items <= union["other"].get(key, set()) for key, items in old["other"].items()
                    if key not in _ACCOUNT_STATE))


def shown_by(part: dict, older: Sequence[dict], *, accounts: bool = False) -> bool:
    """Whether standing whole-checkout rows (``older``, their ``row_facts``) already show every fact a part shows the
    same way, so an ordinary turn need not send it while they stand: each decision with its words and standing, each
    author group with its account and each group the record is in, each decision with no binding, the record with
    its reader's account of it (surface, state, aggregate verdict, seats; ``lines``), every other field's items, and
    for the task ``accounts`` their own state exactly (``_ACCOUNT_STATE`` and whether a source is unavailable): a
    repaired gap or a resolved obligation is news the old rows contradict. A record's part with neither a decision
    nor a group shows its state alone, which no older row states typed: it is not shown."""
    union = _union(older)
    if not older or (part["records"] and not (part["decisions"] or part["grouped"])):
        return False
    if accounts and (part["unavailable"] != union["unavailable"] or any(
            part["other"].get(key, set()) != union["other"].get(key, set()) for key in _ACCOUNT_STATE)):
        return False
    return (part["records"] <= union["records"] and part["unbound"] <= union["unbound"]
            and all(union["lines"].get(rid) == line for rid, line in part["lines"].items())
            and all(union["decisions"].get(ref) == sha for ref, sha in part["decisions"].items())
            and all(union["groups"].get(ref) == sha for ref, sha in part["groups"].items())
            and part["grouped"] <= set(union["groups"])
            and all(items <= union["other"].get(key, set()) for key, items in part["other"].items())
            and (union["unavailable"] or not part["unavailable"]))


def part_standing(view: Mapping[str, Any]) -> dict:
    """A part's typed counts for its meta (the facts row reads these, never the text): its decisions by standing, and
    the author groups it holds."""
    counts = {"current": 0, "historical": 0, "open": 0, "groups": 0}
    for row in view.get("decision_rows") or []:
        if isinstance(row, Mapping):
            key = "groups" if row.get("decision_kind") == "actor_history_group" else row.get("history_role")
            if key in counts:
                counts[key] += 1
    return counts


def part_envelope(view: Mapping[str, Any]) -> dict:
    """A part's typed meta beside its identity: ``standing`` (``part_standing``) and, on the task accounts, the ids of
    the records whose change the producer says ended (``concluded``: ``review_doctrine.concluded_records``), which the
    physical cut reads without decoding a row (``concluded_parts``)."""
    concluded = view.get("concluded")
    return {"standing": part_standing(view),
            **({"concluded": sorted(concluded)} if isinstance(concluded, Mapping) and concluded else {})}


def concluded_parts(messages: Sequence[dict]) -> dict:
    """``{position: (record id, how it ended)}`` of each standing record part (the newest copy of its identity) whose
    change the newest task accounts row names concluded in its meta, not yet a decision list: what a physical cut may
    show as its decision list (``decision_list_row``). ``how`` is that accounts row's own fact for the record, read from
    the bound row (``{}`` where it cannot be read). The meta decides; no row is read for meaning."""
    latest = {identity: index for index, row in enumerate(messages)
              if (identity := _review_index_identity(row)) is not None and identity[0] == "commit"}
    at = latest.get(("commit", "accounts"))
    named = messages[at][REVIEW_CONTEXT_INDEX_KEY].get("concluded") if at is not None else None
    if not isinstance(named, list):
        return {}
    try:
        how = _resident_view(messages[at]).get("concluded")
    except (ValueError, KeyError, TypeError, AttributeError):
        how = None
    how = how if isinstance(how, Mapping) else {}
    return {latest[part]: (rid, how[rid] if isinstance(how.get(rid), Mapping) else {}) for rid in named
            if isinstance(rid, str) and (part := ("commit", "record:" + rid)) in latest
            and not _listed_envelope(messages[latest[part]][REVIEW_CONTEXT_INDEX_KEY])}


# A review part's decision a physical cut lists has only these fields; any other keeps it whole (``_listed_decision``).
_LISTED_DECISION_KEYS = frozenset({"review_record_id", "revision", "subject", "decision_kind", "seat_id", "part",
                                   "history_role", "source", "remark", "status", "reason", "decision_ref"})
_FINDING_WORDS = frozenset({"reason", "summary", "recommendation"})  # its prose, which an author's account stands for
_FINDING_FACTS = ("item", "verdict", "severity", "obligation_id")  # a finding's typed identity, never its words


def account_findings(decision: Mapping[str, Any], binding: Mapping[str, Any], notes: Mapping[int, Mapping[str, Any]]) -> dict:
    """The fields of a concluded change's settled answer whose author accounted for some findings: ``notes`` (by a
    finding's position) stand for the critic's prose of those findings. A finding keeps every other field (item,
    verdict, severity, obligation) and the decision its standing, status and source; a finding with no account keeps
    the critic's words. The row names its decision's exact binding, so the words returned later are the same decision
    (``_listed_decision`` keeps it whole, as the mind's note)."""
    findings = [copy.deepcopy(finding) if n not in notes else {
        **{key: copy.deepcopy(value) for key, value in finding.items() if key not in _FINDING_WORDS},
        "authored_view": {"authorship": "actor", "remark": notes[n]["remark"], "reason": notes[n]["reason"]}}
        for n, finding in enumerate(decision["reason"]["findings"])]
    return {"reason": {**copy.deepcopy(dict(decision["reason"])), "findings": findings},
            **({"remark": copy.deepcopy(findings)} if _same_json(decision.get("remark"), decision["reason"]["findings"]) else {}),
            "authored_view": {"authorship": "actor", "bound_decision": copy.deepcopy(dict(binding)),
                              "findings": sorted(notes), "rule": "Actor's account of these findings (zero-based) of a "
                              "concluded change; the critic's letter is at this decision's source; no verdict, standing "
                              "or closure changes."}}


def ended_fact(concluded: Any, rid: Any) -> Any:
    """The exact 1A fact that ended ``rid`` (``review_doctrine.concluded_records``), with the head's own fact for an
    earlier round that inherits it: a choice stamped with it acts only while the reading names this same fact."""
    fact = concluded.get(rid) if isinstance(concluded, Mapping) else None
    if isinstance(fact, Mapping) and fact.get("by") == "earlier_round_of":
        return {**copy.deepcopy(dict(fact)), "head": copy.deepcopy(concluded.get(fact.get("record_id")))}
    return copy.deepcopy(fact)


def concluded_answer(history: Mapping[str, Any], entry: Mapping[str, Any], *, reach: Any = None, stamp: Any = None) -> bool:
    """A settled answer of a record this reading names ``concluded`` (never derived here), with ``stamp`` by the very fact
    a choice was made under (``ended_fact``), whose source this actor reads again (``reach``, ``own_reach``); else none."""
    row, ended = entry["row"], history.get("concluded")
    record, ref = row.get("review_record_id"), _decision_ref(row.get("source"))
    if (reach is None or not entry["bound_decision"] or row.get("decision_kind") != "review_part" or ref is None
            or row.get("history_role") not in ("current", "historical") or not isinstance(ended, Mapping)
            or not isinstance(record, str) or record not in ended or not isinstance(row.get("reason"), Mapping)
            or stamp is not None and (not isinstance(stamp, Mapping) or stamp.get(record) != ended_fact(ended, record))
            or not reach(row["source"], ref)):
        return False
    return any(isinstance(wave, Mapping) and wave.get("review_record_id") == record and isinstance(seat, Mapping)
               and seat.get("seat_id") == row.get("seat_id") and not (seat.get("response") or {}).get("unavailable")
               and _decision_ref((seat.get("response") or {}).get("source")) == ref
               for wave in history.get("rounds") or [] for seat in (wave.get("reviewers") or []
                                                                    if isinstance(wave, Mapping) else []))


def foldable_findings(history: Mapping[str, Any], entry: Mapping[str, Any], *, reach: Any = None) -> list[int]:
    """The findings of a ``concluded_answer`` its author may account for one by one; none for any other decision."""
    findings = entry["row"].get("reason", {}).get("findings") if concluded_answer(history, entry, reach=reach) else None
    return [n for n, finding in enumerate(findings) if isinstance(finding, Mapping) and "authored_view" not in finding
            and isinstance(finding.get("reason"), str)] if isinstance(findings, list) else []


def own_reach(ctx: Any, task_id: str) -> Any:
    """``reach(source, ref)``: whether this actor reads the answer at ``ref`` again through the call its address
    names: ``read_file`` of its own retained source (root ``artifact_store``, that very path), the name admitted for it
    (``arg_feedback.repair_call_available``) and those exact arguments admitted by the reader's own check
    (``core_file_tools.read_admission``: profile, binding, Presence, protected paths, availability), resolving to that
    retained file at its size (no body is read). Another task's source, the ledger reader or no tool context: none."""
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.review_history import note_read_gap
    from ouroboros.review_history_view import _reader
    from ouroboros.tools.arg_feedback import repair_call_available
    from ouroboros.tools.core_file_tools import read_admission

    roots = {getattr(ctx, "budget_drive_root", None), getattr(ctx, "drive_root", None)} - {None}

    def reach(source: Any, ref: Mapping[str, Any]) -> bool:
        read = _reader(source, ref)
        args = read.get("arguments") if isinstance(read, Mapping) else None
        if not (isinstance(args, Mapping) and read.get("tool") == "read_file" and args.get("root") == "artifact_store"
                and args.get("path") == ref.get("path") and ref.get("kind") == "task_source"
                and ref.get("root") == "artifact_store" and (not isinstance(source, Mapping) or source.get("task_id") in (
                    None, "", task_id))):
            return False
        try:
            if not repair_call_available(ctx, "read_file"):
                return False
            _root, binding, refusal = read_admission(ctx, "artifact_store", ref["path"], allow_virtual=True,
                                                     on_read_error=note_read_gap)
            if refusal is not None or binding is None:
                return False
            target = binding.target_path.resolve()
            matched = next((root for root in roots if target == (task_artifact_dir_path(root, task_id) / ref["path"]).resolve()), None)
            if matched is None:
                return False
            if target.is_file():
                return target.stat().st_size == ref["size"]
            from ouroboros.evidence_packs import handle_info
            info = handle_info(matched, task_id, ref["path"])
            return isinstance(info, dict) and info.get("size") == ref["size"]
        except Exception as exc:  # noqa: BLE001 -- an address whose admission cannot be read opens nothing
            note_read_gap(exc)
            return False
    return reach


_WIRE_FINDING = ("item", "verdict", "severity", "reason", "obligation_id")  # a finding's fields as a seat writes them


def said_once(text: Any, parts: Any, findings: Mapping[str, Any]) -> tuple[Any, int]:
    """``(a seat's letter beside the answers its author chose, how many entries they hold)``. ``findings`` are those
    answers' recorded findings by part (``decision_rows[].reason``, never the rounds' mirror, whose finding words
    ``review_history.review_decision_aliases`` replaced). In the letter's one JSON value as the gate parsed it
    (``triad_review._whole_json``; a bare array answers the seat's first part) an entry that is exactly one of them in
    the fields a seat writes becomes ``{"finding": n}``, its position there, each taken once; everything else keeps its
    place and order: a PASS row (not recorded), a part left out, ``change_clean``, an entry the parser reworded or
    dropped a field of. Each recorded finding names one entry, equal ones each their own; an equal entry no finding is
    left for keeps its words. A letter that is no one JSON value, repeats a key, holds a number its JSON text would not
    give back exactly, or already holds an entry that reads as a reference (``{"finding": n}``) keeps every word."""
    from decimal import Decimal, DecimalException
    from ouroboros.triad_review import _whole_json

    def exact(literal: str) -> float:
        if Decimal(repr(number := float(literal))) != Decimal(literal):
            raise ValueError("a number the letter's JSON would not give back exactly")
        return number
    try:
        value = _whole_json(text, unique_keys=True, parse_float=exact) if isinstance(text, str) else None
    except DecimalException:
        return None, 0
    blocks = dict(value) if isinstance(value, dict) else {next(iter(parts or ()), "change"): value}
    if any(isinstance(entry, Mapping) and set(entry) == {"finding"} for entries in blocks.values()
           if isinstance(entries, list) for entry in entries):
        return value, 0
    held = 0
    for part, entries in blocks.items():
        free = {n: {key: finding[key] for key in _WIRE_FINDING if key in finding}
                for n, finding in enumerate(findings.get(part) or ()) if isinstance(finding, Mapping)}
        if isinstance(entries, list) and free:
            blocks[part] = []
            for entry in entries:
                n = next((n for n, wire in free.items() if _same_json(entry, wire)), None)
                blocks[part].append(entry if n is None else {"finding": n})
                held += free.pop(n, None) is not None
    return (blocks if isinstance(value, dict) else next(iter(blocks.values()))), held


def letters_said_once(history: Mapping[str, Any], shown: Mapping[str, Any], bodies: Sequence[dict],
                      groups: Sequence[Mapping[str, Any]]) -> dict:
    """``{body digest: that seat letter said once}`` (``rounds[i].reviewers[j].response.text``, ``said_once``) beside the
    answers its author chose: the applied ``groups``' ``answers`` and those with finding accounts, while the shown row
    lists its findings (a note on the whole decision, or a group of history in its place, does not).
    Every carrier of the letter's exact source (its seat, and any seat whose answer is ``same_content_as`` it, each by
    its record, seat and full source reference) must say it alike: one carrier left out, or an author's rebuttal that
    is the same text (``author_rebuttal.same_content_as``, whose words are read here), keeps it whole."""
    now = {row.get("decision_ref"): row for row in shown.get("decision_rows") or [] if isinstance(row, Mapping)}
    chosen = {(record, seat, part) for group in groups for record, seats in (group.get("answers") or {}).items()
              for seat, parts in seats.items() for part in parts}
    answers: dict = {}  # (record, seat, its exact source) -> {part: recorded findings}; two answers to one part: none
    for row in history.get("decision_rows") or []:
        mine = now.get(row.get("decision_ref")) if isinstance(row, Mapping) and row.get("decision_kind") == "review_part" else {}
        if isinstance(mine, Mapping) and isinstance(mine.get("reason"), Mapping) and (
                (row.get("review_record_id"), str(row.get("seat_id")), row.get("part")) in chosen
                or (mine.get("authored_view") or {}).get("findings")):
            parts = answers.setdefault((row.get("review_record_id"), row.get("seat_id"), _source_sha(row)), {})
            parts[row.get("part")] = () if row.get("part") in parts else row["reason"].get("findings")
    found: dict = {}
    for body in bodies if answers else ():
        ref = body["binding"]["source_ref"]
        if any(isinstance(wave, Mapping) and isinstance(rebuttal := wave.get("author_rebuttal"), Mapping) and ref == _immutable_ref(
                (rebuttal.get("same_content_as") or {}).get("ref")) for wave in history.get("rounds") or []):
            continue
        carriers = [(wave.get("review_record_id"), seat) for wave in history.get("rounds") or [] if isinstance(wave, Mapping)
                    for seat in wave.get("reviewers") or [] if isinstance(seat, Mapping)
                    and isinstance(response := seat.get("response"), Mapping) and ref in (
                        _immutable_ref((response.get("source") or {}).get("ref")) if "text" in response else None,
                        _immutable_ref((response.get("same_content_as") or {}).get("ref")))]
        said = [said_once(body["value"], seat.get("parts"), answers.get((rid, seat.get("seat_id"), _source_sha(
            seat["response"])), {})) for rid, seat in carriers] if body["path"][-2:] == ["response", "text"] else []
        if said and said[0][1] and all(_same_json(list(one), list(said[0])) for one in said):
            found[_sha(body["binding"])] = said[0][0]
    return found


def _source_sha(carrier: Mapping[str, Any]) -> str:
    """A carrier's exact retained source: a seat's response, or the decision row of its answer."""
    return _sha(_immutable_ref((carrier.get("source") or {}).get("ref")))


def intact_letter(row: Mapping[str, Any]) -> bool:
    """A letter's own row: its text is the one its meta binds (``visible_sha256``); no other words joined it."""
    meta, text = row.get(REVIEW_HISTORY_MESSAGE_KEY), row.get("content")
    return isinstance(meta, dict) and isinstance(text, str) and meta.get("visible_sha256") == hashlib.sha256(
        text.encode("utf-8")).hexdigest()


def letters_in_place(candidate: list, rendered: Mapping[str, tuple], floor: int | None) -> list:
    """At a fold, each letter its author's choice says once, or a row of which said it so, as the view says it now
    (``rendered``: its record and row, whole while a physical cut shows that record as its list): its newest row at
    or after ``floor`` takes that text, its earlier ones there leave. A row whose text is not the one its meta binds
    (``visible_sha256``: other words joined it) is not that letter's row and keeps every word."""
    rows: dict = {}
    for i, row in enumerate(candidate):
        if intact_letter(row) and (floor is None or i >= floor) and (
                key := _sha(row[REVIEW_HISTORY_MESSAGE_KEY].get("binding"))) in rendered:
            rows.setdefault(key, []).append(i)
    swap, gone = {}, set()
    for key, at in rows.items():
        _record, now = rendered[key]
        if now[REVIEW_HISTORY_MESSAGE_KEY].get("said_once") or any(
                candidate[i][REVIEW_HISTORY_MESSAGE_KEY].get("said_once") for i in at):
            gone.update(at[:-1])
            swap[at[-1]] = now
    return [swap.get(i, row) for i, row in enumerate(candidate) if i not in gone]


def with_ties(rows: Sequence[dict], origins: Sequence[int], saved: Sequence[Any], unit: Any) -> list:
    """Each accepted account with the capsule written with it (``account_capsule``, kept in the record only): one taken
    from this fold's request (its input ``origins`` index past the ``saved`` ties) this fold's ``unit``, a carried one
    its own saved tie, an account saved before ties none. Never matched by equal words."""
    return [{**row, **({"account_capsule": tie} if (tie := unit if i >= len(saved) else saved[i]) else {})}
            for row, i in zip(rows, origins)]


def latest_accounts(accepted: list, current: Mapping[str, Any], asked: Mapping[int, int], gaps: list,
                    requested_from: int | None) -> list:
    """The accounts that stand: explicit later selections replace earlier equal or fully covered groups, disjoint and
    partially overlapping ones keep their authored meaning, and one decision's account is either the whole decision's
    or its findings', whichever its author chose later. A group of history alone replaces its rows, so a finding's
    account there would be said applied and not show: it is a gap (``decision_held_by_author_group``)."""
    latest = {}
    for note in accepted:
        latest.pop(note_key(note), None)
        latest[note_key(note)] = note
    chosen, later_groups, whole, parted = [], [], set(), set()
    for note in reversed(list(latest.values())):
        if "bound_decisions" in note:
            members = {_sha(binding) for binding in _note_bindings(note)}
            if any(members <= newer for newer in later_groups):
                continue
            later_groups.append(members)
        else:
            decision, _number = finding_decision(note["bound_decision"])
            later, own = (whole, parted) if decision is not None else (parted, whole)
            if (key := _sha(decision or note["bound_decision"])) in later:
                continue
            own.add(key)
        chosen.append(note)
    held = {_sha(binding) for note in chosen if "bound_decisions" in note and "ended" not in note and all(current.get(
        _sha(binding), {}).get("groupable") for binding in _note_bindings(note)) for binding in _note_bindings(note)}
    hidden = [note for note in chosen if "bound_decision" in note and _sha(finding_decision(note["bound_decision"])[0] or {}) in held]
    for note in hidden:
        index = asked[id(note)]
        gaps.append({"selection": copy.deepcopy(note), "reason": "decision_held_by_author_group", **(
            {"request_index": index - requested_from} if requested_from is not None and index >= requested_from else {})})
    return [note for note in reversed(chosen) if all(note is not other for other in hidden)]


LIST_HEADING = "[Review decision list]"
LIST_RULE = ("A physical cut of this window shows this concluded record's decisions as their list (`concluded` says what "
             "record in the data ended its change): each settled seat answer by its seat, part, standing, status and, "
             "per finding, its checklist item, verdict and severity; my notes, author decisions and every open decision "
             "stay whole. The reviewer's words for an answer are at the address its `text` names, the whole record at "
             "its ledger reader in `addresses`, and the whole earlier row at `whole_row` in the cut's checkpoint. "
             "Not a new verdict, and no reason line the reviewers did not write.")


def _listed_decision(decision: Any, record: Mapping[str, Any], addresses: Mapping[str, Any]) -> dict | None:
    """A settled seat answer's list entry, or None where the decision stays whole: an open one, the mind's note
    (``authored_view``), an author decision or another kind, an answer that is not one typed object whose ``findings``
    are objects, a field outside the review part's shape, or a source with no reader in ``addresses``. The entry keeps
    its identity, seat, part, standing and status, per finding its typed facts (``_FINDING_FACTS``), and at ``text`` the
    address of the answer; a record id, revision or subject the record states once leaves the entry."""
    reason = decision.get("reason") if isinstance(decision, Mapping) else None
    findings = reason.get("findings") if isinstance(reason, Mapping) else None
    if (not isinstance(findings, list) or "discarded" in reason or decision.get("decision_kind") != "review_part"
            or decision.get("history_role") not in ("current", "historical") or set(decision) - _LISTED_DECISION_KEYS
            or not isinstance(decision.get("source"), str) or decision["source"] not in addresses
            or not all(isinstance(finding, Mapping) for finding in findings)):
        return None
    entry = {key: decision[key] for key in ("decision_ref", "decision_kind", "seat_id", "part", "history_role", "status")
             if key in decision}
    entry.update(remark=[{key: finding[key] for key in _FINDING_FACTS if key in finding} for finding in findings],
                 text=decision["source"])
    entry.update({key: decision[key] for key in ("review_record_id", "revision", "subject")
                  if key in decision and not _same_json(decision[key], record.get(key))})
    return entry


def decision_list_row(row: Mapping[str, Any], *, source: Mapping[str, Any], position: int,
                      concluded: Any = None, letter_sources: set | None = None) -> dict | None:
    """The decision list a physical cut shows in place of a concluded record's part (owner 1A, 28.11, after the list
    of 09.10: the decision list never leaves the window, texts go by address): every field of the part as written, each
    settled seat answer as its list entry (``_listed_decision``) and every other decision whole, the address table, how
    the change ended (``concluded``) and where the whole earlier row stands in the cut's checkpoint ``source``
    (``whole_row``, its pre-cut ``position``). A pure projection of the row's own bound view: nothing is read from the
    ledger, nothing is worded by the host. The envelope (``display: 2``) keeps the part's identity, standing and full
    ``sha256``: this reader holds the list as the record's standing copy (nothing is sent again until a decision changes),
    a reader from before it an unknown row it never retires. A short letter that will survive the cut needs its
    numbered findings here (``letter_sources``), so its record part stays whole."""
    meta = row.get(REVIEW_CONTEXT_INDEX_KEY)
    identity = _review_index_identity(dict(row))
    if identity is None or not identity[1].startswith("record:") or _listed_envelope(meta):
        return None
    try:
        view = dict(_resident_view(row))
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    record, addresses, decisions = view.get("review_record"), view.get("addresses"), view.get("decision_rows")
    if (not isinstance(record, Mapping) or record.get("review_record_id") != meta["record"]
            or not isinstance(addresses, Mapping) or not isinstance(decisions, list)):
        return None
    record = dict(record)
    if "subject" not in record:  # the record's subject once, as its decisions state it
        record.update(next(({"subject": d["subject"]} for d in decisions if isinstance(d, Mapping) and "subject" in d), {}))
    if isinstance(concluded, Mapping) and "rationale" in concluded:  # the author's words stay once, in the accounts
        concluded = {**{key: value for key, value in concluded.items() if key != "rationale"},
                     "rationale_at": "the task accounts' concluded"}
    entries = []
    for decision in decisions:
        listed = _listed_decision(decision, record, addresses)
        if (letter_sources and listed and listed["remark"] and (ref := _decision_ref(addresses[listed["text"]]))
                and ref["sha256"] in letter_sources):
            return None
        entries.append(listed or decision)
    view.update(review_record=record, decision_rows=entries,
                whole_row={"checkpoint": dict(source), "position": position}, **({"concluded": concluded} if concluded else {}))
    text = LIST_HEADING + "\n" + json.dumps({"family": "commit", "review_record": meta["record"], "current": view,
                                             "rule": LIST_RULE}, ensure_ascii=False, sort_keys=True)
    return {"role": "user", "content": text, REVIEW_CONTEXT_INDEX_KEY: {
        **{key: meta[key] for key in ("family", "contribution", "record", "standing", "sha256") if key in meta},
        "display": 2, "visible_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}}


def standing_checkout_rows(messages: Sequence[dict]) -> list[int]:
    """Positions of the whole-checkout change rows from before parts that still stand (none superseded yet)."""
    obsolete = set(obsolete_review_index_positions(messages))
    return [index for index, row in enumerate(messages) if index not in obsolete
            and (identity := _review_index_identity(row)) is not None and _whole_checkout(identity)]


def _covered(messages: Sequence[dict], at: int, latest: Mapping[tuple, int]) -> bool:
    """The whole-checkout row at ``at`` is represented by the parts whose newest copies stand after it, the task
    accounts among them (``represented``), or, wherever they stand, by the standing parts that show every fact it
    shows the same way (``shown_by`` too: an older binary after a rollback appends its row after parts that already
    show all of it, Astra RA3). An unreadable row, or one with a fact no standing part shows so, never is."""
    parts = {index: _row_facts(messages[index]) for identity, index in latest.items()
             if identity[0] == "commit" and not _whole_checkout(identity)}
    old = _row_facts(messages[at])
    if old is None or None in parts.values() or ("commit", "accounts") not in latest:
        return False  # no reading of the row without the task accounts
    later, standing = [facts for index, facts in parts.items() if index > at], list(parts.values())
    return ((latest[("commit", "accounts")] > at and represented(old, later))
            or (represented(old, standing) and shown_by(old, standing, accounts=True)))


def obsolete_review_index_positions(messages: Sequence[dict]) -> tuple[int, ...]:
    """The superseded copies of the resident review rows, as sorted positions: every valid copy of one identity
    (``_review_index_identity``) except the newest in ``messages``, and a whole-checkout change row from before parts
    once the parts after it represent it, or the standing parts show all of it the same way (``_covered``).

    The newest copy is never named; a row whose visible text no longer matches its
    binding is unknown and stays whole. Superseded copies are typed host state: the
    host retires them at its rewrite boundaries after retaining their exact rows: an
    applied fold and a renewal keep the whole transcript checkpoint, while a recovery
    pass after a provider refusal (``host_copies``) and a departure keep only the rows
    they remove, with their positions; ``refresh_compacted_review_context`` does the
    same at an applied authored fold. Transcript identity only, never a read of
    producer state.
    """
    latest, obsolete = {}, []
    for index, row in enumerate(messages):
        identity = _review_index_identity(row)
        if identity is not None:
            if identity in latest:
                obsolete.append(latest[identity])
            latest[identity] = index
    obsolete += [index for identity, index in latest.items()
                 if _whole_checkout(identity) and _covered(messages, index, latest)]
    return tuple(sorted(obsolete))


def decisions_split(messages: Sequence[dict]) -> str:
    """The facts row's split of the resident review decisions, typed from the change rows' meta and identity alone
    (no text decoded, Astra RA2): the newest copy of each part gives ``records R; current X, earlier Y`` (open and
    author groups when there are any, and how many records a physical cut shows as their decision list), and each
    whole-checkout row from before parts still resident is named uncounted. "" when no standing part carries counts."""
    latest = {identity: index for index, row in enumerate(messages)
              if (identity := _review_index_identity(row)) is not None and identity[0] == "commit"}
    totals, records, untyped, listed = {"current": 0, "historical": 0, "open": 0, "groups": 0}, 0, 0, 0
    for identity, index in latest.items():
        counts = messages[index][REVIEW_CONTEXT_INDEX_KEY].get("standing")
        if isinstance(counts, Mapping):
            records += identity[1].startswith("record:")
            listed += _listed_envelope(messages[index][REVIEW_CONTEXT_INDEX_KEY])
            for key in totals:
                totals[key] += counts[key] if type(counts.get(key)) is int else 0
        elif _whole_checkout(identity):
            untyped += 1
    if not records and not totals["groups"]:
        return ""
    text = (f"records {records}" + (f" ({listed} as their decision list)" if listed else "")
            + f"; current {totals['current']}, earlier {totals['historical']}")
    text += (f", open {totals['open']}" if totals["open"] else "") + (f", author groups {totals['groups']}" if totals["groups"] else "")
    return text + (f"; {untyped} earlier whole-checkout row{'s' if untyped > 1 else ''} uncounted" if untyped else "")
